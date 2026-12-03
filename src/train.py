"""Train and evaluate one architecture on either TIMIT sentence or phoneme targets."""
import argparse,csv,time
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from .data import find_timit,build_vocab,TimitDataset,collate,BLANK,PAD
from .models import build_model
from .metrics import batch_metrics
from .utils import seed_everything,save_checkpoint,write_json

MODELS=('rnn','lstm','cnn','las')
def decode_ctc(logits,lengths,vocab):
    ids=logits.argmax(-1)
    return [vocab.decode(ids[i,:int(lengths[i])].tolist(),ctc=True) for i in range(len(ids))]

def loss_for(model_name,model,batch,device,ctc_loss,ce_loss,train=True):
    x,lens,flat,tl,di,do,refs,paths=batch
    x=x.to(device); lens=lens.to(device)
    if model_name in ('rnn','lstm'):
        logits=model(x,lens).clone(); logits[...,:len(('pad','bos','eos'))]=-1e4
        logp=logits.float().log_softmax(-1).transpose(0,1)
        loss=ctc_loss(logp,flat.to(device),lens.cpu(),tl.cpu())
        preds=decode_ctc(logits,lens, None) if False else None
        return loss,logits,refs,lens,preds
    di=di.to(device); do=do.to(device); logits=model(x,lens,di)
    loss=ce_loss(logits.reshape(-1,logits.size(-1)),do.reshape(-1))
    return loss,logits,refs,lens,None

@torch.no_grad()
def evaluate(model,loader,device,name,vocab,target,ctc_loss,ce_loss):
    model.eval(); losses=[]; refs=[]; hyps=[]
    for batch in loader:
        loss,logits,brefs,lens,_=loss_for(name,model,batch,device,ctc_loss,ce_loss,False)
        losses.append(float(loss.item())); refs.extend(brefs)
        if name in ('rnn','lstm'): pred=decode_ctc(logits,lens,vocab)
        else:
            x=batch[0].to(device); l=batch[1].to(device)
            pred=[vocab.decode(row.tolist()) for row in model.greedy(x,l)]
        hyps.extend(pred)
    metrics=batch_metrics(refs,hyps,target); metrics['loss']=sum(losses)/max(1,len(losses))
    return metrics,refs,hyps

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True); p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--target',choices=['text','phoneme'],default='text'); p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=8); p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--workers',type=int,default=2); p.add_argument('--cache-dir',default='feature_cache')
    p.add_argument('--out',default='checkpoints'); p.add_argument('--results',default='outputs')
    p.add_argument('--patience',type=int,default=8); p.add_argument('--min-delta',type=float,default=0.001); p.add_argument('--no-amp',action='store_true'); p.add_argument('--seed',type=int,default=42)
    args=p.parse_args(); seed_everything(args.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device:',device)
    rows=find_timit(args.data,args.target); splits={s:[r for r in rows if r['split']==s] for s in ('train','valid','test')}
    print('Utterances:',{k:len(v) for k,v in splits.items()})
    vocab=build_vocab(rows,args.target); print('Vocabulary size:',len(vocab.itos))
    ds={k:TimitDataset(v,vocab,args.target,args.cache_dir,augment=(k=='train')) for k,v in splits.items()}
    loaders={k:DataLoader(ds[k],batch_size=args.batch_size,shuffle=k=='train',num_workers=args.workers,
        collate_fn=collate,pin_memory=device.type=='cuda',persistent_workers=args.workers>0) for k in ds}
    model=build_model(args.model,80,len(vocab.itos)).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=3,min_lr=1e-6)
    ctc_loss=nn.CTCLoss(blank=BLANK,zero_infinity=True); ce_loss=nn.CrossEntropyLoss(ignore_index=PAD)
    amp=device.type=='cuda' and not args.no_amp
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    ckpt_dir=Path(args.out); result_dir=Path(args.results); ckpt_dir.mkdir(parents=True,exist_ok=True); result_dir.mkdir(parents=True,exist_ok=True)
    tag=f'{args.model}_{args.target}'; ckpt_path=ckpt_dir/f'{tag}_best.pt'; best_score=float('inf'); best_wer=float('inf'); best_cer=float('inf'); bad=0; history=[]; start=time.time()
    for epoch in range(1,args.epochs+1):
        model.train(); train_losses=[]
        for batch in loaders['train']:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                loss,*_=loss_for(args.model,model,batch,device,ctc_loss,ce_loss)
            if not torch.isfinite(loss):
                print('Skipping non-finite batch loss'); continue
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(optimizer); scaler.update(); train_losses.append(float(loss.item()))
        vm,_,_=evaluate(model,loaders['valid'],device,args.model,vocab,args.target,ctc_loss,ce_loss)
        scheduler.step(vm['loss'])
        # Select checkpoints using the actual transcription objective, not loss alone.
        # WER is primary; CER contributes a smaller tie-breaking/secondary weight.
        selection_score = vm['wer'] + 0.25 * vm['cer'] if args.target == 'text' else vm['per']
        row={'epoch':epoch,'train_loss':sum(train_losses)/max(1,len(train_losses)),
             'selection_score':selection_score,'learning_rate':optimizer.param_groups[0]['lr'],
             **{'valid_'+k:v for k,v in vm.items()}}
        history.append(row); print(row,flush=True)
        if selection_score < best_score - args.min_delta:
            best_score=selection_score; best_wer=vm.get('wer',float('nan')); best_cer=vm.get('cer',float('nan'))
            bad=0; save_checkpoint(ckpt_path,model,args.model,vocab,args.target,epoch,vm)
        else:
            bad+=1
            if bad>=args.patience:
                print(f'Early stopping after {epoch} epochs (no validation-score improvement for {args.patience} epochs).',flush=True)
                break
    ck=torch.load(ckpt_path,map_location=device,weights_only=False); model.load_state_dict(ck['model'])
    tm,refs,hyps=evaluate(model,loaders['test'],device,args.model,vocab,args.target,ctc_loss,ce_loss)
    tm.update({'training_time_sec':round(time.time()-start,2),'parameter_count':sum(p.numel() for p in model.parameters()),'best_epoch':ck['epoch'],'target':args.target,'model':args.model,'checkpoint_selection':'validation WER + 0.25*CER' if args.target=='text' else 'validation PER','max_epochs':args.epochs,'early_stopping_patience':args.patience})
    save_checkpoint(ckpt_path,model,args.model,vocab,args.target,ck['epoch'],tm)
    with (result_dir/f'{tag}_test_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['audio','reference','prediction']); w.writerows((row['audio'],' '.join(r) if isinstance(r,list) else r,' '.join(h) if isinstance(h,list) else h) for row,r,h in zip(splits['test'],refs,hyps))
    write_json(result_dir/f'{tag}_history.json',history); write_json(result_dir/f'{tag}_test_metrics.json',tm)
    print('TEST METRICS:',tm,flush=True)
if __name__=='__main__': main()
