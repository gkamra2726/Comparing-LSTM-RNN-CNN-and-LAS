"""Run inference on one TIMIT-style WAV file using a trained checkpoint."""
import argparse,torch
from .data import extract_logmel,Vocab
from .utils import load_checkpoint

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--audio',required=True); a=p.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model,vocab,ck=load_checkpoint(a.checkpoint,device)
    feat=extract_logmel(a.audio); x=feat.unsqueeze(0).to(device); lens=torch.tensor([len(feat)],device=device)
    with torch.no_grad():
        if ck['model_name'] in ('rnn','lstm'):
            logits=model(x,lens); logits[...,:3]=-1e4; ids=logits.argmax(-1)[0].tolist(); pred=vocab.decode(ids,ctc=True)
        else: pred=vocab.decode(model.greedy(x,lens)[0].tolist())
    if ck['target']=='phoneme': print('Predicted phonemes:', ' '.join(pred))
    else: print('Predicted transcript:',pred)
if __name__=='__main__': main()
