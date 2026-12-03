"""Four acoustic architectures: BiRNN-CTC, BiLSTM-CTC, CNN-attention and LAS."""
import torch
from torch import nn
from .data import PAD, BOS, EOS

class CTCEncoder(nn.Module):
    def __init__(self,input_dim,vocab_size,kind='rnn',hidden=192,layers=3,dropout=.25):
        super().__init__(); rnn=nn.RNN if kind=='rnn' else nn.LSTM
        self.encoder=rnn(input_dim,hidden,layers,batch_first=True,bidirectional=True,dropout=dropout if layers>1 else 0)
        self.norm=nn.LayerNorm(hidden*2); self.drop=nn.Dropout(dropout); self.output=nn.Linear(hidden*2,vocab_size)
    def forward(self,x,lengths):
        packed=nn.utils.rnn.pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
        y,_=self.encoder(packed); y,_=nn.utils.rnn.pad_packed_sequence(y,batch_first=True)
        return self.output(self.drop(self.norm(y)))

class AdditiveAttention(nn.Module):
    def __init__(self,enc_dim,dec_dim,attn_dim=192):
        super().__init__(); self.enc=nn.Linear(enc_dim,attn_dim,bias=False); self.dec=nn.Linear(dec_dim,attn_dim,bias=False); self.v=nn.Linear(attn_dim,1,bias=False)
    def forward(self,encoder,hidden,mask):
        q=hidden[0][-1] if isinstance(hidden,tuple) else hidden[-1]
        score=self.v(torch.tanh(self.enc(encoder)+self.dec(q).unsqueeze(1))).squeeze(-1)
        score=score.masked_fill(~mask,-1e4); weights=score.softmax(-1)
        return torch.bmm(weights.unsqueeze(1),encoder).squeeze(1)

class AttentiveDecoder(nn.Module):
    def __init__(self,vocab_size,enc_dim,hidden=192,emb=128,cell='gru',dropout=.2):
        super().__init__(); self.embedding=nn.Embedding(vocab_size,emb,padding_idx=PAD); self.drop=nn.Dropout(dropout)
        self.attn=AdditiveAttention(enc_dim,hidden)
        self.cell=cell; rnn=nn.GRU if cell=='gru' else nn.LSTM
        self.rnn=rnn(emb+enc_dim,hidden,batch_first=True)
        self.out=nn.Linear(hidden+enc_dim+emb,vocab_size); self.hidden=hidden
    def step(self,token,state,enc,mask):
        emb=self.drop(self.embedding(token)); ctx=self.attn(enc,state,mask)
        y,state=self.rnn(torch.cat([emb,ctx],-1).unsqueeze(1),state)
        logits=self.out(torch.cat([y[:,0],ctx,emb],-1))
        # Decoder never emits padding, BOS, or the CTC-only blank symbol.
        logits[:,[PAD,BOS,3]]=-1e4
        return logits,state
    def forward(self,enc,lens,targets):
        mask=torch.arange(enc.size(1),device=enc.device)[None,:]<lens[:,None]
        b=enc.size(0); h=enc.new_zeros(1,b,self.hidden)
        state=(h,torch.zeros_like(h)) if self.cell=='lstm' else h
        logits=[]
        for t in range(targets.size(1)):
            z,state=self.step(targets[:,t],state,enc,mask); logits.append(z)
        return torch.stack(logits,1)
    @torch.no_grad()
    def greedy(self,enc,lens,max_len=220):
        mask=torch.arange(enc.size(1),device=enc.device)[None,:]<lens[:,None]
        b=enc.size(0); h=enc.new_zeros(1,b,self.hidden); state=(h,torch.zeros_like(h)) if self.cell=='lstm' else h
        token=torch.full((b,),BOS,device=enc.device,dtype=torch.long); out=[]; ended=torch.zeros(b,device=enc.device,dtype=torch.bool)
        for _ in range(max_len):
            z,state=self.step(token,state,enc,mask); token=z.argmax(-1); out.append(token); ended|=token.eq(EOS)
            if ended.all(): break
        return torch.stack(out,1)

class CNNEncoderDecoder(nn.Module):
    """2-D convolutional acoustic encoder, BiGRU sequence layer and attention decoder."""
    def __init__(self,input_dim,vocab_size,hidden=160):
        super().__init__()
        self.cnn=nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.BatchNorm2d(32),nn.GELU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.GELU(),nn.MaxPool2d(2))
        freq=input_dim//4
        self.proj=nn.Linear(64*freq,hidden); self.encoder=nn.GRU(hidden,hidden,batch_first=True,bidirectional=True)
        self.decoder=AttentiveDecoder(vocab_size,hidden*2,hidden=hidden,cell='gru')
    def encode(self,x,lens):
        z=self.cnn(x.unsqueeze(1)).permute(0,2,1,3).flatten(2); z=self.proj(z)
        out_lens=torch.div(lens,4,rounding_mode='floor').clamp(min=1,max=z.size(1))
        p=nn.utils.rnn.pack_padded_sequence(z,out_lens.cpu(),batch_first=True,enforce_sorted=False)
        p,_=self.encoder(p); y,_=nn.utils.rnn.pad_packed_sequence(p,batch_first=True,total_length=z.size(1))
        return y,out_lens
    def forward(self,x,lens,targets):
        e,l=self.encode(x,lens); return self.decoder(e,l,targets)
    @torch.no_grad()
    def greedy(self,x,lens,max_len=220):
        e,l=self.encode(x,lens); return self.decoder.greedy(e,l,max_len)

class LAS(nn.Module):
    """Pyramidal BiLSTM Listener with additive attention and LSTM Speller."""
    def __init__(self,input_dim,vocab_size,hidden=160,emb=128):
        super().__init__(); self.listener1=nn.LSTM(input_dim,hidden,batch_first=True,bidirectional=True)
        self.listener2=nn.LSTM(hidden*4,hidden,batch_first=True,bidirectional=True)
        self.decoder=AttentiveDecoder(vocab_size,hidden*2,hidden=hidden,emb=emb,cell='lstm')
    def encode(self,x,lens):
        p=nn.utils.rnn.pack_padded_sequence(x,lens.cpu(),batch_first=True,enforce_sorted=False)
        p,_=self.listener1(p); y,_=nn.utils.rnn.pad_packed_sequence(p,batch_first=True)
        if y.size(1)%2: y=torch.cat([y,y[:,-1:]],dim=1)
        y=y.reshape(y.size(0),y.size(1)//2,y.size(2)*2)
        lens=torch.div(lens+1,2,rounding_mode='floor').clamp(min=1,max=y.size(1))
        p=nn.utils.rnn.pack_padded_sequence(y,lens.cpu(),batch_first=True,enforce_sorted=False)
        p,_=self.listener2(p); out,_=nn.utils.rnn.pad_packed_sequence(p,batch_first=True,total_length=y.size(1))
        return out,lens
    def forward(self,x,lens,targets):
        e,l=self.encode(x,lens); return self.decoder(e,l,targets)
    @torch.no_grad()
    def greedy(self,x,lens,max_len=220):
        e,l=self.encode(x,lens); return self.decoder.greedy(e,l,max_len)

def build_model(name,input_dim,vocab_size):
    if name=='rnn': return CTCEncoder(input_dim,vocab_size,'rnn')
    if name=='lstm': return CTCEncoder(input_dim,vocab_size,'lstm')
    if name=='cnn': return CNNEncoderDecoder(input_dim,vocab_size)
    if name=='las': return LAS(input_dim,vocab_size)
    raise ValueError(f'Unknown architecture: {name}')
