"""TIMIT data discovery, transcript parsing, log-Mel features and batching."""
from __future__ import annotations
import hashlib, re
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

PAD, BOS, EOS, BLANK, UNK = 0, 1, 2, 3, 4
SPECIAL = ["<pad>", "<bos>", "<eos>", "<blank>", "<unk>"]
TEXT_TOKENS = list(" abcdefghijklmnopqrstuvwxyz'")

def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z' ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

class Vocab:
    def __init__(self, tokens=None, kind='text'):
        self.kind = kind
        self.itos = SPECIAL + (tokens if tokens is not None else TEXT_TOKENS)
        self.stoi = {s:i for i,s in enumerate(self.itos)}
    def encode(self, sequence):
        return [self.stoi.get(t, UNK) for t in sequence]
    def decode(self, ids, ctc=False):
        out=[]; prev=None
        for value in ids:
            i=int(value)
            if ctc:
                if i != BLANK and i >= len(SPECIAL) and i != prev: out.append(self.itos[i])
                prev=i
            else:
                if i == EOS: break
                if i >= len(SPECIAL): out.append(self.itos[i])
        return out if self.kind == 'phoneme' else ''.join(out).strip()
    def to_dict(self): return {"itos":self.itos, "kind":self.kind}
    @classmethod
    def from_dict(cls, obj):
        v=cls([], kind=obj.get('kind','text')); v.itos=obj['itos']; v.stoi={s:i for i,s in enumerate(v.itos)}; return v

def _split_component(path: Path):
    for part in path.parts:
        if part.upper() in ('TRAIN','TEST'): return part.upper().lower()
    return None

def _read_text(path: Path):
    raw=path.read_text(errors='ignore').strip()
    if not raw: return ''
    # TIMIT .TXT: start_sample end_sample transcript
    parts=raw.split(maxsplit=2)
    sentence=parts[2] if len(parts)==3 else raw
    return normalize_text(sentence)

def _read_phonemes(path: Path):
    phones=[]
    for line in path.read_text(errors='ignore').splitlines():
        bits=line.strip().split()
        if len(bits)>=3:
            phone=bits[2].strip().lower()
            if phone: phones.append(phone)
    return phones

def find_timit(root, target='text'):
    """Return rows with official TRAIN/TEST split and speaker-disjoint validation."""
    root=Path(root)
    if target not in ('text','phoneme'): raise ValueError("target must be 'text' or 'phoneme'")
    rows=[]
    for wav in root.rglob('*'):
        if wav.suffix.lower() != '.wav': continue
        split=_split_component(wav)
        if split is None: continue
        suffix='.TXT' if target=='text' else '.PHN'
        side=wav.with_suffix(suffix)
        if not side.exists(): side=wav.with_suffix(suffix.lower())
        if not side.exists(): continue
        sequence=_read_text(side) if target=='text' else _read_phonemes(side)
        if sequence:
            rows.append({'audio':str(wav),'sequence':sequence,'split':split,'speaker':wav.parent.name})
    if not rows:
        ext='.TXT' if target=='text' else '.PHN'
        raise RuntimeError(f"No matching .WAV + {ext} pairs found under {root}. Check the extracted TIMIT directory and selected target.")
    train=[r for r in rows if r['split']=='train']; test=[r for r in rows if r['split']=='test']
    if not train or not test:
        raise RuntimeError(f"Expected both TRAIN and TEST directories; found {len(train)} train and {len(test)} test pairs.")
    # Validation is split by speaker, never by utterance.
    speakers=sorted({r['speaker'] for r in train})
    rng=np.random.default_rng(42); rng.shuffle(speakers)
    nval=max(1, round(.10*len(speakers)))
    val_speakers=set(speakers[:nval])
    for r in train: r['split']='valid' if r['speaker'] in val_speakers else 'train'
    return rows

def build_vocab(rows, target):
    if target=='text': return Vocab(TEXT_TOKENS, kind='text')
    tokens=sorted({p for r in rows if r['split']=='train' for p in r['sequence']})
    return Vocab(tokens, kind='phoneme')

def _load_wave(path, sample_rate):
    try:
        audio, sr=sf.read(path, dtype='float32')
        if audio.ndim==2: audio=audio.mean(axis=1)
        x=torch.from_numpy(np.asarray(audio,dtype=np.float32).copy())
    except Exception:
        # Some distributions keep NIST SPHERE data under a .WAV suffix.
        import torchaudio
        x,sr=torchaudio.load(path)
        if x.ndim==2: x=x.mean(dim=0)
    if sr != sample_rate:
        import torchaudio
        x=torchaudio.functional.resample(x, sr, sample_rate)
    return x.float()

def extract_logmel(path, sample_rate=16000, n_mels=80):
    import torchaudio
    x=_load_wave(path, sample_rate)
    mel=torchaudio.transforms.MelSpectrogram(sample_rate=sample_rate,n_fft=400,win_length=400,hop_length=160,n_mels=n_mels)(x)
    feat=torch.log(mel.clamp_min(1e-6)).transpose(0,1)
    # Per-utterance normalization
    feat=(feat-feat.mean(0,keepdim=True))/(feat.std(0,keepdim=True).clamp_min(1e-5))
    return feat.contiguous()

def apply_spec_augment(feat, time_masks=2, freq_masks=2, max_time=30, max_freq=8):
    """Light SpecAugment on normalized [time, mel] features; training data only."""
    feat = feat.clone()
    t, f = feat.shape
    for _ in range(time_masks):
        width = int(torch.randint(0, min(max_time, t) + 1, (1,)).item())
        if width:
            start = int(torch.randint(0, max(1, t - width + 1), (1,)).item())
            feat[start:start + width, :] = 0.0
    for _ in range(freq_masks):
        width = int(torch.randint(0, min(max_freq, f) + 1, (1,)).item())
        if width:
            start = int(torch.randint(0, max(1, f - width + 1), (1,)).item())
            feat[:, start:start + width] = 0.0
    return feat


class TimitDataset(Dataset):
    def __init__(self, rows, vocab, target='text', cache_dir=None, sample_rate=16000, n_mels=80, augment=False):
        self.rows=rows; self.vocab=vocab; self.target=target; self.cache_dir=Path(cache_dir) if cache_dir else None
        self.sample_rate=sample_rate; self.n_mels=n_mels; self.augment=augment
        if self.cache_dir: self.cache_dir.mkdir(parents=True,exist_ok=True)
    def _get_features(self, path):
        cache=None
        if self.cache_dir:
            st=Path(path).stat()
            key=hashlib.sha1(f"{path}|{st.st_size}|{st.st_mtime_ns}|{self.sample_rate}|{self.n_mels}".encode()).hexdigest()
            cache=self.cache_dir/f'{key}.pt'
            if cache.exists(): return torch.load(cache,map_location='cpu',weights_only=True)
        feat=extract_logmel(path,self.sample_rate,self.n_mels)
        if cache:
            tmp=cache.with_suffix('.tmp'); torch.save(feat,tmp); tmp.replace(cache)
        return feat
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        row=self.rows[i]
        feat=self._get_features(row['audio'])
        if self.augment:
            feat=apply_spec_augment(feat)
        seq=row['sequence'] if self.target=='phoneme' else list(row['sequence'])
        ids=torch.tensor(self.vocab.encode(seq),dtype=torch.long)
        return feat,ids,row['sequence'],row['audio']

def collate(batch):
    feats,targets,refs,paths=zip(*batch)
    lengths=torch.tensor([len(x) for x in feats],dtype=torch.long)
    max_t=int(lengths.max()); x=torch.zeros(len(batch),max_t,feats[0].shape[1])
    for i,f in enumerate(feats): x[i,:len(f)]=f
    target_lens=torch.tensor([len(t) for t in targets],dtype=torch.long)
    flat=torch.cat(targets) if int(target_lens.sum()) else torch.empty(0,dtype=torch.long)
    max_u=max(len(t)+1 for t in targets)
    dec_in=torch.full((len(batch),max_u),PAD,dtype=torch.long)
    dec_out=torch.full((len(batch),max_u),PAD,dtype=torch.long)
    for i,t in enumerate(targets):
        seq=torch.cat([torch.tensor([BOS]),t,torch.tensor([EOS])])
        dec_in[i,:len(seq)-1]=seq[:-1]; dec_out[i,:len(seq)-1]=seq[1:]
    return x,lengths,flat,target_lens,dec_in,dec_out,refs,paths
