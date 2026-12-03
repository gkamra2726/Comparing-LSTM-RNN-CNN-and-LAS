import json, random
from pathlib import Path
import numpy as np
import torch
from .data import Vocab

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def save_checkpoint(path,model,model_name,vocab,target,epoch,metrics,input_dim=80):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    torch.save({'model':model.state_dict(),'model_name':model_name,'target':target,'vocab':vocab.to_dict(),'epoch':epoch,'metrics':metrics,'input_dim':input_dim},path)

def load_checkpoint(path,device):
    from .models import build_model
    ck=torch.load(path,map_location=device,weights_only=False); vocab=Vocab.from_dict(ck['vocab'])
    model=build_model(ck['model_name'],ck.get('input_dim',80),len(vocab.itos)).to(device)
    model.load_state_dict(ck['model']); model.eval(); return model,vocab,ck

def write_json(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True); Path(path).write_text(json.dumps(obj,indent=2))
