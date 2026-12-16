import importlib
from types import SimpleNamespace
import torch
from torch import nn

class AddEncoderLayer(nn.Module):
    """Defined Add-Fusion: external token bank mean + post-self-attention global token."""
    def __init__(self, old):
        super().__init__()
        for name in ['self_attention','conv1','conv2','norm1','norm2','norm3','dropout']:
            setattr(self,name,getattr(old,name))
        self.activation = old.activation

    def forward(self,x,cross,x_mask=None,cross_mask=None,tau=None,delta=None):
        x = self.norm1(x+self.dropout(self.self_attention(x,x,x,attn_mask=x_mask,tau=tau,delta=None)[0]))
        g = self.norm2(x[:,-1:,:]+cross.mean(dim=1,keepdim=True))
        x = torch.cat([x[:,:-1,:],g],dim=1)
        y = self.dropout(self.activation(self.conv1(x.transpose(-1,1))))
        y = self.dropout(self.conv2(y).transpose(-1,1))
        return self.norm3(x+y)

def build(cfg):
    # Imports exactly the requested official model; bypasses exp_basic's unrelated dependencies.
    module = importlib.import_module('models.'+cfg['model'])
    model = module.Model(SimpleNamespace(**cfg))
    if cfg['variant']=='add_fusion':
        model.encoder.layers = nn.ModuleList([AddEncoderLayer(x) for x in model.encoder.layers])
    return model

def effective(model,cfg):
    d = {'parameter_count':sum(p.numel() for p in model.parameters()), 'numeric_inputs':3,
         'time_features':['HourOfDay','DayOfWeek','DayOfMonth','DayOfYear'], 'decoder_inputs':'None; encoder-only',
         'output_selection':'last 24 steps, last channel', 'source_model':cfg['model']}
    if cfg['model']=='TimeXer':
        d.update(patch_len=model.en_embedding.patch_len,stride=model.en_embedding.patch_len,
                 target_patches=model.patch_num,global_tokens=1,external_bank_tokens=6,
                 external_bank='2 numeric history + 4 historical time feature tokens',use_norm=model.use_norm)
    if cfg['model']=='PatchTST':
        d.update(patch_len=model.patch_embedding.patch_len,stride=model.patch_embedding.stride,
                 padding=str(model.patch_embedding.padding_patch_layer),patches=21)
    if cfg['model']=='DLinear':
        d.update(individual=model.individual,moving_avg=model.decompsition.moving_avg.kernel_size)
    return d

def forward(model,batch,device):
    x,y,xm = (t.to(device,non_blocking=True) for t in batch)
    p = model(x,xm,None,None)[:,-24:,-1:]
    assert p.shape==y.shape and p.shape[1:]==(24,1)
    return p,y
