import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import copy
import importlib
import numpy as np
import torch
from types import SimpleNamespace
from common import *
from build_configs import make
from train import seed_all,state_hash
from model_adapter import build,effective
from data import Windows

def check():
    checks={}
    cfg=make('NP','TimeXer',2021,'main')
    ds=Windows(cfg,'train');x,y,xm=ds[0]
    inp=x.unsqueeze(0).cuda();mark=xm.unsqueeze(0).cuda()
    seed_all(2021);m=build(cfg).cuda().eval()
    seed_all(2021);original=importlib.import_module('models.TimeXer').Model(SimpleNamespace(**cfg)).cuda().eval()
    assert state_hash(m)==state_hash(original)
    with torch.no_grad():
        a=m(inp.clone(),mark,None,None);b=original(inp.clone(),mark,None,None)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    checks['full_equals_official_same_seed_weights_input']=True
    hashes={}
    for model_name in ['TimeXer','iTransformer','PatchTST','DLinear']:
        c=make('NP',model_name,2021,'main');hs=[]
        for s in [2021,2021,2022]:
            seed_all(s);m1=build(c).cuda().eval();hs.append(state_hash(m1))
        assert hs[0]==hs[1] and hs[0]!=hs[2]
        with torch.no_grad():p=m1(inp.clone(),mark,None,None)[:,-24:,-1:]
        assert tuple(p.shape)==(1,24,1) and torch.isfinite(p).all()
        hashes[model_name]=hs
        d=effective(m1,c)
        if model_name=='PatchTST':assert d['patch_len']==16 and d['stride']==8 and d['patches']==21
        if model_name=='DLinear':assert d['individual'] is False and d['moving_avg']==25
    checks['four_models_seed_and_output_shape']=hashes
    for v in ['zero_exogenous','random_exogenous']:
        c=dict(cfg,variant=v);d=Windows(c,'train');xx,yy,mm=d[0];xx1,_,_=d[1]
        assert torch.equal(xx[:,-1],x[:,-1]) and torch.equal(yy,y) and torch.equal(mm,xm)
        assert torch.equal(d[0][0],xx) and torch.equal(xx[1:,:2],xx1[:-1,:2])
        seed_all(2021);mv=build(c).cuda().eval();captured=[]
        handle=mv.ex_embedding.value_embedding.register_forward_pre_hook(lambda mod,args:captured.append(args[0].detach().cpu()))
        with torch.no_grad():
            p1=mv(xx.unsqueeze(0).cuda(),mark,None,None)
            p2=mv(xx.unsqueeze(0).cuda(),mark,None,None)
        handle.remove();torch.testing.assert_close(p1,p2,rtol=0,atol=0)
        if v=='zero_exogenous':assert torch.count_nonzero(captured[0][:,:2,:])==0
        else:
            assert ((xx[:,:2]>=0)&(xx[:,:2]<1)).all()
            normalized=(xx-xx.mean(0))/torch.sqrt(xx.var(0,unbiased=False)+1e-5)
            torch.testing.assert_close(captured[0][0,:2,:],normalized[:,:2].T)
        checks[v+'_target_labels_time_unchanged_overlap_fixed_embedding_verified']=True
    full_count=sum(p.numel() for p in original.parameters())
    ca=dict(cfg,variant='add_fusion');add=build(ca).cuda().eval()
    removed=full_count-sum(p.numel() for p in add.parameters())
    expected=sum(p.numel() for layer in original.encoder.layers for p in layer.cross_attention.parameters())
    assert removed==expected and removed>0
    with torch.no_grad():assert tuple(add(inp,mark,None,None).shape)==(1,24,1)
    checks['add_fusion_removed_cross_attention_parameters']=removed
    # Verify restoration of optimizer and RNG yields exactly the same next training update.
    c=make('NP','iTransformer',2021,'main');seed_all(2021);ma=build(c).cuda().train()
    oa=torch.optim.Adam(ma.parameters(),lr=1e-4)
    def step(mod,opt):
        opt.zero_grad();pred=mod(inp.clone(),mark,None,None)[:,-24:,-1:];loss=(pred-y.unsqueeze(0).cuda()).square().mean();loss.backward();opt.step()
    step(ma,oa)
    saved=copy.deepcopy({'model':ma.state_dict(),'optimizer':oa.state_dict(),'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()})
    step(ma,oa);expected_hash=state_hash(ma)
    mb=build(c).cuda().train();ob=torch.optim.Adam(mb.parameters(),lr=1e-4)
    mb.load_state_dict(saved['model']);ob.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['cpu']);torch.cuda.set_rng_state_all(saved['cuda'])
    step(mb,ob);assert state_hash(mb)==expected_hash
    checks['checkpoint_rng_optimizer_next_update_exact']=True
    atomic_json(ROOT/'results/protocol_checks.json',{'passed':True,'checks':checks,'timestamp':now(),'pipeline_sha256':pipeline_fingerprint()})
    update_status('protocol_checks');print('ALL PROTOCOL CHECKS PASSED',checks)

if __name__=='__main__':check()
