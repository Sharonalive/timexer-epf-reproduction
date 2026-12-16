import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import gc
import hashlib
import random
import time
import traceback
import numpy as np
import torch
from common import *
from data import loader,forecast_index
from model_adapter import build,effective,forward

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)

def state_hash(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def atomic_torch(path,obj):
    temp=path.with_name(path.name+'.tmp')
    # PyTorch 2.0 Windows zip writer mishandles non-ASCII filenames; Python opens Unicode paths correctly.
    with temp.open('wb') as f:torch.save(obj,f)
    os.replace(str(temp),str(path))

def load_torch(path,device='cpu'):
    with path.open('rb') as f:return torch.load(f,map_location=device)

def evaluate(model,dl,cfg,device,collect=False):
    model.eval();sse=0.;sae=0.;n=0;preds=[];truths=[]
    with torch.no_grad():
        for j,b in enumerate(dl):
            if cfg.get('max_eval_batches') and j>=cfg['max_eval_batches']: break
            with torch.cuda.amp.autocast(enabled=cfg['amp']):
                p,y=forward(model,b,device)
            assert torch.isfinite(p).all() and torch.isfinite(y).all()
            pn=p.detach().cpu().numpy();yn=y.detach().cpu().numpy()
            d=pn.astype('float64')-yn.astype('float64')
            sse+=np.square(d).sum();sae+=np.abs(d).sum();n+=d.size
            if collect:preds.append(pn);truths.append(yn)
    assert n>0
    return sse/n,sae/n,(np.concatenate(preds) if collect else None),(np.concatenate(truths) if collect else None)

def validate_inputs(cfg):
    base={k:v for k,v in cfg.items() if k not in ['config_sha256','run_id']}
    assert obj_sha(base)==cfg['config_sha256'],'config content hash mismatch'
    assert commit()==cfg['source_commit']
    assert source_fingerprint()==cfg['source_sha256'],'source changed; rebuild configs'
    assert pipeline_fingerprint()==cfg['pipeline_sha256'],'training code changed; rebuild configs'
    assert sha(SOURCE/'dataset/EPF'/(cfg['dataset']+'.csv'))==cfg['data_sha256']
    assert sha(ROOT/cfg['scaler_reference'])==cfg['scaler_sha256']
    import importlib.metadata as md
    assert all(md.version(k)==v for k,v in cfg['environment_packages'].items()),'package versions changed'

def run(cfg,resume):
    validate_inputs(cfg)
    assert torch.cuda.is_available(),'GPU required; do not silently run on CPU'
    out=ROOT/'runs'/cfg['run_id'];out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/'config.json',cfg)
    env=read_json(ROOT/'environment.json');env.update(run_python=sys.executable,run_time=now(),run_gpu=torch.cuda.get_device_name(0))
    atomic_json(out/'environment.json',env)
    seed_all(cfg['seed']);device=torch.device(cfg['device'])
    gen=torch.Generator().manual_seed(cfg['seed'])
    ds,train_dl=loader(cfg,'train',gen);_,val_dl=loader(cfg,'val')
    model=build(cfg).float().to(device)
    details=effective(model,cfg);details['initialization_sha256']=state_hash(model)
    atomic_json(out/'effective_model.json',details)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'],weight_decay=0.)
    amp_scaler=torch.cuda.amp.GradScaler(enabled=cfg['amp'])
    best=float('inf');bad=0;best_epoch=0;history=[];start_epoch=0;elapsed_before=0.
    last=out/'checkpoint_last.pth'
    if resume and last.exists():
        s=load_torch(last)
        assert s['config_sha256']==cfg['config_sha256']
        model.load_state_dict(s['model']);optimizer.load_state_dict(s['optimizer']);amp_scaler.load_state_dict(s['amp_scaler'])
        random.setstate(s['python_rng']);np.random.set_state(s['numpy_rng']);torch.set_rng_state(s['torch_rng']);torch.cuda.set_rng_state_all(s['cuda_rng'])
        gen.set_state(s['loader_rng'])
        start_epoch=s['epoch'];best=s['best'];bad=s['bad'];best_epoch=s['best_epoch'];history=s['history'];elapsed_before=s['train_wall_s']
        print('RESUMED completed epoch',start_epoch,flush=True)
    print('START',cfg['run_id'],'windows',len(ds),'params',details['parameter_count'],flush=True)
    torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
    for epoch in range(start_epoch,cfg['train_epochs']):
        if bad>=cfg['patience']:break
        model.train();t0=time.perf_counter();total=0.;num=0
        for j,b in enumerate(train_dl):
            if cfg.get('max_train_batches') and j>=cfg['max_train_batches']:break
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=cfg['amp']):
                p,y=forward(model,b,device);loss=torch.nn.functional.mse_loss(p,y)
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite training loss')
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(optimizer)
            # Infinite max_norm validates finite gradients without changing their values.
            torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True,foreach=True)
            amp_scaler.step(optimizer);amp_scaler.update()
            total+=float(loss.detach())*y.numel();num+=y.numel()
            if (j+1)%1000==0:print('epoch',epoch+1,'batch',j+1,'/',len(train_dl),'seconds',round(time.perf_counter()-t0,1),flush=True)
        val,_,_,_=evaluate(model,val_dl,cfg,device)
        if val<=best:
            best=val;best_epoch=epoch+1;bad=0
            atomic_torch(out/'checkpoint_best.pth',model.state_dict())
        else:bad+=1
        row={'epoch':epoch+1,'train_mse':total/num,'val_mse':val,'lr':optimizer.param_groups[0]['lr'],
             'epoch_wall_s':time.perf_counter()-t0,'best_epoch':best_epoch}
        history.append(row)
        with (out/'epoch_metrics.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(history)
        # Same type1 timing as official: end of epoch 1 sets lr to 1e-4, then halves.
        for group in optimizer.param_groups:group['lr']=cfg['learning_rate']*(.5**epoch)
        atomic_torch(last,{'model':model.state_dict(),'optimizer':optimizer.state_dict(),'amp_scaler':amp_scaler.state_dict(),
            'epoch':epoch+1,'best':best,'best_epoch':best_epoch,'bad':bad,'history':history,
            'train_wall_s':elapsed_before+time.perf_counter()-started,'config_sha256':cfg['config_sha256'],
            'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
            'cuda_rng':torch.cuda.get_rng_state_all(),'loader_rng':gen.get_state(),
            'scheduler':{'kind':'official_type1','next_lr':optimizer.param_groups[0]['lr']}})
        print(json.dumps(row),flush=True)
    train_wall=elapsed_before+time.perf_counter()-started
    model.load_state_dict(load_torch(out/'checkpoint_best.pth',device));model.eval()
    # Test loader first constructed only after all model selection is finished.
    test_ds,test_dl=loader(cfg,'test')
    warm=next(iter(test_dl))
    with torch.no_grad():
        for _ in range(3):forward(model,warm,device)
    torch.cuda.synchronize();t0=time.perf_counter()
    mse,mae,pred,true=evaluate(model,test_dl,cfg,device,True)
    torch.cuda.synchronize();test_wall=time.perf_counter()-t0
    np.save(out/'pred.npy',pred);np.save(out/'true.npy',true)
    idx=forecast_index(cfg['dataset']).iloc[:len(pred)]
    idx.to_csv(out/'forecast_index.csv',index=False)
    assert pred.shape==true.shape and pred.shape[1:]==(24,1)
    assert cfg['suite']=='smoke' or len(pred)==len(test_ds)
    d=pred.astype('float64')-true.astype('float64')
    assert abs(np.mean(d*d)-mse)<1e-12 and abs(np.mean(abs(d))-mae)<1e-12
    metrics=dict(run_id=cfg['run_id'],dataset=cfg['dataset'],model=cfg['model'],variant=cfg['variant'],suite=cfg['suite'],
        seed=cfg['seed'],profile=cfg['profile'],status='success',config_sha256=cfg['config_sha256'],mse=mse,mae=mae,
        best_epoch=best_epoch,best_val_mse=best,epochs_completed=len(history),train_wall_s=train_wall,test_wall_s=test_wall,
        inference_seconds_per_sample=test_wall/len(pred),timing='3 warmup batches; synchronized; includes dataloader and host transfer, excludes loading/plotting',
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        parameter_count=details['parameter_count'],initialization_sha256=details['initialization_sha256'],
        actual_batch=cfg['batch_size'],effective_batch=cfg['batch_size'],amp=cfg['amp'],device=torch.cuda.get_device_name(0),
        test_samples=len(pred),error='',finished_at=now())
    atomic_json(out/'metrics.json',metrics)
    files=['config.json','environment.json','effective_model.json','epoch_metrics.csv','checkpoint_best.pth',
           'checkpoint_last.pth','metrics.json','pred.npy','true.npy','forecast_index.csv']
    atomic_json(out/'output_checksums.json',{f:sha(out/f) for f in files})
    atomic_json(out/'SUCCESS.json',{'config_sha256':cfg['config_sha256'],'outputs_sha256':sha(out/'output_checksums.json'),
        'stage':cfg['stage'],'finished_at':now()})
    print('VERIFIED_SUCCESS',json.dumps(metrics),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    try:run(read_json(a.config),a.resume)
    except BaseException:
        traceback.print_exc();raise
    finally:
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
