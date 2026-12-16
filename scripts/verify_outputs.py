import argparse
import numpy as np
import pandas as pd
from common import *

def verify(cfg,deep=True):
    out=ROOT/'runs'/cfg['run_id']
    success=read_json(out/'SUCCESS.json')
    assert success['config_sha256']==cfg['config_sha256']
    assert success['stage']==cfg['stage']
    assert read_json(out/'config.json')==cfg
    assert source_fingerprint()==cfg['source_sha256'] and pipeline_fingerprint()==cfg['pipeline_sha256']
    assert sha(SOURCE/'dataset/EPF'/(cfg['dataset']+'.csv'))==cfg['data_sha256']
    assert sha(ROOT/cfg['scaler_reference'])==cfg['scaler_sha256']
    checks=read_json(out/'output_checksums.json')
    assert sha(out/'output_checksums.json')==success['outputs_sha256']
    for f,h in checks.items():
        assert (out/f).exists(),f
        if deep:assert sha(out/f)==h,f+' corrupt'
    m=read_json(out/'metrics.json')
    assert (out/'train.log').is_file() and (out/'train.log').stat().st_size>0
    assert m['status']=='success'
    assert all(m[k]==cfg[k] for k in ['run_id','dataset','model','variant','seed','suite','profile','config_sha256'])
    p=np.load(out/'pred.npy');y=np.load(out/'true.npy')
    assert p.shape==y.shape and p.shape[1:]==(24,1) and np.isfinite(p).all() and np.isfinite(y).all()
    d=p.astype('float64')-y.astype('float64')
    assert abs(np.mean(d*d)-m['mse'])<1e-11 and abs(np.mean(abs(d))-m['mae'])<1e-11
    index=pd.read_csv(out/'forecast_index.csv')
    expected=pd.read_csv(ROOT/'data_audit'/(cfg['dataset']+'_forecast_index.csv')).iloc[:len(p)]
    pd.testing.assert_frame_equal(index,expected)
    source=pd.read_csv(SOURCE/'dataset/EPF'/(cfg['dataset']+'.csv'))
    scaler=read_json(ROOT/cfg['scaler_reference'])
    target=((source['OT'].to_numpy(dtype='float64')-scaler['scaler_mean'][-1])/scaler['scaler_scale'][-1]).astype('float32')
    starts=np.arange(len(source)-int(len(source)*.2),len(source)-int(len(source)*.2)+len(y))
    np.testing.assert_array_equal(y[:,:,0],target[starts[:,None]+np.arange(24)[None,:]])
    hist=pd.read_csv(out/'epoch_metrics.csv')
    assert m['best_epoch']==int(hist.loc[hist.val_mse==hist.val_mse.min(),'epoch'].iloc[-1])
    assert abs(float(hist.val_mse.min())-m['best_val_mse'])<1e-10
    assert m['epochs_completed']==len(hist) and 1<=len(hist)<=cfg['train_epochs']
    if cfg['stage']=='formal':
        assert len(p)==len(pd.read_csv(ROOT/'data_audit'/(cfg['dataset']+'_forecast_index.csv')))
        assert len(hist)==cfg['train_epochs'] or len(hist)-m['best_epoch']>=cfg['patience']
    return m

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--expected-main',type=int,default=60);ap.add_argument('--expected-ablation',type=int,default=18);a=ap.parse_args()
    state=read_json(ROOT/'RUN_STATUS.json');good=[];errors=[]
    for rid,r in state['runs'].items():
        if r['status']=='success':
            try:
                assert r.get('exit_code')==0,'native process exit code not confirmed'
                good.append(verify(read_json(r['config'])))
            except Exception as e:errors.append({'run_id':rid,'error':repr(e)})
    counts={s:sum(x['suite']==s for x in good) for s in ['main','ablation','smoke']}
    result={'verified':counts,'expected':{'main':a.expected_main,'ablation':a.expected_ablation},'errors':errors,
            'complete':counts['main']==a.expected_main and counts['ablation']==a.expected_ablation and not errors,'timestamp':now()}
    atomic_json(ROOT/'results/verification.json',result);print(json.dumps(result,ensure_ascii=False))
    if errors:raise SystemExit(1)
    if not result['complete']:raise SystemExit(2)
