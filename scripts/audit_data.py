import argparse
import numpy as np
import pandas as pd
from common import ROOT,SOURCE,DATASETS,atomic_json,sha,update_status
from data import official,forecast_index

def audit(dataset):
    p=SOURCE/'dataset/EPF'/(dataset+'.csv')
    df=pd.read_csv(p); dates=pd.to_datetime(df.date)
    columns=[c for c in df.columns if c not in ['date','OT']]+['OT']
    n=len(df); nt=int(n*.7); ntest=int(n*.2); nv=n-nt-ntest
    assert len(columns)==3 and dates.is_monotonic_increasing and not dates.duplicated().any()
    assert (dates.diff().dropna()==pd.Timedelta(hours=1)).all()
    assert not df.isna().any().any() and np.isfinite(df[columns].to_numpy()).all()
    splits={}; scaler=None
    for split,lo,hi in [('train',0,nt),('val',nt,nt+nv),('test',nt+nv,n)]:
        ds=official(dataset,split)
        scaler=ds.scaler
        np.testing.assert_allclose(scaler.mean_,df[columns].iloc[:nt].mean().to_numpy())
        np.testing.assert_allclose(scaler.scale_,df[columns].iloc[:nt].std(ddof=0).to_numpy())
        offset=0 if split=='train' else lo-168
        starts=np.arange(offset+168,hi-24+1)
        assert len(starts)==len(ds) and (starts>=lo).all() and (starts+23<hi).all()
        assert (dates.iloc[starts-1].to_numpy()<dates.iloc[starts].to_numpy()).all()
        splits[split]={'target_start_row_0based':lo,'target_end_exclusive':hi,'input_start_row':offset,
                       'windows':len(ds),'first_label':str(dates.iloc[starts[0]]),
                       'last_label':str(dates.iloc[starts[-1]+23]),'all_window_time_assertions':True}
    out={'dataset':dataset,'sha256':sha(p),'rows':n,'columns_original':list(df.columns),'columns_model':columns,
         'dtypes':{c:str(t) for c,t in df.dtypes.items()},'start':str(dates.iloc[0]),'end':str(dates.iloc[-1]),
         'interval_counts_seconds':{str(k.total_seconds()):int(v) for k,v in dates.diff().value_counts().items()},
         'duplicates':0,'missing':df.isna().sum().to_dict(),'infinity':0,'target':'OT','exogenous_columns':columns[:-1],
         'splits':splits,'train_rows':nt,'val_rows':nv,'test_rows':ntest,
         'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),'scaler_fit_rows':[0,nt],
         'fixed_plot_sample_ids':[0,(splits['test']['windows']-1)//2,splits['test']['windows']-1]}
    atomic_json(ROOT/'data_audit'/(dataset+'.json'),out)
    forecast_index(dataset).to_csv(ROOT/'data_audit'/(dataset+'_forecast_index.csv'),index=False)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--datasets',nargs='+',default=DATASETS); args=ap.parse_args()
    records=[audit(d) for d in args.datasets]
    pd.DataFrame([{k:r[k] for k in ['dataset','rows','train_rows','val_rows','test_rows','sha256','start','end']} for r in records]).to_csv(ROOT/'data_audit/overview.csv',index=False)
    update_status('data_audit')
    print([(r['dataset'],r['rows'],{s:x['windows'] for s,x in r['splits'].items()}) for r in records])
