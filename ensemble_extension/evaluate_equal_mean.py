"""Fixed three-seed ensemble reassessment. No model training or test-fitted weights."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

EXT=Path(__file__).resolve().parent;ROOT=EXT.parent
sys.path.insert(0,str(ROOT/'scripts'))
from common import read_json,atomic_json,sha,obj_sha,now
from verify_outputs import verify

DATASETS=['NP','PJM','BE','FR','DE'];SEEDS=[2021,2022,2023]


def main():
    for name in ['runs','results']:(EXT/name).mkdir(parents=True,exist_ok=True)
    ids=read_json(ROOT/'configs/ACTIVE_CONFIGS.json')['run_ids'];state=read_json(ROOT/'RUN_STATUS.json')
    rows=[];manifests=[]
    for dataset in DATASETS:
        metrics=[];preds=[];truth=None;members=[];indices=None
        for seed in SEEDS:
            rid=next(x for x in ids if x.startswith(f'{dataset}_TimeXer_full_s{seed}_main_'))
            record=state['runs'][rid];assert record['status']=='success' and record['exit_code']==0
            cfg=read_json(record['config']);met=verify(cfg,deep=False);out=ROOT/'runs'/rid
            checksum=read_json(out/'output_checksums.json')
            for filename in ['pred.npy','true.npy','forecast_index.csv','checkpoint_best.pth']:
                assert sha(out/filename)==checksum[filename]
            p=np.load(out/'pred.npy').astype('float64');y=np.load(out/'true.npy')
            ix=pd.read_csv(out/'forecast_index.csv')
            if truth is None:truth=y;indices=ix
            else:
                np.testing.assert_array_equal(truth,y);pd.testing.assert_frame_equal(indices,ix)
            metrics.append(met);preds.append(p)
            members.append(dict(seed=seed,run_id=rid,config_sha256=cfg['config_sha256'],
                pred_sha256=sha(out/'pred.npy'),best_checkpoint_sha256=sha(out/'checkpoint_best.pth'),
                best_val_mse=met['best_val_mse'],weight=1/3))
        stack=np.stack(preds);mean=stack.mean(0);delta=mean-truth.astype('float64')
        mse=float(np.square(delta).mean());mae=float(np.abs(delta).mean())
        base_mse=float(np.mean([m['mse'] for m in metrics]));base_mae=float(np.mean([m['mae'] for m in metrics]))
        diversity=float(np.square(stack-mean[None]).mean())
        assert abs(base_mse-mse-diversity)<1e-12
        assert np.all(np.abs(delta)<=np.abs(stack-truth[None]).mean(0)+1e-12)
        selected=min(metrics,key=lambda x:x['best_val_mse'])
        row=dict(dataset=dataset,mean_single_mse=base_mse,ensemble_mse=mse,
            mse_improvement_pct=100*(base_mse-mse)/base_mse,mean_single_mae=base_mae,ensemble_mae=mae,
            mae_improvement_pct=100*(base_mae-mae)/base_mae,validation_selected_seed=selected['seed'],
            validation_selected_mse=selected['mse'],validation_selected_mae=selected['mae'],
            mse_improvement_vs_validation_selected_pct=100*(selected['mse']-mse)/selected['mse'],
            mae_improvement_vs_validation_selected_pct=100*(selected['mae']-mae)/selected['mae'],
            member_forecast_diversity_mse=diversity,model_count=3,test_windows=len(mean))
        rows.append(row);out=EXT/'runs'/(dataset+'_equal_mean_2021_2022_2023');out.mkdir(parents=True,exist_ok=True)
        np.save(out/'pred.npy',mean);np.save(out/'true.npy',truth);indices.to_csv(out/'forecast_index.csv',index=False)
        atomic_json(out/'members.json',dict(rule='unweighted arithmetic mean; float64 accumulation',members=members))
        atomic_json(out/'metrics.json',row)
        manifest={n:sha(out/n) for n in ['pred.npy','true.npy','forecast_index.csv','members.json','metrics.json']}
        atomic_json(out/'output_checksums.json',manifest);manifests.append(dict(dataset=dataset,files=manifest))
    df=pd.DataFrame(rows);df.to_csv(EXT/'results/comparison.csv',index=False)
    macro={k:float(df[k].mean()) for k in ['mean_single_mse','ensemble_mse','mean_single_mae','ensemble_mae']}
    macro.update(mse_improvement_pct=100*(macro['mean_single_mse']-macro['ensemble_mse'])/macro['mean_single_mse'],
                 mae_improvement_pct=100*(macro['mean_single_mae']-macro['ensemble_mae'])/macro['mean_single_mae'])
    atomic_json(EXT/'results/verification.json',dict(time=now(),new_training_runs=0,evaluated_ensembles=5,
        original_members_verified=15,weights=[1/3]*3,test_fitted_parameters=0,
        mse_variance_decomposition_verified=True,mae_convexity_bound_verified_pointwise=True,
        all_markets_both_better_than_mean_members=bool(((df.mse_improvement_pct>0)&(df.mae_improvement_pct>0)).all()),
        all_markets_both_better_than_validation_selected_member=bool(((df.mse_improvement_vs_validation_selected_pct>0)&(df.mae_improvement_vs_validation_selected_pct>0)).all()),
        ensemble_repeats_per_market=1,macro=macro,artifacts=manifests))
    status=dict(updated_at=now(),status='assessment_complete',new_training_runs=0,
        ensemble_evaluations=5,repeated_ensembles_per_market=1,verified=True)
    atomic_json(EXT/'RUN_STATUS.json',status)
    state=read_json(ROOT/'RUN_STATUS.json');state['ensemble_assessment']=status
    atomic_json(ROOT/'RUN_STATUS.json',state)
    print(df.to_string(index=False));print(json.dumps(macro))


if __name__=='__main__':main()
