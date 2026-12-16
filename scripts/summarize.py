import numpy as np
import pandas as pd
from common import *
from verify_outputs import verify

PAPER={'NP':(.236,.268),'PJM':(.093,.192),'BE':(.379,.243),'FR':(.385,.208),'DE':(.440,.415)}

def summarize():
    state=read_json(ROOT/'RUN_STATUS.json');rows=[];accepted=[]
    for rid,r in state['runs'].items():
        c=read_json(r['config'])
        if c['suite']=='smoke':continue
        row={k:c[k] for k in ['run_id','dataset','model','variant','seed','profile','suite','config_sha256']}
        row.update(status=r['status'],mse=None,mae=None,best_epoch=None,epochs_completed=None,train_wall_s=None,
            test_wall_s=None,peak_allocated_bytes=None,peak_reserved_bytes=None,error=r.get('error',''))
        if r['status']=='success':
            assert r.get('exit_code')==0,'accepted task must have confirmed native zero exit'
            m=verify(c,deep=False);row.update(m);accepted.append(m)
        rows.append(row)
    raw=pd.DataFrame(rows);raw.to_csv(ROOT/'results/raw_metrics.csv',index=False,encoding='utf-8-sig')
    summary=[]
    for (d,m,v,p),g in raw.groupby(['dataset','model','variant','profile'],sort=False):
        good=g[g.status=='success'];row=dict(dataset=d,model=m,variant=v,profile=p,n_seeds=len(good),expected_seeds=3,
            completed_seeds=','.join(str(s) for s in good.seed))
        for metric in ['mse','mae','train_wall_s','test_wall_s','peak_allocated_bytes','parameter_count']:
            vals=good[metric].astype(float) if metric in good else pd.Series([],dtype=float)
            row[metric+'_mean']=float(vals.mean()) if len(vals) else None
            row[metric+'_std']=float(vals.std(ddof=1)) if len(vals)>1 else None
        summary.append(row)
    summary=pd.DataFrame(summary);summary.to_csv(ROOT/'results/summary_metrics.csv',index=False,encoding='utf-8-sig')
    pc=[]
    for d,(pmse,pmae) in PAPER.items():
        g=summary[(summary.dataset==d)&(summary.model=='TimeXer')&(summary.variant=='full')]
        r=g.iloc[0];row={'dataset':d,'n_seeds':r.n_seeds,'paper_reference_mse':pmse,'paper_reference_mae':pmae,
            'reproduction_mse':r.mse_mean,'reproduction_mae':r.mae_mean,
            'mse_relative_difference_pct':(r.mse_mean-pmse)/pmse*100 if r.n_seeds else None,
            'mae_relative_difference_pct':(r.mae_mean-pmae)/pmae*100 if r.n_seeds else None}
        pc.append(row)
    full_tx=summary[(summary.model=='TimeXer')&(summary.variant=='full')]
    if len(full_tx)==5 and (full_tx.n_seeds>0).all() and full_tx.n_seeds.nunique()==1 and full_tx.completed_seeds.nunique()==1:
        rmse=float(full_tx.mse_mean.mean());rmae=float(full_tx.mae_mean.mean())
        pc.append({'dataset':'MACRO_AVG','n_seeds':int(full_tx.n_seeds.min()),'paper_reference_mse':.307,'paper_reference_mae':.265,
            'reproduction_mse':rmse,'reproduction_mae':rmae,'mse_relative_difference_pct':(rmse-.307)/.307*100,
            'mae_relative_difference_pct':(rmae-.265)/.265*100})
    pd.DataFrame(pc).to_csv(ROOT/'results/paper_comparison.csv',index=False,encoding='utf-8-sig')
    macros=[];improvements=[]
    for model in MODELS:
        g=raw[(raw.model==model)&(raw.variant=='full')&(raw.status=='success')]
        per_seed=[]
        for seed,sg in g.groupby('seed'):
            if len(sg)==5:
                per_seed.append({'mse':sg.mse.mean(),'mae':sg.mae.mean()})
        macros.append({'model':model,'profile':'original','n_complete_market_seeds':len(per_seed),
            'mse_mean':np.mean([x['mse'] for x in per_seed]) if per_seed else None,
            'mae_mean':np.mean([x['mae'] for x in per_seed]) if per_seed else None,
            'mse_std':np.std([x['mse'] for x in per_seed],ddof=1) if len(per_seed)>1 else None,
            'mae_std':np.std([x['mae'] for x in per_seed],ddof=1) if len(per_seed)>1 else None})
    for dataset in DATASETS:
        dg=summary[(summary.dataset==dataset)&(summary.variant=='full')]
        tx=dg[dg.model=='TimeXer'].iloc[0]
        for _,baseline in dg[dg.model!='TimeXer'].iterrows():
            improvements.append({'dataset':dataset,'baseline':baseline.model,'timexer_n':tx.n_seeds,'baseline_n':baseline.n_seeds,
                'mse_improvement_pct':(baseline.mse_mean-tx.mse_mean)/baseline.mse_mean*100 if tx.n_seeds and baseline.n_seeds else None,
                'mae_improvement_pct':(baseline.mae_mean-tx.mae_mean)/baseline.mae_mean*100 if tx.n_seeds and baseline.n_seeds else None})
    pd.DataFrame(macros).to_csv(ROOT/'results/macro_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(improvements).to_csv(ROOT/'results/baseline_improvements.csv',index=False,encoding='utf-8-sig')
    ab=summary[(summary.model=='TimeXer')&summary.dataset.isin(['NP','BE'])]
    ab.to_csv(ROOT/'results/ablation_metrics.csv',index=False,encoding='utf-8-sig')
    raw[['run_id','dataset','model','variant','seed','profile','status','error']].to_csv(ROOT/'results/task_inventory.csv',index=False,encoding='utf-8-sig')
    deviations=[
        ('随机种子','附件固定三个 seed 2021/2022/2023；原文报告五次重复','所有正式运行'),
        ('基线配置','附件预设课程对比配置，不声称原论文最终基线超参','iTransformer/PatchTST/DLinear'),
        ('Add-Fusion','本复现定义：每层外部六 token 的均值相加；移除 cross-attention 参数','补充实验'),
        ('Python','复用现有 Python 3.9.21 CUDA 环境构建 venv；未另装建议的 3.10','已验证兼容'),
        ('依赖','torch 2.0.1+cu118 替代 2.0.0；scipy 1.13.1、matplotlib 3.9.4；详见锁文件','不改变四模型结构'),
        ('硬件','RTX3060 Laptop 6GB 替代论文 RTX4090 24GB','本机实测'),
        ('训练入口','独立入口修复训练种子，延迟按模型导入，无关 Reformer/M4/sktime 延迟导入','source_diff.patch'),
        ('验证口径','验证不 shuffle；全部目标元素加权平均替代批均值；只用验证选模，训练期间不访问测试','所有模型一致'),
        ('确定性','确定性算子，关闭 cuDNN benchmark 与 TF32；同环境相同seed初始化/输出已测试','不保证跨版本跨硬件逐位相同'),
        ('资源配置','保留官方 TimeXer 512 维及各市场层数/批量，FP32，无 AMP，无梯度累积','如后续改变须另设 profile'),
        ('FR 日期元数据','固定官方 FR.csv 实际为 2011-01-09 至 2016-12-31；论文 A.1 描述为 2012-01-09 至 2017-12-31','保留官方 CSV，不平移日期；限制与原文的日历信息可比性')]
    pd.DataFrame(deviations,columns=['item','detail','scope']).to_csv(ROOT/'results/deviations.csv',index=False,encoding='utf-8-sig')
    atomic_json(ROOT/'results/summary_status.json',{'updated_at':now(),'formal_verified':len(accepted),
        'main':sum(x['suite']=='main' for x in accepted),'ablation':sum(x['suite']=='ablation' for x in accepted)})
    print('summarized accepted formal runs',len(accepted))

if __name__=='__main__':summarize()
