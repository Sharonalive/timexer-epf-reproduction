import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import *

plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'figure.dpi':130})

def save(fig,name,outputs):
    fig.tight_layout();fig.savefig(ROOT/'figures'/(name+'.png'),bbox_inches='tight');fig.savefig(ROOT/'figures'/(name+'.svg'),bbox_inches='tight');plt.close(fig);outputs.append(name+'.png')

def plot():
    raw=pd.read_csv(ROOT/'results/raw_metrics.csv');good=raw[raw.status=='success'];outputs=[]
    for dataset in DATASETS:
        g=good[(good.dataset==dataset)&(good.variant=='full')]
        if g.empty:continue
        fig,axes=plt.subplots(1,2,figsize=(10,3.8))
        for ax,metric in zip(axes,['mse','mae']):
            for i,model in enumerate(MODELS):
                vals=g[g.model==model][metric].to_numpy()
                if len(vals):
                    ax.bar(i,np.mean(vals),alpha=.7,color='#267d91')
                    ax.scatter(np.full(len(vals),i)+np.linspace(-.1,.1,len(vals)),vals,color='#22313f',zorder=3,s=18)
                    if len(vals)>1:ax.errorbar(i,np.mean(vals),yerr=np.std(vals,ddof=1),capsize=4,color='black')
            ax.set_xticks(range(len(MODELS)),MODELS,rotation=15);ax.set_ylabel(metric.upper()+'（标准化尺度）');ax.grid(axis='y',alpha=.2)
        fig.suptitle(dataset+'：已完成的正式实验（点为独立训练 seed；误差棒为跨 seed 样本标准差）',fontsize=10)
        save(fig,dataset+'_model_errors',outputs)
        fig,axes=plt.subplots(1,2,figsize=(10,3.8))
        for _,r in g[g.seed==2021].iterrows():
            h=pd.read_csv(ROOT/'runs'/r.run_id/'epoch_metrics.csv')
            axes[0].plot(h.epoch,h.train_mse,label=r.model);axes[1].plot(h.epoch,h.val_mse,label=r.model)
        for ax,title in zip(axes,['训练 MSE','验证 MSE（唯一选模依据）']):
            ax.set_title(title);ax.set_xlabel('epoch');ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle(dataset+' / seed=2021 / 正式实验')
        save(fig,dataset+'_learning_curves',outputs)
        audit=read_json(ROOT/'data_audit'/(dataset+'.json'));ids=audit['fixed_plot_sample_ids']
        selected=g[g.seed==2021]
        if not selected.empty:
            fig,axes=plt.subplots(3,1,figsize=(11,8))
            first=selected.iloc[0];true=np.load(ROOT/'runs'/first.run_id/'true.npy');idx=pd.read_csv(ROOT/'runs'/first.run_id/'forecast_index.csv')
            for ax,i in zip(axes,ids):
                truth=true[i,:,0]*audit['scaler_scale'][-1]+audit['scaler_mean'][-1]
                ax.plot(range(24),truth,color='black',lw=2,label='真实电价')
                for _,r in selected.iterrows():
                    p=np.load(ROOT/'runs'/r.run_id/'pred.npy',mmap_mode='r')[i,:,0]*audit['scaler_scale'][-1]+audit['scaler_mean'][-1]
                    ax.plot(range(24),p,label=r.model,alpha=.85)
                ax.set_title(f'{dataset} / seed=2021 / sample_id={i} / '+str(idx.iloc[i].first_target_time),fontsize=10)
                ax.set_ylabel('电价（CSV 原始单位）');ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=5)
            axes[-1].set_xlabel('预测步（小时，0 对应首个目标时点）')
            save(fig,dataset+'_fixed_predictions',outputs)
    ab=good[(good.model=='TimeXer')&good.dataset.isin(['NP','BE'])]
    if (ab.variant!='full').any():
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,d in zip(axes,['NP','BE']):
            variants=['full','zero_exogenous','random_exogenous','add_fusion']
            for i,v in enumerate(variants):
                vals=ab[(ab.dataset==d)&(ab.variant==v)].mse.to_numpy()
                if len(vals):
                    ax.bar(i,vals.mean(),color='#c27b50',alpha=.7);ax.scatter(np.full(len(vals),i),vals,color='black',s=14)
                    if len(vals)>1:ax.errorbar(i,vals.mean(),yerr=vals.std(ddof=1),capsize=4,color='black')
            ax.set_xticks(range(4),variants,rotation=20);ax.set_title(d);ax.set_ylabel('MSE（标准化）')
        fig.suptitle('真实完成的补充实验；缺失版本不填值')
        save(fig,'ablation',outputs)
    atomic_json(ROOT/'figures/figure_status.json',{'updated_at':now(),'figures':outputs,
        'ablation_note':'已绘制' if 'ablation.png' in outputs else '尚无成功补充实验，未生成数值消融图'})
    print('figures',len(outputs))

if __name__=='__main__':plot()
