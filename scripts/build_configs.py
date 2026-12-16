import argparse
from common import *

def write_active_manifest(state):
    ids=list(state['runs'])
    atomic_json(ROOT/'configs/ACTIVE_CONFIGS.json',{'updated_at':now(),'count':len(ids),
        'formal_count':sum(r['suite']!='smoke' for r in state['runs'].values()),'run_ids':ids,
        'note':'Other hash-named files may be superseded historical configs; only these IDs are active.'})

def make(dataset,model,seed,suite,variant='full'):
    c=dict(dataset=dataset,model=model,seed=seed,suite=suite,stage='smoke' if suite=='smoke' else 'formal',variant=variant,
           profile='original',task_name='long_term_forecast',features='MS',enc_in=3,dec_in=3,c_out=1,
           seq_len=168,pred_len=24,label_len=48,patch_len=24,use_norm=1,n_heads=8,e_layers=2,
           d_model=128,d_ff=512,factor=1,dropout=.1,activation='gelu',embed='timeF',freq='h',moving_avg=25,
           learning_rate=1e-4,train_epochs=10,patience=3,batch_size=16,augmentation_ratio=0,num_workers=0,
           lradj='type1',optimizer='Adam',weight_decay=0.,amp=False,gradient_accumulation=1,
           deterministic=True,allow_tf32=False,train_shuffle=True,val_shuffle=False,test_shuffle=False,drop_last=False,
           inverse=False,validation_aggregation='all target elements, float64 sum',device='cuda:0',
           source_commit=commit(),source_sha256=source_fingerprint(),pipeline_sha256=pipeline_fingerprint(),
           environment_packages=read_json(ROOT/'environment.json')['packages'],
           data_sha256=sha(SOURCE/'dataset/EPF'/(dataset+'.csv')),scaler_reference='data_audit/'+dataset+'.json',
           scaler_sha256=sha(ROOT/'data_audit'/(dataset+'.json')),
           effective_patch={'TimeXer':[24,24],'PatchTST':[16,8]}.get(model),
           time_usage='historical hour,weekday,day-of-month,day-of-year; TimeXer bank has 6 tokens',
           source_modifications='lazy unrelated Reformer/sktime imports; official models unchanged; dedicated audited trainer',
           replacement_position='after training-scaler transform, before official per-window normalization; originals never reach numeric exogenous embeddings',
           random_replacement='per seed/split/global-row Uniform[0,1); embedding sees window-standardized random values')
    if model=='TimeXer':
        c.update(d_model=512)
        layer,ff,bs={'NP':(3,512,4),'PJM':(3,2048,16),'BE':(2,512,16),'FR':(2,2048,16),'DE':(1,2048,4)}[dataset]
        c.update(e_layers=layer,d_ff=ff,batch_size=bs)
    if suite=='smoke':
        c.update(train_epochs=1,max_train_batches=3,max_eval_batches=2)
    c['config_sha256']=obj_sha(c)
    c['run_id']=f'{dataset}_{model}_{variant}_s{seed}_{suite}_{c["config_sha256"][:12]}'
    return c

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--suite',choices=['all','main','ablation','smoke'],default='all');ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS);a=ap.parse_args()
    configs=[]
    if a.suite in ['all','smoke']:
        configs += [make('NP',m,2021,'smoke') for m in MODELS]
    if a.suite in ['all','main']:
        configs += [make(d,m,s,'main') for s in a.seeds for d in DATASETS for m in MODELS]
    if a.suite in ['all','ablation']:
        configs += [make(d,'TimeXer',s,'ablation',v) for s in a.seeds for d in ['NP','BE'] for v in ['zero_exogenous','random_exogenous','add_fusion']]
    state=read_json(ROOT/'RUN_STATUS.json') if (ROOT/'RUN_STATUS.json').exists() else {'runs':{},'stages':{}}
    suites={c['suite'] for c in configs}
    wanted={c['run_id'] for c in configs}
    for rid in list(state['runs']):
        if state['runs'][rid]['suite'] in suites and rid not in wanted:
            state.setdefault('superseded_runs',{})[rid]=state['runs'].pop(rid)
    for c in configs:
        path=ROOT/'configs'/(c['run_id']+'.json');atomic_json(path,c)
        state['runs'].setdefault(c['run_id'],{'suite':c['suite'],'status':'pending','config':str(path),'config_sha256':c['config_sha256']})
    atomic_json(ROOT/'RUN_STATUS.json',state);write_active_manifest(state);update_status('configuration')
    print('generated',len(configs),'configs')
