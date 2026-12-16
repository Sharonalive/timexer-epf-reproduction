import json
import statistics
import psutil
from common import ROOT,read_json,now,atomic_json

def live(r):
    try:
        p=psutil.Process(r['pid']);return p.is_running() and abs(p.create_time()-r['process_created'])<.1
    except KeyError:return False
    except psutil.Error:
        # A Codex sandbox may expose only processes in its own job. Missing there does not prove death.
        return None if len(psutil.pids())<20 else False

def progress():
    state=read_json(ROOT/'RUN_STATUS.json');active=[];completed=[];groups={}
    for rid,r in state['runs'].items():
        c=read_json(r['config'])
        if r['status']=='running':
            h=ROOT/'runs'/rid/'epoch_metrics.csv';epoch=0
            if h.exists():
                import csv
                with h.open(encoding='utf-8') as f:epoch=len(list(csv.DictReader(f)))
            try:children=[{'pid':p.pid,'name':p.name()} for p in psutil.Process(r['pid']).children(recursive=True)]
            except (KeyError,psutil.Error):children=None
            active.append({'run_id':rid,'pid':r.get('pid'),'alive':live(r),'children':children,'epochs_completed':epoch,'log':r.get('log')})
        if r['status']=='success' and c['suite']!='smoke':
            m=read_json(ROOT/'runs'/rid/'metrics.json');completed.append({k:m[k] for k in ['run_id','mse','mae','best_epoch','epochs_completed','train_wall_s']})
            key=(c['model'],c['e_layers'],c['d_model'],c['d_ff'],c['batch_size'],c['variant']=='add_fusion')
            groups.setdefault(key,[]).append(m['train_wall_s'])
    estimates=[]
    for key,times in groups.items():
        remaining=0
        for r in state['runs'].values():
            c=read_json(r['config'])
            k=(c['model'],c['e_layers'],c['d_model'],c['d_ff'],c['batch_size'],c['variant']=='add_fusion')
            remaining+=int(r['status']!='success' and r['suite']!='smoke' and k==key)
        estimates.append({'model_configuration_key':key,'completed_observations':len(times),'median_train_wall_s':statistics.median(times),
            'remaining_tasks':remaining,'rough_remaining_train_hours':statistics.median(times)*remaining/3600,
            'limitation':'only matching model dimensions/layers/batch/fusion groups; early stopping and thermal load vary; unseen groups have no time estimate; excludes current progress and plotting'})
    result={'timestamp':now(),'process_visibility':'restricted; null means unknown' if len(psutil.pids())<20 else 'system',
            'counts':state['counts'],'queue_alive':live(state.get('queue',{})),'active':active,
            'supervisor':read_json(ROOT/'logs/supervisor.json') if (ROOT/'logs/supervisor.json').exists() else None,
            'completed':completed,'estimates':estimates}
    if result['supervisor']:result['supervisor']['alive']=live(result['supervisor'])
    atomic_json(ROOT/'results/progress_snapshot.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':progress()
