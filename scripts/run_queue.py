import argparse
import os
import subprocess
import sys
import traceback
import psutil
from common import *
from verify_outputs import verify

def live(rec):
    try:
        p=psutil.Process(rec['pid'])
        return p.is_running() and abs(p.create_time()-rec['process_created'])<.1
    except KeyError:return False
    except psutil.Error:
        if len(psutil.pids())<20:
            raise RuntimeError('Sandbox cannot verify other terminal processes; check from local PowerShell before recovering a lock')
        return False

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--suite',choices=['all','main','ablation','smoke'],default='all')
    ap.add_argument('--seeds',nargs='+',type=int);ap.add_argument('--datasets',nargs='+');ap.add_argument('--models',nargs='+');ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    lock=ROOT/'queue.lock.json'
    if lock.exists() and live(read_json(lock)):raise RuntimeError('Existing queue is alive: '+str(read_json(lock)))
    if lock.exists():lock.unlink()
    me={'pid':os.getpid(),'process_created':psutil.Process().create_time(),'started_at':now(),'arguments':sys.argv}
    # Atomic exclusive lock prevents two queues from racing.
    fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(me,f)
    child=None
    try:
        state=read_json(ROOT/'RUN_STATUS.json');state['queue']={**me,'status':'running'}
        atomic_json(ROOT/'RUN_STATUS.json',state);update_status()
        for rid in list(state['runs']):
            if (ROOT/'STOP_AFTER_CURRENT').exists():
                print('Stop requested; complete run/epoch checkpoints remain resumable.',flush=True)
                break
            state=read_json(ROOT/'RUN_STATUS.json');r=state['runs'][rid];cfg=read_json(r['config'])
            if a.suite!='all' and cfg['suite']!=a.suite:continue
            if a.seeds and cfg['seed'] not in a.seeds:continue
            if a.datasets and cfg['dataset'] not in a.datasets:continue
            if a.models and cfg['model'] not in a.models:continue
            if r['status']=='running' and live(r):raise RuntimeError('Training process already alive: '+rid)
            if (ROOT/'runs'/rid/'SUCCESS.json').exists() and r.get('exit_code')==0:
                try:
                    verify(cfg)
                    r.update(status='success',accepted_at=now());atomic_json(ROOT/'RUN_STATUS.json',state);update_status()
                    print('SKIP VERIFIED',rid,flush=True);continue
                except Exception as e:
                    r.update(status='failed',error='prior output validation: '+repr(e))
            if cfg['suite']!='smoke':
                smoke=[x for x in state['runs'].values() if x['suite']=='smoke']
                if len(smoke)!=4 or any(x['status']!='success' for x in smoke):
                    raise RuntimeError('All four smoke tasks must pass before formal training')
                if not (ROOT/'results/protocol_checks.json').exists() or not read_json(ROOT/'results/protocol_checks.json')['passed']:
                    raise RuntimeError('Protocol checks must pass before formal training')
            out=ROOT/'runs'/rid;out.mkdir(parents=True,exist_ok=True)
            command=[sys.executable,'-u',str(ROOT/'scripts/train.py'),'--config',r['config']]
            if a.resume:command.append('--resume')
            r.update(status='running',started_at=now(),command=command,log=str(out/'train.log'),exit_code=None)
            flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
            with (out/'train.log').open('a',encoding='utf-8') as log:
                child=subprocess.Popen(command,cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,creationflags=flags)
                r.update(pid=child.pid,process_created=psutil.Process(child.pid).create_time())
                atomic_json(ROOT/'RUN_STATUS.json',state);update_status()
                print('RUN',rid,'PID',child.pid,flush=True)
                code=child.wait()
            child=None;r['exit_code']=code;r['finished_at']=now()
            atomic_json(out/'process_exit.json',{'pid':r['pid'],'process_created':r['process_created'],'exit_code':code,'finished_at':r['finished_at']})
            try:
                assert code==0,'nonzero exit '+str(code)
                verify(cfg);r.update(status='success',error='')
                print('ACCEPTED',rid,flush=True)
            except Exception:
                r.update(status='failed',error=traceback.format_exc())
                atomic_json(ROOT/'RUN_STATUS.json',state);update_status()
                raise RuntimeError('Run failed; checkpoint and log saved: '+rid)
            atomic_json(ROOT/'RUN_STATUS.json',state);update_status(cfg['suite']+'_progress')
            if cfg['suite']!='smoke':
                # Refresh user-facing artifacts after each accepted formal task.
                for script in ['summarize.py','plot_results.py']:
                    subprocess.run([sys.executable,str(ROOT/'scripts'/script)],cwd=str(ROOT),check=True,creationflags=flags)
        state=read_json(ROOT/'RUN_STATUS.json');state['queue'].update(status='finished',finished_at=now(),exit_code=0)
        atomic_json(ROOT/'RUN_STATUS.json',state);update_status()
        flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
        formal=[v for v in state['runs'].values() if v['suite']!='smoke']
        if len(formal)==78 and all(v['status']=='success' for v in formal):
            subprocess.run([sys.executable,str(ROOT/'scripts/verify_outputs.py'),'--expected-main','60','--expected-ablation','18'],check=True,creationflags=flags)
            update_status('all_78_verified')
        for script in ['summarize.py','plot_results.py']:
            subprocess.run([sys.executable,str(ROOT/'scripts'/script)],cwd=str(ROOT),check=True,creationflags=flags)
    except BaseException:
        if child is not None and child.poll() is None:
            child.terminate();child.wait()
        state=read_json(ROOT/'RUN_STATUS.json');state['queue'].update(status='stopped',finished_at=now(),exit_code=1,error=traceback.format_exc())
        for r in state['runs'].values():
            if r['status']=='running' and not live(r):r.update(status='failed',error='interrupted; resume from last completed epoch')
        atomic_json(ROOT/'RUN_STATUS.json',state);update_status();raise
    finally:
        if lock.exists() and read_json(lock).get('pid')==os.getpid():lock.unlink()

if __name__=='__main__':main()
