"""Validate release scope and replay saved predictions without importing torch."""
import argparse
import ast
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'.git', '.venv', '__pycache__', '_matplotlib_cache', 'source', 'runs', 'logs', 'configs', 'data_audit', 'results', 'figures'}
ROOT_GENERATED = {'environment.json', 'requirements-lock.txt', 'RUN_STATUS.json', 'HANDOFF_STATUS.md', 'MONITOR_STATUS.json', 'queue.lock.json', 'RELEASE_MANIFEST.json'}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:return list(csv.DictReader(f))


def file_inventory():
    out = {}
    for p in ROOT.rglob('*'):
        if not p.is_file():continue
        rel = p.relative_to(ROOT)
        if rel.parts[0] in SKIP or '__pycache__' in rel.parts or '_matplotlib_cache' in rel.parts:continue
        if len(rel.parts) == 1 and rel.name in ROOT_GENERATED:continue
        if rel.parts[:2] == ('artifacts', 'local'):continue
        out[rel.as_posix()] = {'sha256': sha(p), 'bytes': p.stat().st_size}
    return dict(sorted(out.items()))


def close(actual, expected, label):
    if not np.isclose(float(actual), float(expected), rtol=0, atol=1e-11):raise AssertionError((label, actual, expected))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=Path)
    parser.add_argument('--write-manifest', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    inventory = file_inventory()
    mp = ROOT / 'RELEASE_MANIFEST.json'
    if args.write_manifest:mp.write_text(json.dumps({'files': inventory}, ensure_ascii=False, indent=2), encoding='utf-8')
    if inventory != read(mp)['files']:raise AssertionError('Published file list or SHA changed')
    forbidden_dirs = {'report', 'reports', 'diffusion_extension', 'weighted_loss_extension', 'ema_extension', 'multiscale_extension'}
    forbidden_files = {'write_report.py', 'report_analysis.py', 'build_combined_report.py', 'derive_results.py', 'plot_ensemble.py', 'package_results.py', 'verify_delivery.py'}
    links, code = 0, 0
    for rel in inventory:
        p = ROOT / rel
        if forbidden_dirs.intersection(Path(rel).parts) or p.name in forbidden_files or p.suffix in ['.html','.pth','.pt','.npy','.npz','.zip']:
            raise AssertionError('Out-of-scope file: ' + rel)
        if p.stat().st_size >= 25*1024**2:raise AssertionError('Large source publication file: ' + rel)
        if p.suffix in ['.py','.json','.csv','.md','.txt','.patch']:
            text = p.read_text(encoding='utf-8-sig')
            for pattern in [r'(?i)\b[A-Z]:[\\/]+Users[\\/]+[^\s"<>]+',r'\b(?:LAPTOP|DESKTOP)-[A-Z0-9]{5,}\b',r'\bgh[pousr]_[A-Za-z0-9]{30,}\b',r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----']:
                if re.search(pattern,text):raise AssertionError('Machine path or credential-shaped text: ' + rel)
            if p.suffix == '.json':json.loads(text)
            if p.suffix == '.py':ast.parse(text,filename=rel);code+=1
            if p.suffix == '.md':
                for link in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',text):
                    if link.startswith(('http://','https://','#')):continue
                    target = (p.parent/unquote(link.split('#')[0])).resolve()
                    target.relative_to(ROOT)
                    if not target.exists():raise AssertionError('Missing Markdown target: ' + link)
                    links+=1
    provenance = read(ROOT/'provenance/code_files.json')
    for rel,h in provenance['unchanged_files'].items():
        if sha(ROOT/rel)!=h:raise AssertionError('Historical code changed: '+rel)
    for item in provenance['output_only_changes']:
        if sha(ROOT/item['file'])!=item['current_sha256']:raise AssertionError('Publication adjustment differs')
    if 'write_report.py' in (ROOT/'scripts/run_queue.py').read_text(encoding='utf-8') or '.md' in (ROOT/'ensemble_extension/evaluate_equal_mean.py').read_text(encoding='utf-8'):
        raise AssertionError('An entry point still generates an experiment report')
    manifest = read(ROOT/'artifacts/predictions_manifest.json')
    records = manifest['runs']
    if Counter(r['suite'] for r in records)!={'main':60,'ablation':18,'smoke':4}:raise AssertionError('Wrong experiment matrix')
    metrics = {}
    for r in records:
        base=ROOT/'published/runs'/r['run_id'];cfg=read(base/'config.json');m=read(base/'metrics.json')
        content={k:v for k,v in cfg.items() if k not in ['config_sha256','run_id']}
        h=hashlib.sha256(json.dumps(content,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
        if h!=cfg['config_sha256'] or h!=m['config_sha256'] or m['status']!='success':raise AssertionError('Invalid historical configuration')
        hist=rows(base/'epoch_metrics.csv');best=min(float(x['val_mse']) for x in hist)
        epoch=[int(x['epoch']) for x in hist if float(x['val_mse'])==best][-1]
        close(best,m['best_val_mse'],'validation best')
        if epoch!=m['best_epoch'] or len(hist)!=m['epochs_completed']:raise AssertionError('Validation selection differs')
        metrics[r['run_id']]=m
    raw=rows(ROOT/'published/results/raw_metrics.csv')
    if len(raw)!=78 or len({r['run_id'] for r in raw})!=78:raise AssertionError('Wrong formal result count')
    for r in raw:
        for key in ['mse','mae']:close(r[key],metrics[r['run_id']][key],'raw metrics')
    for r in rows(ROOT/'published/results/summary_metrics.csv'):
        group=[x for x in raw if all(x[k]==r[k] for k in ['dataset','model','variant','profile'])]
        if len(group)!=3:raise AssertionError('Expected three seeds')
        for key in ['mse','mae']:
            v=[float(x[key]) for x in group];close(np.mean(v),r[key+'_mean'],'mean');close(np.std(v,ddof=1),r[key+'_std'],'std')
    result=dict(passed=True,files=len(inventory),python_files=code,local_links=links,formal_metadata_runs=78,smoke_metadata_runs=4,
                experiment_reports_included=0,unselected_experiments_included=0,prediction_runs_recomputed=0,ensemble_evaluations_recomputed=0,new_training_runs=0)
    if args.predictions:
        folder=args.predictions.resolve()
        if read(folder/'predictions_manifest.json')!=manifest:raise AssertionError('Prediction manifest differs')
        checked=set();members={}
        for r in records:
            for rel,h in r['files_sha256'].items():
                if rel not in checked:
                    if sha(folder/rel)!=h:raise AssertionError('Prediction attachment SHA differs')
                    checked.add(rel)
            p=np.load(folder/r['prediction_file'],allow_pickle=False)['prediction'];y=np.load(folder/r['truth_file'],allow_pickle=False)['truth']
            if p.shape!=y.shape or list(p.shape)!=r['shape'] or p.shape[1:]!=(24,1):raise AssertionError('Array shapes differ')
            for v,key in [(p,'original_pred_npy_sha256'),(y,'original_true_npy_sha256')]:
                buf=io.BytesIO();np.save(buf,v,allow_pickle=False)
                if hashlib.sha256(buf.getvalue()).hexdigest()!=r[key]:raise AssertionError('Original NPY bytes differ')
            d=p.astype('float64')-y.astype('float64')
            if not np.isfinite(d).all():raise AssertionError('Non-finite prediction error')
            close(np.square(d).mean(),metrics[r['run_id']]['mse'],'saved MSE');close(abs(d).mean(),metrics[r['run_id']]['mae'],'saved MAE')
            if r['suite']=='main' and r['model']=='TimeXer':members[(r['dataset'],r['seed'])]=(p,y,r)
        compare={r['dataset']:r for r in rows(ROOT/'ensemble_extension/results/comparison.csv')};macro=defaultdict(list)
        for dataset in ['NP','PJM','BE','FR','DE']:
            group=[members[(dataset,s)] for s in [2021,2022,2023]];truth=group[0][1]
            for _,y,r in group:
                np.testing.assert_array_equal(truth,y)
                if r['files_sha256'][r['index_file']]!=group[0][2]['files_sha256'][group[0][2]['index_file']]:raise AssertionError('Time index differs')
            stack=np.stack([p.astype('float64') for p,_,_ in group]);mean=stack.mean(0);error=mean-truth
            ms=[metrics[r['run_id']] for _,_,r in group];selected=min(ms,key=lambda m:m['best_val_mse'])
            if len({m['initialization_sha256'] for m in ms})!=3:raise AssertionError('Seed initializations are not distinct')
            if selected['seed']!=int(compare[dataset]['validation_selected_seed']):raise AssertionError('Selection did not use validation')
            for key,value in [('mse',np.square(error).mean()),('mae',abs(error).mean())]:
                base=np.mean([m[key] for m in ms]);close(value,compare[dataset]['ensemble_'+key],'ensemble');close(base,compare[dataset]['mean_single_'+key],'member mean');close(selected[key],compare[dataset]['validation_selected_'+key],'selected control')
                macro['ensemble_'+key].append(float(value));macro['mean_single_'+key].append(float(base))
            close(np.mean([m['mse'] for m in ms])-np.square(error).mean(),np.square(stack-mean[None]).mean(),'variance identity')
            if not np.all(abs(error)<=abs(stack-truth[None]).mean(0)+1e-12):raise AssertionError('MAE convexity failed')
        result.update(prediction_runs_recomputed=82,ensemble_evaluations_recomputed=5,macro={k:float(np.mean(v)) for k,v in macro.items()})
    out=json.dumps(result,ensure_ascii=False,indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(out,encoding='utf-8')
    print(out)


if __name__=='__main__':main()
