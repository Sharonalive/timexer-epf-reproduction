import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'source' / 'TimeXer'
DATASETS = ['NP', 'PJM', 'BE', 'FR', 'DE']
MODELS = ['DLinear', 'iTransformer', 'PatchTST', 'TimeXer']
SEEDS = [2021, 2022, 2023]

def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(str(tmp), str(path))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def obj_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()

def source_fingerprint():
    files = sorted(SOURCE.rglob('*.py')) + [SOURCE / 'requirements.txt', SOURCE / 'scripts/forecast_exogenous/EPF/TimeXer.sh']
    return obj_sha({str(p.relative_to(SOURCE)): sha(p) for p in files})

def pipeline_fingerprint():
    names = ['common.py', 'data.py', 'model_adapter.py', 'train.py']
    return obj_sha({n: sha(ROOT / 'scripts' / n) for n in names})

def commit():
    return subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()

def update_status(stage=None):
    p = ROOT / 'RUN_STATUS.json'
    state = read_json(p) if p.exists() else {'runs': {}, 'stages': {}}
    if stage:
        state['stages'][stage] = {'updated_at': now(), 'status': 'success'}
    counts = {}
    for suite in ['smoke', 'main', 'ablation']:
        tasks = [v for v in state['runs'].values() if v['suite'] == suite]
        counts[suite] = {s: sum(x['status'] == s for x in tasks) for s in ['pending','running','success','failed','blocked']}
    state.update(updated_at=now(), counts=counts)
    state['next_pending_id'] = next((k for k,v in state['runs'].items() if v['status'] == 'pending'), None)
    atomic_json(p, state)
    done_main = counts['main']['success']
    done_ab = counts['ablation']['success']
    running = [(k,v.get('pid')) for k,v in state['runs'].items() if v['status']=='running']
    queue = state.get('queue', {})
    text = f'''# TimeXer 实验交接状态

更新时间（北京时间）：{state['updated_at']}
项目：`{ROOT}`
官方 commit：`{commit()}`
真实成功：主实验 {done_main}/60，补充实验 {done_ab}/18；冒烟 {counts['smoke']['success']}/4（不计正式）。

## 阶段与队列
```json
{json.dumps(state.get('stages',{}), ensure_ascii=False, indent=2)}
```
队列：`{json.dumps(queue, ensure_ascii=False)}`
训练中的任务和 PID：`{running}`。启动或仍在运行均不等于完成。
最近子进程命令、退出码、日志和所有任务 ID 见 RUN_STATUS.json 的 runs 字段。

## 恢复命令（PowerShell）
```powershell
Set-Location -LiteralPath '{ROOT}'
& '.\.venv\Scripts\python.exe' scripts\run_queue.py --suite all --resume
```
如果已有存活队列，命令会拒绝重复启动。只有配置、源码、训练代码、数据和输出校验均一致的 success 才跳过。
中断恢复从最近完整 epoch 的 optimizer、学习率、AMP、全部 RNG 和 DataLoader generator 状态继续；中途中断的 epoch 重跑。

## 数量与异常
```json
{json.dumps(counts, ensure_ascii=False, indent=2)}
```
失败堆栈：runs/<run_id>/train.log；epoch 日志：epoch_metrics.csv；断点：checkpoint_last.pth。
待运行 ID 及失败原因以 RUN_STATUS.json 为准；报告、图表始终只汇总验收成功的正式结果。
'''
    (ROOT / 'HANDOFF_STATUS.md').write_text(text, encoding='utf-8')
    return state

if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
