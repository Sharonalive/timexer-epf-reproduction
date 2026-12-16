import importlib.metadata as metadata
import platform
import shutil
import subprocess
import sys
import time
import psutil
import torch
from common import ROOT, atomic_json, now, update_status

def environment():
    packages = {}
    for name in ['torch','numpy','pandas','scipy','scikit-learn','matplotlib','einops','psutil']:
        packages[name] = metadata.version(name)
    gpu = None
    if torch.cuda.is_available():
        a = torch.randn(256, 256, device='cuda:0')
        t = time.perf_counter()
        b = a @ a
        torch.cuda.synchronize()
        assert b.isfinite().all().item()
        gpu = {'name':torch.cuda.get_device_name(0), 'total_bytes':torch.cuda.get_device_properties(0).total_memory,
               'free_total_bytes':torch.cuda.mem_get_info(), 'compute_check':True, 'check_seconds':time.perf_counter()-t}
    return {'timestamp':now(), 'os':platform.platform(), 'hostname':platform.node(),
            'cpu':platform.processor(), 'cpu_logical':psutil.cpu_count(), 'ram':dict(psutil.virtual_memory()._asdict()),
            'python':sys.executable, 'python_version':sys.version, 'prefix':sys.prefix, 'base_prefix':sys.base_prefix,
            'packages':packages, 'cuda_runtime':torch.version.cuda, 'gpu':gpu,
            'disk':dict(shutil.disk_usage(str(ROOT))._asdict()),
            'nvidia_smi':subprocess.check_output(['nvidia-smi'], text=True),
            'is_local_windows':sys.platform=='win32', 'environment_strategy':'project venv --system-site-packages; no base package writes'}

if __name__ == '__main__':
    env = environment()
    atomic_json(ROOT / 'environment.json', env)
    freeze = subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    (ROOT/'requirements-lock.txt').write_text(freeze,encoding='utf-8')
    update_status('environment')
    print(env['python'], env['packages'], env['gpu'])
