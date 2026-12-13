import hashlib
import json
import os
import platform
import random
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import psutil
import torch
from .game import ROOT, NO_WINDOW

def sync(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize()

def configure(config):
    torch.set_num_threads(config['torch_threads'])
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(config['seed'])
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(config['deterministic'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config['deterministic']
    device = config['device']
    if device=='auto': device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    return device, np.random.default_rng(config['seed'])

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def source_hashes():
    files=sorted((ROOT/'alphazero').rglob('*.py'))+sorted((ROOT/'alphazero').rglob('*.mjs'))
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}

def command(args):
    try:
        return subprocess.check_output(args,text=True,encoding='utf-8',errors='replace',
            cwd=ROOT,stderr=subprocess.DEVNULL,creationflags=NO_WINDOW,timeout=10).strip()
    except (OSError,subprocess.SubprocessError): return None

def environment():
    cpu = platform.processor()
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu=winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    battery=psutil.sensors_battery()
    return dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
        executable=os.sys.executable,platform=platform.platform(),cpu=cpu,
        physical_cores=psutil.cpu_count(logical=False),logical_cpus=psutil.cpu_count(),
        ram_bytes=psutil.virtual_memory().total,torch=torch.__version__,numpy=np.__version__,
        psutil=psutil.__version__,cuda_runtime=torch.version.cuda,cuda_available=torch.cuda.is_available(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        gpu_arches=torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
        nvidia_smi=command(['nvidia-smi','--query-gpu=name,driver_version,power.limit','--format=csv,noheader']),
        node=command(['node','--version']),git_head=command(['git','rev-parse','HEAD']),
        git_status=command(['git','status','--short']),
        plugged_in=battery.power_plugged if battery else None,source_hashes=source_hashes())

class Monitor:
    """Sample process tree CPU/RSS and device-wide GPU counters at ~1s intervals.

    CPU seconds excludes this Python monitor thread where not separately measurable;
    GPU samples are device-wide, not attributable exclusively to this job.
    """
    def __init__(self, path, device, interval=1.0):
        self.path,self.device,self.interval=Path(path),device,interval
        self.stop=threading.Event(); self.rows=[]; self.proc=psutil.Process()
        self.cpu_start=self.cpu_seconds(); self.start=time.perf_counter()
        self.thread=threading.Thread(target=self.run,daemon=True)

    def processes(self):
        try: return [self.proc]+self.proc.children(recursive=True)
        except psutil.Error: return [self.proc]

    def cpu_seconds(self):
        total=0
        for p in self.processes():
            try:
                t=p.cpu_times();total+=t.user+t.system
            except psutil.Error: pass
        return total

    def sample(self):
        rss=0
        for p in self.processes():
            try: rss+=p.memory_info().rss
            except psutil.Error: pass
        row=dict(elapsed=time.perf_counter()-self.start,process_tree_rss_bytes=rss,
            system_memory_used_bytes=psutil.virtual_memory().used,system_cpu_percent=psutil.cpu_percent())
        # External polling has overhead; its wall time is included in this monitored run.
        if str(self.device).startswith('cuda'):
            text=command(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu',
                '--format=csv,noheader,nounits'])
            if text:
                try:
                    vals=[float(x.strip()) for x in text.splitlines()[0].split(',')]
                    row.update(zip(['gpu_util_percent','gpu_memory_mib','gpu_power_w','gpu_temperature_c'],vals))
                except ValueError: row['gpu_raw']=text
        self.rows.append(row)

    def run(self):
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(self.interval)

    def __enter__(self):
        if str(self.device).startswith('cuda'): torch.cuda.reset_peak_memory_stats()
        self.thread.start();return self

    def __exit__(self,*args):
        # Timing/CPU endpoint before joining the sampler, so shutdown wait is not work time.
        elapsed=time.perf_counter()-self.start
        cpu=max(0,self.cpu_seconds()-self.cpu_start)
        self.stop.set();self.thread.join(timeout=15)
        self.path.write_text(''.join(json.dumps(r)+'\n' for r in self.rows),encoding='utf-8')
        self.summary=dict(wall_seconds=elapsed,cpu_seconds=cpu,mean_cpu_cores=cpu/elapsed,
            samples=len(self.rows),sampled_peak_rss_bytes=max([r['process_tree_rss_bytes'] for r in self.rows],default=0))
        for field in ('gpu_util_percent','gpu_memory_mib','gpu_power_w','gpu_temperature_c'):
            values=[r[field] for r in self.rows if field in r]
            if values:
                self.summary['mean_'+field]=float(np.mean(values))
                self.summary['max_'+field]=max(values)
        if str(self.device).startswith('cuda'):
            self.summary.update(torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())
