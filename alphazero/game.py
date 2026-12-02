"""Persistent batched IPC: every rule transition executes the original JS engine."""
import json
import os
import subprocess
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0

class Rules:
    def __init__(self):
        self.process = subprocess.Popen(['node', str(ROOT/'alphazero/bridge.mjs')],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
            text=True, encoding='utf-8', bufsize=1, creationflags=NO_WINDOW)
        self.seconds = 0.0
        self.calls = 0

    def call(self, requests):
        if not requests:
            return []
        start = time.perf_counter()
        self.process.stdin.write(json.dumps(requests, separators=(',', ':'))+'\n')
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('Rules worker exited unexpectedly')
        response = json.loads(line)
        self.seconds += time.perf_counter()-start
        self.calls += 1
        if 'error' in response:
            raise ValueError(response['error'])
        return response['result']

    def new(self, n=7, k=2, count=1):
        return self.call([dict(op='new', n=n, k=k)]*count)

    def steps(self, states, actions):
        return self.call([dict(op='step', state=s, action=int(a)) for s,a in zip(states, actions, strict=True)])

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()

    def __enter__(self): return self
    def __exit__(self, *args): self.close()

def mask(s):
    out = np.zeros(s['n']**2, dtype=np.bool_)
    out[s['legal']] = True
    return out

def encode(s):
    n, side = s['n'], s['side']
    b,w,ab,aw = (int(s[k]) for k in ('black','white','adjBlack','adjWhite'))
    own, other, forbidden, other_forbidden = (b,w,aw,ab) if side==1 else (w,b,ab,aw)
    # Forbidden planes describe empty cells adjacent to opposing stones.
    empty = ((1 << (n*n))-1) & ~(b|w)
    planes = [own, other, forbidden & empty, other_forbidden & empty]
    x = np.zeros((6,n,n), dtype=np.float32)
    for channel,bits in enumerate(planes):
        for i in range(n*n): x[channel,i//n,i%n] = bool(bits & (1<<i))
    x[4] = mask(s).reshape(n,n)
    x[5].fill(side==1)
    return x

def terminal_value(s, player=None):
    if s['result']=='ongoing': raise ValueError('not terminal')
    player = s['side'] if player is None else player
    return 0.0 if s['winner']==0 else (1.0 if s['winner']==player else -1.0)

def symmetry(x, pi, legal, transform):
    """Same spatial D4 transform on every input plane, policy and mask."""
    n = x.shape[-1]
    def apply(a):
        if transform >= 4: a = np.flip(a, axis=-1)
        return np.rot90(a, transform % 4, axes=(-2,-1)).copy()
    return apply(x), apply(pi.reshape(n,n)).reshape(-1), apply(legal.reshape(n,n)).reshape(-1)
