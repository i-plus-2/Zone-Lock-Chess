"""Safe default is smoke. A pilot run requires explicit --mode train."""
import argparse
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from .game import ROOT, Rules, symmetry
from .model import PolicyValueNet, masked_log_policy
from .runtime import configure, environment, sha, source_hashes, sync, Monitor
from .search import play_games

DEFAULT = ROOT/'alphazero/configs/az001.json'

def load_config(path=DEFAULT):
    c=json.loads(Path(path).read_text(encoding='utf-8'))
    validate(c)
    return c

def validate(c):
    if c['board_size'] not in (7,9,11) or c['k']!=2 or c['value_target']!='wdl':
        raise ValueError('This experiment is restricted to N=7,9,11; K=2; WDL')
    for k in ('iterations','games_per_iteration','simulations','updates_per_iteration','batch_size',
              'channels','blocks','buffer_size','parallel_games','torch_threads'):
        if type(c[k]) is not int or c[k]<1: raise ValueError('invalid '+k)
    if not 0<=c['root_noise']<=1: raise ValueError('root_noise must be in [0,1]')
    for k in ('dirichlet_alpha','c_puct','learning_rate','temperature'):
        if not np.isfinite(c[k]) or c[k]<=0: raise ValueError('invalid '+k)
    if c['weight_decay']<0 or c['temperature_moves']<0: raise ValueError('negative parameter')
    if c['device'] not in ('auto','cpu','cuda'): raise ValueError('invalid device')

def make_model(c,device): return PolicyValueNet(c['board_size'],c['channels'],c['blocks']).to(device)

def make_optimizer(model,c):
    return torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])

def update(model, optimizer, replay, c, rng, device):
    ids=rng.integers(0,len(replay),size=c['batch_size'])
    batch=[]; targets=[]
    for i in ids:
        x,pi,legal,z=replay[int(i)]
        batch.append(symmetry(x,pi,legal,int(rng.integers(8))))
        targets.append(z)
    x=torch.from_numpy(np.stack([b[0] for b in batch]).astype(np.float32)).to(device)
    pi=torch.from_numpy(np.stack([b[1] for b in batch])).to(device)
    legal=torch.from_numpy(np.stack([b[2] for b in batch])).to(device)
    z=torch.tensor(targets,dtype=torch.float32,device=device)
    model.train();optimizer.zero_grad(set_to_none=True)
    logits,v=model(x)
    policy_loss=-(pi*masked_log_policy(logits,legal)).sum(-1).mean()
    value_loss=(v-z).square().mean()
    loss=policy_loss+value_loss
    if not bool(torch.isfinite(loss)): raise RuntimeError('nonfinite loss')
    loss.backward();optimizer.step()
    return dict(loss=loss.item(),policy_loss=policy_loss.item(),value_loss=value_loss.item())

def save_checkpoint(path, model, optimizer, replay, c, rng, iteration):
    path=Path(path)
    if path.exists(): raise FileExistsError(path)
    data=dict(format_version=1,model=model.state_dict(),optimizer=optimizer.state_dict(),
        replay=list(replay),config=c,iteration=iteration,rng=rng.bit_generator.state,
        python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        rules_sha256=sha(ROOT/'alphazero/vendor/chess-engine.mjs'),source_hashes=source_hashes())
    tmp=path.with_suffix('.tmp')
    torch.save(data,tmp);os.replace(tmp,path)

def restore(path, model, optimizer, c, rng, device):
    # Contains Python/NumPy RNG and replay state; only load trusted, locally produced files.
    data=torch.load(path,map_location='cpu',weights_only=False)
    if data['format_version']!=1 or data['rules_sha256']!=sha(ROOT/'alphazero/vendor/chess-engine.mjs'):
        raise ValueError('checkpoint format/rule version mismatch')
    allowed={'device','iterations','torch_threads'}
    if {k:v for k,v in c.items() if k not in allowed}!={k:v for k,v in data['config'].items() if k not in allowed}:
        raise ValueError('resume configuration differs from checkpoint')
    if data['source_hashes']!=source_hashes(): raise ValueError('code changed since checkpoint; explicit migration required')
    model.load_state_dict(data['model']);optimizer.load_state_dict(data['optimizer'])
    # load_state_dict places moment tensors on parameter devices and preserves
    # AdamW's CPU scalar step counter when capturable/fused are disabled.
    rng.bit_generator.state=data['rng'];random.setstate(data['python_rng'])
    np.random.set_state(data['numpy_rng']);torch.set_rng_state(data['torch_rng'])
    if device=='cuda' and data['cuda_rng']: torch.cuda.set_rng_state_all(data['cuda_rng'])
    return deque(data['replay'],maxlen=c['buffer_size']),data['iteration']

def output_dir(label, requested=None):
    p=Path(requested) if requested else ROOT/'experiments/alphazero/runs'/f'{datetime.now():%Y%m%d-%H%M%S}-{label}'
    p.mkdir(parents=True,exist_ok=False)
    return p

def run(c,out,mode,resume=None):
    device,rng=configure(c)
    model=make_model(c,device);optimizer=make_optimizer(model,c)
    replay=deque(maxlen=c['buffer_size']);completed=0
    if resume: replay,completed=restore(resume,model,optimizer,c,rng,device)
    (out/'checkpoints').mkdir();(out/'games').mkdir()
    (out/'config.json').write_text(json.dumps(c,indent=2),encoding='utf-8')
    (out/'environment.json').write_text(json.dumps(environment(),indent=2),encoding='utf-8')
    rows=[]
    if not resume: save_checkpoint(out/'checkpoints/initial.pt',model,optimizer,replay,c,rng,0)
    with Rules() as rules:
        # Warm CUDA up before measuring; do not update initial parameters or BN statistics.
        model.eval()
        with torch.no_grad(): model(torch.zeros(1,6,c['board_size'],c['board_size'],device=device))
        sync(device)
        for iteration in range(completed+1,(completed if mode=='init' else c['iterations'])+1):
            with Monitor(out/f'resources-selfplay-{iteration}.jsonl',device) as monitor:
                samples,games,stats=play_games(model,device,rules,c,rng)
            replay.extend(samples)
            (out/'games'/f'{iteration:03d}.json').write_text(json.dumps(games),encoding='utf-8')
            (out/f'opening-policy-{iteration:03d}.json').write_text(json.dumps(samples[0][1].tolist()),encoding='utf-8')
            start=time.perf_counter()
            before_update={k:v.detach().clone() for k,v in model.named_parameters()} if mode=='smoke' else None
            with Monitor(out/f'resources-training-{iteration}.jsonl',device) as training_monitor:
                losses=[update(model,optimizer,replay,c,rng,device) for _ in range(c['updates_per_iteration'])]
                sync(device)
            train_seconds=training_monitor.summary['wall_seconds']
            changed=any(not torch.equal(v,before_update[k]) for k,v in model.named_parameters()) if before_update else None
            if mode=='smoke' and not changed: raise AssertionError('gradient updates did not change weights')
            checkpoint=out/'checkpoints'/f'iteration-{iteration:03d}.pt'
            save_start=time.perf_counter()
            save_checkpoint(checkpoint,model,optimizer,replay,c,rng,iteration)
            row=dict(iteration=iteration,selfplay=stats,selfplay_resources=monitor.summary,
                training_seconds=train_seconds,training_resources=training_monitor.summary,
                updates=c['updates_per_iteration'],losses=losses,replay_size=len(replay),
                checkpoint_seconds=time.perf_counter()-save_start,checkpoint_bytes=checkpoint.stat().st_size,
                parameters_changed=changed)
            rows.append(row)
            with (out/'training.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(dict(iteration=iteration,games=len(games),selfplay_seconds=stats['seconds'],
                training_seconds=train_seconds,loss=losses[-1]['loss'])),flush=True)
            # Full restore and identical next update prove optimizer/replay/RNG continuity in smoke mode.
            if mode=='smoke':
                restored=make_model(c,device);opt2=make_optimizer(restored,c);rng2=np.random.default_rng()
                buffer2,it=restore(checkpoint,restored,opt2,c,rng2,device)
                assert it==iteration and len(buffer2)==len(replay)
                for k,v in model.state_dict().items(): assert torch.equal(v,restored.state_dict()[k]),k
                loss1=update(model,optimizer,replay,c,rng,device)
                loss2=update(restored,opt2,buffer2,c,rng2,device)
                assert loss1==loss2,(loss1,loss2)
                for k,v in model.state_dict().items(): assert torch.equal(v,restored.state_dict()[k]),k
                row['resume_exact_next_update']=True
                print('Checkpoint restore + exact next optimizer update: PASS',flush=True)
    (out/'summary.json').write_text(json.dumps(dict(mode=mode,device=device,iterations=rows),indent=2),encoding='utf-8')
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=DEFAULT)
    p.add_argument('--mode',choices=['init','smoke','train'],default='smoke')
    p.add_argument('--output',type=Path);p.add_argument('--resume',type=Path)
    p.add_argument('--device',choices=['auto','cpu','cuda'])
    args=p.parse_args();c=load_config(args.config)
    if args.mode=='smoke':
        c.update(iterations=1,games_per_iteration=2,simulations=8,updates_per_iteration=2,parallel_games=2)
    if args.device:c['device']=args.device
    out=output_dir(args.mode,args.output)
    print('Output:',out,flush=True)
    run(c,out,args.mode,args.resume)

if __name__=='__main__':main()
