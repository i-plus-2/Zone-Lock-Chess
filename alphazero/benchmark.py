"""Bounded local measurements, NOT a pilot training run."""
import argparse
import json
import sys
import time
import numpy as np
import torch
from .game import Rules, encode, mask
from .search import Evaluator, play_games
from .runtime import configure, environment, sync, Monitor
from .train import load_config, make_model, make_optimizer, update, output_dir, DEFAULT

def micro(c,device,out):
    rows=[]
    for n in (7,9,11):
        cfg=dict(c,board_size=n,device=device)
        configure(cfg);model=make_model(cfg,device);model.eval()
        with Rules() as rules:s=rules.new(n,2)[0]
        evaluator=Evaluator(model,device)
        for batch in (1,8,32,128):
            for _ in range(3):evaluator([s]*batch)
            sync(device);start=time.perf_counter()
            for _ in range(10):evaluator([s]*batch)
            sync(device)
            seconds=time.perf_counter()-start
            rows.append(dict(kind='inference',device=device,n=n,batch=batch,
                calls=10,seconds=seconds,positions_per_second=10*batch/seconds))
        x=encode(s).astype(np.uint8);legal=mask(s)
        replay=[(x,legal.astype(np.float32)/legal.sum(),legal,0.)]
        opt=make_optimizer(model,cfg);rng=np.random.default_rng(c['seed'])
        warmup_updates=10 if device=='cuda' else 3
        measured_updates=100 if device=='cuda' else 10
        for _ in range(warmup_updates):update(model,opt,replay,cfg,rng,device)
        sync(device)
        with Monitor(out/f'micro-{device}-n{n}.jsonl',device) as monitor:
            start=time.perf_counter()
            for _ in range(measured_updates):update(model,opt,replay,cfg,rng,device)
            sync(device);elapsed=time.perf_counter()-start
        rows.append(dict(kind='training',device=device,n=n,batch=cfg['batch_size'],updates=measured_updates,
            seconds=elapsed,updates_per_second=measured_updates/elapsed,resources=monitor.summary,
            warmup_updates=warmup_updates,
            note='Synthetic repeated opening, capacity/timing test only; warmup updates excluded.'))
        print(json.dumps(rows[-1]),flush=True)
        del model,opt,evaluator
        if device=='cuda':torch.cuda.empty_cache()
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=DEFAULT);p.add_argument('--output')
    p.add_argument('--suite',choices=['all','selfplay','micro'],default='all')
    p.add_argument('--device',choices=['all','cpu','cuda'],default='all')
    p.add_argument('--parallel',type=int,help='Measure only this self-play batch size (at least 2 games)')
    args=p.parse_args();c=load_config(args.config)
    if args.parallel is not None and args.parallel<1:p.error('--parallel must be positive')
    if args.device=='cuda' and not torch.cuda.is_available():p.error('CUDA is unavailable')
    out=output_dir('benchmark',args.output);print('Output:',out,flush=True)
    (out/'environment.json').write_text(json.dumps(environment(),indent=2),encoding='utf-8')
    (out/'config.json').write_text(json.dumps(c,indent=2),encoding='utf-8')
    capacity=[]
    for n in (7,9,11):
        sample=(np.zeros((6,n,n),dtype=np.uint8),np.zeros(n*n,dtype=np.float32),
            np.zeros(n*n,dtype=np.bool_),0.0)
        raw=sum(a.nbytes for a in sample[:3])+8
        owned=sum(sys.getsizeof(a) for a in sample)+sys.getsizeof(sample)
        capacity.append(dict(n=n,positions=c['buffer_size'],raw_bytes=raw*c['buffer_size'],
            python_objects_estimated_bytes=owned*c['buffer_size'],
            note='Array payload + Python objects estimate; excludes allocator, deque and runtime.'))
    result=dict(selfplay=[],micro=[],replay_capacity=capacity)
    if args.suite in ('all','selfplay'):
        cases=[('cpu',1,1,2),('cpu',1,8,8),('cpu',4,8,8)]
        if torch.cuda.is_available():cases += [('cuda',1,1,2),('cuda',1,8,8),('cuda',1,16,16),('cuda',1,8,8)]
        if args.parallel is not None:
            devices=['cpu']+(['cuda'] if torch.cuda.is_available() else [])
            cases=[(d,c['torch_threads'],args.parallel,max(2,args.parallel)) for d in devices]
        cases=[case for case in cases if args.device=='all' or case[0]==args.device]
        for idx,(device,threads,parallel,count) in enumerate(cases):
            cfg=dict(c,device=device,torch_threads=threads,parallel_games=parallel,games_per_iteration=count)
            device,rng=configure(cfg);model=make_model(cfg,device)
            with Rules() as rules:
                evaluator=Evaluator(model,device)
                for _ in range(3):evaluator(rules.new(7,2,parallel))
                with Monitor(out/f'selfplay-{idx}-{device}-p{parallel}.jsonl',device) as monitor:
                    samples,games,stats=play_games(model,device,rules,cfg,rng)
            row=dict(device=device,torch_threads=threads,parallel_games=parallel,stats=stats,resources=monitor.summary,
                outcomes=[g['winner'] for g in games])
            result['selfplay'].append(row)
            (out/f'games-{idx}.json').write_text(json.dumps(games),encoding='utf-8')
            (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
            print(json.dumps(row),flush=True)
            del model,evaluator,samples
            if device=='cuda':torch.cuda.empty_cache()
    if args.suite in ('all','micro'):
        devices=['cpu']+(['cuda'] if torch.cuda.is_available() else [])
        devices=[d for d in devices if args.device=='all' or d==args.device]
        for device in devices:
            result['micro'].extend(micro(c,device,out))
            (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Benchmark saved:',out,flush=True)

if __name__=='__main__':main()
