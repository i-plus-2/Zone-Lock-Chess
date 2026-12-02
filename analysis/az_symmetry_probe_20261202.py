"""Small controlled inference-only probes. Never trains or edits checkpoints."""
import json
import time
from pathlib import Path
from collections import Counter
import numpy as np
from alphazero.game import Rules
from alphazero.runtime import configure, environment, sha, sync
from alphazero.search import Evaluator, Node, search
from evaluation.az001 import load_model, max_visit_action, model_digest
from evaluation.mcts import MCTSBackend
from analysis.az_match_audit_20261202 import ROOT, OUT, coord, state_key, PERMS

def distribution(xs):
    a=np.asarray(xs)*1000
    return dict(n=len(a),mean_ms=float(a.mean()),median_ms=float(np.median(a)),p95_ms=float(np.quantile(a,.95)))

def get_states(rules,prefixes):
    states=rules.new(7,2,len(prefixes))
    for ply in range(max(map(len,prefixes))):
        ids=[i for i,p in enumerate(prefixes) if ply<len(p)]
        nexts=rules.steps([states[i] for i in ids],[prefixes[i][ply] for i in ids])
        for i,s in zip(ids,nexts):states[i]=s
    assert all(s['result']=='ongoing' for s in states)
    return states

def choose_az(states,ev,rules,c):
    roots=[Node(s) for s in states]
    search(roots,rules,ev,c,np.random.default_rng(0),noise=False)
    return [max_visit_action(r,64) for r in roots],roots

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    runs=ROOT/'experiments/alphazero/runs'
    c=json.loads((runs/'20261202-194320-train/config.json').read_text())
    c.update(simulations=64,root_noise=0.,reuse_tree=False,temperature_moves=0)
    device,_=configure(c)
    report=dict(environment=environment(),seed=20261205,coordinate_convention='A1=index0, D4=index24, C3=index16, E5=index32',models={},mcts={})
    rows=sorted([json.loads(x) for x in (runs/'20261202-222825-evaluation/games-mcts.jsonl').read_text().splitlines()],key=lambda r:(r['pair'],r['candidate_side']))
    rng=np.random.default_rng(20261205)
    prefixes=[]
    for ply in [3,8,16,24]:
        candidates=sorted({tuple(r['moves'][:ply]) for r in rows if len(r['moves'])>ply})
        prefixes += [list(candidates[i]) for i in rng.choice(len(candidates),6,replace=False)]
    # One explicitly requested opening pair plus 24 positions spanning a game.
    base_prefixes=[[24,16]]+prefixes
    rotated_prefixes=[[48-a for a in p] for p in base_prefixes]
    all_prefixes=base_prefixes+rotated_prefixes
    report['base_prefixes']=base_prefixes
    n=len(base_prefixes)
    with Rules() as rules:
        states=get_states(rules,all_prefixes)
        for a,b in zip(states[:n],states[n:]):assert state_key(a,2)==state_key(b)
        for iteration,run in [(20,'20261202-120944-train'),(40,'20261202-194320-train')]:
            path=runs/run/'checkpoints'/f'iteration-{iteration:03d}.pt'
            model,info=load_model(path,device);before=model_digest(model);ev=Evaluator(model,device)
            ev(states[:1]);sync(device)
            policy,value=ev(states)
            actions,roots=choose_az(states,ev,rules,c)
            pairs=[]
            for i in range(n):
                a,b=actions[i],actions[i+n]
                visits_a=np.array([roots[i].children[x].visits if x in roots[i].children else 0 for x in range(49)])
                visits_b=np.array([roots[i+n].children[x].visits if x in roots[i+n].children else 0 for x in range(49)])
                # Compare all 49 probabilities after undoing the 180-degree rotation.
                pairs.append(dict(prefix=[coord(x) for x in base_prefixes[i]],rotated_prefix=[coord(x) for x in rotated_prefixes[i]],
                    action=coord(a),rotated_action=coord(b),expected_rotated_action=coord(48-a),symmetric=b==48-a,
                    policy_total_variation=float(np.abs(policy[i]-policy[i+n][::-1]).sum()/2),
                    value=float(value[i]),rotated_value=float(value[i+n]),value_abs_difference=float(abs(value[i]-value[i+n])),
                    visit_total_variation=float(np.abs(visits_a-visits_b[::-1]).sum()/128),
                    first_top=[dict(action=coord(x),visits=int(visits_a[x]),prior=float(policy[i,x])) for x in np.argsort(-visits_a)[:4]],
                    rotated_top=[dict(action=coord(x),visits=int(visits_b[x]),prior=float(policy[i+n,x])) for x in np.argsort(-visits_b)[:4]]))
            # Sequential single-position latency, no batching; warm search first.
            choose_az([states[1]],ev,rules,c)
            timings=[];single_actions=[]
            for i in range(1,n):
                sync(device);start=time.perf_counter()
                a,_=choose_az([states[i]],ev,rules,c);sync(device)
                timings.append(time.perf_counter()-start);single_actions.append(a[0])
            assert model_digest(model)==before and sha(path)==info['sha256']
            report['models'][str(iteration)]=dict(checkpoint=info,pairs=pairs,
                sample_rot180_matches=sum(p['symmetric'] for p in pairs[1:]),sample_count=n-1,
                sampled_policy_tv_mean=float(np.mean([p['policy_total_variation'] for p in pairs[1:]])),
                sampled_value_abs_difference_mean=float(np.mean([p['value_abs_difference'] for p in pairs[1:]])),
                single_position_latency=distribution(timings),single_position_seconds=timings,
                single_vs_batch_actions_same=sum(a==b for a,b in zip(single_actions,actions[1:n])),models_unchanged=True)
            print('AZ probe complete',iteration,flush=True)
        for budget in [64,128,256,1024]:
            with MCTSBackend(simulations=budget) as backend:
                backend.choose([states[1]],[20261205])
                wall=[];engine=[];responses=[]
                for i in range(1,n):
                    start=time.perf_counter();a=backend.choose([states[i]],[20261205+i])[0]
                    wall.append(time.perf_counter()-start);engine.append(a['elapsedSeconds']);responses.append(coord(a['action']))
                report['mcts'][str(budget)]=dict(single_position_latency=distribution(wall),engine_latency=distribution(engine),
                    single_position_seconds=wall,responses=responses,metadata=backend.metadata)
                if budget==1024:
                    # Distributional diagnostic: independent deterministic seeds, not a rotation-coupled RNG.
                    seeds=list(range(20261205,20261237))
                    left=backend.choose([states[0]]*32,seeds)
                    right=backend.choose([states[n]]*32,seeds)
                    report['mcts']['1024']['center_example']=dict(replicates=32,
                        c3_responses=dict(Counter(coord(x['action']) for x in left)),
                        e5_responses=dict(Counter(coord(x['action']) for x in right)),
                        same_seed_rot180_matches=sum(b['action']==48-a['action'] for a,b in zip(left,right)),
                        caveat='same seed is not a rotation-coupled random stream; single-action agreement is descriptive only')
            print('MCTS latency probe complete',budget,flush=True)
    (OUT/'symmetry-probe.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('OUTPUT',OUT/'symmetry-probe.json',flush=True)

if __name__=='__main__':main()
