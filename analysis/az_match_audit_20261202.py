"""Read-only audit of saved AZ matches; writes independent JSON analysis only.

Run from repository root: .venv-az/Scripts/python.exe -m analysis.az_match_audit_20261202
"""
import json
import hashlib
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
from alphazero.game import Rules
from evaluation.az001 import stats, verify_records

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/alphazero/audits/20261202-match-audit'

def coord(a):
    return chr(65+a%7)+str(a//7+1)

def perm(t):
    out=[]
    for a in range(49):
        r,c=divmod(a,7)
        if t>=4:c=6-c
        for _ in range(t%4):r,c=6-c,r
        out.append(r*7+c)
    return out

PERMS=[perm(t) for t in range(8)]
assert PERMS[2]==list(reversed(range(49)))
assert len({tuple(p) for p in PERMS})==8

@lru_cache(maxsize=500000)
def transform_bits(bits,t):
    v=0
    while bits:
        bit=bits & -bits
        v |= 1 << PERMS[t][bit.bit_length()-1]
        bits ^= bit
    return v

def board(s,t=0):
    return tuple(transform_bits(int(s[k]),t) for k in ('black','white','dead'))

def state_key(s,t=0):
    return (s['n'],s['k'],s['side'],s['result'])+tuple(
        transform_bits(int(s[k]),t) for k in ('black','white','dead','adjBlack','adjWhite'))+(
        transform_bits(sum(1 << a for a in s['legal']),t),)

def description(counter):
    total=sum(counter.values())
    return dict(total=total,unique=len(counter),repeated_excess=total-len(counter),
                max_frequency=max(counter.values(),default=0))

def response_symmetry(observations):
    # Equal state includes side, legal mask, adjacency, board colors; never swap colors.
    groups=defaultdict(list)
    for o in observations:groups[state_key(o['state'])].append(o)
    comparisons=matched=0; contexts=fully_consistent=0; examples=[]; by_ply=defaultdict(lambda:[0,0,0])
    for key,aa in groups.items():
        other=state_key(aa[0]['state'],2)
        if key>=other or other not in groups:continue
        bb=groups[other];n=ok=0
        for a in aa:
            for b in bb:
                if a['game']==b['game']:continue
                n+=1;match=b['action']==48-a['action'];ok+=int(match)
                if not match and len(examples)<3:
                    examples.append(dict(ply=a['ply'],game_a=a['game'],game_b=b['game'],
                        prefix_a=[coord(x) for x in a['prefix']],prefix_b=[coord(x) for x in b['prefix']],
                        action_a=coord(a['action']),expected_b=coord(48-a['action']),actual_b=coord(b['action'])))
        if n:
            contexts+=1;fully_consistent+=ok==n;comparisons+=n;matched+=ok
            z=by_ply[str(aa[0]['ply'])];z[0]+=1;z[1]+=n;z[2]+=ok
    same_state_pairs=same_state_agree=0
    for aa in groups.values():
        for i,a in enumerate(aa):
            for b in aa[i+1:]:
                if a['game']!=b['game']:
                    same_state_pairs+=1;same_state_agree+=a['action']==b['action']
    return dict(distinct_rot180_state_pairs=contexts,fully_consistent_state_pairs=fully_consistent,
                observed_crossgame_response_pairs=comparisons,symmetric_responses=matched,
                by_ply=dict(by_ply),same_state_response_pairs=same_state_pairs,
                same_state_response_agreements=same_state_agree,mismatch_examples=examples)

def replay_diversity(rules,rows):
    states=rules.new(7,2,len(rows));stage={};obs=defaultdict(list)
    # Counts pre-decision ongoing positions. Initial 0/1 plies are intentionally shared.
    for ply in range(max(len(r['moves']) for r in rows)):
        active=[i for i,r in enumerate(rows) if ply<len(r['moves'])]
        if ply>=2:
            exact=Counter(state_key(states[i]) for i in active)
            d4=Counter(min(state_key(states[i],t) for t in range(8)) for i in active)
            stage[str(ply)]=dict(exact=description(exact),d4=description(d4))
        for i in active:
            r=rows[i];offset=ply-len(r['opening'])
            if offset>=0:
                d=r['decisions'][offset]
                obs[d['actor']].append(dict(state=states[i],action=d['action'],ply=ply,
                    game=f"{r['pair']}/{r['candidate_side']}",prefix=r['moves'][:ply]))
        following=rules.steps([states[i] for i in active],[rows[i]['moves'][ply] for i in active])
        for i,s in zip(active,following):states[i]=s
    for s,r in zip(states,rows):assert s==r['final_state']
    exact_seq=Counter(tuple(r['moves']) for r in rows)
    d4_seq=Counter(min(tuple(PERMS[t][a] for a in r['moves']) for t in range(8)) for r in rows)
    final_exact=Counter(board(s) for s in states)
    final_d4=Counter(min(board(s,t) for t in range(8)) for s in states)
    opens=[tuple(r['opening']) for r in rows if r['candidate_side']==1]
    opening_d4=Counter(min(tuple(PERMS[t][a] for a in seq) for t in range(8)) for seq in opens)
    return dict(openings_exact=description(Counter(opens)),openings_d4=description(opening_d4),
                full_trajectory_exact=description(exact_seq),full_trajectory_d4=description(d4_seq),
                terminal_board_exact=description(final_exact),terminal_board_d4=description(final_d4),
                stages=stage,rot180_responses={a:response_symmetry(v) for a,v in obs.items()})

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    report=dict(matches=[],small_runs=[],incomplete_runs=[])
    pair_vectors={}
    with Rules() as rules:
        for p in sorted((ROOT/'experiments/alphazero/runs').glob('*-evaluation')):
            if not (p/'summary.json').exists():
                report['incomplete_runs'].append(p.name);continue
            c=json.loads((p/'config.json').read_text());s=json.loads((p/'summary.json').read_text())
            for opponent,m in s['matches'].items():
                row=dict(run=p.name,iteration=c['candidate']['iteration'],opponent=opponent,
                    az_simulations=c['simulations'],mcts_simulations=c['mcts']['params']['simulations'] if c.get('mcts') else None,
                    seed=c['seed'],statistics=m['statistics'],wall_seconds=m['seconds'],
                    mean_wall_seconds_per_game=m['seconds']/m['statistics']['overall']['games'],
                    resource_summary=m.get('resources'),models_unchanged=s.get('models_unchanged'),
                    checkpoints_unchanged=s.get('checkpoints_unchanged'))
                row['timing']={}
                for actor,t in m.get('search_timing',{}).items():
                    row['timing'][actor]=dict(t,amortized_ms_per_decision=1000*t['group_search_seconds']/t['decisions'],
                        seconds_per_game=t['group_search_seconds']/m['statistics']['overall']['games'])
                if c['pairs']<100:
                    report['small_runs'].append(row);continue
                rows=sorted([json.loads(x) for x in (p/f'games-{opponent}.jsonl').read_text().splitlines()],key=lambda r:(r['pair'],r['candidate_side']))
                fresh=stats(rows,c['seed'])
                for k,v in m['statistics'].items():
                    if k in fresh:assert fresh[k]==v,(p,k)
                sanity=[r for r in s['empty_board'] if r['opponent']==opponent]
                row['verified_games']=verify_records(rules,rows+sanity,7,2,c['simulations'],row['mcts_simulations'],'full')
                row['diversity']=replay_diversity(rules,rows)
                if opponent=='mcts':
                    ts=[d['mcts']['search_seconds'] for r in rows for d in r['decisions'] if d['actor']=='mcts']
                    row['mcts_recorded_latency_ms']=dict(mean=float(np.mean(ts)*1000),median=float(np.median(ts)*1000),p95=float(np.quantile(ts,.95)*1000),
                        forced_move_count=sum(d['mcts']['forced_move'] for r in rows for d in r['decisions'] if d['actor']=='mcts'))
                row['openings_sha256']=hashlib.sha256((p/'openings.json').read_bytes()).hexdigest()
                pair_vectors[(c['candidate']['iteration'],row['mcts_simulations'],c['seed'])]=np.array([
                    sum(r['candidate_score'] for r in rows if r['pair']==i)/2 for i in range(c['pairs'])])
                report['matches'].append(row)
                print('audited',p.name,opponent,row['verified_games'],flush=True)
    indices=np.random.default_rng(20261202).integers(100,size=(20000,100))
    report['paired_differences']=[]
    for budget,seed in [(256,20261203),(1024,20261204)]:
        delta=pair_vectors[(40,budget,seed)]-pair_vectors[(20,budget,seed)]
        report['paired_differences'].append(dict(iterations=[20,40],mcts_simulations=budget,seed=seed,
            delta_score_percentage_points=float(delta.mean()*100),paired_bootstrap_95_pp=(np.quantile(delta[indices].mean(axis=1),[.025,.975])*100).tolist(),replicates=20000))
    (OUT/'match-audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('OUTPUT',OUT/'match-audit.json',flush=True)

if __name__=='__main__':main()
