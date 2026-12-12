"""Paired-color evaluation of a trained AlphaZero checkpoint. No optimization."""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
import numpy as np
import torch
from alphazero.game import ROOT, Rules
from alphazero.runtime import configure, environment, sha, source_hashes, Monitor
from alphazero.search import Evaluator, Node, search
from alphazero.train import make_model, output_dir, validate
from .mcts import MCTSBackend, rollout_depth

def load_model(path, device):
    # Checkpoints include NumPy replay/RNG objects. Only read trusted local files.
    data=torch.load(path,map_location='cpu',weights_only=False)
    if data['format_version']!=1: raise ValueError('unsupported checkpoint format')
    if data['rules_sha256']!=sha(ROOT/'alphazero/vendor/chess-engine.mjs'):
        raise ValueError('checkpoint rule version differs')
    if data['source_hashes']!=source_hashes():
        raise ValueError('training source changed since checkpoint; audit/migration required')
    config=data['config'];validate(config)
    model=make_model(config,device)
    model.load_state_dict(data['model']);model.eval();model.requires_grad_(False)
    if not all(bool(torch.isfinite(v).all()) for v in model.state_dict().values()):
        raise ValueError('nonfinite model weights')
    info=dict(path=str(Path(path).resolve()),sha256=sha(path),iteration=data['iteration'],config=config)
    return model,info

def model_digest(model):
    h=hashlib.sha256()
    for name,tensor in model.state_dict().items():
        h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@contextmanager
def evaluation_lock(out):
    # The OS releases the lock even if the process is interrupted.
    with (out / '.evaluation.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f'Cannot lock evaluation output: {out}') from error
        yield


def saved_games(path):
    """Return complete games and any unterminated suffix of the log."""
    if not path.exists():
        return [], 0, b''
    data = path.read_bytes()
    last_complete = data.rfind(b'\n') + 1
    rows = [json.loads(line) for line in data[:last_complete].splitlines()]
    tail = data[last_complete:]
    if tail:
        try:
            rows.append(json.loads(tail))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return rows, last_complete, tail
    return rows, len(data), tail

def openings(rules,n,k,pairs,seed,plies=2):
    """IID sequential-uniform legal openings, with replacement, shared by all matches."""
    rng=np.random.default_rng(np.random.SeedSequence([seed,100]))
    states=rules.new(n,k,pairs);moves=[[] for _ in states]
    for _ in range(plies):
        if any(s['result']!='ongoing' for s in states):raise ValueError('opening reached terminal')
        actions=[int(rng.choice(s['legal'])) for s in states]
        states=rules.steps(states,actions)
        for history,a in zip(moves,actions):history.append(a)
    if any(s['result']!='ongoing' for s in states):raise ValueError('opening reached terminal')
    return [dict(pair=i,moves=m,state=s) for i,(m,s) in enumerate(zip(moves,states))]

def actor_for(candidate_side,side,opponent):
    return 'candidate' if candidate_side==side else opponent

def result_score(winner,candidate_side):
    return 0.5 if winner==0 else float(winner==candidate_side)

def max_visit_action(root,simulations,tie_break="index"):
    if root.visits!=simulations or sum(c.visits for c in root.children.values())!=simulations:
        raise AssertionError('fresh-root simulation budget mismatch')
    if tie_break=='prior':
        return min(root.children,key=lambda a:(-root.children[a].visits,-root.children[a].prior,a))
    # Deterministic tie-break: lowest row-major action among maximum visits.
    return min(root.children,key=lambda a:(-root.children[a].visits,a))

def play_match(rules,evaluators,config,starts,opponent,seed,parallel,emit=None,kind='paired',timings=None,skip_keys=None):
    pending=[]
    for opening in starts:
        for color in (1,2):
            if skip_keys and (opening['pair'],color) in skip_keys:
                continue
            game_seed=[seed,0 if kind=='paired' else 1,opening['pair'],color,
                       {'random':0,'initial':1,'mcts':2,'checkpoint':3}[opponent]]
            pending.append(dict(pair=opening['pair'],candidate_side=color,state=opening['state'],
                moves=list(opening['moves']),opening=list(opening['moves']),decisions=[],
                rng=np.random.default_rng(np.random.SeedSequence(game_seed)),rng_seed=game_seed))
    next_game=0;active=[];records=[]
    unused_rng=np.random.default_rng(0) # search(noise=False) never consumes it.
    while active or next_game<len(pending):
        while len(active)<parallel and next_game<len(pending):
            active.append(pending[next_game]);next_game+=1
        actions={};mcts_info={}
        for actor in ('candidate',opponent):
            group=[g for g in active if actor_for(g['candidate_side'],g['state']['side'],opponent)==actor]
            if not group:continue
            actor_start=time.perf_counter()
            if actor=='random':
                for g in group:
                    actions[id(g)]=(int(g['rng'].choice(g['state']['legal'])),0,0)
            elif actor=='mcts':
                seeds=[int(g['rng'].integers(0,2**32)) for g in group]
                infos=evaluators['mcts'].choose([g['state'] for g in group],seeds)
                for g,info in zip(group,infos,strict=True):
                    actions[id(g)]=(info['action'],info['roundSimulations'],info['recommendedBranchSimulations'])
                    mcts_info[id(g)]=info
            else:
                # Fresh independent trees: never reuse another network's priors/values.
                roots=[Node(g['state']) for g in group]
                budget=config.get('opponent_simulations',config['simulations']) if actor!='candidate' else config['simulations']
                actor_config=dict(config,simulations=budget)
                search(roots,rules,evaluators[actor],actor_config,unused_rng,noise=False)
                for g,r in zip(group,roots):
                    if actor=='candidate' and config.get('candidate_tie_break')=='prior':
                        a=max_visit_action(r,budget,'prior')
                    else:
                        a=max_visit_action(r,budget)
                    actions[id(g)]=(a,r.visits,r.children[a].visits)
            if timings is not None:
                t=timings.setdefault(actor,dict(group_search_seconds=0.,decisions=0,simulations=0,engine_seconds=0.))
                t['group_search_seconds']+=time.perf_counter()-actor_start
                t['decisions']+=len(group)
                t['simulations']+=sum(actions[id(g)][1] for g in group)
                if actor=='mcts':t['engine_seconds']+=sum(mcts_info[id(g)]['elapsedSeconds'] for g in group)
        next_states=rules.steps([g['state'] for g in active],[actions[id(g)][0] for g in active])
        finished=[]
        for g,state in zip(active,next_states):
            a,sims,visits=actions[id(g)]
            decision=dict(player=g['state']['side'],
                actor=actor_for(g['candidate_side'],g['state']['side'],opponent),
                action=a,simulations=sims,selected_visits=visits)
            if id(g) in mcts_info:
                info=mcts_info[id(g)]
                decision['mcts']=dict(seed=info['seed'],forced_move=info['forcedMove'],
                    terminal_evaluations=info['terminalEvaluations'],truncated_evaluations=info['truncatedEvaluations'],
                    search_seconds=info['elapsedSeconds'],reused_tree=info['reusedTree'])
            g['decisions'].append(decision)
            g['moves'].append(a);g['state']=state
            if state['result']!='ongoing':
                row=dict(kind=kind,opponent=opponent,pair=g['pair'],candidate_side=g['candidate_side'],
                    opening=g['opening'],moves=g['moves'],decisions=g['decisions'],
                    rng_seed=g['rng_seed'],winner=state['winner'],difference=state['difference'],
                    candidate_score=result_score(state['winner'],g['candidate_side']),final_state=state)
                records.append(row);finished.append(g)
                if emit:emit(row)
        for g in finished:active.remove(g)
    return sorted(records,key=lambda r:(r['pair'],r['candidate_side']))

def stats(rows,seed=20261202):
    pairs={}
    for row in rows:
        key=row['pair'];color=row['candidate_side']
        if color in pairs.setdefault(key,{}):raise ValueError('duplicate pair/color')
        pairs[key][color]=row
    if not pairs or any(set(p)!={1,2} for p in pairs.values()):raise ValueError('incomplete color pairs')
    def counts(rs):
        wins=sum(r['candidate_score']==1 for r in rs)
        draws=sum(r['candidate_score']==0.5 for r in rs)
        return dict(games=len(rs),wins=wins,draws=draws,losses=len(rs)-wins-draws,
            win_rate=wins/len(rs),score_rate=(wins+draws/2)/len(rs))
    pair_scores=np.array([sum(r['candidate_score'] for r in pair.values())/2 for pair in pairs.values()])
    rng=np.random.default_rng(seed)
    means=pair_scores[rng.integers(len(pair_scores),size=(10000,len(pair_scores)))].mean(axis=1)
    # Distribution-free bound for independent opening-pair scores in [0,1].
    # Remains nondegenerate when every game is won, unlike percentile bootstrap.
    radius=math.sqrt(math.log(2/0.05)/(2*len(pair_scores)))
    mean=float(pair_scores.mean())
    return dict(overall=counts(rows),as_black=counts([r for r in rows if r['candidate_side']==1]),
        as_white=counts([r for r in rows if r['candidate_side']==2]),pairs=len(pair_scores),
        paired_score_bootstrap_95=np.quantile(means,[.025,.975]).tolist(),
        paired_score_hoeffding_95=[max(0.,mean-radius),min(1.,mean+radius)],
        bootstrap_replicates=10000,bootstrap_seed=seed,
        unique_openings=len({tuple(r['opening']) for r in rows}),
        unique_games=len({tuple(r['moves']) for r in rows}),
        mean_moves=float(np.mean([len(r['moves']) for r in rows])),
        mean_candidate_stone_margin=float(np.mean([r['difference']*(1 if r['candidate_side']==1 else -1) for r in rows])))

def verify_records(rules,rows,n,k,simulations,mcts_simulations=None,mcts_depth='full',opponent_simulations=None):
    states=rules.new(n,k,len(rows))
    for r in rows:
        assert r['moves'][:len(r['opening'])]==r['opening']
        assert len(r['decisions'])==len(r['moves'])-len(r['opening'])
        for turn,d in enumerate(r['decisions'],start=len(r['opening'])):
            assert d['action']==r['moves'][turn] and d['player']==1+turn%2
            assert d['actor']==actor_for(r['candidate_side'],d['player'],r['opponent'])
            if d['actor']=='mcts':
                if mcts_simulations is None:raise ValueError('MCTS budget required for verification')
                info=d['mcts'];assert info['reused_tree'] is False
                assert d['simulations']==(0 if info['forced_move'] else mcts_simulations)
                assert info['terminal_evaluations']+info['truncated_evaluations']==d['simulations']
                if mcts_depth=='full' or int(mcts_depth)>=n*n:assert info['truncated_evaluations']==0
                assert d['selected_visits']==0 if info['forced_move'] else d['selected_visits']>0
            else:
                budget=simulations if d['actor']=='candidate' or opponent_simulations is None else opponent_simulations
                assert d['simulations']==(0 if d['actor']=='random' else budget)
                assert d['selected_visits']>0 if d['actor']!='random' else d['selected_visits']==0
    for turn in range(max(len(r['moves']) for r in rows)):
        indices=[i for i,r in enumerate(rows) if turn<len(r['moves'])]
        for i in indices:
            offset=turn-len(rows[i]['opening'])
            if offset>=0:
                d=rows[i]['decisions'][offset]
                if d['actor']=='mcts':assert d['mcts']['forced_move']==(len(states[i]['legal'])==1)
        next_states=rules.steps([states[i] for i in indices],[rows[i]['moves'][turn] for i in indices])
        for i,s in zip(indices,next_states):states[i]=s
    for r,s in zip(rows,states):
        assert s==r['final_state'] and s['result']!='ongoing'
        assert s['winner']==r['winner'] and s['difference']==r['difference']
        assert r['candidate_score']==result_score(s['winner'],r['candidate_side'])
    return len(rows)

def report(out,summary):
    tie_rule = ('候选模型并列时按先验概率、最小行动编号依次选择'
                if summary.get('candidate_tie_break') == 'prior' else '并列取最小行动编号')
    lines=['# AlphaZero 棋力评估','',
        f"主评估 {summary['main_games']} 局；空棋盘核对 {summary['sanity_games']} 局（单独报告）。",
        f"N={summary['board_size']}、K={summary['k']}。候选模型每步 {summary['simulations']} 次模拟，关闭根噪声，按最大访问数落子，{tie_rule}。每步新建树。",'',
        '100个（或命令指定数量的）独立随机合法两手开局，每个开局交换模型颜色各下一局；各对手共用开局集。开局按合法落点逐步均匀抽样、有放回，允许偶然重复。',
        '结论针对该开局分布，不等同于空棋盘最优策略、棋盘公平性或理论不败证明。',
        '初始模型与候选模型搜索预算相同；随机对手在合法动作中均匀采样，不做搜索。','','| 对手 | 执色 | 胜/平/负 | 得分率 |',
        '|---|---|---|---:|']
    for opponent,entry in summary['matches'].items():
        s=entry['statistics']
        for key,label in [('overall','合计'),('as_black','黑'),('as_white','白')]:
            r=s[key];lines.append(f"| {opponent} | {label} | {r['wins']}/{r['draws']}/{r['losses']} | {r['score_rate']:.1%} |")
        lo,hi=s['paired_score_bootstrap_95'];hl,hh=s['paired_score_hoeffding_95']
        lines += ['',f"{opponent}：按开局对重采样的95% bootstrap得分区间 {lo:.1%}–{hi:.1%}；较保守的Hoeffding区间 {hl:.1%}–{hh:.1%}。",
            f"唯一开局 {s['unique_openings']}，唯一完整棋谱 {s['unique_games']}，评估用时 {entry['seconds']:.1f} 秒。",'']
        for actor,t in entry.get('search_timing',{}).items():
            lines.append(f"{actor}：{t['decisions']}次决策、实际{t['simulations']}次模拟；分组搜索累计{t['group_search_seconds']:.3f}秒，摊到每个决策{t['group_search_seconds']/max(1,t['decisions']):.4f}秒。")
    if summary.get('mcts'):
        params=summary['mcts']['params']
        lines += ['',f"MCTS配置：{params['simulations']}模拟/步，目标{params['objective']}，深度{params['maxSearchSteps']}，UCT探索系数{params['exploration']}。",
            'MCTS原样复用研究分支实现，每步新建树；仅一个合法动作时沿用原实现直接落子，实际模拟0次。完整模拟设深度=N²，并逐步验证截断叶子数为0。',
            '同模拟次数不等于同计算量/耗时：AlphaZero为批量神经网络引导的PUCT，MCTS为CPU上的UCT及完整启发式随机模拟。分组累计时间含规则调用/通信，摊销时间不是独立单步延迟，亦非同时间预算比较。','']
    lines += ['得分率=(胜+0.5×平)/局数。区间以开局对为抽样单位，避免把交换颜色的两局视作独立样本。bootstrap为近似区间，饱和胜率可能退化；同时提供有界得分的保守区间。两个对照的区间分别计算，未做多重比较校正。',
        '', '## 空棋盘核对（不纳入区间）','']
    for row in summary['empty_board']:
        lines.append(f"- 对 {row['opponent']}，候选执{'黑' if row['candidate_side']==1 else '白'}：得分 {row['candidate_score']}，黑白子数差 {row['difference']}。")
    lines += ['',f"全部 {summary['verified_games']} 局按规则引擎重放一致；模型状态和checkpoint文件摘要均未改变。",
        f"总墙钟时间 {summary['seconds']:.1f} 秒；环境、来源、完整棋谱和逐秒资源记录均保存在本目录。",'',
        '## 下一步解释','',
        '若明显胜过初始模型，说明在本评估协议下训练产生了提升；若只胜随机但不胜初始模型，需要检查搜索与训练效果。胜率不能替代对旧MCTS、不同随机种子和更大样本的验证。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True,help='Completed training run containing checkpoints')
    parser.add_argument('--iteration',type=int,default=20)
    parser.add_argument('--pairs',type=int,default=100)
    parser.add_argument('--simulations',type=int,default=64)
    parser.add_argument('--candidate-tie-break',choices=['index','prior'],default='index')
    parser.add_argument('--opponent-simulations',type=int,help='Search budget for the neural network opponent')
    parser.add_argument('--parallel',type=int,default=32)
    parser.add_argument('--seed',type=int,default=20261203)
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--opponents',nargs='+',choices=['random','initial','mcts','checkpoint'],default=['random','initial'])
    parser.add_argument('--opponent-checkpoint',type=Path,help='Trained opponent for --opponents checkpoint')
    parser.add_argument('--initial-checkpoint',type=Path,help='Original initial.pt for a resumed run')
    parser.add_argument('--mcts-simulations',type=int,default=64)
    parser.add_argument('--mcts-objective',choices=['outcome','stone-difference'],default='outcome')
    parser.add_argument('--mcts-rollout-depth',type=rollout_depth,default='full')
    parser.add_argument('--mcts-exploration',type=float,default=2.)
    parser.add_argument('--mcts-rollout-temperature',type=float,default=1.3)
    parser.add_argument('--mcts-rollout-candidates',type=int,default=12)
    parser.add_argument('--mcts-visit-threshold',type=float,default=.8)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume-output',action='store_true',help='Append only missing games to an existing evaluation')
    args=parser.parse_args()
    if min(args.pairs,args.simulations,args.parallel,args.iteration,args.mcts_simulations)<1:parser.error('counts must be positive')
    if len(set(args.opponents))!=len(args.opponents):parser.error('duplicate opponents')
    if 'checkpoint' in args.opponents or args.opponent_checkpoint:
        if args.opponents!=['checkpoint'] or not args.opponent_checkpoint:
            parser.error('--opponents checkpoint requires --opponent-checkpoint and a single opponent')
    if args.opponent_simulations is not None:
        if args.opponent_simulations<1 or not any(op in args.opponents for op in ['initial','checkpoint']):
            parser.error('--opponent-simulations requires a neural network opponent and positive budget')
    started=time.perf_counter()
    training_config=json.loads((args.run/'config.json').read_text())
    validate(training_config)
    config=dict(training_config,device=args.device,seed=args.seed,root_noise=0.,temperature_moves=0,
                reuse_tree=False,simulations=args.simulations)
    if args.opponent_simulations is not None:
        config['opponent_simulations']=args.opponent_simulations
    if args.candidate_tie_break=='prior':
        config['candidate_tie_break']='prior'
    device,_=configure(config)
    candidate,trained=load_model(args.run/'checkpoints'/f'iteration-{args.iteration:03d}.pt',device)
    initial,untrained=load_model(args.opponent_checkpoint or args.initial_checkpoint or args.run/'checkpoints/initial.pt',device)
    if trained['iteration']!=args.iteration or (not args.opponent_checkpoint and untrained['iteration']!=0):raise ValueError('incorrect checkpoint iteration')
    for key in ('board_size','k','channels','blocks','value_target','seed'):
        if trained['config'][key]!=untrained['config'][key]:raise ValueError('checkpoint configuration mismatch: '+key)
    if args.resume_output:
        if not args.output or not (args.output/'config.json').exists():
            parser.error('--resume-output requires an existing --output directory')
        out=args.output
    else:
        out=output_dir('head-to-head' if args.opponent_checkpoint else 'evaluation',args.output)
    with evaluation_lock(out):
        if (out/'summary.json').exists():
            parser.error('evaluation is already complete')
        evaluate(args,out,config,device,candidate,initial,trained,untrained,started)


def evaluate(args,out,config,device,candidate,initial,trained,untrained,started):
    before=[model_digest(candidate),model_digest(initial)]
    n,k=config['board_size'],config['k']
    print('Output:',out,flush=True)
    meta=dict(candidate=trained,initial=untrained,seed=args.seed,pairs=args.pairs,opponents=args.opponents,
        simulations=args.simulations,parallel=args.parallel,device=device,opening_plies=2,
        root_noise=0,temperature=0,reuse_tree=False,tie_break='minimum row-major action',
        evaluation_sources={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'evaluation').rglob('*')
                            if p.suffix in ('.py','.mjs','.js','.json')})
    if args.opponent_simulations is not None:
        meta['opponent_simulations']=args.opponent_simulations
    if args.candidate_tie_break=='prior':
        meta['candidate_tie_break']='highest prior among maximum visits, then minimum index'
        meta['opponent_tie_break']='minimum index among maximum visits'
    evaluations={'candidate':Evaluator(candidate,device),'initial':Evaluator(initial,device)}
    if args.opponent_checkpoint:
        evaluations['checkpoint']=evaluations.pop('initial')
        meta['opponent_checkpoint']=meta.pop('initial')
    results={};all_records=[];sanity=[]
    backend=(MCTSBackend(simulations=args.mcts_simulations,objective=args.mcts_objective,
        depth=args.mcts_rollout_depth,exploration=args.mcts_exploration,
        rollout_temperature=args.mcts_rollout_temperature,rollout_candidates=args.mcts_rollout_candidates,
        visit_threshold=args.mcts_visit_threshold) if 'mcts' in args.opponents else nullcontext(None))
    with backend as mcts, Rules() as rules:
        if mcts:evaluations['mcts']=mcts
        meta['mcts']=mcts.metadata if mcts else None
        starts=openings(rules,n,k,args.pairs,args.seed)
        if args.resume_output:
            previous=json.loads((out/'config.json').read_text(encoding='utf-8'))
            comparable=lambda d: {k:v for k,v in d.items() if k!='evaluation_sources'}
            if comparable(previous)!=comparable(meta):
                raise ValueError('resume evaluation configuration or checkpoint differs')
            if json.loads((out/'openings.json').read_text(encoding='utf-8'))!=starts:
                raise ValueError('saved openings differ from the evaluation configuration')
            attempt = Path(tempfile.mkdtemp(prefix='resume-',dir=out))
            (attempt/'sources.json').write_text(json.dumps(meta['evaluation_sources'],indent=2),encoding='utf-8')
        else:
            attempt = out
            (out/'config.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
            (out/'openings.json').write_text(json.dumps(starts),encoding='utf-8')
        (attempt/'environment.json').write_text(json.dumps(environment(),indent=2),encoding='utf-8')
        for opponent in args.opponents:
            game_file=out/f'games-{opponent}.jsonl'
            existing, valid_end, tail = saved_games(game_file) if args.resume_output else ([],0,b'')
            keys={(r['pair'],r['candidate_side']) for r in existing}
            if len(keys)!=len(existing) or not all(
                0<=r['pair']<args.pairs and r['candidate_side'] in (1,2)
                and r['opponent']==opponent and r['opening']==starts[r['pair']]['moves'] for r in existing
            ):
                raise ValueError(f'saved game keys or openings differ: {game_file}')
            if existing:
                verify_records(rules,existing,n,k,args.simulations,args.mcts_simulations,args.mcts_rollout_depth,args.opponent_simulations)
            if tail:
                with game_file.open('r+b') as game_log:
                    if valid_end < game_log.seek(0,2):
                        (attempt/f'{game_file.name}.incomplete-tail').write_bytes(tail)
                        game_log.truncate(valid_end)
                    else:
                        game_log.write(b'\n')
            count=[len(existing)];timings={}
            with game_file.open('a' if args.resume_output else 'x',encoding='utf-8') as f:
                def emit(row):
                    f.write(json.dumps(row)+'\n');f.flush();count[0]+=1
                    if count[0]%16==0 or count[0]==2*args.pairs:
                        print(f'{opponent}: {count[0]}/{2*args.pairs} games',flush=True)
                with Monitor(attempt/f'resources-{opponent}.jsonl',device) as monitor:
                    t=time.perf_counter()
                    records=play_match(rules,evaluations,config,starts,opponent,args.seed,args.parallel,emit,timings=timings,skip_keys=keys)
                    records=sorted(existing+records,key=lambda r:(r['pair'],r['candidate_side']))
                    seconds=time.perf_counter()-t
            results[opponent]=dict(seconds=seconds,statistics=stats(records,args.seed),resources=monitor.summary,search_timing=timings,resumed_games=len(existing),
                timing_scope='remaining games this invocation' if args.resume_output else 'all main games')
            all_records.extend(records)
            (out/'partial-results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
            empty=[dict(pair=0,moves=[],state=rules.new(n,k)[0])]
            sanity.extend(play_match(rules,evaluations,config,empty,opponent,args.seed,2,kind='empty_sanity'))
        (out/'empty-board.json').write_text(json.dumps(sanity,indent=2),encoding='utf-8')
        verified=verify_records(rules,all_records+sanity,n,k,args.simulations,args.mcts_simulations,args.mcts_rollout_depth,args.opponent_simulations)
    if before!=[model_digest(candidate),model_digest(initial)]:raise AssertionError('evaluation changed model state')
    for info in (trained,untrained):
        if sha(info['path'])!=info['sha256']:raise AssertionError('checkpoint changed during evaluation')
    summary=dict(board_size=n,k=k,main_games=len(all_records),sanity_games=len(sanity),verified_games=verified,
        matches=results,empty_board=sanity,simulations=args.simulations,
        opponent_simulations=args.opponent_simulations or args.simulations,
        candidate_tie_break=args.candidate_tie_break,mcts=meta['mcts'],
        seconds=time.perf_counter()-started,models_unchanged=True,checkpoints_unchanged=True)
    if args.opponent_checkpoint:
        result=results['checkpoint']['statistics']
        score=result['overall']
        low,high=result['paired_score_bootstrap_95']
        lines=[f"# Round {trained['iteration']} vs round {untrained['iteration']}",
               f"Results from round {trained['iteration']}'s perspective.",
               f"W/D/L: {score['wins']}/{score['draws']}/{score['losses']}. Score: {score['score_rate']:.2%}.",
               f"Paired bootstrap 95% interval: {low:.2%} to {high:.2%}.",
               f"{args.pairs} opening pairs, seed {args.seed}; candidate {args.simulations}, opponent {args.opponent_simulations or args.simulations} simulations per move.",
               f"{verified} games replay-verified, including two separate empty-board checks."]
        (out/'report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    else:
        report(out,summary)
    if args.opponent_simulations is not None:
        with (out/'report.md').open('a',encoding='utf-8') as f:
            f.write(f'\nCandidate search budget: {args.simulations}; neural opponent budget: {args.opponent_simulations}.\n')
    if args.opponent_checkpoint and args.candidate_tie_break=='prior':
        with (out/'report.md').open('a',encoding='utf-8') as f:
            f.write('\nCandidate ties: highest prior, then minimum index. Opponent ties: minimum index.\n')
    if args.resume_output:
        with (out/'report.md').open('a',encoding='utf-8') as f:
            f.write('\nResumed evaluation. Statistics include all saved games. Time and resource measurements cover this invocation only.\n')
    pending_summary=attempt/'summary.json.tmp'
    pending_summary.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    pending_summary.replace(out/'summary.json')
    print(json.dumps({name:r['statistics'] for name,r in results.items()}),flush=True)
    print('Verified all games; models/checkpoints unchanged. Report:',out/'report.md',flush=True)

if __name__=='__main__':main()
