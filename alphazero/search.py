"""PUCT with one leaf per active game in each inference batch.

Each node's W is in that node's side-to-move perspective. Selection uses -Q(child).
No pass action: the owning rule engine terminates and autofills instead.
"""
import math
import time
import numpy as np
import torch
from .game import encode, mask, terminal_value
from .model import masked_log_policy

class Node:
    def __init__(self, state, prior=1.0):
        self.state = state
        self.prior = float(prior)
        self.visits = 0
        self.value_sum = 0.0
        self.children = {}
        self.expanded = False

def backup(path, value):
    for node in reversed(path):
        node.visits += 1
        node.value_sum += value
        value = -value

class Evaluator:
    def __init__(self, model, device):
        self.model, self.device = model, device
        self.seconds, self.calls, self.positions = 0.0, 0, 0

    @torch.inference_mode()
    def __call__(self, states):
        start = time.perf_counter()
        self.model.eval()
        x = torch.from_numpy(np.stack([encode(s) for s in states])).to(self.device)
        legal = torch.from_numpy(np.stack([mask(s) for s in states])).to(self.device)
        logits, value = self.model(x)
        policy = masked_log_policy(logits,legal).exp().cpu().numpy()
        values = value.cpu().numpy()
        self.seconds += time.perf_counter()-start
        self.calls += 1
        self.positions += len(states)
        return policy, values

def expand(node, policy):
    node.children = {a:Node(None,policy[a]) for a in node.state['legal']}
    node.expanded = True

def search(roots, rules, evaluate, config, rng, noise=True):
    # Evaluate newly created roots; reused roots keep their neural priors.
    fresh = [r for r in roots if not r.expanded]
    if fresh:
        policies,_ = evaluate([r.state for r in fresh])
        for r,p in zip(fresh,policies): expand(r,p)
    root_priors = []
    for r in roots:
        priors = np.array([c.prior for c in r.children.values()])
        if noise:
            frac = config['root_noise']
            priors = (1-frac)*priors+frac*rng.dirichlet(np.full(len(priors),config['dirichlet_alpha']))
        root_priors.append(dict(zip(r.children,priors)))
    for _ in range(config['simulations']):
        paths, missing, requests = [], [], []
        for root, priors in zip(roots,root_priors):
            path = [root]
            node = root
            while node.expanded:
                scale = config['c_puct']*math.sqrt(max(1,node.visits))
                def score(item):
                    a,c = item
                    q = c.value_sum/c.visits if c.visits else 0.0
                    p = priors[a] if node is root else c.prior
                    return -q+scale*p/(1+c.visits)
                a, child = max(node.children.items(),key=score)
                path.append(child)
                if child.state is None:
                    missing.append(child)
                    requests.append(dict(op='step',state=node.state,action=a))
                    break
                node = child
            paths.append(path)
        for child,state in zip(missing,rules.call(requests)): child.state=state
        live = [p for p in paths if p[-1].state['result']=='ongoing']
        if live:
            policies,values = evaluate([p[-1].state for p in live])
            for path,policy,value in zip(live,policies,values):
                expand(path[-1],policy)
                backup(path,float(value))
        for path in paths:
            if path[-1].state['result']!='ongoing': backup(path,terminal_value(path[-1].state))
    return roots

def play_games(model, device, rules, config, rng, count=None):
    count = config['games_per_iteration'] if count is None else count
    evaluator = Evaluator(model,device)
    started = time.perf_counter()
    rule_start = rules.seconds
    samples, records = [], []
    next_id = 0
    active = []
    def add_game():
        nonlocal next_id
        active.append(dict(id=next_id,root=Node(rules.new(config['board_size'],config['k'])[0]),
            history=[],moves=[]))
        next_id+=1
    for _ in range(min(count,config['parallel_games'])): add_game()
    while active:
        search([g['root'] for g in active],rules,evaluator,config,rng)
        finished=[]
        for g in active:
            root=g['root']; s=root.state
            visits=np.zeros(config['board_size']**2,dtype=np.float64)
            for a,c in root.children.items(): visits[a]=c.visits
            pi=(visits/visits.sum()).astype(np.float32)
            # Search target remains visit distribution; temperature changes move selection only.
            if len(g['moves']) < config['temperature_moves']:
                temp=config['temperature']
                logp=np.full_like(visits,-np.inf)
                logp[visits>0]=np.log(visits[visits>0])/temp
                p=np.exp(logp-np.max(logp));p/=p.sum()
                a=int(rng.choice(len(p),p=p))
            else:
                a=int(rng.choice(np.flatnonzero(visits==visits.max())))
            g['history'].append((encode(s).astype(np.uint8),pi,mask(s),s['side']))
            g['moves'].append(a)
            child=root.children[a]
            if child.state is None: child.state=rules.steps([s],[a])[0]
            g['root']=child if config['reuse_tree'] else Node(child.state)
            if child.state['result']!='ongoing':
                end=child.state
                samples.extend((x,p,m,terminal_value(end,side)) for x,p,m,side in g['history'])
                records.append(dict(game=g['id'],moves=g['moves'],winner=end['winner'],
                    difference=end['difference'],final_state=end))
                finished.append(g)
        for g in finished:
            active.remove(g)
            if next_id<count: add_game()
    elapsed=time.perf_counter()-started
    return samples, records, dict(seconds=elapsed,games=count,positions=len(samples),
        search_simulations=len(samples)*config['simulations'],
        games_per_second=count/elapsed,positions_per_second=len(samples)/elapsed,
        inference_seconds=evaluator.seconds,inference_calls=evaluator.calls,
        inference_positions=evaluator.positions,mean_inference_batch=evaluator.positions/max(1,evaluator.calls),
        rules_ipc_seconds=rules.seconds-rule_start,
        other_seconds=elapsed-evaluator.seconds-(rules.seconds-rule_start))
