"""Batched transport to the unmodified, seeded JS research MCTS (CPU)."""
import json
import math
import subprocess
from alphazero.game import ROOT, NO_WINDOW, Rules
from alphazero.runtime import sha

def rollout_depth(value):
    if value=='full':return value
    try:n=int(value)
    except (TypeError,ValueError):raise ValueError('rollout depth must be full or a positive integer')
    if n<1:raise ValueError('rollout depth must be positive')
    return n

class MCTSBackend(Rules):
    # Inherit only JSON RPC/cleanup, never alter the checkpointed Rules class.
    def __init__(self,simulations=64,objective='outcome',depth='full',exploration=2.,
                 rollout_temperature=1.3,rollout_candidates=12,visit_threshold=.8):
        if type(simulations) is not int or simulations<1:raise ValueError('simulations must be positive')
        if objective not in ('outcome','stone-difference'):raise ValueError('unknown MCTS objective')
        if not math.isfinite(exploration) or exploration<0:raise ValueError('invalid exploration')
        if not math.isfinite(rollout_temperature) or rollout_temperature<=0:raise ValueError('invalid rollout temperature')
        if type(rollout_candidates) is not int or rollout_candidates<1:raise ValueError('invalid candidate limit')
        if not 0<visit_threshold<=1:raise ValueError('visit threshold must be in (0,1]')
        self.params=dict(simulations=simulations,objective=objective,maxSearchSteps=rollout_depth(depth),
            exploration=exploration,rolloutTemperature=rollout_temperature,
            rolloutCandidateLimit=rollout_candidates,visitFractionThreshold=visit_threshold,
            valueDeadzoneRatio=.01,timeLimit=2.)
        provenance=json.loads((ROOT/'evaluation/vendor/provenance.json').read_text())
        if sha(ROOT/'evaluation/vendor/ai-engine.js')!=provenance['sha256']:
            raise ValueError('vendored MCTS differs from recorded source')
        self.metadata=dict(params=self.params,provenance=provenance,reuse_tree=False,
            time_limit_used=False,forced_single_move_simulations=0,
            rules_sha256=sha(ROOT/'alphazero/vendor/chess-engine.mjs'))
        self.process=subprocess.Popen(['node',str(ROOT/'evaluation/mcts_bridge.mjs')],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=None,text=True,
            encoding='utf-8',bufsize=1,creationflags=NO_WINDOW)
        self.seconds=0.;self.calls=0

    def choose(self,states,seeds):
        return self.call([dict(state=s,seed=int(seed),params=self.params)
                          for s,seed in zip(states,seeds,strict=True)])
