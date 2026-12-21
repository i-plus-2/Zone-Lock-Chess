"""PUCT with independent roots batched at each iteration and optional self-play noise."""
from dataclasses import dataclass
from itertools import zip_longest
from math import sqrt
from time import perf_counter

import numpy as np
import torch

from .ending import LEFT, N, RIGHT, neighborhood
from . import endgame as python_solver
from .game import CELLS, State, encode

MARGINS = np.arange(-CELLS, CELLS + 1)


def undominated(state):
    """Retain equal sets. Two different crosses intersect in at most two cells."""
    own, opp = state.own, state.opp
    up, down = opp << N, opp >> N
    left, right = (opp & ~RIGHT) << 1, (opp & ~LEFT) >> 1
    one, two, three = opp, 0, 0
    for targets in (up, down, left, right):
        three |= two & targets
        two |= one & targets
        one |= targets
    # A strict superset must be able to hit every one of these targets.
    # One target: it is also hit by some legal move of degree at least two.
    multi = own & two
    singles = (own & one & ~two) & ~neighborhood(opp & neighborhood(multi))
    # Two targets: another cross can cover both only at an orthogonally
    # adjacent center (both centers are targets) or a diagonal center.
    high = own & three
    covered = ((opp & neighborhood(high & opp))
               | (up & left & (high << (N+1))) | (up & right & (high << (N-1)))
               | (down & left & (high >> (N-1))) | (down & right & (high >> (N+1))))
    return (singles | (multi & ~covered) | high) or own


@torch.inference_mode()
def predict(net, states):
    """CPU NumPy arrays for policy probabilities and current-player score distribution."""
    if not states or any(not s.own for s in states):
        raise ValueError("Expected a nonempty batch of nonterminal states")
    if net.training:
        net.eval()
    x = encode(states, next(net.parameters()).device)
    policy, score = net(x)
    packed = torch.cat((policy.softmax(1), score.softmax(1)), 1).cpu().numpy()
    if not np.isfinite(packed).all():
        raise ValueError("Non-finite network probabilities")
    return packed[:, :CELLS], packed[:, CELLS:]


def _utility(margins, score_weight, draw_value=0.0):
    sign = np.sign(margins)
    if not np.isscalar(draw_value) or draw_value:
        sign = np.where(margins == 0, draw_value, sign)
    if not score_weight:
        return sign
    return (1-score_weight) * sign + score_weight * np.tanh(margins / 3.0)


def values(states, distributions, komi, score_weight=0.0, black_draw=.5):
    """Expected W-D-L utility after subtracting komi from black."""
    offsets = np.array([komi if s.black else -komi for s in states])
    draw = 0.0
    if black_draw != .5:
        draw = (2*black_draw-1) * np.array([1 if s.black else -1 for s in states])[:, None]
    return (distributions * _utility(MARGINS - offsets[:, None], score_weight, draw)).sum(1)


class Node:
    def __init__(self, state, endgame=0, solver=python_solver):
        self.state = state
        self.exact = state.exact_score()
        self.endgame = endgame
        self.solver = solver
        self.prior = None
        self.children = {}
        self.total = 0

    def expand(self, prior, prune=True):
        self._select = None
        self.visits = np.zeros(CELLS, dtype=np.int32)
        self.q = np.zeros(CELLS, dtype=np.float32)
        # A finite illegal logit can underflow to zero, as can a legal prior.
        mask = undominated(self.state) if prune else self.state.own
        self.legal = np.unpackbits(np.frombuffer(mask.to_bytes((CELLS+7)//8, "little"),
                                                 dtype=np.uint8), count=CELLS, bitorder="little").astype(bool)
        self.prior = prior.copy()
        if mask != self.state.own:
            self.prior[~self.legal] = 0
            total = self.prior.sum()
            if total > 0:
                self.prior /= total
            else:
                self.prior[self.legal] = 1 / mask.bit_count()

    def choose(self, cpuct):
        if self.solver is not python_solver:
            if not self.total:
                self._select = self.solver.selector(self.visits, self.q, self.prior, self.legal)
            if self._select:
                a = self._select(self.total, cpuct * sqrt(max(1, self.total)))
                if a >= 0:
                    return a, self.child(a)
        # FPU uses this node's mean return in the side-to-move perspective.
        # Leave unvisited Q entries untouched for backup and reporting.
        if self.total:
            mean = (self.q @ self.visits) / self.total
            q = np.where(self.visits == 0, np.float32(mean), self.q)
        else:
            q = self.q
        scores = q + cpuct * sqrt(max(1, self.total)) * self.prior / (1 + self.visits)
        scores[~self.legal] = -np.inf
        leaders = np.flatnonzero(scores == scores.max())
        if len(leaders) == 1:
            a = int(leaders[0])
        else:
            rng = np.random.default_rng([self.state.own, self.state.opp, self.total])
            a = int(rng.choice(leaders))
        return a, self.child(a)

    def child(self, a):
        if a not in self.children:
            child = Node(self.state.play(a), self.endgame, self.solver)
            if self.endgame and child.exact is None:
                child.exact = self.solver.exact_leaf(child.state, self.endgame)
            self.children[a] = child
        return self.children[a]

    def best_action(self):
        # A single visit per action is common when all explored moves score below zero.
        # Never use row-major ordering as a preference among visit leaders.
        ids = np.flatnonzero(self.visits == self.visits.max())
        for metric in (self.prior, self.q):
            if len(ids) == 1:
                return int(ids[0])
            ids = ids[metric[ids] == metric[ids].max()]
        if len(ids) == 1:
            return int(ids[0])
        return int(np.random.default_rng([self.state.own, self.state.opp]).choice(ids))


@dataclass
class Result:
    action: int
    visits: np.ndarray
    value: float
    exact: bool = False
    optimal: tuple[int, ...] = ()
    target: np.ndarray | None = None


def policy_target(root, clean, winner, cpuct):
    """Discount visits induced by noise, keeping leaders and high-value discoveries."""
    visits = root.visits.astype(np.float64)
    clean = clean.astype(np.float64)
    cutoff = root.q[winner] + cpuct*sqrt(root.total)*clean[winner]/(1+visits[winner])
    trim = ((clean < root.prior) & (root.q < cutoff) & (visits < visits[winner]))
    # Preserve P/(1+N) at fixed Q. The noisy denominator is positive on trim.
    visits[trim] = np.maximum(0, (visits[trim]+1)*clean[trim]/root.prior[trim]-1)
    return visits.astype(np.float32)


def _halving(root, simulations, width, winners):
    """Deterministic sequential halving. Each batch visits disjoint root edges."""
    rng = np.random.default_rng([root.state.own, root.state.opp])
    legal = rng.permutation(np.flatnonzero(root.legal))
    logp = np.log(np.maximum(root.prior, 1e-30))
    ids = legal[np.argsort(-logp[legal], kind="stable")[:min(simulations, width)]]
    remaining = simulations
    while remaining:
        n = len(ids)
        stages = max(1, (n-1).bit_length())
        repeats = max(1, remaining // (n * stages))
        if n <= 2:
            repeats = (remaining + n - 1) // n
        for _ in range(repeats):
            active = ids[:remaining]
            yield [(root, int(i)) for i in active]
            remaining -= len(active)
        # Rank surviving moves by a prior bonus and their updated mean return.
        scale = .25 * (50 + root.visits[ids].max())
        rank = logp[ids] + scale * root.q[ids]
        ids = ids[np.argsort(-rank, kind="stable")[:(n+1)//2]]
    winners[root] = int(ids[0])


def search(net, states: list[State], simulations=64, komi=0.0, cpuct=1.5, *,
           noise_rngs=None, seconds=None, prune=True, endgame=0, score_weight=0.0,
           native=False, root_width=0, black_draw=.5, proof=0, denoise=False, stop_at=None):
    """One fresh PUCT tree per position. Results have root-player perspective."""
    if (simulations < 1 or cpuct <= 0 or not np.isfinite([komi, cpuct]).all()
            or not isinstance(endgame, int) or endgame < 0
            or not 0 <= score_weight <= 1 or not 0 <= black_draw <= 1
            or (seconds is not None and (not np.isfinite(seconds) or seconds <= 0))):
        raise ValueError("Invalid PUCT parameters")
    if not states or any(not s.own for s in states):
        raise ValueError("Expected a nonempty batch of nonterminal states")
    if noise_rngs is not None and len(noise_rngs) != len(states):
        raise ValueError("One noise generator per root required")
    if not isinstance(root_width, int) or root_width < 0 or (
            root_width and (seconds is not None or noise_rngs is not None)):
        raise ValueError("Root halving requires a fixed simulation budget and no noise")
    if not isinstance(proof, int) or proof < 0 or (proof and (
            not native or komi != 1 or score_weight or black_draw != .5 or noise_rngs is not None)):
        raise ValueError("Root proof needs native WDL search at black -1 without self-play noise")
    if stop_at is not None and (seconds is not None or noise_rngs is not None
                                or len(states) != 1 or not np.isfinite(stop_at)):
        raise ValueError("A move deadline requires one inference root")
    deadline = stop_at if seconds is None else perf_counter()+seconds
    if native:
        from . import native as solver
    else:
        solver = python_solver
    answers = [None] * len(states)
    roots, pending = [], []
    for i, s in enumerate(states):
        root = Node(s, endgame, solver)
        if root.exact is not None:
            # Return a legal playback move with zero visits. No simulation was made.
            action, optimal = next(s.tail()), ()
        else:
            solution = solver.solve(s, endgame) if endgame else None
            if solution is None:
                # A WDL witness is enough to play, but must not be used as
                # the complete set of optimal actions in a training label.
                outcome = solver.prove(s, proof) if proof else None
                if outcome is not None:
                    value, action = outcome
                    answers[i] = Result(action, np.zeros(CELLS, dtype=np.int32), float(value), True)
                    continue
                pending.append(i)
                roots.append(root)
                continue
            root.exact, optimal = solution.raw_black, solution.actions
            rng = noise_rngs[i] if noise_rngs is not None else np.random.default_rng([s.own, s.opp])
            action = int(rng.choice(optimal))
        value = _utility(root.exact - komi, score_weight, 2*black_draw-1) * (1 if s.black else -1)
        answers[i] = Result(action, np.zeros(CELLS, dtype=np.int32), float(value), True, optimal)
    if not roots:
        return answers
    if stop_at is not None and perf_counter() >= stop_at:
        raise TimeoutError("Move deadline reached during endgame search")
    priors, _ = predict(net, [r.state for r in roots])
    clean = {}
    for i, root, prior in zip(pending, roots, priors):
        root.expand(prior, prune)
        if noise_rngs is not None:
            rng = noise_rngs[i]
            p = root.prior
            if denoise:
                clean[i] = p.copy()
            idx = np.flatnonzero(root.legal)
            noise = rng.dirichlet(np.full(len(idx), 10.0 / len(idx)))
            p[idx] = 0.75 * p[idx] + 0.25 * noise
    winners = {}
    if root_width:
        rounds = zip_longest(*(_halving(r, simulations, root_width, winners) for r in roots),
                             fillvalue=())
        batches = ([edge for group in groups for edge in group] for groups in rounds)
    else:
        edges = [(r, None) for r in roots]
        batches = (edges for _ in range(simulations))
    for batch in batches:
        paths, live = [], []
        v = np.empty(len(batch))
        for i, (node, forced) in enumerate(batch):
            path = []
            if forced is not None:
                path.append((node, forced))
                node = node.child(forced)
            while node.prior is not None:
                a, child = node.choose(cpuct)
                path.append((node, a))
                node = child
            paths.append(path)
            if node.exact is None:
                live.append((i, node))
            else:
                s = node.state
                v[i] = _utility(node.exact - komi, score_weight, 2*black_draw-1) * (1 if s.black else -1)
        if live:
            leaves = [node.state for _, node in live]
            policy, margins = predict(net, leaves)
            estimates = values(leaves, margins, komi, score_weight, black_draw)
            for (i, node), p, value in zip(live, policy, estimates):
                node.expand(p, prune)
                v[i] = value
        for path, value in zip(paths, v):
            for node, a in reversed(path):
                value = -value
                node.total += 1
                node.visits[a] += 1
                node.q[a] += (value - node.q[a]) / node.visits[a]
        if deadline is not None and perf_counter() >= deadline:
            break
    for i, r in zip(pending, roots):
        # A timed UI request can stop before the final halving stage.
        action = winners[r] if r in winners else r.best_action()
        target = policy_target(r, clean[i], action, cpuct) if i in clean else None
        answers[i] = Result(action, r.visits, float(r.q @ r.visits / r.total), target=target)
    return answers
