"""Exact play on the remaining bipartite interaction graph.

Every move earns the number of opposing legal cells it blocks. Isolated
vertices affect the starting balance, but never the future blocking game.
Each component is a sorted tuple of nonempty adjacency rows, one per move.
Duplicate rows still count as distinct targets for the other player.
"""
from dataclasses import dataclass
from functools import lru_cache

from .ending import neighborhood
from .game import CROSS, State


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def _columns(rows):
    columns = {}
    for i, hits in enumerate(rows):
        for bit in _bits(hits):
            columns[bit] = columns.get(bit, 0) | (1 << i)
    return columns


@lru_cache(32768)
def _reverse(rows):
    return tuple(sorted(_columns(rows).values()))


def _split(rows):
    """Connected components in compact coordinates. No isolated vertices."""
    pending = list(rows)
    while pending:
        hits = pending.pop()
        group = [hits]
        while True:
            rest = []
            before = hits
            for row in pending:
                if hits & row:
                    group.append(row)
                    hits |= row
                else:
                    rest.append(row)
            pending = rest
            if hits == before or not rest:
                break
        # Renumber columns locally to reuse subgames across board geometries.
        yield _reverse(_reverse(tuple(sorted(group))))


def _maximal(masks):
    keep = []
    for hits in sorted(set(masks), key=int.bit_count, reverse=True):
        if not any((hits & larger) == hits for larger in keep):
            yield hits
            keep.append(hits)


@lru_cache(32768)
def _options(rows):
    columns = _columns(rows)
    return tuple((hits.bit_count(), tuple(_split(row for bit, row in columns.items()
                                                if not bit & hits)))
                 for hits in _maximal(rows))


@lru_cache(32768)
def _switch(rows):
    """Both sides can take all opposing vertices at once. Return its total stake."""
    other = _reverse(rows)
    if rows[-1].bit_count() == len(other) and other[-1].bit_count() == len(rows):
        return len(rows) + len(other)
    return 0


@lru_cache(131072)
def _swing(parts):
    """Optimal future blocks minus blocks conceded, from the mover's view."""
    if not parts:
        return 0
    stakes = tuple(map(_switch, parts))
    largest = max(stakes)
    if largest and min(stakes):
        # Exchanging an earlier small stake with a later larger one cannot hurt.
        order = sorted(range(len(parts)), key=stakes.__getitem__, reverse=True)
        return sum((stakes[i] if j % 2 == 0 else 0) - len(parts[i])
                   for j, i in enumerate(order))
    if largest:
        # Reply in the other equal-stake component. The pair's fixed score
        # can be nonzero when the two sides have different vertex counts.
        unmatched, paired = {}, set()
        offset = 0
        for i, size in enumerate(stakes):
            if size in unmatched:
                j = unmatched.pop(size)
                offset += size - len(parts[i]) - len(parts[j])
                paired.update((i, j))
            elif size:
                unmatched[size] = i
        if paired:
            return offset + _swing(tuple(p for i, p in enumerate(parts) if i not in paired))
    other = tuple(map(_reverse, parts))
    best = -sum(map(len, parts))
    first_max = stakes.index(largest)
    for i, rows in enumerate(parts):
        if i and rows == parts[i-1]:
            continue
        if stakes[i] and i != first_max:
            continue  # All other one-move components are interchangeable or worse.
        rest = other[:i] + other[i+1:]
        for earned, child in _options(rows):
            # The players share the turn order across disconnected components.
            best = max(best, earned - _swing(tuple(sorted(rest + child))))
    return best


@dataclass(frozen=True, slots=True)
class Solution:
    raw_black: int
    swing: int
    actions: tuple[int, ...]


def _active(state, limit):
    if (state.own & state.opp).bit_count() * 2 > limit:
        return None
    a = state.own & neighborhood(state.opp)
    if not a or a.bit_count() > limit:
        return None
    b = state.opp & neighborhood(a)
    if a.bit_count() + b.bit_count() <= limit:
        return a, b


def _margin(state, swing):
    d = state.own.bit_count() - state.opp.bit_count() + swing
    margin = d - int(d > 0)
    return margin if state.black else -margin


def exact_leaf(state: State, limit):
    """Score-only path for PUCT. Avoid enumerating the set of best actions."""
    active = _active(state, limit)
    if active is None:
        return None
    a, b = active
    parts = _split(CROSS[bit.bit_length()-1] & b for bit in _bits(a))
    return _margin(state, _swing(tuple(sorted(parts))))


def solve(state: State, limit=26):
    """Solve a contested state with at most limit active vertices, else return None.

    Return all maximizing actions among inclusion-maximal blocking sets.
    Use State.exact_score and State.tail for positions without interactions.
    """
    active = _active(state, limit)
    if active is None:
        return None
    a, b = active
    moves = {}
    for bit in _bits(a):
        i = bit.bit_length()-1
        moves.setdefault(CROSS[i] & b, []).append(i)
    # For each maximal blocking set, every move with that set leaves the same
    # residual graph. The played vertex has no surviving neighbor.
    columns = {bit: CROSS[bit.bit_length()-1] & a for bit in _bits(b)}
    scores = {}
    for hits in _maximal(moves):
        child = _split(row for bit, row in columns.items() if not bit & hits)
        scores[hits] = hits.bit_count() - _swing(tuple(sorted(child)))
    value = max(scores.values())
    actions = tuple(sorted(i for hits, v in scores.items() if v == value for i in moves[hits]))
    return Solution(_margin(state, value), value, actions)
