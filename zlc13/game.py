"""Two legal masks are sufficient for all future moves. Bit 0 is top left."""
from dataclasses import dataclass

import numpy as np

from .ending import N, independent_score

CELLS = N * N
FULL = (1 << CELLS) - 1
BYTES = (CELLS + 7) // 8
CROSS = tuple(
    sum(1 << (r*N+c) for r, c in ((i,j), (i-1,j), (i+1,j), (i,j-1), (i,j+1))
        if 0 <= r < N and 0 <= c < N)
    for i in range(N) for j in range(N)
)


@dataclass(frozen=True, slots=True)
class State:
    own: int = FULL
    opp: int = FULL
    black: bool = True

    def play(self, action: int) -> "State":
        a = int(action)
        if a != action or not 0 <= a < CELLS or not (self.own >> a) & 1:
            raise ValueError(f"Illegal move {action}")
        return State(self.opp & ~CROSS[a], self.own ^ (1 << a), not self.black)

    def final_black_score(self) -> int:
        # Check only the side to move. The opponent may have to play one last stone.
        if self.own:
            raise ValueError("Game still in progress")
        return (-1 if self.black else 1) * self.opp.bit_count()

    def exact_score(self):
        return independent_score(self.own, self.opp, self.black)

    def tail(self):
        """Deterministic legal completion for playback only, after exact settlement."""
        if self.exact_score() is None:
            raise ValueError("The players can still block each other")
        state = self
        while state.own:
            action = (state.own & -state.own).bit_length() - 1
            yield action
            state = state.play(action)


def encode(states, device="cpu"):
    """Return float32 [B,2,13,13] with current player first."""
    import torch
    data = b"".join(m.to_bytes(BYTES, "little") for s in states for m in (s.own, s.opp))
    packed = np.frombuffer(data, dtype=np.uint8).reshape(-1, 2, BYTES)
    x = np.unpackbits(packed, axis=-1, count=CELLS, bitorder="little")
    return torch.from_numpy(x.reshape(-1, 2, N, N).astype(np.float32)).to(device)


def replay(actions, visits=None):
    """Visit rows may be omitted or zero only for an exactly settled suffix."""
    state = State()
    positions, moves = [], []
    for action in actions:
        positions.append(state)
        state = state.play(action)
        moves.append(int(action))
    margin = state.final_black_score()
    x = encode(positions).numpy()
    score = np.array([margin if s.black else -margin for s in positions], dtype=np.int64)
    if visits is None:
        policy = np.eye(CELLS, dtype=np.float32)[moves]
    else:
        policy = np.asarray(visits, dtype=np.float32)
        if (policy.ndim != 2 or policy.shape[1] != CELLS or len(policy) > len(moves)
                or not np.isfinite(policy).all() or (policy < 0).any()):
            raise ValueError("Invalid visit counts")
        if len(policy) < len(moves):
            policy = np.pad(policy, ((0, len(moves)-len(policy)), (0, 0)))
        zero = np.flatnonzero(policy.sum(1) == 0)
        if len(zero):
            if positions[zero[0]].exact_score() is None:
                raise ValueError("Missing visits at a contested position")
            # Uniform bookkeeping target, not a search result. Exclude from training.
            policy = policy.copy()
            policy[zero] = x[zero, 0].reshape(len(zero), CELLS)
        if ((policy.sum(1) <= 0).any()
                or (policy * (1 - x[:, 0].reshape(-1, CELLS))).any()):
            raise ValueError("Invalid or illegal visit counts")
        policy = policy / policy.sum(1, keepdims=True)
    return dict(x=x, policy=policy, score=score)
