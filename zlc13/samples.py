"""Training labels and losses for the two score representations."""
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from .game import CELLS, N


def block_targets(x, score):
    """Exact future net blocks at every ply of a complete, untrimmed replay."""
    counts = x.sum((2, 3), dtype=np.int64)
    d = counts[:, 0] - counts[:, 1]
    # The mover plays once more precisely when an odd number of plies remain.
    # This resolves the two different pre-settlement balances behind raw 0.
    extra = (len(x) - np.arange(len(x))) % 2
    z = score + extra
    if not np.array_equal(z - (z > 0), score):
        raise ValueError("Terminal scores do not match the full replay length")
    return z-d


def dataset(paths, *, net_blocks=False):
    shards = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            x, pi, score = (data[k] for k in ("x", "policy", "score"))
            if net_blocks:
                if "actions" not in data or len(data["actions"]) != len(x):
                    raise ValueError(f"Expected the full replay including its tail in {path}")
                score = block_targets(x, score)
            if "search_plies" in data:
                end = int(data["search_plies"])
                if not 0 < end <= len(x):
                    raise ValueError(f"Invalid search_plies in {path}")
                x, pi, score = x[:end], pi[:end], score[:end]
        b = len(x)
        if (not b or x.shape != (b, 2, N, N) or pi.shape != (b, CELLS) or score.shape != (b,)
                or not np.isin(x, [0, 1]).all() or not np.isfinite(pi).all() or (pi < 0).any()
                or not np.allclose(pi.sum(1), 1, atol=1e-5) or (pi[x[:,0].reshape(b,-1) == 0] != 0).any()
                or not np.isin(score, np.arange(-CELLS, CELLS+1)).all()):
            raise ValueError(f"Invalid zlc13 samples in {path}")
        shards.append(TensorDataset(torch.tensor(x, dtype=torch.float32),
                                    torch.tensor(pi, dtype=torch.float32),
                                    torch.tensor(score, dtype=torch.long)))
    return torch.utils.data.ConcatDataset(shards)


def train_step(net, optimizer, x, policy, score, *, net_blocks=False):
    """One full update. All tensors must already be on the model device."""
    net.train()
    optimizer.zero_grad(set_to_none=True)
    logits, margins = net(x, net_blocks=True) if net_blocks else net(x)
    loss = F.cross_entropy(logits, policy) + F.cross_entropy(margins, score + CELLS)
    loss.backward()
    optimizer.step()
    return loss.detach()
