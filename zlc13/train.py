"""Rebuild the 13x13 release from random initialization, with round checkpoints."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .game import N, State, replay
from .inference import Captured
from .model import Net, load, save
from .samples import dataset, train_step
from .search import search


@dataclass(frozen=True)
class Stage:
    first: int
    seed: int
    simulations: int
    lr: float
    endgame: int


STAGES = (
    Stage(1, 131214, 64, .0008, 0),
    Stage(21, 131214, 64, .0004, 32),
    Stage(29, 391417, 96, .0003, 40),
    Stage(41, 701422, 96, .0003, 40),
    Stage(53, 978451, 96, .00025, 40),
    Stage(61, 275829, 128, .0002, 44),
    Stage(73, 522793, 128, .00018, 60),
)


def stage(rnd):
    if not 1 <= rnd <= 84:
        raise ValueError("Expected a round in 1..84")
    return next(s for s in reversed(STAGES) if s.first <= rnd)


def selfplay(net, folder, rnd, *, smoke=False):
    """Play one batch of independent games with the previous round's frozen net."""
    cfg = stage(rnd)
    count = 2 if smoke else 100
    player = net.eval()
    if rnd >= 29 and next(net.parameters()).is_cuda:
        player = Captured(player, (count,))
    games = [(i, State(), [], [], np.random.default_rng(cfg.seed + 10000*rnd + i))
             for i in range(count)]
    ply = 0
    while games:
        explore = rnd < 29 or ply < 30
        results = search(player, [g[1] for g in games], 2 if smoke else cfg.simulations,
                         komi=1, cpuct=1.5, endgame=cfg.endgame, native=rnd >= 29,
                         noise_rngs=[g[4] for g in games] if explore else None)
        live = []
        for (i, state, moves, visits, rng), result in zip(games, results, strict=True):
            v = result.visits
            action = result.action
            if result.optimal:
                # Uniform over undominated optimal actions, without policy noise.
                v = np.zeros_like(v)
                v[list(result.optimal)] = 1
            elif explore and ply < 50:
                weights = v.astype(float) ** (1 if ply < 24 else 3)
                action = int(rng.choice(len(v), p=weights/weights.sum()))
            state = state.play(action)
            moves.append(action)
            visits.append(v)
            if state.exact_score() is None:
                live.append((i, state, moves, visits, rng))
            else:
                # Keep the full suffix for parity in block_targets, exclude it from training.
                moves.extend(state.tail())
                np.savez_compressed(folder / f"game{i:03}.npz", **replay(moves, visits),
                                    actions=moves, search_plies=len(visits))
        games = live
        ply += 1


def sources(root, rnd, *, warmup=False, smoke=False):
    def games(r):
        return [root / f"r{r}" / f"game{i:03}.npz" for i in range(2 if smoke else 100)]

    if warmup:
        return [p for r in range(16, 21) for p in games(r)]
    files = games(rnd)
    if rnd >= 6:
        rng = random.Random(stage(rnd).seed + rnd)
        history = (50, 25) if rnd < 29 else (50, 25, 15, 10)
        for age, count in enumerate(history, 1):
            files.extend(rng.sample(games(rnd-age), count))
    return files


def fit(net, optimizer, files, rnd):
    seed = stage(rnd).seed + rnd
    rng = random.Random(seed)
    device = next(net.parameters()).device
    blocks = rnd >= 53
    samples = dataset(files, net_blocks=blocks)
    loader = DataLoader(samples, batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    total = 0.
    for _ in range(3):
        for x, pi, score in loader:
            rotation, flip = rng.randrange(4), rng.randrange(2)

            def transform(t):
                y = torch.rot90(t, rotation, (-2, -1))
                return y.flip(-1) if flip else y

            policy = transform(pi.reshape(-1, N, N)).flatten(1)
            loss = train_step(net, optimizer, transform(x).to(device), policy.to(device),
                              score.to(device), net_blocks=blocks).item()
            if not np.isfinite(loss):
                raise ValueError("Non-finite loss")
            total += loss * len(x)
    return dict(round=rnd, positions=3*len(samples), steps=3*len(loader),
                mean_loss=total/(3*len(samples)))


def average(root):
    """Average all floating tensors on CPU, retain integer buffers from round 84."""
    nets = [load(root / f"r{r}" / "net.pt") for r in range(77, 85)]
    if any(net.variant != "swing" for net in nets):
        raise ValueError("Expected eight Swing checkpoints")
    states = [net.state_dict() for net in nets]
    weights = {k: torch.stack([s[k] for s in states]).mean(0) if t.is_floating_point() else t
               for k, t in states[-1].items()}
    nets[-1].load_state_dict(weights)
    return nets[-1]


def restore(net, optimizer, path, rnd):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["version"] != 1 or state["metrics"]["round"] != rnd:
        raise ValueError(f"Unexpected checkpoint in {path}")
    net.load_state_dict(state["weights"])
    optimizer.load_state_dict(state["optimizer"])


def train(root, until, device, *, smoke=False):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(STAGES[0].seed)
    net = Net("fusion").to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=STAGES[0].lr)
    root.mkdir(parents=True, exist_ok=True)
    config = root / "config.json"
    settings = dict(stages=[vars(s) for s in STAGES], smoke=smoke)
    if config.exists():
        if json.loads(config.read_text(encoding="utf8")) != settings:
            raise ValueError("Different run in output directory")
    elif any(root.iterdir()):
        raise ValueError("Expected an empty output directory")
    else:
        config.write_text(json.dumps(settings, indent=2), encoding="utf8")

    def run(rnd, warmup=False):
        folder = root / ("warmup" if warmup else f"r{rnd}")
        folder.mkdir(exist_ok=True)
        checkpoint = folder / "net.pt"
        if checkpoint.exists():
            restore(net, optimizer, checkpoint, rnd)
            return
        if not warmup:
            selfplay(net, folder, rnd, smoke=smoke)
        files = sources(root, rnd, warmup=warmup, smoke=smoke)
        metrics = fit(net, optimizer, files, rnd)
        (folder / "train.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(dict(version=1, variant=net.variant, weights=net.state_dict(),
                        optimizer=optimizer.state_dict(), metrics=metrics), tmp)
        tmp.replace(checkpoint)
        print(folder.name, metrics, flush=True)

    for rnd in range(1, until+1):
        if rnd == 21:
            # The architectures share parameters. Preserve the AdamW state across the switch.
            net = Net("swing").to(device)
            optimizer = torch.optim.AdamW(net.parameters())
            restore(net, optimizer, root / "r20/net.pt", 20)
        for group in optimizer.param_groups:
            group["lr"] = stage(rnd).lr
        if rnd == 21:
            run(20, warmup=True)
        run(rnd)
    if until == 84:
        save(average(root), root / "avg8.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", type=int, default=84)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="two games, two simulations, one round")
    args = parser.parse_args()
    if not 1 <= args.until <= 84:
        parser.error("--until must be in 1..84")
    default = Path("experiments/swing") / ("smoke" if args.smoke else "train")
    train(args.output or default, 1 if args.smoke else args.until, args.device, smoke=args.smoke)
