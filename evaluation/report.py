"""Recalculate paired scores from archived moves or a complete regression run."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from .regression import ROOT, openings

ARCHIVE = ROOT / "evaluation/records"


def read_run(path):
    config = json.loads((path / "config.json").read_text(encoding="utf8"))
    records, expected, decisions = [], [], []
    for i, start in enumerate(config["openings"]):
        pair = json.loads((path / f"{i}.json").read_text(encoding="utf8"))
        games = sorted(pair["games"], key=lambda g: g["side"])
        if (pair["pair"] != i or pair["prefix"] != start
                or [g["side"] for g in games] != [1, 2]):
            raise ValueError(f"Invalid pair {i}")
        item = dict(start=start)
        for key, game in zip(("black", "white"), games):
            item[key] = [d[0] for d in game["decisions"]]
            decisions.extend(d for j, d in enumerate(game["decisions"], len(start))
                             if j % 2 + 1 == game["side"])
        records.append(item)
        expected.append([g["winner"] for g in games])
    standard = config["model"]["search"]["standard"]
    budgets = {standard["simulations"], standard.get("extendTo")}
    solved = sum(d[3] == "exact" for d in decisions)
    partial = sum(d[3] != "exact" and d[1] not in budgets for d in decisions)
    print(f"  New: {len(decisions)} decisions, {solved} exact, {partial} off-budget counts")
    return records, expected, config["seed"]


def check(path, save=None):
    suite, n = path.stem.split("-")
    size = int(n)
    if path.is_dir():
        records, expected, seed = read_run(path)
        count = len(records)
    else:
        records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        # Legacy archives used the original 200-pair book without metadata.
        book = records[0].get("book") if records else None
        seed, count = (book["seed"], book["pairs"]) if book is not None else (20261220, 200)
        expected = None
    starts = [r["start"] for r in records]
    distinct = len({tuple(s) for s in starts})
    if size not in (7, 9, 11) or suite != "random" or not starts:
        raise ValueError(f"Unknown or empty suite {path}")
    if len(starts) != count or starts != openings(size, count, seed):
        raise ValueError(f"Opening sequence mismatch in {path}")

    data = subprocess.check_output(["node", "evaluation/replay.mjs", n], cwd=ROOT,
                                   input=json.dumps(records).encode("utf8"))
    winners = json.loads(data)
    if expected is not None and winners != expected:
        raise ValueError("Stored results disagree with website rules")
    winners = np.array(winners)
    scores = np.where(winners == 0, .5, winners == [1, 2])
    w, d, l = [int((scores == s).sum()) for s in (1, .5, 0)]
    black, white = scores.mean(axis=0)
    print(f"{path.stem}: {len(records)} pairs ({distinct} distinct), W/D/L {w}/{d}/{l}, "
          f"{scores.mean():.3%}, black {black:.2%}, white {white:.2%}", end="")
    # Resample whole openings, keeping both colors together.
    rng = np.random.default_rng(20261220)
    means = rng.choice(scores.mean(axis=1), size=(10000, len(records))).mean(axis=1)
    low, high = np.quantile(means, [.025, .975])
    print(f", 95% CI [{low:.3%}, {high:.3%}]")
    if save and path.is_dir():
        save.mkdir(parents=True, exist_ok=True)
        records[0]["book"] = dict(seed=seed, pairs=count)
        text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
        (save / (path.name + ".jsonl")).write_text(text, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="run directories or archived JSONL files")
    parser.add_argument("--save", type=Path, help="save compact games from completed runs here")
    args = parser.parse_args()
    paths = args.paths or [ARCHIVE / f"random-{n}.jsonl" for n in (7, 9, 11)]
    for path in paths:
        check(path, args.save)
