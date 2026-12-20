"""Paired regression for the original web models. No training environment required."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = "29cd4201e2954b21ac6b32ad8b120746bccf2729"


def openings(size, pairs, seed):
    # Same two independent, sequential-uniform draws as evaluation.az001.
    cells = list(range(size ** 2))

    def replies(a):
        row, col = divmod(a, size)
        return [i for i in cells if abs(i // size - row) + abs(i % size - col) > 1]

    rng = np.random.default_rng(np.random.SeedSequence([seed, 100]))
    first = [int(rng.choice(cells)) for _ in range(pairs)]
    return [[a, int(rng.choice(replies(a)))] for a in first]


def run(args):
    size = args.size
    directory = args.output.resolve() / f"random-{size}"
    directory.mkdir(exist_ok=True, parents=True)
    book = openings(size, args.pairs, args.seed)
    manifest = "az_web/models/manifest.json"

    def original(name):
        return subprocess.check_output(["git", "show", f"{BASE}:{name}"], cwd=ROOT)

    model = json.loads((ROOT / manifest).read_text(encoding="utf8"))["models"][str(size)]
    if model != json.loads(original(manifest))["models"][str(size)]:
        raise ValueError("The baseline and current model settings differ")
    config = dict(size=size, suite="random", seed=args.seed, base=BASE, model=model, openings=book)
    path = directory / "config.json"
    if path.exists() and json.loads(path.read_text(encoding="utf8")) != config:
        raise ValueError("Different experiment in output directory")
    path.write_text(json.dumps(config, indent=2), encoding="utf8")
    (directory / "previous.mjs").write_bytes(original("az_web/search.mjs"))
    for name in ("search.mjs", "endgame.mjs", "inference.mjs"):
        source = (ROOT / "az_web" / name).read_bytes()
        saved = directory / name
        if saved.exists() and saved.read_bytes() != source:
            raise ValueError("Search code changed; use another output directory")
        saved.write_bytes(source)

    start = time.monotonic()
    count = min(args.workers, len(book))

    def worker(shard):
        subprocess.run(["node", "evaluation/regression.mjs", str(directory), str(shard), str(count)],
                       cwd=ROOT, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    print(f"{size}x{size}: {len(book)} pairs, {count} workers", flush=True)
    with ThreadPoolExecutor(count) as pool:
        list(pool.map(worker, range(count)))
    print(f"{size}x{size}: finished in {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int, choices=[7, 9, 11])
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/regression")
    args = parser.parse_args()
    if min(args.workers, args.pairs) < 1:
        parser.error("workers and pairs must be positive")
    run(args)
