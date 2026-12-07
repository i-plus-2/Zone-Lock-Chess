"""Resume the original AZ80 with twice the replay capacity and evaluate at round 100."""
import json
from pathlib import Path
import subprocess
import sys

import torch

from alphazero.game import ROOT
from alphazero.runtime import sha, source_hashes
from alphazero.train import run
from evaluation.quick import checkpoint


def main():
    initial = checkpoint(80, 9)
    control = checkpoint(100, 9)
    data = torch.load(initial, map_location="cpu", weights_only=False)
    assert data["iteration"] == 80 and len(data["replay"]) == data["config"]["buffer_size"] == 50000
    assert data["source_hashes"] == source_hashes()
    expected = json.loads((control.parents[1] / "config.json").read_text())
    assert dict(data["config"], iterations=100) == expected
    experiment = ROOT / "experiments/alphazero/branches/n9-az80-buffer100k"
    experiment.mkdir(parents=True, exist_ok=False)
    train = experiment / "train"
    train.mkdir()
    data["config"] = dict(data["config"], buffer_size=100000)
    migrated = experiment / "round-080-expanded.pt"
    torch.save(data, migrated)
    del data
    config = dict(expected, buffer_size=100000)
    manifest = dict(parent=str(initial), parent_sha256=sha(initial), control=str(control),
                    control_sha256=sha(control), expanded_sha256=sha(migrated),
                    inherited_positions=50000, training_config=config)
    (experiment / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Starting branch", experiment, flush=True)
    run(config, train, "train", migrated)
    results = {}
    for opponent in (control, initial):
        label = opponent.stem
        output = experiment / ("vs-original-" + label)
        subprocess.run([sys.executable, "-m", "evaluation.az001", "--run", str(train),
                        "--iteration", "100", "--opponents", "checkpoint",
                        "--opponent-checkpoint", str(opponent), "--simulations", "64",
                        "--pairs", "100", "--seed", "20261206", "--output", str(output)],
                       cwd=ROOT, check=True)
        summary = json.loads((output / "summary.json").read_text())
        assert summary["verified_games"] == 202
        results[label] = summary["matches"]["checkpoint"]["statistics"]
    (experiment / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
