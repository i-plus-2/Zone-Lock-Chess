"""11x11 pilot, verified first round, then resume through round 20."""
import json
import math
import numpy as np
import torch

from alphazero.game import Rules
from alphazero.runtime import Monitor, configure, environment
from alphazero.search import Evaluator, play_games
from alphazero.train import (load_config, make_model, make_optimizer, output_dir,
                             restore, run, update)


def verify_games(games, rules):
    states = rules.new(11, 2, len(games))
    for turn in range(max(len(g["moves"]) for g in games)):
        ids = [i for i, g in enumerate(games) if turn < len(g["moves"])]
        following = rules.steps([states[i] for i in ids], [games[i]["moves"][turn] for i in ids])
        for i, state in zip(ids, following):
            states[i] = state
    for state, game in zip(states, games):
        assert state == game["final_state"] and state["result"] != "ongoing"


def main():
    config = dict(load_config(), experiment="AZ-N11", board_size=11)
    pilot = output_dir("n11-pilot")
    save = lambda name, obj: (pilot / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print("Pilot:", pilot, flush=True)
    device, rng = configure(config)
    save("environment.json", environment())
    save("config.json", config)
    model = make_model(config, device)
    with Rules() as rules:
        evaluator = Evaluator(model, device)
        for _ in range(3):
            evaluator(rules.new(11, 2, 32))
        case = dict(config, games_per_iteration=32)
        with Monitor(pilot / "resources.jsonl", device) as monitor:
            _, games, stats = play_games(model, device, rules, case, rng)
        verify_games(games, rules)
    save("games.json", games)
    save("results.json", dict(stats=stats, resources=monitor.summary, verified_games=32))
    print("Pilot complete:", stats, flush=True)
    del model
    first = output_dir("n11-train")
    first_config = dict(config, iterations=1)
    print("First round:", first, flush=True)
    run(first_config, first, "train")
    checkpoint = first / "checkpoints/iteration-001.pt"
    model = make_model(config, device)
    optimizer = make_optimizer(model, config)
    replay, iteration = restore(checkpoint, model, optimizer, config, np.random.default_rng(), device)
    assert iteration == 1 and len(replay) > 0
    games = json.loads((first / "games/001.json").read_text())
    with Rules() as rules:
        verify_games(games, rules)
    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert all(torch.equal(v.cpu(), data["model"][k]) for k, v in model.state_dict().items())
    assert all(math.isfinite(float(v)) for row in json.loads((first / "summary.json").read_text())["iterations"]
               for loss in row["losses"] for v in loss.values())
    assert all(float(s["step"]) == 100 for s in optimizer.state.values())
    for x, policy, legal, z in replay:
        assert x.shape == (6, 11, 11) and policy.shape == legal.shape == (121,)
        assert z in (-1, 0, 1) and np.isclose(policy.sum(), 1) and (policy[~legal] == 0).all()
    # An optimizer step after restore verifies device placement and valid replay batches.
    loss = update(model, optimizer, replay, config, np.random.default_rng(20261207), device)
    assert math.isfinite(loss["loss"])
    (first / "verification.json").write_text(json.dumps(dict(verified_games=100, replay_positions=len(replay),
        restored_iteration=iteration, optimizer_steps=100, restored_update_loss=loss), indent=2))
    del model, optimizer, replay, data
    continued = output_dir("n11-train")
    print("Continuing through 20:", continued, flush=True)
    run(dict(config, iterations=20), continued, "train", checkpoint)
    final = torch.load(continued / "checkpoints/iteration-020.pt", map_location="cpu", weights_only=False)
    assert final["iteration"] == 20 and all(float(s["step"]) == 2000 for s in final["optimizer"]["state"].values())
    (continued / "verification.json").write_text(json.dumps(dict(iteration=20, optimizer_steps=2000,
        replay_positions=len(final["replay"]), pilot=str(pilot), first_round=str(first)), indent=2))
    print("STAGE COMPLETE:", continued, flush=True)


if __name__ == "__main__":
    main()
