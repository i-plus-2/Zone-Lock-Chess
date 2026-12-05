"""Measure serial and batched self-play using one randomly initialized 9x9 model."""
import json

from alphazero.game import Rules
from alphazero.runtime import Monitor, configure, environment
from alphazero.search import Evaluator, play_games
from alphazero.train import load_config, make_model, output_dir


def main():
    config = dict(load_config(), experiment="N9-selfplay-pilot", board_size=9, seed=20261205)
    device, rng = configure(config)
    model = make_model(config, device)
    out = output_dir("n9-selfplay-pilot")
    print(out, flush=True)
    def save(name, data):
        (out / name).write_text(json.dumps(data, indent=2), encoding="utf-8")
    save("config.json", config)
    save("environment.json", environment())
    results = []
    with Rules() as rules:
        for parallel, count in [(1, 2), (32, 32)]:
            evaluate = Evaluator(model, device)
            for _ in range(3):
                evaluate(rules.new(9, 2, parallel))
            case = dict(config, parallel_games=parallel, games_per_iteration=count)
            with Monitor(out / f"resources-{parallel}.jsonl", device) as monitor:
                _, games, stats = play_games(model, device, rules, case, rng)
            for game in games:
                state = rules.new(9, 2)[0]
                for action in game["moves"]:
                    state = rules.steps([state], [action])[0]
                assert state == game["final_state"] and state["result"] != "ongoing"
            save(f"games-{parallel}.json", games)
            results.append(dict(parallel=parallel, stats=stats, resources=monitor.summary))
            save("results.json", results)
            print(parallel, stats, flush=True)


if __name__ == "__main__":
    main()
