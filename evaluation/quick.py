"""Short commands for the local AZ-001 experiment."""
import argparse
import subprocess
import sys
from pathlib import Path

from alphazero.train import ROOT, load_config, output_dir, run

RUNS = ROOT / 'experiments/alphazero/runs'


def matching_checkpoints(iteration, board):
    name = f'iteration-{iteration:03d}.pt'
    return [p for p in sorted(RUNS.glob(f'*-train/checkpoints/{name}'))
            if load_config(p.parents[1] / 'config.json')['board_size'] == board]


def checkpoint(iteration, board=7):
    paths = matching_checkpoints(iteration, board)
    if len(paths) != 1:
        raise SystemExit(f'Expected one training checkpoint for round {iteration}, found {len(paths)}: {paths}')
    return paths[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    train = modes.add_parser('train')
    train.add_argument('start', type=int)
    train.add_argument('end', type=int)
    train.add_argument('--board', type=int, choices=[7, 9, 11], default=7)
    for name, opponent in [('duel', 'opponent_round'), ('mcts', 'budget')]:
        match = modes.add_parser(name)
        match.add_argument('candidate', type=int)
        match.add_argument(opponent, type=int)
        match.add_argument('--board', type=int, choices=[7, 9, 11], default=7)
        match.add_argument('--seed', type=int, default=20261206 if name == 'duel' else 20261204)
        match.add_argument('--pairs', type=int, default=100)
        match.add_argument('--simulations', type=int, default=64)
    args = parser.parse_args()
    if args.mode == 'train':
        if args.start < 0 or args.end <= args.start:
            parser.error('end must be greater than start')
        resume = checkpoint(args.start, args.board) if args.start else None
        if matching_checkpoints(args.start + 1, args.board):
            parser.error('next round already exists; resume from the latest saved round')
        if resume:
            config = load_config(resume.parents[1] / 'config.json')
        else:
            config = load_config()
            config['board_size'] = args.board
            if args.board != 7:
                config['experiment'] = f'AZ-N{args.board}'
        config['iterations'] = args.end
        out = output_dir('train' if args.board == 7 else f'n{args.board}-train')
        print('Output:', out, flush=True)
        run(config, out, 'train', resume)
        return
    candidate = checkpoint(args.candidate, args.board)
    command = [sys.executable, '-m', 'evaluation.az001', '--run', str(candidate.parents[1]),
               '--iteration', str(args.candidate), '--pairs', str(args.pairs),
               '--simulations', str(args.simulations), '--seed', str(args.seed)]
    if args.mode == 'duel':
        command += ['--opponents', 'checkpoint', '--opponent-checkpoint', str(checkpoint(args.opponent_round, args.board))]
    else:
        initial = checkpoint(1, args.board).with_name('initial.pt')
        command += ['--opponents', 'mcts', '--mcts-simulations', str(args.budget),
                    '--initial-checkpoint', str(initial)]
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
