"""Export trusted release checkpoints to browser-only inference assets."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch

from alphazero.game import ROOT, Rules, encode
from alphazero.runtime import sha
from evaluation.az001 import load_model


EXPERIMENTS = ROOT / 'experiments/alphazero'
CHECKPOINTS = {
    7: 'milestones/AZ-001-N7-K2-round100/checkpoints/iteration-100.pt',
    9: 'milestones/AZ-N9-K2-round080/checkpoints/iteration-080.pt',
    11: 'branches/n11-s512-random20/train-040/checkpoints/iteration-040.pt',
}
SEARCH_SETTINGS = {
    7: {'standard': {'simulations': 64}},
    9: {'standard': {'simulations': 64, 'extendTo': 128, 'extendForPlayer': 2, 'maxLeaderVisits': 1}},
    11: {
        'standard': {'simulations': 64, 'extendTo': 128, 'visitGap': 2},
        'fixed128': {'simulations': 128},
    },
    13: {'standard': {'simulations': 128, 'rootWidth': 16}},
}


class SwingAdapter(torch.nn.Module):
    """Expose the 13x13 net-block model through the existing six-plane K=2 interface."""

    def __init__(self, checkpoint):
        super().__init__()
        from zlc13.model import load
        self.net = load(checkpoint)
        if self.net.variant != 'swing':
            raise ValueError('Expected a Swing inference checkpoint')

    def forward(self, board):
        other_legal = 1 - board[:, 0] - board[:, 1] - board[:, 3]
        masks = torch.stack((board[:, 4], other_legal), dim=1)
        policy, logits = self.net(masks, net_blocks=True)
        balance = (board[:, 4] - other_legal).sum((1, 2))
        # White moves with one fewer stone. K=2 therefore means a draw at
        # balance + future net blocks = 2 for black or -1 for white.
        target = 3 * board[:, 5, 0, 0] - 1 - balance
        outcome = torch.sign(self.net.bins.float() - target[:, None])
        value = (logits.softmax(1) * outcome).sum(1, keepdim=True)
        return policy, value


def reference_positions(model, size):
    """Save PyTorch outputs at fixed early, middle and late live positions."""
    rng = np.random.default_rng(20261216)
    middle, late = size * size // 3, size * size // 2
    targets = (0, 1, 10, 11, middle, middle + 1, late, late + 1)
    positions = []
    with Rules() as rules, torch.inference_mode():
        state = rules.new(size, 2)[0]
        moves = []
        for ply in range(targets[-1] + 1):
            if state['result'] != 'ongoing':
                raise ValueError(f'{size}x{size} reference game ended before ply {ply}')
            if ply in targets:
                features = encode(state)
                logits, value = model(torch.from_numpy(features).unsqueeze(0))
                positions.append(dict(
                    moves=list(moves), input=features.ravel().tolist(), legal=state['legal'],
                    policy=logits[0].tolist(), value=value.item(),
                ))
            action = int(rng.choice(state['legal']))
            moves.append(dict(row=action // size, col=action % size, player=state['side']))
            state = rules.steps([state], [action])[0]
    return positions


def export_model(size, output, fixtures, swing_checkpoint=None):
    if size == 13:
        model = SwingAdapter(swing_checkpoint).eval()
        digest = sha(swing_checkpoint)
        model_id = f'az84-avg8-n13-{digest[:12]}'
        c_puct = 1.5
    else:
        checkpoint = EXPERIMENTS / CHECKPOINTS[size]
        model, info = load_model(checkpoint, torch.device('cpu'))
        config = info['config']
        if config['board_size'] != size or config['k'] != 2:
            raise ValueError(f'Unexpected release rules in {checkpoint}')
        digest = info['sha256']
        model_id = f'az{info["iteration"]}-n{size}-{digest[:12]}'
        c_puct = config['c_puct']
    path = output / f'{model_id}.onnx'
    torch.onnx.export(
        model, (torch.zeros((1, 6, size, size)),), str(path), dynamo=False,
        input_names=['board'], output_names=['policy', 'value'], opset_version=17,
    )
    onnx.checker.check_model(str(path))
    if fixtures is not None:
        (fixtures / f'n{size}.json').write_text(
            json.dumps(reference_positions(model, size), indent=None), encoding='utf-8',
        )
    print(f'{path.name}  {path.stat().st_size:,} bytes', flush=True)
    return dict(
        id=model_id, boardSize=size, path=path.name, sha256=sha(path),
        checkpointSha256=digest, bytes=path.stat().st_size,
        cPuct=c_puct, search=SEARCH_SETTINGS[size],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, choices=SEARCH_SETTINGS, action='append')
    parser.add_argument('--swing-checkpoint', type=Path, help='R77–84 averaged 13x13 Swing weights')
    parser.add_argument('--output', type=Path, default=ROOT / 'az_web/models')
    parser.add_argument('--fixtures', type=Path, help='Optional output directory for PyTorch parity fixtures')
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.fixtures is not None:
        args.fixtures.mkdir(parents=True, exist_ok=True)

    sizes = dict.fromkeys(args.size or CHECKPOINTS)
    if 13 in sizes and not args.swing_checkpoint:
        parser.error('--size 13 requires --swing-checkpoint')
    path = args.output / 'manifest.json'
    models = {}
    if path.exists():
        existing = json.loads(path.read_text(encoding='utf-8'))
        if existing.get('formatVersion') != 1 or existing.get('threshold') != 2:
            raise ValueError('Incompatible model manifest')
        models = existing['models']
    for size in sizes:
        models[str(size)] = export_model(size, args.output, args.fixtures, args.swing_checkpoint)
    manifest = dict(formatVersion=1, threshold=2, models=models)
    path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
