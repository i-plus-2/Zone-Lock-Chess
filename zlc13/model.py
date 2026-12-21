"""13x13 feature and graph network for Fusion and Swing."""
import torch
from torch import nn
from torch.nn import functional as F

from .game import CELLS, N

VARIANTS = ("fusion", "swing")
WIDTH = 64


def cross(x, kernel):
    # Depthwise sum over self and four orthogonal cells. No wrap at board edges.
    return F.conv2d(x, kernel.expand(x.shape[1], 1, 3, 3), padding=1, groups=x.shape[1])


def features(x, kernel, *, active_only=False):
    """[B,side,5,N,N]. Every feature is zero outside that side's legal mask."""
    degree = x * cross(x.flip(1), kernel)
    safe = x * (degree == 0)
    if active_only:
        # Removing isolates leaves all positive degrees unchanged.
        x = x - safe
        safe = torch.zeros_like(x)
    threat = x * cross(degree.flip(1), kernel)
    high = x * cross((degree == 5).to(x.dtype).flip(1), kernel)
    return torch.stack((x, degree / 5, safe, threat / 25, high / 5), dim=2)


def score_from_swing(logits, x, active, bins, *, net_blocks=False):
    """Convert future net blocks t to raw score d+t-1[d+t>0] in logit space."""
    # Isolated cells cannot be blocked. Also exclude impossible residual bins.
    n = active.sum((2, 3)).long()
    logits = logits.masked_fill((bins < -n[:, :1]) | (bins > n[:, 1:]), -1e9)
    if net_blocks:
        return logits
    counts = x.sum((2, 3)).long()
    d = counts[:, :1] - counts[:, 1:]

    def take(t):
        index = (t + CELLS).clamp(0, 2*CELLS)
        return logits.gather(1, index).masked_fill(t.abs() > CELLS, -1e9)

    raw = take(bins + (bins > 0).long() - d)
    # Both pre-settlement balances 0 and 1 are a raw draw.
    draw = torch.logaddexp(raw[:, CELLS:CELLS+1], take(1-d))
    return torch.cat((raw[:, :CELLS], draw, raw[:, CELLS+1:]), 1)


def conv(cin, cout, size=3):
    return nn.Sequential(nn.Conv2d(cin, cout, size, padding=size // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU())


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(conv(WIDTH, WIDTH),
                                    nn.Conv2d(WIDTH, WIDTH, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(WIDTH))

    def forward(self, h):
        return F.silu(h + self.layers(h))


class Graph(nn.Module):
    """Two sets of vertices. One shared update per round for both colors."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Conv2d(5, WIDTH, 1)
        self.updates = nn.ModuleList(
            nn.Sequential(nn.Conv2d(2*WIDTH, WIDTH, 1), nn.SiLU(), nn.Conv2d(WIDTH, WIDTH, 1))
            for _ in range(5)
        )

    def forward(self, f, kernel):
        batch = f.shape[0]
        nodes = f.flatten(0, 1)
        mask = nodes[:, :1]
        h = self.embed(nodes) * mask
        for update in self.updates:
            # Swap sides within each position. Illegal sources and destinations stay zero.
            opposite = h.reshape(batch, 2, WIDTH, N, N).flip(1).flatten(0, 1)
            message = cross(opposite, kernel) * 0.2
            h = (h + update(torch.cat((h, message), dim=1))) * mask
        return h.reshape(batch, 2*WIDTH, N, N)


class Net(nn.Module):
    """Input is nonterminal. Score bin i means current side leads by i - 169 before komi."""
    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Choose from {VARIANTS}")
        self.variant = variant
        self.register_buffer("kernel", torch.tensor([[0.,1.,0.],[1.,1.,1.],[0.,1.,0.]])[None,None])
        if variant == "swing":
            self.register_buffer("bins", torch.arange(-CELLS, CELLS+1)[None], persistent=False)
        self.body = nn.Sequential(conv(10, WIDTH),
                                  *(Block() for _ in range(6)))
        self.graph = Graph()
        self.fuse = conv(WIDTH * 3, WIDTH, 1)
        self.policy = nn.Conv2d(WIDTH, 1, 1)
        self.score = nn.Sequential(nn.Linear(2*WIDTH, 32), nn.SiLU(), nn.Linear(32, 2*CELLS+1))

    def forward(self, x, *, net_blocks=False):
        if x.ndim != 4 or x.shape[1:] != (2, N, N):
            raise ValueError("Expected [batch,2,13,13]")
        if net_blocks and self.variant != "swing":
            raise ValueError("Net-block targets require Swing")
        f = features(x, self.kernel, active_only=self.variant == "swing")
        h = self.body(f.flatten(1, 2))
        h = self.fuse(torch.cat((h, self.graph(f, self.kernel)), dim=1))
        logits = self.policy(h).flatten(1).float()
        logits = logits.masked_fill(x[:, 0].flatten(1) == 0, -1e9)
        pooled = torch.cat((h.mean((2, 3)), h.amax((2, 3))), dim=1)
        scores = self.score(pooled).float()
        if self.variant == "swing":
            scores = score_from_swing(scores, x, f[:, :, 0], self.bins, net_blocks=net_blocks)
        return logits, scores


def save(net, path):
    torch.save(dict(version=1, variant=net.variant, weights=net.state_dict()), path)


def load(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["version"] != 1:
        raise ValueError("Unknown checkpoint version")
    net = Net(ckpt["variant"])
    net.load_state_dict(ckpt["weights"])
    return net.to(device).eval()
