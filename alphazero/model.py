import torch
from torch import nn

class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(channels,channels,3,padding=1,bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(),
            nn.Conv2d(channels,channels,3,padding=1,bias=False), nn.BatchNorm2d(channels))
    def forward(self, x): return torch.relu(x+self.layers(x))

class PolicyValueNet(nn.Module):
    def __init__(self, n=7, channels=64, blocks=5):
        super().__init__()
        self.trunk = nn.Sequential(nn.Conv2d(6,channels,3,padding=1,bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(), *[Residual(channels) for _ in range(blocks)])
        self.policy = nn.Sequential(nn.Conv2d(channels,2,1,bias=False),nn.BatchNorm2d(2),
            nn.ReLU(),nn.Flatten(),nn.Linear(2*n*n,n*n))
        self.value = nn.Sequential(nn.Conv2d(channels,1,1,bias=False),nn.BatchNorm2d(1),
            nn.ReLU(),nn.Flatten(),nn.Linear(n*n,64),nn.ReLU(),nn.Linear(64,1),nn.Tanh())
    def forward(self, x):
        h = self.trunk(x)
        return self.policy(h), self.value(h).squeeze(-1)

def masked_log_policy(logits, legal):
    if not bool(legal.any(dim=-1).all()):
        raise ValueError('network policy requested for terminal state')
    return torch.log_softmax(logits.masked_fill(~legal, -1e9), dim=-1)
