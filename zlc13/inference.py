"""Frozen self-play inference."""
import torch
from torch import nn


class Captured(nn.Module):
    """One reusable CUDA graph per requested batch size. Single caller, eval only."""

    def __init__(self, net, batches=(1,)):
        super().__init__()
        self.net = net
        self.device = next(net.parameters()).device
        if self.device.type != "cuda" or net.training:
            raise ValueError("CUDA graph inference requires a frozen eval-mode CUDA net")
        self.batches = frozenset(batches)
        self.graphs = {}
        self.eval()

    def _capture(self, x):
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            static = x.clone()
            for _ in range(3):
                self.net(static)
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = self.net(static)
        return graph, static, outputs

    @torch.inference_mode()
    def forward(self, x):
        if self.training or self.net.training:
            raise ValueError("Captured graphs cannot be used for training")
        if len(x) not in self.batches:
            return self.net(x)
        with torch.cuda.device(self.device):
            if len(x) not in self.graphs:
                self.graphs[len(x)] = self._capture(x)
            graph, static, outputs = self.graphs[len(x)]
            static.copy_(x)
            graph.replay()
            # A future replay overwrites the captured outputs in place.
            return tuple(o.clone() for o in outputs)
