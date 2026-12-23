"""TGAT for timestamped Wikipedia edits. See Xu et al. (ICLR 2020), §3.

This implementation only needs the harmonic encoder and scaled dot-product
variant. A lookup at (node, t) may read events strictly before t.
"""

from math import sqrt

import numpy as np
import torch
from torch import nn


class StatusHead(nn.Sequential):
    """Binary logit for a user at one observation time."""

    def __init__(self, width):
        super().__init__(
            nn.Linear(width, 80),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(80, 10),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(10, 1),
        )

    def forward(self, states):
        return super().forward(states).flatten()


def feedforward(width, hidden, output):
    layers = nn.Sequential(
        nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, output)
    )
    for layer in (layers[0], layers[-1]):
        nn.init.xavier_normal_(layer.weight)
    return layers


class Clock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.frequency = nn.Parameter(
            torch.logspace(0, -9, width, dtype=torch.float64).float()
        )
        self.offset = nn.Parameter(torch.zeros(width))

    def forward(self, age):
        return (age[..., None] * self.frequency + self.offset).cos()


class ReadHistory(nn.Module):
    """Rows represent one head of one query. Padding receives no mass."""

    def __init__(self, head_width, dropout):
        super().__init__()
        self.temperature = sqrt(head_width)
        self.regularize = nn.Dropout(dropout)

    def forward(self, query, keys, values, *, padding):
        logits = (query @ keys.mT) / self.temperature
        valid_logits = logits.masked_fill(padding, torch.finfo(logits.dtype).min)
        weights = valid_logits.softmax(-1).masked_fill(padding, 0)
        sampled = self.regularize(weights)
        return sampled @ values, sampled


class TemporalBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        channels = 3 * width
        if heads < 1 or channels % heads:
            raise ValueError("heads must divide the concatenated feature width")
        self.heads = heads
        self.update = feedforward(channels + width, width, width)
        self.projections = nn.ModuleList(
            nn.Linear(channels, channels, bias=False) for _ in range(3)
        )
        head_width = channels // heads
        for projection in self.projections:
            nn.init.normal_(projection.weight, std=sqrt(2 / (channels + head_width)))
        self.read = ReadHistory(head_width, dropout)
        self.norm = nn.LayerNorm(channels)
        self.mix = nn.Linear(channels, channels)
        nn.init.xavier_normal_(self.mix.weight)
        self.regularize = nn.Dropout(dropout)

    def project(self, index, tokens):
        x = self.projections[index](tokens)
        return x.unflatten(-1, (self.heads, -1)).movedim(2, 0).flatten(0, 1)

    def forward(self, center, now, history, padding):
        token = torch.cat((center, torch.zeros_like(center), now[:, 0]), -1)[:, None]
        q, k, v = [
            self.project(i, seq) for i, seq in enumerate((token, history, history))
        ]
        mask = padding[:, None].repeat(self.heads, 1, 1)
        attended, _ = self.read(q, k, v, padding=mask)
        combined = (
            attended[:, 0].unflatten(0, (self.heads, -1)).transpose(0, 1).flatten(1)
        )
        context = self.norm(token[:, 0] + self.regularize(self.mix(combined)))
        return self.update(torch.cat((context, center), dim=1))


class TGAT(nn.Module):
    def __init__(
        self, graph, node_features, event_features, depth=2, heads=2, dropout=0.1
    ):
        super().__init__()
        self.graph = graph
        self.width = node_features.shape[1]
        if self.width != event_features.shape[1]:
            raise ValueError(
                "Wikipedia configuration requires equal node and event widths"
            )
        # Buffers live on the model device, but do not enter published checkpoints.
        for name, matrix in (
            ("people_and_pages", node_features),
            ("events", event_features),
        ):
            self.register_buffer(
                name, torch.as_tensor(matrix, dtype=torch.float32), persistent=False
            )
        self.clock = Clock(self.width)
        # Preserve the seeded draw order of the archived experiment. Its first
        # pair scorer was unused; do not keep dead parameters in this model.
        feedforward(2 * self.width, self.width, self.width)
        self.layers = nn.ModuleList(
            TemporalBlock(self.width, heads, dropout) for _ in range(depth)
        )
        self.score = feedforward(2 * self.width, self.width, 1)
        self.hide_events = False

    def encode(self, ids, cutoffs, depth, fanout):
        device = self.events.device
        if depth == 0:
            return self.people_and_pages[torch.as_tensor(ids, device=device)]
        center = self.encode(ids, cutoffs, depth - 1, fanout)
        neighbors, rows, stamps = self.graph.get_temporal_neighbor(ids, cutoffs, fanout)
        # Every branch moves its own cutoff back to the sampled interaction.
        states = self.encode(neighbors.ravel(), stamps.ravel(), depth - 1, fanout)
        attributes = self.events[torch.as_tensor(rows, device=device)]
        if self.hide_events:
            attributes = torch.zeros_like(attributes)
        gap = torch.as_tensor(
            np.subtract(cutoffs[:, None], stamps), dtype=torch.float32, device=device
        )
        history = torch.cat(
            (states.unflatten(0, rows.shape), attributes, self.clock(gap)), -1
        )
        now = self.clock(torch.zeros_like(gap[:, :1]))
        return self.layers[depth - 1](
            center, now, history, torch.as_tensor(neighbors == 0, device=device)
        )

    def pair_logits(self, users, pages):
        return self.score(torch.cat((users, pages), -1)).flatten()

    def forward(self, users, pages, times, fanout):
        a, b = [self.encode(x, times, len(self.layers), fanout) for x in (users, pages)]
        return self.pair_logits(a, b)

    def contrast(self, users, actual, control, times, fanout):
        a, b, c = [
            self.encode(x, times, len(self.layers), fanout)
            for x in (users, actual, control)
        ]
        return self.pair_logits(a, b).sigmoid(), self.pair_logits(a, c).sigmoid()
