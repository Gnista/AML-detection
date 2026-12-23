"""Replay one real Wikipedia batch and show how TGAT's equations reach PyTorch.
Run with the same environment as run.py. Does not write to disk.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from graph import NeighborFinder
from model import TGAT, StatusHead
from checkpoints import load_encoder, load_head
from run import batches, seed_all, split


class InspectGraph(NeighborFinder):
    """Keep sampled edge IDs and their LOCAL cutoffs for the selected source row."""

    def __init__(self, train, size, row):
        super().__init__(train, size)
        self.row = row
        self.calls = []

    def get_temporal_neighbor(self, src_idx_l, cut_time_l, num_neighbors=20):
        n, e, t = super().get_temporal_neighbor(src_idx_l, cut_time_l, num_neighbors)
        assert np.all((n == 0) | (t < cut_time_l[:, None]))
        # First three draws belong to source, next three to positive, then negative.
        if len(self.calls) < 3:
            i = self.row
            if len(self.calls) == 2:
                i = slice(i * num_neighbors, (i + 1) * num_neighbors)
            self.calls.append((n[i].copy(), e[i].copy(), t[i].copy()))
        return n, e, t


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("run"))
    out = ap.parse_args().out
    if (out / "metrics.json").exists():
        cfg = json.loads((out / "metrics.json").read_text())["config"]
        if (
            cfg["seed"],
            cfg["neighbors"],
            cfg["bs"],
            cfg.get("exclude_current", False),
        ) != (2020, 20, 200, False):
            ap.error(
                "The fixed teaching example requires the default experiment settings."
            )
    base = Path(__file__).resolve().parent
    prefix = str(base / "processed/ml_wikipedia")
    df = pd.read_csv(prefix + ".csv")
    edge, node = np.load(prefix + ".npy"), np.load(prefix + "_node.npy")
    parts, info = split(df, 2020)
    train = parts["train"]
    u, v, t, y = next(batches(train, 200))
    i = int(np.flatnonzero(train.idx.to_numpy()[:200] == 229)[0])
    graph = InspectGraph(train, len(node), i)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    seed_all(2020)
    net = TGAT(graph, node, edge, depth=2, heads=2, dropout=0.1).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    seed_all(2021)
    neg = np.random.choice(np.unique(train.i), len(u))
    state = np.random.get_state()
    report = dict(
        device=str(device),
        split=info,
        row=i,
        event_id=229,
        input=[int(u[i]), int(v[i]), int(t[i]), int(y[i]), int(neg[i])],
        original_row=df.loc[df.idx == 229].iloc[0].to_dict(),
        history_counts=[
            len(graph.find_before(n, t[i])[0]) for n in (u[i], v[i], neg[i])
        ],
    )
    # Inspect scaled dot product attention for the outermost source query.
    attention = net.layers[1].read
    obs = {}

    def record(layer, args, result):
        if obs:
            return
        q, k, val = args
        obs["sizes"] = [list(x.shape) for x in (q, k, val, result[1], result[0])]
        logits = (q[i, 0] @ k[i].T) / layer.temperature
        obs["scores"] = logits.detach().cpu().tolist()
        obs["weights"] = logits.softmax(-1).detach().cpu().tolist()
        if not layer.training:
            torch.testing.assert_close(
                result[1][i, 0], logits.softmax(-1), atol=1e-4, rtol=1e-4
            )

    hook = attention.register_forward_hook(record)
    net.train()
    opt.zero_grad(set_to_none=True)
    p, n = net.contrast(u, v, neg, t, 20)
    # Two independent batch means, as in run.py.
    lp = F.binary_cross_entropy(p, torch.ones_like(p))
    ln = F.binary_cross_entropy(n, torch.zeros_like(n))
    loss = lp + ln
    loss.backward()
    w = net.clock.frequency
    old = w.detach().clone()
    assert net.events.grad is None
    assert net.people_and_pages.grad is None
    assert w.grad is not None and w.grad.abs().sum() > 0
    opt.step()
    report["train"] = dict(
        p=float(p[i].detach()),
        n=float(n[i].detach()),
        pair_loss=float((-p[i].log() - (1 - n[i]).log()).detach()),
        positive_mean=lp.item(),
        negative_mean=ln.item(),
        batch_loss=loss.item(),
        grad_norm=w.grad.norm().item(),
        max_freq_change=(w - old).abs().max().item(),
        shapes=obs["sizes"],
    )
    (_, self_ids, _), (ids, eids, times), (ids2, eids2, times2) = graph.calls
    report["sample"] = dict(
        self_edge_ids=self_ids.tolist(),
        outer_edge_ids=eids.tolist(),
        outer_times=times.tolist(),
        last_slot=int(ids[-1]),
        first_features=edge[eids[-1], :3].tolist(),
        hop2_from_last=list(map(int, [ids2[-1, -1], eids2[-1, -1], times2[-1, -1]])),
    )
    hook.remove()
    # Replace the in-memory model by the stored validation winner, same batch and draws.
    # These scores demonstrate a forward pass on training examples, not test metrics.
    if (out / "encoder.pt").exists():
        load_encoder(net, out)
        net.eval()
        graph.calls.clear()
        obs.clear()
        hook = attention.register_forward_hook(record)
        np.random.set_state(state)
        with torch.no_grad():
            pp, nn = net.contrast(u, v, neg, t, 20)
        hook.remove()
        assert np.array_equal(graph.calls[1][1], eids)
        report["replay"] = dict(
            p=pp[i].item(),
            n=nn[i].item(),
            head1_weights=obs["weights"],
            scores=obs["scores"],
            weight_sum=sum(obs["weights"]),
        )
        if (out / "classifier.pt").exists():
            head = StatusHead(net.width).to(device)
            load_head(head, out)
            head.eval()
            net.graph = NeighborFinder(df, len(node))
            seed_all(222)
            with torch.no_grad():
                z = net.encode(u[i : i + 1], t[i : i + 1], 1, 20)
                report["node_demo"] = dict(
                    shape=list(z.shape), label=int(y[i]), score=head(z).sigmoid().item()
                )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
