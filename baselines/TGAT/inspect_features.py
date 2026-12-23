"""Inspect one real edit, show the two-hop cutoff, and verify input alignment."""

import argparse
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch

from graph import NeighborFinder
from model import TGAT
from checkpoints import load_encoder
from run import split, seed_all, evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("run"))
    out = parser.parse_args().out
    config = json.loads((out / "metrics.json").read_text())["config"]
    name = config["data"]
    path = Path("data") / (name + ".csv")
    prefix = "processed/ml_" + name
    df = pd.read_csv(prefix + ".csv")
    edge = np.load(prefix + ".npy")
    node = np.load(prefix + "_node.npy")
    assert not node.any() and not edge[0].any() and np.isfinite(edge).all()
    assert len(edge) == len(df) + 1 and len(node) == df.i.max() + 1
    assert df.u.max() + 1 == df.i.min() and df.u.min() == 1
    assert df.ts.is_monotonic_increasing and df.idx.is_unique
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with path.open() as f:
        next(f)
        for j, raw in enumerate(f, 1):
            if j not in (1, 2, 3, len(df) // 2, len(df)):
                continue
            x = raw.strip().split(",")
            row = df.iloc[j - 1]
            assert [row.u, row.i, row.ts, row.label, row.idx] == [
                int(x[0]) + 1,
                int(x[1]) + 1 + df.u.max(),
                float(x[2]),
                int(x[3]),
                j,
            ]
            np.testing.assert_array_equal(np.array(x[4:], np.float32), edge[j])
        assert j == len(df)
    parts, _ = split(df, config["seed"])
    finder = NeighborFinder(df, len(node))
    # Pick the earliest validation query that has a two-hop path.
    for query in parts["val"].itertuples():
        ns, es, ts = finder.find_before(query.u, query.ts)
        if len(ns) < 2:
            continue
        ns2, es2, ts2 = finder.find_before(ns[-1], ts[-1])
        if len(ns2) and ns2[-1] != query.u:
            break
    else:
        raise RuntimeError("No two-hop example")
    assert ts2.max() < ts.max() < query.ts
    seed_all(1234)
    torch.set_num_threads(2)
    net = TGAT(finder, node, edge, depth=2, heads=2).eval()
    load_encoder(net, out)

    def predict():
        np.random.seed(1234)
        return float(
            net(
                np.array([query.u]),
                np.array([query.i]),
                np.array([query.ts]),
                config["neighbors"],
            )
            .sigmoid()
            .item()
        )

    with torch.no_grad():
        score = predict()
        original = net.events[query.idx].clone()
        net.events[query.idx] += 10.0
        changed = predict()
        assert changed == score
        net.events[query.idx].copy_(original)
    # Supplemental comparison for the paper's stricter unseen-to-unseen wording.
    test, train = parts["all"], parts["train"]
    both = test[~test.u.isin(train.u) & ~test.i.isin(train.i)]
    extra = {"count": len(both), "pages": int(both.i.nunique())}
    if len(both) and both.i.nunique() > 1:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            net = net.cuda()
        extra.update(
            evaluate(
                net,
                both,
                np.unique(both.i),
                argparse.Namespace(**config),
                config["seed"] + 2000,
            )
        )
    result = dict(
        both_unseen=extra,
        sha256=digest,
        rows=len(df),
        users=int(df.u.nunique()),
        pages=int(df.i.nunique()),
        edge_shape=list(edge.shape),
        node_shape=list(node.shape),
        node_nonzero=int(np.count_nonzero(node)),
        label_positives={
            k: int(x.label.sum()) for k, x in dict(total=df, **parts).items()
        },
        time_range=[float(df.ts.min()), float(df.ts.max())],
        duplicate_timestamps=int(df.ts.duplicated().sum()),
        trace=dict(
            query=[int(query.u), int(query.i), float(query.ts), int(query.idx)],
            prior_count=len(ns),
            latest=[int(query.u), int(ns[-1]), float(ts[-1]), int(es[-1])],
            hop2_latest=[int(ns[-1]), int(ns2[-1]), float(ts2[-1]), int(es2[-1])],
            cpu_score=score,
            after_current_edge_change=changed,
        ),
    )
    print(json.dumps(result, indent=2))
    (out / "features.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
