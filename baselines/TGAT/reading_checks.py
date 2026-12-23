"""Two TGAT reading exercises. Run beside run.py with the saved Wikipedia checkpoint."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from graph import NeighborFinder
from model import TGAT
from checkpoints import load_encoder
from run import split


def main():
    torch.set_num_threads(2)
    base = Path(__file__).resolve().parent
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("run"))
    out = ap.parse_args().out
    cfg = json.loads((out / "metrics.json").read_text())["config"]
    query = json.loads((out / "features.json").read_text())["trace"]["query"]
    prefix = str(base / "processed" / "ml_wikipedia")
    df = pd.read_csv(prefix + ".csv")
    nodes = np.load(prefix + "_node.npy")
    edges = np.load(prefix + ".npy")
    parts, _ = split(df, cfg["seed"])
    train, new = parts["train"], parts["new"]
    finder = NeighborFinder(df, len(nodes))
    model = TGAT(finder, nodes, edges, depth=2, heads=2).eval()
    load_encoder(model, out)

    # At each test event, does an unseen endpoint have literally no prior events?
    def counts(ids):
        a, b = finder.bounds(ids.to_numpy(), new.ts.to_numpy())
        return b - a

    nu, ni = ~new.u.isin(train.u), ~new.i.isin(train.i)
    empty_u = nu & (counts(new.u) == 0)
    empty_i = ni & (counts(new.i) == 0)
    cold = empty_u | empty_i
    stats = dict(
        new_edges=len(new),
        any_unseen_endpoint_without_history=int(cold.sum()),
        all_unseen_endpoints_have_history=int((~cold).sum()),
        both_endpoints_without_history=int((empty_u & empty_i).sum()),
    )
    # Only use the strict past, then move query and graph timestamps independently.
    u, v, t, idx = query
    history = df[df.ts < t].copy()

    def score(offset, query_offset):
        model.graph = NeighborFinder(history.assign(ts=history.ts + offset), len(nodes))
        np.random.seed(1234)
        with torch.no_grad():
            return float(
                model(
                    np.array([u]),
                    np.array([v]),
                    np.array([t + query_offset]),
                    cfg["neighbors"],
                )
                .sigmoid()
                .item()
            )

    probe = dict(
        event=idx,
        original=score(0, 0),
        shift_all_1day=score(86400, 86400),
        delay_query_1day_no_new_events=score(0, 86400),
    )
    assert probe["original"] == probe["shift_all_1day"]
    result = dict(unseen=stats, time_probe=probe)
    print(json.dumps(result, indent=2))
    (out / "reading_checks.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
