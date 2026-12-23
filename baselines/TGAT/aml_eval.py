"""Wikipedia status classification, feature masking and the three-feature baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from checkpoints import load_encoder, load_head
from graph import NeighborFinder
from model import StatusHead, TGAT
from run import split, batches


def features(graph, records):
    t = records.ts.to_numpy()
    start, end = graph.bounds(records.u.to_numpy(), t)
    count = end - start
    gap = np.where(count > 0, t - graph.times[end - 1], 0)
    return np.column_stack((np.log1p(count), np.log1p(gap), count == 0))


def summarize(labels, scores):
    order = np.argsort(-scores, kind="stable")
    sizes = [k for k in (20, 50, 100, 200, 500, 1000) if k <= len(labels)]
    return dict(
        auc=float(roc_auc_score(labels, scores)),
        ap=float(average_precision_score(labels, scores)),
        hits={k: int(labels[order[:k]].sum()) for k in sizes},
        ties={k: int((scores == scores[order[k - 1]]).sum()) for k in sizes},
    )


@torch.no_grad()
def classify(model, head, records, fanout, mask=None):
    # Restart sampling for paired comparisons; keep all temporal cutoffs.
    np.random.seed(222)
    hook = None
    if mask == "time":
        hook = model.clock.register_forward_hook(
            lambda m, args, output: torch.zeros_like(output)
        )
    model.hide_events = mask == "events"
    try:
        values = [
            head(model.encode(u, t, 1, fanout)).sigmoid()
            for u, _, t, _ in batches(records, 100)
        ]
        return torch.cat(values).cpu().numpy()
    finally:
        model.hide_events = False
        if hook is not None:
            hook.remove()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("run"))
    out = parser.parse_args().out
    ref = json.loads((out / "metrics.json").read_text(encoding="utf8"))
    cfg = ref["config"]
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    df = pd.read_csv("processed/ml_wikipedia.csv")
    edges = np.load("processed/ml_wikipedia.npy")
    nodes = np.load("processed/ml_wikipedia_node.npy")
    parts, info = split(df, cfg["seed"])
    if info["counts"] != ref["split"]["counts"]:
        raise ValueError("Data split disagrees with the selected checkpoint.")
    train, test = parts["node_train"], parts["all"]
    graph = NeighborFinder(df, len(nodes))
    model = TGAT(graph, nodes, edges).to(device)
    head = StatusHead(model.width).to(device)
    load_encoder(model, out)
    load_head(head, out)
    model.eval()
    head.eval()
    labels = test.label.to_numpy()
    lr = LogisticRegression(max_iter=1000).fit(features(graph, train), train.label)
    scores = {
        key: classify(model, head, test, cfg["neighbors"], mask)
        for key, mask in (
            ("tgat", None),
            ("zero_time", "time"),
            ("zero_edge", "events"),
        )
    }
    scores["lr"] = lr.predict_proba(features(graph, test))[:, 1]
    report = {name: summarize(labels, values) for name, values in scores.items()}
    report.update(
        labels=int(labels.sum()),
        n=len(labels),
        unique_positive_users=int(test.loc[labels == 1, "u"].nunique()),
    )
    delta = report["tgat"]["auc"] - ref["nodes"]["auc"]
    print(f"Node AUC difference vs. training run: {delta:+.8f}")
    if abs(delta) > 0.001:
        print("Warning: verify the checkpoint, software versions and input data.")
    text = json.dumps(report, indent=2)
    (out / "aml_eval.json").write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
