"""Wikipedia TGAT reproduction. Run from this directory after process.py."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from graph import NeighborFinder
from model import TGAT, StatusHead
from checkpoints import load_encoder, load_head


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split(df, seed):
    t1, t2 = np.quantile(df.ts, [0.70, 0.85])
    nodes = np.union1d(df.u, df.i)
    future = df[df.ts > t1]
    pool = np.union1d(future.u, future.i).tolist()
    hidden = random.Random(seed).sample(pool, int(0.1 * len(nodes)))
    train = df[(df.ts <= t1) & ~df.u.isin(hidden) & ~df.i.isin(hidden)]
    seen = np.union1d(train.u, train.i)
    assert not np.intersect1d(seen, hidden).size
    test = df[df.ts > t2]
    known = test.u.isin(seen) & test.i.isin(seen)
    parts = dict(
        train=train,
        val=df[(df.ts > t1) & (df.ts <= t2)],
        all=test,
        seen=test[known],
        new=test[~known],
        node_train=df[df.ts <= t2],
    )
    info = dict(
        cutoffs=[float(t1), float(t2)],
        hidden=len(hidden),
        unseen=len(nodes) - len(seen),
        counts={k: len(v) for k, v in parts.items()},
    )
    return parts, info


def batches(frame, size):
    src, dst, ts, y = (frame[c].to_numpy(copy=True) for c in ("u", "i", "ts", "label"))
    for j in range(0, len(src), size):
        s = slice(j, j + size)
        yield src[s], dst[s], ts[s], y[s]


def scores(pos, neg):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    p = np.r_[pos, neg]
    return dict(
        ap=float(average_precision_score(y, p)),
        auc=float(roc_auc_score(y, p)),
        acc=float(np.mean((p > 0.5) == y)),
    )


def controls(rng, pool, actual, exclude):
    # Default keeps the published reproduction's draws. Strict mode is opt-in.
    sampled = rng.choice(pool, len(actual))
    if exclude:
        if len(np.unique(pool)) < 2:
            raise ValueError("Need at least two candidate pages")
        while (same := sampled == actual).any():
            sampled[same] = rng.choice(pool, int(same.sum()))
    return sampled


@torch.no_grad()
def evaluate(net, frame, pool, args, seed, by_batch=False):
    net.eval()
    np.random.seed(seed)
    neg = controls(
        np.random.default_rng(seed),
        pool,
        frame.i.to_numpy(),
        getattr(args, "exclude_current", False),
    )
    probs, j = [], 0
    for u, v, t, _ in batches(frame, args.bs):
        p, n = net.contrast(u, v, neg[j : j + len(u)], t, args.neighbors)
        probs.append(torch.stack([p, n]))
        j += len(u)
    p, n = torch.cat(probs, dim=1).cpu().numpy()
    result = scores(p, n)
    result["same_page_controls"] = int(np.count_nonzero(neg == frame.i.to_numpy()))
    if by_batch:
        local = [scores(p[j : j + 30], n[j : j + 30]) for j in range(0, len(p), 30)]
        result["mean_batch30"] = {
            k: float(np.mean([s[k] for s in local])) for k in local[0]
        }
    return result


def fit_edges(net, train_graph, full_graph, parts, pool, out, args):
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    loss_fn = torch.nn.BCELoss()
    train = parts["train"]
    neg_pool = np.unique(train.i)
    history = []
    best, best_epoch = -1, 0
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        net.graph = train_graph
        net.train()
        seed_all(args.seed + epoch)
        running = 0.0
        for j, (u, v, t, _) in enumerate(batches(train, args.bs)):
            neg = controls(np.random, neg_pool, v, args.exclude_current)
            opt.zero_grad(set_to_none=True)
            p, n = net.contrast(u, v, neg, t, args.neighbors)
            loss = loss_fn(p, torch.ones_like(p)) + loss_fn(n, torch.zeros_like(n))
            loss.backward()
            opt.step()
            running += loss.item() * len(u)
            if j in (0, 9) or (j + 1) % 100 == 0:
                print(
                    "edge",
                    epoch,
                    "batch",
                    j + 1,
                    "elapsed",
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
        net.graph = full_graph
        val = evaluate(net, parts["val"], pool, args, args.seed + 1000)
        row = dict(
            epoch=epoch,
            loss=running / len(train),
            val=val,
            seconds=round(time.perf_counter() - start, 2),
        )
        history.append(row)
        if val["ap"] > best:
            best, best_epoch = val["ap"], epoch
            torch.save(net.state_dict(), out / "encoder.pt")
        print(row, flush=True)
        (out / "edge_history.json").write_text(json.dumps(history, indent=2))
        if epoch - best_epoch >= 3:
            break
    return best_epoch


def nodes(net, parts, out, args, device):
    # Follow learn_node.py: use only layer 1 of the frozen encoder, on source nodes.
    seed_all(222)
    net.eval()
    head = StatusHead(net.width).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=3e-4)
    hist = []
    for epoch in range(1, args.node_epochs + 1):
        head.train()
        loss_sum = 0.0
        for u, _, t, y in batches(parts["node_train"], 100):
            with torch.no_grad():
                z = net.encode(u, t, 1, args.neighbors)
            opt.zero_grad(set_to_none=True)
            y = torch.as_tensor(y.astype(np.float32), device=device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head(z), y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(u)
        hist.append(loss_sum / len(parts["node_train"]))
        print("node", epoch, hist[-1], flush=True)
    if args.node_epochs:
        torch.save(head.state_dict(), out / "classifier.pt")
    load_head(head, out)
    head.eval()
    np.random.seed(222)
    with torch.no_grad():
        p = (
            torch.cat(
                [
                    head(net.encode(u, t, 1, args.neighbors)).sigmoid()
                    for u, _, t, _ in batches(parts["all"], 100)
                ]
            )
            .cpu()
            .numpy()
        )
    labels = parts["all"].label
    auc = float(roc_auc_score(labels, p)) if labels.nunique() == 2 else None
    return dict(auc=auc, train_loss=hist)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="wikipedia", choices=["wikipedia"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--node-epochs", type=int, default=15)
    parser.add_argument("--neighbors", type=int, default=20)
    parser.add_argument("--bs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--out", type=Path, default=Path("run"))
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--exclude-current",
        action="store_true",
        help="Resample controls matching the true page",
    )
    args = parser.parse_args()
    out = args.out
    if min(args.bs, args.neighbors) < 1 or (
        not args.eval_only and min(args.epochs, args.node_epochs) < 1
    ):
        parser.error("Batch size, neighbors and training epochs must be positive")
    if not args.eval_only and any(
        (out / f).exists() for f in ("encoder.pt", "classifier.pt", "metrics.json")
    ):
        parser.error("Existing results: use a fresh --out directory or --eval-only")
    if args.eval_only and not all(
        (out / f).is_file() for f in ("encoder.pt", "classifier.pt", "metrics.json")
    ):
        parser.error(
            "Evaluation requires encoder.pt, classifier.pt and metrics.json in --out"
        )
    out.mkdir(exist_ok=True, parents=True)
    if args.eval_only:
        config = json.loads((out / "metrics.json").read_text())["config"]
        for key in ("seed", "data", "bs", "neighbors"):
            setattr(args, key, config[key])
        args.exclude_current = config.get("exclude_current", False)
        args.epochs = args.node_epochs = 0
    if args.data != "wikipedia" or args.bs <= 0 or args.neighbors <= 0:
        parser.error("Unexpected data or invalid model settings")
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    prefix = "processed/ml_" + args.data
    df = pd.read_csv(prefix + ".csv")
    edge = np.load(prefix + ".npy")
    node = np.load(prefix + "_node.npy")
    assert len(edge) == len(df) + 1 and np.array_equal(df.idx, np.arange(1, len(edge)))
    assert df.ts.is_monotonic_increasing and node.shape[1] == edge.shape[1]
    if args.data == "wikipedia":
        assert len(df) == 157474 and edge.shape[1] == 172 and len(node) == 9228
    parts, info = split(df, args.seed)
    env = dict(
        torch=str(torch.__version__),
        numpy=np.__version__,
        pandas=pd.__version__,
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    )
    print(env, info, flush=True)
    train_graph = NeighborFinder(parts["train"], len(node))
    full_graph = NeighborFinder(df, len(node))
    net = TGAT(train_graph, node, edge, depth=2, heads=2, dropout=0.1).to(device)
    pool = np.unique(df.i)
    best_epoch = None
    if args.epochs:
        best_epoch = fit_edges(net, train_graph, full_graph, parts, pool, out, args)
    load_encoder(net, out)
    net.graph = full_graph
    results = dict(config=vars(args), env=env, split=info, best_epoch=best_epoch)
    for k in ("all", "seen", "new"):
        # Match the repo's new-node negative destination pool. Seen uses seen items only.
        candidates = dict(
            all=pool, seen=np.unique(parts["train"].i), new=np.unique(parts["new"].i)
        )[k]
        results[k] = evaluate(net, parts[k], candidates, args, args.seed + 2000, True)
        print(k, results[k], flush=True)
    results["nodes"] = nodes(net, parts, out, args, device)
    if device.type == "cuda":
        results["peak_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20)
    print(results["nodes"], flush=True)
    name = "check.json" if args.eval_only else "metrics.json"
    (out / name).write_text(json.dumps(results, default=str, indent=2))


if __name__ == "__main__":
    main()
