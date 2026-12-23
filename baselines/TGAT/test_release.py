"""Small, offline release checks. Synthetic events only."""

from argparse import Namespace
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from aml_eval import features, summarize
from checkpoints import load_encoder
from graph import NeighborFinder
from model import TGAT
from reproduce import verify
from run import batches, controls, fit_edges, nodes, seed_all, split


class ReleaseTests(unittest.TestCase):
    def test_negative_policy(self):
        true = np.tile([4, 5], 100)
        pool = np.array([4, 5])
        rng = np.random.default_rng
        np.testing.assert_array_equal(
            controls(rng(3), pool, true, False), rng(3).choice(pool, 200)
        )
        self.assertTrue((controls(rng(3), pool, true, True) != true).all())
        with self.assertRaises(ValueError):
            controls(rng(3), pool[:1], true, True)

    def test_statistics_exclude_same_timestamp(self):
        frame = pd.DataFrame(
            dict(
                u=[1, 1, 1, 1],
                i=[2, 2, 2, 2],
                ts=[5.0, 8.0, 8.0, 9.0],
                idx=[1, 2, 3, 4],
            )
        )
        stats = features(NeighborFinder(frame, 3), frame)
        np.testing.assert_allclose(stats[:, 0], np.log1p([0, 1, 1, 3]))
        np.testing.assert_allclose(stats[:, 1], np.log1p([0, 3, 3, 1]))
        np.testing.assert_array_equal(stats[:, 2], [1, 0, 0, 0])

    def test_topk_preserves_input_order(self):
        result = summarize(np.arange(22) % 2, np.ones(22))
        self.assertEqual(result["hits"], {20: 10})
        self.assertEqual(result["ties"], {20: 22})

    def test_digest_rejects_invalid_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.csv"
            p.write_bytes(b"x")
            with self.assertRaises(ValueError):
                verify(p, "0" * 64)

    def test_training_roundtrip(self):
        seed_all(42)
        torch.set_num_threads(2)
        t = np.arange(150)
        frame = pd.DataFrame(
            dict(
                u=(t % 10) + 1,
                i=(t % 7) + 11,
                idx=t + 1,
                ts=t * 1.0,
                label=(t % 4 == 0).astype(int),
            )
        )
        self.assertEqual([len(b[0]) for b in batches(frame, 149)], [149, 1])
        parts, _ = split(frame, 42)
        graph = NeighborFinder(frame, 18)
        train = NeighborFinder(parts["train"], 18)
        edge = np.random.randn(151, 4).astype(np.float32)
        edge[0] = 0
        model = TGAT(train, np.zeros((18, 4)), edge)
        args = Namespace(
            neighbors=3, bs=16, seed=42, epochs=1, node_epochs=1, exclude_current=True
        )
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            self.assertEqual(
                fit_edges(model, train, graph, parts, np.unique(frame.i), folder, args),
                1,
            )
            load_encoder(model, folder)
            metrics = nodes(model, parts, folder, args, "cpu")
            rebuilt = TGAT(graph, np.zeros((18, 4)), edge)
            load_encoder(rebuilt, folder)
            args.node_epochs = 0
            self.assertEqual(
                metrics["auc"], nodes(rebuilt, parts, folder, args, "cpu")["auc"]
            )
            self.assertTrue(np.isfinite(metrics["auc"]))


if __name__ == "__main__":
    unittest.main()
