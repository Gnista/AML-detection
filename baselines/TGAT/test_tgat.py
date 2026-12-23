"""Regression tests for the temporal boundary, features, splits and batch shape."""

import unittest

import numpy as np
import pandas as pd
import torch

from graph import NeighborFinder
from model import TGAT
from process import reindex
from run import split


class TestTGAT(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            dict(
                u=[1, 1, 1, 2],
                i=[3, 4, 3, 4],
                ts=[20.0, 10.0, 20.0, 30.0],
                idx=[1, 2, 3, 4],
                label=0,
            )
        )
        self.graph = NeighborFinder(self.df, 6)

    def test_strict_cutoff_and_duplicates(self):
        for t, expected in [(10, []), (11, [2]), (20, [2]), (21, [2, 1, 3])]:
            self.assertEqual(self.graph.find_before(1, t)[1].tolist(), expected)
        self.assertEqual(self.graph.find_before(3, 21)[0].tolist(), [1, 1])

    def test_sampling(self):
        n, e, t = self.graph.get_temporal_neighbor(
            np.array([1, 1, 2, 5]), np.array([10, 20, 31, 50]), 4
        )
        np.testing.assert_array_equal(n[:, 0], [0, 4, 4, 0])
        np.testing.assert_array_equal(e[:, 0], [0, 2, 4, 0])
        np.testing.assert_array_equal(t[:, 0], [0.0, 10.0, 30.0, 0.0])
        self.assertTrue((e == e[:, 0:1]).all())

    def test_batch_bounds_against_brute_force(self):
        rng = np.random.default_rng(42)
        df = pd.DataFrame(
            dict(
                u=rng.integers(1, 13, 400),
                i=rng.integers(13, 20, 400),
                ts=rng.integers(0, 25, 400),
                idx=np.arange(1, 401),
            )
        )
        finder = NeighborFinder(df, 21)
        nodes, times = rng.integers(0, 21, 500), rng.integers(-1, 28, 500)
        a, b = finder.bounds(nodes, times)
        for j, (n, t) in enumerate(zip(nodes, times)):
            ids = (
                np.flatnonzero(
                    ((df.u.values == n) | (df.i.values == n)) & (df.ts.values < t)
                )
                + 1
            )
            np.testing.assert_array_equal(np.sort(finder.edges[a[j] : b[j]]), ids)

    def test_no_current_edge_features_and_singleton(self):
        torch.manual_seed(2020)
        edge = np.arange(20).reshape(5, 4).astype(np.float32)
        edge[0] = 0
        net = TGAT(self.graph, np.zeros((6, 4)), edge, depth=2, heads=2).eval()

        def embed(t):
            return net.encode(np.array([1]), np.array([t]), 2, 3)

        with torch.no_grad():
            empty = embed(1.0)
            self.assertEqual(tuple(empty.shape), (1, 4))
            torch.testing.assert_close(empty, embed(10.0))
            z = embed(20.0)
            net.events[[1, 3, 4]] += 123
            torch.testing.assert_close(z, embed(20.0))
            net.events[2] += 23
            self.assertFalse(torch.allclose(z, embed(20.0)))

    def test_id_offset_and_split(self):
        df = pd.DataFrame(
            dict(
                u=np.arange(120) % 10,
                i=np.arange(120) % 7,
                ts=np.arange(120),
                idx=np.arange(120),
                label=0,
            )
        )
        df = reindex(df)
        self.assertEqual((df.u.min(), df.i.min(), df.idx.min()), (1, 11, 1))
        p, info = split(df, 2020)
        self.assertTrue(
            p["train"].ts.max()
            < p["val"].ts.min()
            <= p["val"].ts.max()
            < p["all"].ts.min()
        )
        seen = set(p["train"].u) | set(p["train"].i)
        self.assertTrue(
            all(u in seen and v in seen for u, v in zip(p["seen"].u, p["seen"].i))
        )
        self.assertTrue(
            all(u not in seen or v not in seen for u, v in zip(p["new"].u, p["new"].i))
        )
        self.assertEqual(len(p["all"]), len(p["new"]) + len(p["seen"]))


if __name__ == "__main__":
    unittest.main()
