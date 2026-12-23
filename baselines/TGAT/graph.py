"""Batched version of TGAT's uniform temporal neighborhood sampler."""

import numpy as np


class NeighborFinder:
    def __init__(self, df, n_nodes):
        # The original graph is bidirectional. Retain repeated interactions.
        src = np.r_[df.u, df.i]
        dst = np.r_[df.i, df.u]
        ts = np.tile(df.ts.to_numpy(), 2).astype(np.float64)
        idx = np.tile(df.idx.to_numpy(), 2)
        order = np.lexsort((idx, ts, src))
        self.offsets = np.r_[0, np.bincount(src, minlength=n_nodes).cumsum()]
        # Index zero is the sentinel used by empty rows.
        self.nodes = np.r_[0, dst[order]].astype(np.int64)
        self.edges = np.r_[0, idx[order]].astype(np.int64)
        self.times = np.r_[0.0, ts[order]]
        self.steps = int(np.diff(self.offsets).max()).bit_length()

    def bounds(self, nodes, times):
        # Parallel lower_bound inside each row. Returned slices are [start, end).
        start = self.offsets[nodes] + 1
        lo = start.copy()
        hi = self.offsets[nodes + 1] + 1
        for _ in range(self.steps):
            mid = (lo + hi) // 2
            before = self.times[np.minimum(mid, len(self.times) - 1)] < times
            lo = np.where((lo < hi) & before, mid + 1, lo)
            hi = np.where(before, hi, mid)
        return start, lo

    def find_before(self, node, time):
        a, b = self.bounds(np.array([node]), np.array([time]))
        s = slice(a[0], b[0])
        return self.nodes[s], self.edges[s], self.times[s]

    def get_temporal_neighbor(self, src_idx_l, cut_time_l, num_neighbors=20):
        start, stop = self.bounds(np.asarray(src_idx_l), np.asarray(cut_time_l))
        count = (stop - start)[:, None]
        draws = np.random.random((len(start), num_neighbors))
        pick = (draws * count).astype(np.int64) + start[:, None]
        pick[count[:, 0] == 0] = 0
        pick.sort(axis=1)
        return self.nodes[pick], self.edges[pick], self.times[pick]
