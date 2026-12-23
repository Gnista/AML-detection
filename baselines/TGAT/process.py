"""Build Wikipedia feature tables. Node 0 and event 0 are reserved for padding."""

from pathlib import Path

import numpy as np
import pandas as pd


def reindex(events):
    table = events.copy()
    offset = 1
    for column in ("u", "i"):
        values = np.unique(table[column])
        if not np.array_equal(values, np.arange(len(values))):
            raise ValueError(f"{column} IDs must be dense and zero-based")
        table[column] += offset
        offset += len(values)
    table["idx"] = np.arange(1, len(table) + 1)
    return table


def prepare(source=Path("data/wikipedia.csv"), directory=Path("processed")):
    # The original header uses one field for all 172 features. Avoid reading
    # timestamps through float32 or quantizing the historical cutoff.
    fields = ["u", "i", "ts", "label"]
    columns = fields + [f"x{i}" for i in range(172)]
    frame = pd.read_csv(
        source,
        skiprows=1,
        header=None,
        names=columns,
        index_col=False,
        float_precision="round_trip",
    )
    if len(frame) != 157474 or not frame.ts.is_monotonic_increasing:
        raise ValueError("Unexpected or unsorted JODIE Wikipedia data")
    if frame.isna().any().any() or not frame.label.isin([0, 1]).all():
        raise ValueError("Missing value or invalid target")
    table = reindex(frame[fields])
    features = np.zeros((len(table) + 1, 172), dtype="float32")
    features[1:] = frame.iloc[:, 4:].to_numpy(dtype=np.float32)
    if not np.isfinite(features).all() or table.i.max() != 9227:
        raise ValueError("Invalid Wikipedia features or node count")
    directory.mkdir(exist_ok=True, parents=True)
    table.to_csv(directory / "ml_wikipedia.csv", index=False, lineterminator="\n")
    np.save(directory / "ml_wikipedia.npy", features)
    np.save(directory / "ml_wikipedia_node.npy", np.zeros((9228, 172), dtype="float32"))
    print(
        f"Prepared {len(table):,} events, {table.u.nunique()} users and {table.i.nunique()} pages"
    )


if __name__ == "__main__":
    prepare()
