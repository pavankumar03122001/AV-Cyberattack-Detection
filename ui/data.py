"""Loading the raw CICIoV2024 files and making the chronological split."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import BENIGN, DATA_RAW, RAW_FEATURES, RAW_FILES, SPLIT_FRACTIONS


def load_raw(raw_dir=DATA_RAW) -> pd.DataFrame:
    """Read the six decimal CSV files (one recording per class) into one table.

    Adds:
      * ``source_file`` – which recording a row came from (bookkeeping only,
        never a model input because it would reveal the answer);
      * ``row_in_file`` – original position, i.e. the capture order;
      * ``y_multi`` / ``y_binary`` – the two targets.
    """
    frames = []
    for cls, fname in RAW_FILES.items():
        path = raw_dir / fname
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Download the CICIoV2024 'decimal' files into data/raw/ "
                "(see data/DATASET_MANIFEST.md)."
            )
        d = pd.read_csv(path)
        d["source_file"] = fname
        d["row_in_file"] = np.arange(len(d))
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["y_multi"] = df["specific_class"].astype(str)
    df["y_binary"] = np.where(df["y_multi"] == BENIGN, "NORMAL", "ATTACK")
    return df


def chronological_split(df: pd.DataFrame, fractions=SPLIT_FRACTIONS) -> pd.Series:
    """Split every recording into three *consecutive, non-overlapping* time blocks.

    The dataset has no timestamps or session IDs, but each file is stored in
    capture order.  Taking the first 70 % of every file for training, the next
    15 % for validation and the last 15 % for testing:
      * keeps every class represented in every split (one file = one class);
      * makes the test set "the future" relative to training, so the model is
        tested on payload patterns it may never have seen;
      * avoids the leakage of a random split, where copies of the same frame
        land in both training and test sets.
    """
    f_train, f_val, _ = fractions
    split = pd.Series("", index=df.index, dtype=object)
    for _, sub in df.groupby("source_file"):
        idx = sub.sort_values("row_in_file").index.to_numpy()   # capture order
        n = len(idx)
        a, b = int(n * f_train), int(n * (f_train + f_val))
        split.loc[idx[:a]] = "train"
        split.loc[idx[a:b]] = "val"
        split.loc[idx[b:]] = "test"
    return split


def pattern_keys(df: pd.DataFrame) -> pd.Series:
    """A hashable key for each (ID, 8 bytes) message pattern."""
    return pd.util.hash_pandas_object(df[RAW_FEATURES], index=False)
