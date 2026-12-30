"""Day 6: build demonstration files from the HELD-OUT TEST block only.

Run:  python -m src.make_samples
Writes data/samples/*.csv – small files a user can upload to the app.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import BYTE_COLS, DATA_PROCESSED, DATA_SAMPLES, RAW_FEATURES

LABELS = ["label", "category", "specific_class"]


def main():
    DATA_SAMPLES.mkdir(parents=True, exist_ok=True)
    te = pd.read_csv(DATA_PROCESSED / "test_heldout.csv.gz")
    by = {c: g.sort_values("row_in_file") for c, g in te.groupby("specific_class")}

    # 1) Mixed recording: a stretch of normal traffic with five attack bursts injected,
    #    each burst being consecutive frames from that attack's held-out block.
    benign = by["BENIGN"].iloc[20_000:26_000]
    bursts = [(900, "DoS", 600), (2100, "GAS", 300), (3100, "RPM", 500), (4100, "SPEED", 400),
              (5100, "STEERING_WHEEL", 400)]
    parts, cursor = [], 0
    for pos, cls, n in bursts:
        parts.append(benign.iloc[cursor:pos])
        src = by[cls]
        start = len(src) // 2 - n // 2          # middle of the held-out block
        parts.append(src.iloc[start:start + n])
        cursor = pos
    parts.append(benign.iloc[cursor:])
    mixed = pd.concat(parts)[RAW_FEATURES + LABELS].reset_index(drop=True)
    mixed.to_csv(DATA_SAMPLES / "demo_mixed_traffic_labelled.csv", index=False)
    mixed[RAW_FEATURES].to_csv(DATA_SAMPLES / "demo_mixed_traffic.csv", index=False)

    # 2) Normal traffic only (expected: no or very few alerts)
    by["BENIGN"].iloc[60_000:63_000][RAW_FEATURES].to_csv(DATA_SAMPLES / "demo_normal_only.csv", index=False)

    # 3) The same kind of data written in hexadecimal (as CAN tools often export it)
    hx = mixed.iloc[800:1100][RAW_FEATURES].copy()
    hx["ID"] = hx["ID"].map(lambda v: f"{v:03X}")
    for c in BYTE_COLS:
        hx[c] = hx[c].map(lambda v: f"{v:02X}")
    hx.to_csv(DATA_SAMPLES / "demo_hex_format.csv", index=False)

    # 4) A file with typical data-quality problems (to show validation messages)
    bad = mixed.iloc[880:910][RAW_FEATURES].astype(object).reset_index(drop=True)
    bad.loc[3, "DATA_3"] = np.nan          # missing byte
    bad.loc[7, "DATA_1"] = "abc"           # text instead of a number
    bad.loc[11, "DATA_5"] = 300            # byte larger than 255
    bad.loc[15, "ID"] = 5000               # extended / invalid identifier
    bad.loc[19, "DATA_0"] = 12.5           # not a whole number
    bad.loc[23, "DATA_7"] = -4             # negative byte
    bad.to_csv(DATA_SAMPLES / "demo_with_problems.csv", index=False)

    # 5) A file with the wrong columns (fatal error)
    pd.DataFrame({"timestamp": [0.01, 0.02], "can_id": [291, 513], "payload": ["0001", "FF00"]}).to_csv(
        DATA_SAMPLES / "demo_wrong_columns.csv", index=False)

    # 6) Blank template
    pd.DataFrame([[65, 96, 0, 0, 0, 0, 0, 0, 0], [1068, 132, 13, 160, 0, 0, 0, 0, 0],
                  [291, 3, 3, 0, 9, 7, 3, 7, 4]], columns=RAW_FEATURES).to_csv(
        DATA_SAMPLES / "template.csv", index=False)

    for p in sorted(DATA_SAMPLES.glob("*.csv")):
        print(f"{p.name:40s} {sum(1 for _ in open(p)) - 1:>6} rows")


if __name__ == "__main__":
    main()
