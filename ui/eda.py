"""Day 1-2: dataset manifest, data-quality checks and exploratory figures.

Run:  python -m src.eda
Writes: data/DATASET_MANIFEST.md, reports/eda_summary.json, reports/figures/eda_*.png
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import plot_style as ps
from src.config import (
    BYTE_COLS, DATA_RAW, EDA_PATH, FIGURES_DIR, MULTICLASS_ORDER, RANDOM_SEED, RAW_FEATURES, RAW_FILES, ROOT,
)
from src.data import chronological_split, load_raw, pattern_keys

DOWNLOAD_DATE = "2026-12-14"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(df: pd.DataFrame) -> None:
    rows = []
    for cls, fname in RAW_FILES.items():
        p = DATA_RAW / fname
        sub = df[df.source_file == fname]
        rows.append(f"| `{fname}` | {cls} | {len(sub):,} | {sub[RAW_FEATURES].drop_duplicates().shape[0]:,} | "
                    f"{p.stat().st_size/1e6:.2f} MB | `{sha256(p)[:16]}…` |")
    md = f"""# Dataset manifest

| Field | Value |
|---|---|
| Dataset | **CICIoV2024** – Canadian Institute for Cybersecurity IoV dataset (2024) |
| Publisher | Canadian Institute for Cybersecurity (CIC), University of New Brunswick |
| Landing page | https://www.unb.ca/cic/datasets/iov-dataset-2024.html |
| Download location | http://cicresearch.ca/IOTDataset/CICIoV2024/ → `decimal/` (registration form required) |
| Version / representation | Public release, **decimal** representation (hexadecimal and binary versions also exist) |
| Download date | {DOWNLOAD_DATE} |
| Licence / terms | No separate licence file is published. Access is granted after a registration form; the CIC asks users to cite the paper below. Raw files are kept unchanged in `data/raw/` and are not redistributed with this project. |
| Citation | E. C. P. Neto, H. Taslimasa, S. Dadkhah, S. Iqbal, P. Xiong, T. Rahman, A. A. Ghorbani, "CICIoV2024: Advancing realistic IDS approaches against DoS and spoofing attack in IoV CAN bus," *Internet of Things*, 101209, 2024. |
| Capture | Intact inner structure of a 2019 Ford car (all ECUs) via OBD-II → USB; vehicle immobile for safety. |
| Format | CSV, one CAN frame per row: `ID, DATA_0 … DATA_7, label, category, specific_class` |
| Missing values | {int(df[RAW_FEATURES].isna().sum().sum())} |
| Session / timestamp columns | None. Each class is a separate recording stored in capture order. |

## Files

| File | Class | Rows | Unique (ID+payload) patterns | Size | SHA-256 (prefix) |
|---|---|---:|---:|---:|---|
""" + "\n".join(rows) + f"""

**Total:** {len(df):,} rows, {df[RAW_FEATURES].drop_duplicates().shape[0]:,} unique message patterns.

## Label definitions

| Column | Values | Meaning |
|---|---|---|
| `label` | BENIGN, ATTACK | Binary target |
| `category` | BENIGN, DoS, SPOOFING | Attack family |
| `specific_class` | BENIGN, DoS, GAS, RPM, SPEED, STEERING_WHEEL | Multiclass target |
"""
    (ROOT / "data" / "DATASET_MANIFEST.md").write_text(md, encoding="utf-8")


def main():
    ps.apply()
    df = load_raw()
    write_manifest(df)

    keys = pattern_keys(df)
    df["_key"] = keys.to_numpy()
    summary = {"n_rows": int(len(df)), "n_unique_patterns": int(df["_key"].nunique()),
               "missing_values": int(df[RAW_FEATURES].isna().sum().sum()), "classes": {}}

    benign_ids = set(df.loc[df.y_multi == "BENIGN", "ID"].unique())
    for cls in MULTICLASS_ORDER:
        s = df[df.y_multi == cls]
        ids = sorted(map(int, s.ID.unique()))
        summary["classes"][cls] = {
            "rows": int(len(s)), "unique_patterns": int(s["_key"].nunique()),
            "n_can_ids": len(ids), "can_ids": ids if len(ids) <= 10 else None,
            "ids_also_in_benign": None if cls == "BENIGN" else [i for i in ids if i in benign_ids],
        }
    per_key_classes = df.groupby("_key").y_multi.nunique()
    summary["patterns_with_conflicting_labels"] = int((per_key_classes > 1).sum())
    summary["n_benign_can_ids"] = len(benign_ids)

    # --- how much would the test set "leak" under each split strategy? ---
    split = chronological_split(df)
    tr_keys = set(df.loc[split == "train", "_key"])
    te = df[split == "test"]
    chrono_seen = te["_key"].isin(tr_keys).mean()
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.15, random_state=RANDOM_SEED,
                                      stratify=df.y_multi)
    rnd_seen = pd.Series(df["_key"].to_numpy()[idx_te]).isin(set(df["_key"].to_numpy()[idx_tr])).mean()
    summary["test_rows_seen_in_train"] = {"random_split": float(rnd_seen), "chronological_split": float(chrono_seen)}
    summary["split_sizes"] = split.value_counts().to_dict()
    summary["test_unseen_by_class"] = {
        c: int((~te.loc[te.y_multi == c, "_key"].isin(tr_keys)).sum()) for c in MULTICLASS_ORDER}

    # --- attack drift: which CAN IDs does each attack use in each time block? ---
    drift = {}
    for cls in MULTICLASS_ORDER[1:]:
        sub = df[df.y_multi == cls]
        drift[cls] = {sp: {int(k): int(v) for k, v in sub.loc[split[sub.index] == sp, "ID"].value_counts().items()}
                      for sp in ("train", "val", "test")}
    summary["attack_ids_by_split"] = drift

    EDA_PATH.parent.mkdir(parents=True, exist_ok=True)
    EDA_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    labels = ["Normal", "DoS", "Spoof: GAS", "Spoof: RPM", "Spoof: SPEED", "Spoof: STEERING"]
    colors = [ps.CLASS_COLORS[c] for c in MULTICLASS_ORDER]

    # Figure 1: rows vs unique patterns (two panels, one scale each)
    import matplotlib.pyplot as plt
    rows = [summary["classes"][c]["rows"] for c in MULTICLASS_ORDER]
    uniq = [summary["classes"][c]["unique_patterns"] for c in MULTICLASS_ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, vals, title in ((axes[0], rows, "Rows recorded (log scale)"),
                            (axes[1], uniq, "Distinct ID+payload patterns (log scale)")):
        y = np.arange(len(labels))[::-1]
        ax.barh(y, vals, color=colors, height=0.62)
        ax.set_xscale("log")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        for yi, v in zip(y, vals):
            ax.text(v * 1.15, yi, f"{v:,}", va="center", fontsize=9, color=ps.INK)
        ax.set_xlim(1, max(vals) * 12)
    axes[0].set_yticks(np.arange(len(labels))[::-1], labels)
    fig.suptitle("1.4 million messages, but only ~3.6 thousand distinct ones", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    ps.save(fig, FIGURES_DIR / "eda_class_counts.png")

    # Figure 2: which CAN IDs does each class use?
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for i, cls in enumerate(MULTICLASS_ORDER):
        ids = df.loc[df.y_multi == cls, "ID"].unique()
        yv = len(MULTICLASS_ORDER) - 1 - i
        ax.scatter(ids, np.full(len(ids), yv), s=46 if cls != "BENIGN" else 22, color=ps.CLASS_COLORS[cls],
                   edgecolor="white", linewidth=1.2, zorder=3)
        if cls != "BENIGN":
            ids_sorted = sorted(ids)
            for k, v in enumerate(ids_sorted):
                if len(ids_sorted) == 1:
                    off, ha = (0, 8), "center"
                else:  # two IDs close together: push the labels apart
                    off, ha = ((-6, 8), "right") if k == 0 else ((6, 8), "left")
                ax.annotate(f"{v}", (v, yv), xytext=off, textcoords="offset points", ha=ha,
                            fontsize=8, color=ps.INK)
    ax.set_yticks(range(len(labels))[::-1], labels)
    ax.set_xlabel("CAN identifier (decimal)")
    ax.set_ylim(-0.6, len(labels) - 0.3)
    ax.set_title("Attack messages use CAN IDs that normal traffic never uses")
    ps.save(fig, FIGURES_DIR / "eda_can_id_map.png")

    # Figure 3: leakage under random vs chronological split
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    vals = [rnd_seen * 100, chrono_seen * 100]
    names = ["Random 85/15 split", "Chronological blocks (ours)"]
    ax.barh([1, 0], vals, color=ps.CATEGORICAL[0], height=0.5)
    for yv, v in zip([1, 0], vals):
        ax.text(v - 1, yv, f"{v:.2f} %", va="center", ha="right", color="white", fontsize=10, fontweight="bold")
    ax.set_yticks([1, 0], names)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of test rows whose exact message already appears in training")
    ax.grid(axis="y", visible=False)
    ax.set_title("A random split hides almost no new patterns from the model")
    ps.save(fig, FIGURES_DIR / "eda_split_leakage.png")

    # Figure 4: the split diagram
    fig, ax = plt.subplots(figsize=(10, 3.2))
    seg_colors = {"Train 70 %": ps.SEQ_BLUE[2], "Validation 15 %": ps.SEQ_BLUE[4], "Test 15 %": ps.SEQ_BLUE[6]}
    for i, cls in enumerate(MULTICLASS_ORDER):
        yv = len(MULTICLASS_ORDER) - 1 - i
        ax.broken_barh([(0, 69.8), (70.2, 14.6), (85.2, 14.8)], (yv - 0.32, 0.64),
                       facecolors=list(seg_colors.values()))
        n = summary["classes"][cls]["rows"]
        ax.text(101, yv, f"{n:,} rows", va="center", fontsize=8.5, color=ps.INK2)
    for x, (name, _) in zip([35, 77.5, 92.5], seg_colors.items()):
        ax.text(x, len(labels) - 0.35, name, ha="center", fontsize=9.5, fontweight="bold", color=ps.INK)
    ax.set_yticks(range(len(labels))[::-1], labels)
    ax.set_xlim(0, 112)
    ax.set_ylim(-0.6, len(labels) + 0.1)
    ax.set_xticks([0, 70, 85, 100], ["start of\nrecording", "70 %", "85 %", "end of\nrecording"])
    ax.grid(False)
    ax.set_title("Each recording is cut into consecutive, non-overlapping time blocks", pad=14)
    ps.save(fig, FIGURES_DIR / "eda_split_diagram.png")

    # Figure 6: attack drift – CAN ID used along each attack recording
    # emphasis encoding: ID 513 (the ID two attacks switch to) in one accent, every other ID in grey.
    # Colour here means "CAN ID", not "class", so class colours are deliberately not reused.
    id_color = {291: "#6b7785", 476: "#6b7785", 344: "#6b7785", 128: "#6b7785", 513: "#6a4ce2"}
    atk = MULTICLASS_ORDER[1:]
    fig, ax = plt.subplots(figsize=(10, 3.3))
    for i, cls in enumerate(atk):
        sub = df[df.y_multi == cls].sort_values("row_in_file")
        n = len(sub)
        pos = (np.arange(n) / n * 100)
        bins = np.minimum((pos).astype(int), 99)
        major = pd.Series(sub.ID.to_numpy()).groupby(bins).agg(lambda s_: s_.value_counts().index[0])
        yv = len(atk) - 1 - i
        # draw runs of the same majority ID
        runs, start = [], 0
        vals = major.reindex(range(100)).ffill().to_numpy()
        for k in range(1, 101):
            if k == 100 or vals[k] != vals[start]:
                runs.append((start, k, int(vals[start])))
                start = k
        for a, b_, cid in runs:
            ax.broken_barh([(a + 0.15, b_ - a - 0.3)], (yv - 0.3, 0.6), facecolors=id_color[cid])
            if b_ - a >= 6:
                ax.text((a + b_) / 2, yv, f"ID {cid}", ha="center", va="center", fontsize=8.5,
                        color="white", fontweight="bold")
    for x, lab in ((70, "70 %"), (85, "85 %")):
        ax.axvline(x, color=ps.INK, lw=1)
        ax.text(x + 0.5, len(atk) - 0.45, lab, fontsize=8.5, color=ps.INK)
    ax.text(35, len(atk) - 0.45, "train", ha="center", fontsize=9, color=ps.INK2)
    ax.text(77.5, len(atk) - 0.45, "val", ha="center", fontsize=9, color=ps.INK2)
    ax.text(92.5, len(atk) - 0.45, "test", ha="center", fontsize=9, color=ps.INK2)
    ax.set_yticks(range(len(atk))[::-1], labels[1:])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(atk) - 0.1)
    ax.set_xlabel("Position in the attack recording (%)")
    ax.grid(False)
    ax.set_title("The RPM and SPEED attacks switch to CAN ID 513 late in their recordings", pad=10)
    ps.save(fig, FIGURES_DIR / "eda_attack_drift.png")

    # Figure 5: payload signature per class (mean byte value)
    prof = df.groupby("y_multi")[BYTE_COLS].mean().loc[MULTICLASS_ORDER]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fe"] + ps.SEQ_BLUE)
    fig, ax = plt.subplots(figsize=(8.6, 3.3))
    im = ax.imshow(prof.to_numpy(), cmap=cmap, aspect="auto", vmin=0, vmax=255)
    for (r, c), v in np.ndenumerate(prof.to_numpy()):
        ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=8.5,
                color="white" if v > 140 else ps.INK)
    ax.set_xticks(range(8), [f"Byte {i}" for i in range(8)])
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Mean byte value (0–255)")
    cb.outline.set_visible(False)
    ax.set_title("Every message type has its own payload fingerprint")
    ps.save(fig, FIGURES_DIR / "eda_payload_profile.png")

    print(json.dumps({k: v for k, v in summary.items() if k != "classes"}, indent=2))


if __name__ == "__main__":
    main()
