"""Day 3-4: train candidates, select on validation, evaluate once on the held-out test set.

Run:  python -m src.train
Writes:
  models/detector_bundle.joblib       – selected binary + multiclass pipelines and the explanation profile
  reports/metrics.json                – every number shown in the app and the reports
  reports/evaluation_report.md        – human-readable evaluation
  reports/figures/model_*.png         – evaluation figures
  data/processed/split_index.csv      – exactly which rows went to train / validation / test
  data/processed/test_heldout.csv.gz  – the untouched held-out test block
"""
from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import plot_style as ps
from src.config import (
    ALERT_THRESHOLD, DATA_PROCESSED, FIGURES_DIR, METRICS_PATH, MODEL_BUNDLE_PATH,
    MULTICLASS_ORDER, RANDOM_SEED, RAW_FEATURES, REPORTS_DIR,
)
from src.data import chronological_split, load_raw
from src.detector import pattern_strings
from src.preprocessing import PayloadFeatureBuilder

np.random.seed(RANDOM_SEED)


# ----------------------------------------------------------------------------
# Candidate models
# ----------------------------------------------------------------------------
def candidates():
    """(name, family, pipeline, description-of-settings, complexity rank)."""
    out = [
        ("Majority-class baseline", "baseline",
         Pipeline([("features", PayloadFeatureBuilder(use_engineered=False)),
                   ("model", DummyClassifier(strategy="most_frequent"))]),
         {"strategy": "always predict the most common class"}, 0),
        ("ID-only tree (shortcut check)", "diagnostic",
         Pipeline([("features", PayloadFeatureBuilder(id_only=True)),
                   ("model", DecisionTreeClassifier(random_state=RANDOM_SEED))]),
         {"inputs": "CAN ID only"}, 0),
    ]
    for eng in (False, True):
        fs = "raw + engineered" if eng else "raw"
        for depth in (6, 12, None):
            for cw in (None, "balanced"):
                out.append(("Decision Tree", "dt",
                            Pipeline([("features", PayloadFeatureBuilder(use_engineered=eng)),
                                      ("model", DecisionTreeClassifier(max_depth=depth, class_weight=cw,
                                                                       random_state=RANDOM_SEED))]),
                            {"features": fs, "max_depth": depth, "class_weight": cw},
                            (depth or 99) + (0.5 if eng else 0) + (0.1 if cw else 0)))
        for depth in (12, None):
            for cw in (None, "balanced_subsample"):
                out.append(("Random Forest", "rf",
                            Pipeline([("features", PayloadFeatureBuilder(use_engineered=eng)),
                                      ("model", RandomForestClassifier(
                                          n_estimators=100, max_depth=depth, class_weight=cw,
                                          n_jobs=-1, random_state=RANDOM_SEED))]),
                            {"features": fs, "n_estimators": 100, "max_depth": depth, "class_weight": cw},
                            100 + (depth or 99) + (0.5 if eng else 0) + (0.1 if cw else 0)))
    return out


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def brier(proba, y, classes):
    onehot = (np.asarray(y)[:, None] == np.asarray(classes)[None, :]).astype(float)
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def binary_metrics(y_true, score, thr=ALERT_THRESHOLD):
    y = (np.asarray(y_true) == "ATTACK").astype(int)
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": int(len(y)), "accuracy": float((tp + tn) / len(y)),
        "precision": float(prec), "recall": float(rec),
        "f1": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],  # rows = true NORMAL, ATTACK
    }


def multi_metrics(y_true, y_pred):
    present = [c for c in MULTICLASS_ORDER if c in set(y_true)]
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=present, zero_division=0)
    benign_true = np.asarray(y_true) == "BENIGN"
    fpr = float(np.mean(np.asarray(y_pred)[benign_true] != "BENIGN")) if benign_true.any() else None
    return {
        "n": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)),
        "false_positive_rate": fpr,
        "per_class": {c: {"precision": float(pi), "recall": float(ri), "f1": float(fi), "support": int(si)}
                      for c, pi, ri, fi, si in zip(present, p, r, f, s)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=MULTICLASS_ORDER).tolist(),
    }


def attack_score(pipe, X):
    classes = list(pipe.classes_)
    proba = pipe.predict_proba(X)
    return proba[:, classes.index("ATTACK")] if "ATTACK" in classes else np.zeros(len(X))


def n_nodes(pipe):
    m = pipe.named_steps["model"]
    if hasattr(m, "tree_"):
        return int(m.tree_.node_count)
    if hasattr(m, "estimators_"):
        return int(sum(e.tree_.node_count for e in m.estimators_))
    return 0


# ----------------------------------------------------------------------------
def main():
    t_start = time.time()
    ps.apply()
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading raw data …")
    df = load_raw()
    df["split"] = chronological_split(df).to_numpy()
    df["pattern"] = pattern_strings(df).to_numpy()

    # bookkeeping: exactly which rows went where
    idx = (df.groupby(["source_file", "split"]).row_in_file.agg(["min", "max", "count"])
           .reset_index().rename(columns={"min": "first_row", "max": "last_row", "count": "rows"}))
    idx.to_csv(DATA_PROCESSED / "split_index.csv", index=False)

    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    te[RAW_FEATURES + ["label", "category", "specific_class", "source_file", "row_in_file"]].to_csv(
        DATA_PROCESSED / "test_heldout.csv.gz", index=False, compression="gzip")

    train_patterns = set(tr["pattern"])
    va_unseen = ~va["pattern"].isin(train_patterns).to_numpy()
    te_unseen = ~te["pattern"].isin(train_patterns).to_numpy()
    print(f"train={len(tr):,} val={len(va):,} test={len(te):,} | unseen patterns: "
          f"val={va_unseen.sum():,} test={te_unseen.sum():,}")

    Xtr, Xva, Xte = tr[RAW_FEATURES], va[RAW_FEATURES], te[RAW_FEATURES]

    # ------------------------------------------------------------------
    # 1) Fit every candidate on TRAIN, score on VALIDATION
    # ------------------------------------------------------------------
    results = {"binary": [], "multiclass": []}
    fitted = {"binary": [], "multiclass": []}
    for task, ytr, yva in (("binary", tr.y_binary, va.y_binary), ("multiclass", tr.y_multi, va.y_multi)):
        for name, fam, pipe, params, complexity in candidates():
            t0 = time.time()
            pipe.fit(Xtr, ytr)
            fit_s = time.time() - t0
            if task == "binary":
                s = attack_score(pipe, Xva)
                full, unseen = binary_metrics(yva, s), binary_metrics(yva[va_unseen], s[va_unseen])
                primary, gen = full["f1"], unseen["f1"]
                prob = np.column_stack([1 - s, s])
                br = brier(prob, yva.to_numpy(), ["NORMAL", "ATTACK"])
            else:
                proba = pipe.predict_proba(Xva)
                pred = np.asarray(pipe.classes_)[proba.argmax(1)]
                full, unseen = multi_metrics(yva.to_numpy(), pred), multi_metrics(
                    yva.to_numpy()[va_unseen], pred[va_unseen])
                primary, gen = full["macro_f1"], unseen["macro_f1"]
                br = brier(proba, yva.to_numpy(), list(pipe.classes_))
            rec = {"name": name, "family": fam, "params": {k: str(v) for k, v in params.items()},
                   "complexity": complexity, "fit_seconds": round(fit_s, 2), "n_nodes": n_nodes(pipe),
                   "val_primary": primary, "val_unseen_primary": gen, "val_brier": br,
                   "val_fpr": full["false_positive_rate"]}
            results[task].append(rec)
            fitted[task].append(pipe)
            print(f"[{task:10s}] {name:30s} {str(params):95s} val={primary:.5f} unseen={gen:.5f} "
                  f"brier={br:.5f} fpr={full['false_positive_rate']:.6f} ({fit_s:.1f}s)")

    # ------------------------------------------------------------------
    # 2) Select on VALIDATION only
    #    primary metric -> generalisation to unseen patterns -> score quality (Brier)
    #    -> fewer false alarms -> simpler model
    # ------------------------------------------------------------------
    def key(r):
        return (-round(r["val_primary"], 4), -round(r["val_unseen_primary"], 4), round(r["val_brier"], 5),
                round(r["val_fpr"], 6), r["complexity"])

    selection = {}
    for task in results:
        best = {}
        for fam in ("dt", "rf"):
            idxs = [i for i, r in enumerate(results[task]) if r["family"] == fam]
            best[fam] = min(idxs, key=lambda i: key(results[task][i]))
        winner = min(best.values(), key=lambda i: key(results[task][i]))
        base = next(i for i, r in enumerate(results[task]) if r["family"] == "baseline")
        diag = next(i for i, r in enumerate(results[task]) if r["family"] == "diagnostic")
        selection[task] = {"best_dt": best["dt"], "best_rf": best["rf"], "selected": winner,
                           "baseline": base, "diagnostic": diag}
        print(f"{task}: selected #{winner} {results[task][winner]['name']} {results[task][winner]['params']}")

    # ------------------------------------------------------------------
    # 3) Freeze the chosen settings, refit on TRAIN + VALIDATION, evaluate ONCE on TEST
    #    (standard practice: the validation block has done its job of choosing settings;
    #     adding it to the final fit lets the model see the most recent behaviour.)
    # ------------------------------------------------------------------
    trva = pd.concat([tr, va])
    Xtrva = trva[RAW_FEATURES]
    final_patterns = set(trva["pattern"])
    te_unseen_final = ~te["pattern"].isin(final_patterns).to_numpy()
    print(f"final fit on train+val = {len(trva):,} rows | test rows never seen: {te_unseen_final.sum():,}")

    roles = ("baseline", "diagnostic", "best_dt", "best_rf")
    labels = {"baseline": "Majority-class baseline", "diagnostic": "ID-only tree (shortcut check)",
              "best_dt": "Decision Tree", "best_rf": "Random Forest"}
    final, test_eval, sel_role = {"binary": {}, "multiclass": {}}, {"binary": {}, "multiclass": {}}, {}
    for task, ycol in (("binary", "y_binary"), ("multiclass", "y_multi")):
        sel_role[task] = "best_dt" if selection[task]["selected"] == selection[task]["best_dt"] else "best_rf"
        for role in roles:
            i = selection[task][role]
            pipe = clone(fitted[task][i]).fit(Xtrva, trva[ycol])
            final[task][role] = pipe
            if task == "binary":
                s_ = attack_score(pipe, Xte)
                full = binary_metrics(te.y_binary, s_)
                unseen = binary_metrics(te.y_binary[te_unseen_final], s_[te_unseen_final])
            else:
                pred = pipe.predict(Xte)
                full = multi_metrics(te.y_multi.to_numpy(), pred)
                unseen = multi_metrics(te.y_multi.to_numpy()[te_unseen_final], pred[te_unseen_final])
            test_eval[task][role] = {"label": labels[role], "params": results[task][i]["params"],
                                     "selected": role == sel_role[task], "test": full, "test_unseen": unseen}
            print(f"TEST [{task}] {labels[role]:30s} "
                  + (f"F1={full['f1']:.5f} unseenF1={unseen['f1']:.5f} FPR={full['false_positive_rate']:.6f}"
                     if task == "binary" else
                     f"macroF1={full['macro_f1']:.5f} unseen={unseen['macro_f1']:.5f}"))

    sel_bin = final["binary"][sel_role["binary"]]
    sel_multi = final["multiclass"][sel_role["multiclass"]]

    # Transparency check: the SAME selected settings fitted on TRAIN only (no refit) scored on TEST.
    # Shows how much of the final result comes from seeing the validation block's newer attack behaviour.
    train_only = {}
    for task in ("binary", "multiclass"):
        pipe = fitted[task][selection[task]["selected"]]
        if task == "binary":
            s_ = attack_score(pipe, Xte)
            train_only[task] = {"test": binary_metrics(te.y_binary, s_),
                                "test_unseen": binary_metrics(te.y_binary[te_unseen], s_[te_unseen])}
        else:
            pred = pipe.predict(Xte)
            train_only[task] = {"test": multi_metrics(te.y_multi.to_numpy(), pred),
                                "test_unseen": multi_metrics(te.y_multi.to_numpy()[te_unseen], pred[te_unseen])}
    print("train-only check:", train_only["binary"]["test"]["f1"], train_only["multiclass"]["test"]["macro_f1"])

    # Sensitivity check: what a careless random split would have reported for the same settings
    from sklearn.model_selection import train_test_split
    ia, ib = train_test_split(np.arange(len(df)), test_size=0.15, random_state=RANDOM_SEED, stratify=df.y_multi)
    rnd = {}
    for task, ycol in (("binary", "y_binary"), ("multiclass", "y_multi")):
        pipe = clone(fitted[task][selection[task]["selected"]]).fit(df[RAW_FEATURES].iloc[ia], df[ycol].iloc[ia])
        if task == "binary":
            rnd[task] = binary_metrics(df[ycol].iloc[ib], attack_score(pipe, df[RAW_FEATURES].iloc[ib]))
        else:
            rnd[task] = multi_metrics(df[ycol].iloc[ib].to_numpy(), pipe.predict(df[RAW_FEATURES].iloc[ib]))
    print("random-split check:", rnd["binary"]["f1"], rnd["multiclass"]["macro_f1"])

    # Inference latency of the deployed pair (binary score + attack type)
    t0 = time.perf_counter()
    sel_bin.predict_proba(Xte)
    sel_multi.predict_proba(Xte)
    batch_s = time.perf_counter() - t0
    one = Xte.iloc[[0]]
    singles = []
    for _ in range(200):
        t1 = time.perf_counter()
        sel_bin.predict_proba(one)
        sel_multi.predict_proba(one)
        singles.append(time.perf_counter() - t1)
    latency = {"batch_rows": int(len(Xte)), "batch_seconds": round(batch_s, 3),
               "microseconds_per_row_batch": round(batch_s / len(Xte) * 1e6, 2),
               "single_row_ms_median": round(float(np.median(singles)) * 1e3, 2),
               "single_row_ms_p95": round(float(np.percentile(singles, 95)) * 1e3, 2),
               "hardware": f"{platform.processor() or platform.machine()} ({os.cpu_count()} logical CPUs)"}
    print("latency", latency)

    # Explainability: permutation importance of the selected settings, fitted on TRAIN only and
    # measured on a class-balanced VALIDATION sample (data that model never saw; test untouched)
    sel_multi_tr = fitted["multiclass"][selection["multiclass"]["selected"]]
    rng = np.random.default_rng(RANDOM_SEED)
    samp = np.concatenate([rng.choice(np.where(va.y_multi == c)[0], size=min(4000, (va.y_multi == c).sum()),
                                      replace=False) for c in MULTICLASS_ORDER])
    pi = permutation_importance(sel_multi_tr, Xva.iloc[samp], va.y_multi.iloc[samp], scoring="f1_macro",
                                n_repeats=5, random_state=RANDOM_SEED, n_jobs=1)
    # permutation_importance permutes the *input* columns (the raw 9 fields)
    perm = sorted([{"feature": f, "mean": float(m), "std": float(s)}
                   for f, m, s in zip(RAW_FEATURES, pi.importances_mean, pi.importances_std)],
                  key=lambda d: -d["mean"])
    feat_names = list(sel_multi.named_steps["features"].get_feature_names_out())
    impurity = sorted([{"feature": f, "importance": float(v)} for f, v in
                       zip(feat_names, sel_multi.named_steps["model"].feature_importances_)],
                      key=lambda d: -d["importance"])

    # ------------------------------------------------------------------
    # 4) Save the deployable bundle (profile of normal traffic = train + validation)
    # ------------------------------------------------------------------
    MODEL_BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    benign_fit = trva[trva.y_multi == "BENIGN"]
    sb, sm = selection["binary"]["selected"], selection["multiclass"]["selected"]
    bundle = {
        "binary_pipeline": sel_bin,
        "multi_pipeline": sel_multi,
        "threshold": ALERT_THRESHOLD,
        "benign_ids": sorted(map(int, benign_fit.ID.unique())),
        "benign_patterns": set(benign_fit["pattern"]),
        "training_patterns": final_patterns,
        "binary_model": {"name": results["binary"][sb]["name"], "params": results["binary"][sb]["params"]},
        "multi_model": {"name": results["multiclass"][sm]["name"], "params": results["multiclass"][sm]["params"]},
        "fitted_on": "train + validation blocks (85 % of every recording)",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)

    metrics = {
        "dataset": "CICIoV2024 (decimal)",
        "split": {"method": "chronological 70/15/15 blocks inside every recording",
                  "final_fit": "selected settings refitted on train + validation, tested once on test",
                  "rows": {"train": len(tr), "val": len(va), "test": len(te)},
                  "unseen_pattern_rows": {"val_vs_train": int(va_unseen.sum()),
                                          "test_vs_train": int(te_unseen.sum()),
                                          "test_vs_final_fit": int(te_unseen_final.sum())},
                  "test_unseen_by_class": te.loc[te_unseen_final, "y_multi"].value_counts().to_dict()},
        "threshold": ALERT_THRESHOLD,
        "validation_runs": results,
        "selection": {t: {k: int(v) for k, v in s.items()} for t, s in selection.items()},
        "selected_role": sel_role,
        "test": test_eval,
        "random_split_check": rnd,
        "train_only_check": train_only,
        "latency": latency,
        "feature_importance": {"permutation_val_macro_f1": perm, "impurity": impurity,
                               "model": "selected multiclass settings"},
        "bundle": {k: bundle[k] for k in ("binary_model", "multi_model", "fitted_on", "trained_at", "versions")},
        "training_seconds_total": round(time.time() - t_start, 1),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    make_figures(metrics, te, sel_bin, final["multiclass"]["best_dt"],
                 results["multiclass"][selection["multiclass"]["best_dt"]])
    write_markdown(metrics)
    print(f"Done in {time.time() - t_start:.0f}s")


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def make_figures(m, te, sel_bin, best_dt_multi, best_dt_rec):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fe"] + ps.SEQ_BLUE)
    short = {"BENIGN": "Normal", "DoS": "DoS", "GAS": "Spoof: GAS", "RPM": "Spoof: RPM",
             "SPEED": "Spoof: SPEED", "STEERING_WHEEL": "Spoof: STEERING"}

    # --- model comparison (two panels, one per task; same 0..1 scale)
    roles = ["baseline", "diagnostic", "best_dt", "best_rf"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, task, metric, title in ((axes[0], "binary", "f1", "Detection (normal vs attack): F1"),
                                    (axes[1], "multiclass", "macro_f1", "Attack type (6 classes): macro-F1")):
        names = [m["test"][task][r]["label"] + (" ★" if m["test"][task][r]["selected"] else "") for r in roles]
        full = [m["test"][task][r]["test"][metric] for r in roles]
        uns = [m["test"][task][r]["test_unseen"][metric] for r in roles]
        y = np.arange(len(roles))[::-1]
        ax.barh(y + 0.19, full, height=0.36, color=ps.CATEGORICAL[0], label="Whole test set")
        ax.barh(y - 0.19, uns, height=0.36, color=ps.CATEGORICAL[1], label="Only messages the model never saw")
        for yi, a, b in zip(y, full, uns):
            ax.text(a + 0.01, yi + 0.19, f"{a:.3f}", va="center", fontsize=8.5, color=ps.INK)
            ax.text(b + 0.01, yi - 0.19, f"{b:.3f}", va="center", fontsize=8.5, color=ps.INK)
        ax.set_xlim(0, 1.13)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_yticks(y, names)
    h, lab = axes[0].get_legend_handles_labels()
    fig.suptitle("Held-out test results (★ = model chosen on the validation set)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    ps.save(fig, FIGURES_DIR / "model_comparison.png")

    # --- confusion matrices of the selected models
    def cm_plot(cm, labels, title, path, figsize):
        cm = np.asarray(cm)
        rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=figsize)
        ax.imshow(rown, cmap=cmap, vmin=0, vmax=1)
        for (r, c), v in np.ndenumerate(cm):
            ax.text(c, r, f"{v:,}\n({rown[r, c]*100:.1f}%)" if v else "0", ha="center", va="center",
                    fontsize=8.5, color="white" if rown[r, c] > 0.55 else ps.INK)
        ax.set_xticks(range(len(labels)), labels, rotation=30 if len(labels) > 2 else 0, ha="right" if len(labels) > 2 else "center")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.grid(False)
        ax.set_title(title)
        ps.save(fig, path)

    sb = next(v for v in m["test"]["binary"].values() if v["selected"])
    sm = next(v for v in m["test"]["multiclass"].values() if v["selected"])
    cm_plot(sb["test"]["confusion_matrix"], ["Normal", "Attack"],
            f"Detection – {sb['label']} (test set)", FIGURES_DIR / "model_confusion_binary.png", (4.6, 4.0))
    cm_plot(sm["test"]["confusion_matrix"], [short[c] for c in MULTICLASS_ORDER],
            f"Attack type – {sm['label']} (test set)", FIGURES_DIR / "model_confusion_multiclass.png", (7.4, 6.0))
    cm_plot(sm["test_unseen"]["confusion_matrix"], [short[c] for c in MULTICLASS_ORDER],
            "Attack type – test messages the final model never saw", FIGURES_DIR / "model_confusion_unseen.png",
            (7.4, 6.0))

    # --- permutation importance
    perm = m["feature_importance"]["permutation_val_macro_f1"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    y = np.arange(len(perm))[::-1]
    ax.barh(y, [p["mean"] for p in perm], xerr=[p["std"] for p in perm], color=ps.CATEGORICAL[0], height=0.6,
            error_kw={"ecolor": ps.INK2, "lw": 1})
    ax.set_yticks(y, [p["feature"] for p in perm])
    for yi, p in zip(y, perm):
        ax.text(max(p["mean"], 0) + 0.01, yi, f"{p['mean']:.3f}", va="center", fontsize=8.5, color=ps.INK)
    ax.set_xlabel("Drop in validation macro-F1 when the column is shuffled")
    ax.grid(axis="y", visible=False)
    ax.set_title("Which inputs does the attack-type model rely on?")
    ps.save(fig, FIGURES_DIR / "model_feature_importance.png")

    # --- score distribution of the binary detector
    s = attack_score(sel_bin, te[RAW_FEATURES])
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    bins = np.linspace(0, 1, 41)
    ax.hist(s[te.y_binary == "NORMAL"], bins=bins, color=ps.CATEGORICAL[0], label="Actually normal", alpha=0.9)
    ax.hist(s[te.y_binary == "ATTACK"], bins=bins, color=ps.CATEGORICAL[1], label="Actually attack", alpha=0.9)
    ax.axvline(ALERT_THRESHOLD, color=ps.INK, lw=1.2)
    ax.text(ALERT_THRESHOLD + 0.01, 0.92, f"alert threshold {ALERT_THRESHOLD}", fontsize=8.5, color=ps.INK,
            transform=ax.get_xaxis_transform(), va="top")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Suspicious score given by the detector")
    ax.set_ylabel("Messages")
    ax.legend(loc="center left", bbox_to_anchor=(0.56, 0.5))
    middle = float(np.mean((s > 0.05) & (s < 0.95)))
    ax.set_title("Every test message scored 0 or 1 – none landed near the threshold" if middle == 0
                 else f"Only {middle*100:.2f} % of test messages scored between 0.05 and 0.95")
    ps.save(fig, FIGURES_DIR / "model_score_distribution.png")

    # --- top of the best decision tree, drawn as plain yes/no questions
    draw_tree_rules(best_dt_multi, best_dt_rec, short, FIGURES_DIR / "model_tree_rules.png")


def draw_tree_rules(pipe, rec, short, path, max_depth=3):
    """Readable picture of the first levels of a fitted tree: question boxes and coloured end boxes."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    feat = list(pipe.named_steps["features"].get_feature_names_out())
    t = pipe.named_steps["model"].tree_
    classes = list(pipe.named_steps["model"].classes_)
    nodes, leaves = {}, [0]

    def walk(i, depth):
        is_split = t.children_left[i] != -1 and depth < max_depth
        if is_split:
            l, r = t.children_left[i], t.children_right[i]
            walk(l, depth + 1)
            walk(r, depth + 1)
            x = (nodes[l]["x"] + nodes[r]["x"]) / 2
        else:
            x = leaves[0] * 1.65        # horizontal spacing between end boxes
            leaves[0] += 1
        cls = classes[int(np.argmax(t.value[i][0]))]
        nodes[i] = {"x": x, "y": -depth, "split": is_split, "cls": cls, "n": int(t.n_node_samples[i]),
                    "q": f"{feat[t.feature[i]]} ≤ {int(np.floor(t.threshold[i]))} ?" if is_split else None,
                    "more": t.children_left[i] != -1}
    walk(0, 0)

    fig, ax = plt.subplots(figsize=(max(10, leaves[0] * 1.85), 5.6))
    bw, bh = 1.5, 0.46
    for i, nd in nodes.items():
        if nd["split"]:
            for child, lab in ((t.children_left[i], "yes"), (t.children_right[i], "no")):
                c = nodes[child]
                ax.plot([nd["x"], c["x"]], [nd["y"] - bh / 2, c["y"] + bh / 2], color=ps.AXIS, lw=1.2, zorder=1)
                ax.text((nd["x"] + c["x"]) / 2, (nd["y"] + c["y"]) / 2, lab, fontsize=8.5, color=ps.INK2,
                        ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1), zorder=2)
    for nd in nodes.values():
        if nd["split"]:
            fc, ec, tc, txt = "white", ps.INK2, ps.INK, f"{nd['q']}\n{nd['n']:,} messages"
        elif nd["more"]:   # the tree keeps asking below this level – no final answer yet
            fc, ec, tc, txt = "#eef1f4", "#c2c2c2", ps.INK, f"… more questions\n{nd['n']:,} messages"
        else:              # a real end point: every message reaching it gets this answer
            fc = ps.CLASS_COLORS[nd["cls"]]
            ec, tc = fc, ("#0b0b0b" if nd["cls"] == "RPM" else "white")
            txt = f"→ {short[nd['cls']]}\n{nd['n']:,} msgs"
        ax.add_patch(FancyBboxPatch((nd["x"] - bw / 2, nd["y"] - bh / 2), bw, bh, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec=ec, lw=1.2, zorder=3))
        ax.text(nd["x"], nd["y"], txt, ha="center", va="center", fontsize=8.6, color=tc, zorder=4,
                fontweight="bold" if not (nd["split"] or nd["more"]) else "normal")
    ax.set_xlim(-0.9, (leaves[0] - 1) * 1.65 + 0.9)
    ax.set_ylim(-max_depth - 0.5, 0.5)
    ax.axis("off")
    ax.set_title(f"How the attack-type Decision Tree decides – first {max_depth} levels "
                 f"({rec['params']['features']} features)", fontsize=12)
    ps.save(fig, path)


def write_markdown(m):
    L = ["# Evaluation report", "",
         f"Dataset: {m['dataset']}  ", f"Split: {m['split']['method']}  ",
         f"Rows: train {m['split']['rows']['train']:,} / validation {m['split']['rows']['val']:,} / "
         f"test {m['split']['rows']['test']:,}  ",
         f"Final models: {m['split']['final_fit']}  ",
         f"Test rows with a message pattern never seen in the final fit: "
         f"{m['split']['unseen_pattern_rows']['test_vs_final_fit']:,}",
         "", "## Held-out test results", ""]
    for task, metric in (("binary", "f1"), ("multiclass", "macro_f1")):
        L += [f"### {task.capitalize()}", "",
              "| Model | Settings | Accuracy | " + ("Precision | Recall | F1" if task == "binary" else "Macro-F1 | Weighted-F1") +
              " | False-positive rate | " + ("F1" if task == "binary" else "Macro-F1") + " on unseen patterns |",
              "|---|---|---:|---:|---:|" + ("---:|" if task == "binary" else "") + "---:|---:|"]
        for r in m["test"][task].values():
            t, u = r["test"], r["test_unseen"]
            mid = (f"{t['precision']:.4f} | {t['recall']:.4f} | {t['f1']:.4f}" if task == "binary"
                   else f"{t['macro_f1']:.4f} | {t['weighted_f1']:.4f}")
            L.append(f"| {r['label']}{' **(selected)**' if r['selected'] else ''} | "
                     f"{', '.join(f'{k}={v}' for k, v in r['params'].items())} | {t['accuracy']:.4f} | {mid} | "
                     f"{t['false_positive_rate']:.6f} | {u[metric]:.4f} |")
        L.append("")
    sm = next(v for v in m["test"]["multiclass"].values() if v["selected"])
    L += ["### Per-class results of the selected attack-type model (test set)", "",
          "| Class | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    for c, v in sm["test"]["per_class"].items():
        L.append(f"| {c} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} | {v['support']:,} |")
    r = m["random_split_check"]
    L += ["", "## Sensitivity check: random split (NOT used for any decision)", "",
          f"Same settings, random stratified 85/15 split: detection F1 {r['binary']['f1']:.5f}, "
          f"attack-type macro-F1 {r['multiclass']['macro_f1']:.5f}. The gap to the chronological test shows how much "
          "a random split would overstate performance.", ""]
    t = m["train_only_check"]
    L += ["## Transparency check: selected settings fitted on the training block only", "",
          f"Detection F1 {t['binary']['test']['f1']:.5f}; attack-type macro-F1 "
          f"{t['multiclass']['test']['macro_f1']:.5f} (unseen messages: "
          f"{t['multiclass']['test_unseen']['macro_f1']:.5f}). The difference to the final model shows the value of "
          "refitting on train + validation, which contains the newer RPM/SPEED attack behaviour.", ""]
    L += ["", "## Inference latency", "", "```", json.dumps(m["latency"], indent=2), "```", ""]
    (REPORTS_DIR / "evaluation_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
