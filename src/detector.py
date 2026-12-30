"""Inference + plain-language explanations used by the Streamlit app.

The detector is deliberately read-only: it labels recorded messages for a
human analyst and never sends anything to a vehicle.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from src.config import (
    BENIGN, BYTE_COLS, CLASS_DISPLAY, ID_COL, MODEL_BUNDLE_PATH, PRIORITY_BANDS, RAW_FEATURES,
)


_HEX = np.array([f"{i:02X}" for i in range(256)], dtype=object)


def pattern_strings(df: pd.DataFrame) -> pd.Series:
    """'ID|b0|b1|...|b7' – a readable, hashable key for an exact message pattern."""
    key = df[ID_COL].astype(np.int64).astype(str)
    for c in BYTE_COLS:
        key = key + "|" + df[c].astype(np.int64).astype(str)
    return key


def payload_hex(df: pd.DataFrame) -> pd.Series:
    """The 8 payload bytes as 'AA BB CC ...' (how CAN tools usually display them)."""
    b = df[BYTE_COLS].to_numpy(dtype=np.int64).clip(0, 255)
    out = pd.Series(_HEX[b[:, 0]], index=df.index)
    for j in range(1, 8):
        out = out + " " + _HEX[b[:, j]]
    return out


def priority_for(score: float) -> str:
    for cut, name in PRIORITY_BANDS:
        if score >= cut:
            return name
    return "—"


@dataclass
class ScanOutput:
    results: pd.DataFrame
    seconds: float

    @property
    def alerts(self) -> pd.DataFrame:
        return self.results[self.results["verdict"] == "Suspicious"]


class Detector:
    """Wraps the saved binary detector + multiclass attack-type classifier."""

    def __init__(self, bundle_path=MODEL_BUNDLE_PATH):
        self.bundle = joblib.load(bundle_path)
        self.binary = self.bundle["binary_pipeline"]
        self.multi = self.bundle["multi_pipeline"]
        self.threshold = float(self.bundle["threshold"])
        self.benign_ids = set(self.bundle["benign_ids"])
        self.benign_patterns = set(self.bundle["benign_patterns"])
        self.training_patterns = set(self.bundle["training_patterns"])

    # ------------------------------------------------------------------
    def predict(self, clean: pd.DataFrame, threshold: float | None = None) -> ScanOutput:
        """Score validated rows (output of ``validate_and_clean``)."""
        thr = self.threshold if threshold is None else float(threshold)
        t0 = time.perf_counter()

        X = clean[RAW_FEATURES]
        attack_col = list(self.binary.classes_).index("ATTACK")
        score = self.binary.predict_proba(X)[:, attack_col]
        suspicious = score >= thr

        multi_proba = self.multi.predict_proba(X)
        multi_classes = np.asarray(self.multi.classes_)
        multi_pred = multi_classes[multi_proba.argmax(axis=1)]
        multi_conf = multi_proba.max(axis=1)
        elapsed = time.perf_counter() - t0

        attack_type = np.where(suspicious,
                               np.where(multi_pred == BENIGN, "UNCLASSIFIED", multi_pred),
                               BENIGN)

        out = pd.DataFrame({"row_ref": clean["row_ref"].to_numpy()})
        out["can_id"] = clean[ID_COL].to_numpy()
        out["can_id_hex"] = [f"0x{v:03X}" for v in out["can_id"]]
        out["payload_hex"] = payload_hex(clean).to_numpy()
        for c in BYTE_COLS:
            out[c] = clean[c].to_numpy()
        out["suspicious_score"] = np.round(score, 4)
        out["verdict"] = np.where(suspicious, "Suspicious", "Normal")
        out["priority"] = [priority_for(s) if f else "—" for s, f in zip(score, suspicious)]
        out["attack_type"] = attack_type
        out["attack_type_label"] = [CLASS_DISPLAY.get(a, a) for a in attack_type]
        out["type_confidence"] = np.where(suspicious, np.round(multi_conf, 4), np.nan)
        out["reason"] = self._explain(clean, suspicious).to_numpy()
        out["new_pattern"] = ~pattern_strings(clean).isin(self.training_patterns).to_numpy()

        for c in ("label", "specific_class"):
            if c in clean.columns:
                out[f"true_{c}"] = clean[c].to_numpy()
        return ScanOutput(results=out, seconds=elapsed)

    # ------------------------------------------------------------------
    def _explain(self, clean: pd.DataFrame, suspicious: np.ndarray) -> pd.Series:
        """Human-readable reason for each verdict, based on what normal traffic looked like in training."""
        keys = pattern_strings(clean)
        id_known = clean[ID_COL].isin(self.benign_ids).to_numpy()
        pat_known = keys.isin(self.benign_patterns).to_numpy()
        seen = keys.isin(self.training_patterns).to_numpy()
        ids = clean[ID_COL].astype(np.int64)
        cid = ids.astype(str) + " (0x" + pd.Series([f"{v:03X}" for v in ids], index=clean.index) + ")"
        s = np.asarray(suspicious, dtype=bool)

        texts = [
            "CAN ID " + cid + " never appears in the normal traffic the model learned from.",
            "CAN ID " + cid + " is a normal ID, but this payload was never seen with it in normal traffic"
            " – possibly a spoofed value.",
            pd.Series("This exact message also occurs in normal traffic, yet the model score is above the "
                      "alert threshold – review it in context.", index=clean.index),
            pd.Series("Exact match with normal traffic seen during training.", index=clean.index),
            pd.Series("Known normal CAN ID with a new payload; the model judged it normal.", index=clean.index),
            "CAN ID " + cid + " was not seen in normal training traffic, but the score is below the alert"
            " threshold – worth a manual look.",
        ]
        conds = [s & ~id_known, s & id_known & ~pat_known, s & pat_known,
                 ~s & pat_known, ~s & id_known & ~pat_known, ~s & ~id_known]
        reasons = pd.Series(np.select(conds, [t.to_numpy() for t in texts], default=""), index=clean.index)
        reasons[~seen] += " New pattern not present in the training data – treat the score with extra caution."
        return reasons


def summarize(results: pd.DataFrame) -> dict:
    """Headline numbers for the overview page and the exported summary."""
    n = len(results)
    alerts = results[results["verdict"] == "Suspicious"]
    return {
        "total": n,
        "normal": int(n - len(alerts)),
        "suspicious": int(len(alerts)),
        "suspicious_share": (len(alerts) / n) if n else 0.0,
        "by_type": alerts["attack_type_label"].value_counts().to_dict(),
        "by_priority": alerts["priority"].value_counts().to_dict(),
        "top_ids": alerts["can_id_hex"].value_counts().head(10).to_dict(),
        "new_patterns": int(results["new_pattern"].sum()),
    }
