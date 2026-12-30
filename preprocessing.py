"""Input validation, cleaning and feature construction.

Two very different jobs live here:

1. ``validate_and_clean`` – turns an arbitrary uploaded table into clean,
   typed CAN frames and explains, row by row, anything it had to reject.
   It is *rule based*: nothing is learned from data, so it cannot leak
   information from the test set.

2. ``PayloadFeatureBuilder`` – a scikit-learn transformer that builds the
   model inputs (raw fields + optional engineered payload descriptors).
   It is also stateless; ``fit`` learns nothing.  Keeping it inside the
   saved pipeline guarantees that training and the app build features in
   exactly the same way.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import (
    BYTE_COLS, BYTE_MAX, BYTE_MIN, CAN_ID_MAX, CAN_ID_MIN, ENGINEERED_FEATURES,
    ID_COL, RAW_FEATURES, TARGET_COLUMNS,
)

# ----------------------------------------------------------------------------
# 1. Validation & cleaning
# ----------------------------------------------------------------------------
_ID_ALIASES = {"ID", "CANID", "ARBITRATIONID", "ARBID", "MSGID", "MESSAGEID"}
_HEX_HINT = re.compile(r"(?:^0X)|[A-F]", re.IGNORECASE)


@dataclass
class ValidationResult:
    clean: pd.DataFrame                      # valid rows, typed, + row_ref (+ label cols if given)
    invalid: pd.DataFrame                    # row_ref + reason for each rejected row
    errors: list[str] = field(default_factory=list)    # fatal problems -> nothing can be scored
    warnings: list[str] = field(default_factory=list)  # non-fatal notes for the user
    number_format: str = "decimal"
    has_labels: bool = False
    n_input_rows: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors and len(self.clean) > 0


def _canonical_name(col: str) -> str:
    """Map user column spellings ('data 0', 'Data0', 'can_id' ...) to the schema."""
    key = re.sub(r"[\s_\-\.]", "", str(col)).upper()
    if key in _ID_ALIASES:
        return ID_COL
    m = re.fullmatch(r"(?:DATA|BYTE|D)([0-7])", key)
    if m:
        return f"DATA_{m.group(1)}"
    if key in {"LABEL", "CATEGORY", "SPECIFICCLASS"}:
        return {"LABEL": "label", "CATEGORY": "category", "SPECIFICCLASS": "specific_class"}[key]
    return str(col).strip()


def detect_number_format(df: pd.DataFrame) -> str:
    """Guess whether the ID/DATA columns are written in decimal or hexadecimal.

    Both readings are tried on a sample and the one under which more rows are valid CAN frames wins
    (ties -> decimal).  This way a single stray value such as 'abc' cannot flip a decimal file to hex,
    while real hex exports (which contain values like 'FF' or '1A0') are recognised.
    """
    sample = df[RAW_FEATURES].head(5000)
    if not sample.astype(str).apply(lambda s: s.str.contains(_HEX_HINT, na=False)).to_numpy().any():
        return "decimal"                     # no hex letters at all: nothing suggests hex
    n_dec = int((_parse_and_check(sample, "decimal")[1] == "").sum())
    n_hex = int((_parse_and_check(sample, "hex")[1] == "").sum())
    return "hex" if n_hex > n_dec else "decimal"


def _parse_column(series: pd.Series, number_format: str) -> pd.Series:
    """Convert one column to float (NaN where the value is not a valid integer)."""
    if number_format == "hex":
        def to_int(v):
            if pd.isna(v):
                return np.nan
            s = str(v).strip().lower()
            s = s[2:] if s.startswith("0x") else s
            try:
                return float(int(s, 16))
            except ValueError:
                return np.nan
        return series.map(to_int).astype(float)

    num = pd.to_numeric(series, errors="coerce")
    # reject non-integers such as 12.5 (a CAN byte is always a whole number)
    num = num.where(np.isclose(num, np.round(num)) | num.isna(), np.nan)
    return num.astype(float)


def _parse_and_check(df: pd.DataFrame, fmt: str) -> tuple[pd.DataFrame, pd.Series]:
    """Parse the 9 required columns in one number format and give a reason string per row ('' = valid)."""
    parsed = pd.DataFrame({c: _parse_column(df[c], fmt) for c in RAW_FEATURES})
    reasons = pd.Series("", index=df.index, dtype=object)
    for c in RAW_FEATURES:
        bad = parsed[c].isna()
        reasons[bad] += f"{c} is missing or not a whole number; "
    id_bad = parsed[ID_COL].notna() & ~parsed[ID_COL].between(CAN_ID_MIN, CAN_ID_MAX)
    reasons[id_bad] += f"ID outside {CAN_ID_MIN}–{CAN_ID_MAX} (only standard 11-bit CAN IDs are supported); "
    for c in BYTE_COLS:
        b = parsed[c].notna() & ~parsed[c].between(BYTE_MIN, BYTE_MAX)
        reasons[b] += f"{c} outside {BYTE_MIN}–{BYTE_MAX}; "
    return parsed, reasons


def validate_and_clean(df_in: pd.DataFrame, number_format: str = "auto") -> ValidationResult:
    """Validate an uploaded table of CAN frames.

    Fatal errors (missing columns, empty file) stop the scan.  Individual bad
    rows are *not* silently repaired: they are set aside with a reason, because
    guessing a missing byte could hide exactly the anomaly we want to detect.
    """
    res = ValidationResult(clean=pd.DataFrame(), invalid=pd.DataFrame(columns=["row_ref", "reason"]),
                           n_input_rows=len(df_in))
    if df_in is None or len(df_in) == 0:
        res.errors.append("The file contains no data rows. Please upload a CSV with at least one CAN message.")
        return res

    df = df_in.copy()
    df.columns = [_canonical_name(c) for c in df.columns]
    if df.columns.duplicated().any():
        dups = sorted(set(df.columns[df.columns.duplicated()]))
        res.errors.append(f"Some columns appear more than once after normalising their names: {', '.join(dups)}.")
        return res

    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        res.errors.append(
            "Required column(s) missing: " + ", ".join(missing) +
            ". The file must contain the CAN identifier (ID) and the eight payload bytes DATA_0 … DATA_7."
        )
        return res

    extra = [c for c in df.columns if c not in RAW_FEATURES + TARGET_COLUMNS]
    if extra:
        shown = ", ".join(map(str, extra[:6])) + (" …" if len(extra) > 6 else "")
        res.warnings.append(f"Ignored {len(extra)} extra column(s) not used by the model: {shown}.")

    res.has_labels = "specific_class" in df.columns or "label" in df.columns
    if res.has_labels:
        res.warnings.append("Label columns were found. They are NOT used for detection – only to show how the "
                            "predictions compare with the known answers.")

    fmt = detect_number_format(df) if number_format == "auto" else number_format
    res.number_format = fmt

    parsed, reasons = _parse_and_check(df, fmt)
    row_ref = np.arange(1, len(df) + 1)  # 1-based data-row number in the uploaded file

    invalid_mask = reasons != ""
    res.invalid = pd.DataFrame({"row_ref": row_ref[invalid_mask.to_numpy()],
                                "reason": reasons[invalid_mask].str.rstrip("; ").to_numpy()})

    clean = parsed.loc[~invalid_mask].astype(np.int64)
    clean.insert(0, "row_ref", row_ref[(~invalid_mask).to_numpy()])
    for c in TARGET_COLUMNS:
        if c in df.columns:
            clean[c] = df.loc[~invalid_mask, c].astype(str).str.strip().to_numpy()
    res.clean = clean.reset_index(drop=True)

    if len(res.invalid):
        res.warnings.append(f"{len(res.invalid):,} row(s) could not be checked and were set aside "
                            "(see 'Rows that could not be checked').")
    if len(res.clean) == 0:
        res.errors.append("None of the rows passed validation, so nothing could be scored. "
                          "Check that the values are whole numbers in the chosen number format.")
    return res


# ----------------------------------------------------------------------------
# 2. Feature construction (part of the saved model pipeline)
# ----------------------------------------------------------------------------
def payload_features(X: pd.DataFrame) -> pd.DataFrame:
    """Row-wise descriptors of the 8-byte payload. No statistics are learned."""
    b = X[BYTE_COLS].to_numpy()
    out = pd.DataFrame(index=X.index)
    out["n_zero_bytes"] = (b == 0).sum(axis=1)
    s = np.sort(b, axis=1)
    out["n_unique_bytes"] = 1 + (np.diff(s, axis=1) != 0).sum(axis=1)
    out["payload_max"] = b.max(axis=1)
    out["payload_mean"] = b.mean(axis=1)
    return out[ENGINEERED_FEATURES]


class PayloadFeatureBuilder(BaseEstimator, TransformerMixin):
    """Select the raw CAN fields and (optionally) append engineered payload features.

    ``id_only=True`` builds the deliberately crippled "shortcut check" model
    that may only look at the CAN identifier.
    """

    def __init__(self, use_engineered: bool = True, id_only: bool = False):
        self.use_engineered = use_engineered
        self.id_only = id_only

    def fit(self, X, y=None):  # stateless – nothing to learn
        return self

    def get_feature_names_out(self, input_features=None):
        if self.id_only:
            return np.array([ID_COL])
        return np.array(RAW_FEATURES + (ENGINEERED_FEATURES if self.use_engineered else []))

    def transform(self, X):
        X = pd.DataFrame(X, columns=RAW_FEATURES) if not isinstance(X, pd.DataFrame) else X
        if self.id_only:
            return X[[ID_COL]].to_numpy(dtype=np.float32)
        parts = [X[RAW_FEATURES]]
        if self.use_engineered:
            parts.append(payload_features(X))
        return pd.concat(parts, axis=1).to_numpy(dtype=np.float32)
