"""Central configuration: paths, feature names, class names and constants.

Every other module imports from here so that a single change (e.g. a new
feature) is picked up consistently by training, the app and the tests.
"""
from __future__ import annotations

from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SAMPLES = ROOT / "data" / "samples"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_BUNDLE_PATH = MODELS_DIR / "detector_bundle.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
EDA_PATH = REPORTS_DIR / "eda_summary.json"

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
RANDOM_SEED = 42

# ----------------------------------------------------------------------------
# Dataset schema (CICIoV2024, decimal representation)
# ----------------------------------------------------------------------------
RAW_FILES = {
    "BENIGN": "decimal_benign.csv",
    "DoS": "decimal_DoS.csv",
    "GAS": "decimal_spoofing-GAS.csv",
    "RPM": "decimal_spoofing-RPM.csv",
    "SPEED": "decimal_spoofing-SPEED.csv",
    "STEERING_WHEEL": "decimal_spoofing-STEERING_WHEEL.csv",
}

ID_COL = "ID"
BYTE_COLS = [f"DATA_{i}" for i in range(8)]
RAW_FEATURES = [ID_COL] + BYTE_COLS            # what a user must upload

# Columns that describe the answer.  They are NEVER used as model inputs
# (they would leak the target).  If present in an upload they are only used
# to compare predictions against known labels.
TARGET_COLUMNS = ["label", "category", "specific_class"]

# Engineered, row-wise (stateless) payload descriptors.
ENGINEERED_FEATURES = [
    "n_zero_bytes",      # how many of the 8 bytes are 0   (padding / constant frames)
    "n_unique_bytes",    # how many distinct byte values (randomised vs. fixed payload)
    "payload_max",       # largest byte value            (range of the payload)
    "payload_mean",      # average byte value            (overall "level" of the payload)
]

# Standard CAN uses an 11-bit identifier (0..2047).  The dataset only contains
# 11-bit IDs, so extended 29-bit IDs are outside what the model has learned.
CAN_ID_MIN, CAN_ID_MAX = 0, 2047
BYTE_MIN, BYTE_MAX = 0, 255

# ----------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------
BENIGN = "BENIGN"
MULTICLASS_ORDER = ["BENIGN", "DoS", "GAS", "RPM", "SPEED", "STEERING_WHEEL"]
BINARY_ORDER = ["NORMAL", "ATTACK"]

# Friendly names used in the app and the reports
CLASS_DISPLAY = {
    "BENIGN": "Normal traffic",
    "DoS": "Denial of Service (DoS)",
    "GAS": "Spoofing – Gas pedal",
    "RPM": "Spoofing – Engine RPM",
    "SPEED": "Spoofing – Vehicle speed",
    "STEERING_WHEEL": "Spoofing – Steering wheel",
    "UNCLASSIFIED": "Suspicious – type unclear",
}

CLASS_EXPLANATION = {
    "BENIGN": "Ordinary messages exchanged by the car's electronic control units.",
    "DoS": "A flood of high-priority messages that can crowd legitimate ECUs off the bus.",
    "GAS": "Fake messages that falsify the gas/accelerator pedal reading.",
    "RPM": "Fake messages that falsify the engine revolutions-per-minute reading.",
    "SPEED": "Fake messages that falsify the vehicle speed reading.",
    "STEERING_WHEEL": "Fake messages that falsify the steering wheel reading.",
    "UNCLASSIFIED": "The detector is confident this is abnormal but cannot match it to a known attack type.",
}

# Decision threshold on the binary "suspicious score".
ALERT_THRESHOLD = 0.5
# Score bands used to prioritise alerts for the analyst.
PRIORITY_BANDS = [(0.90, "High"), (0.70, "Medium"), (ALERT_THRESHOLD, "Low")]

# Chronological split fractions (train / validation / test)
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
