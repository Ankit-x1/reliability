"""Paths and constants used across the project. Change things here, not in the modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "ai4i2020.csv"
PROCESSED_CSV = ROOT / "data" / "processed" / "ai4i_clean.csv"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
SUMMARY_JSON = RESULTS_DIR / "summary.json"
INDEX_HTML = ROOT / "index.html"
README = ROOT / "README.md"

ALPHA = 0.05            # significance level for all hypothesis tests
RANDOM_STATE = 42       # reproducibility for sampling / train-test split
BATCH_SIZE = 100        # blocks of 100 consecutive UDI-ordered operations (no timestamps exist,
                        # so a block is NOT a shift or a time interval)
TEST_SIZE = 0.30        # hold-out share for predictive evaluation
CV_FOLDS = 5            # folds for out-of-fold threshold selection on the training set

# ---- Project publishing metadata ----
GITHUB_USER = "Ankit-x1"
AUTHOR = "Ankit Karki"
REPO_NAME = "engineering-reliability-lab"
REPO_URL = f"https://github.com/{GITHUB_USER}/{REPO_NAME}"
SITE_URL = f"https://{GITHUB_USER.lower()}.github.io/{REPO_NAME}/"

# ---- Values stated in the UCI dataset description (used only to document discrepancies) ----
UCI_TYPE_SHARE = {"L": 0.50, "M": 0.30, "H": 0.20}
UCI_MODE_COUNTS = {"twf": 51, "hdf": 115, "pwf": 95, "osf": 98, "rnf": 5}

# Column renames: short snake_case names are easier to code with.
RENAME = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "failure",
    "TWF": "twf", "HDF": "hdf", "PWF": "pwf", "OSF": "osf", "RNF": "rnf",
}

SENSORS = ["air_temp_k", "process_temp_k", "rpm", "torque_nm", "tool_wear_min"]
DERIVED = ["temp_diff_k", "power_w", "strain_min_nm"]
MODES = ["twf", "hdf", "pwf", "osf", "rnf"]
MODE_NAMES = {
    "twf": "Tool wear", "hdf": "Heat dissipation", "pwf": "Power",
    "osf": "Overstrain", "rnf": "Random",
}
TYPE_ORDER = ["L", "M", "H"]

LABELS = {
    "air_temp_k": "Air temperature (K)",
    "process_temp_k": "Process temperature (K)",
    "rpm": "Rotational speed (rpm)",
    "torque_nm": "Torque (N·m)",
    "tool_wear_min": "Tool wear (min)",
    "temp_diff_k": "Process − air temperature (K)",
    "power_w": "Mechanical power (W)",
    "strain_min_nm": "Tool wear × torque (min·N·m)",
}
