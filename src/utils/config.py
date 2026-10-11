RAW_DATA_PATH = "data/raw/cuad.json"
PROCESSED_DIR = "data/processed"
RESULTS_DIR = "results"

SEED = 42

# A clause type is kept only if it has at least this many clauses
MIN_SAMPLES_PER_CLASS = 150

# Contracts (not clauses) are split into train / validation / test
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# Text that no lawyer annotated is sampled as the "Other" class
OTHER_LABEL = "Other"
OTHER_PER_CONTRACT = 3

# Shorter pieces of text are ignored, both in the dataset and in the app
MIN_CLAUSE_CHARS = 30

# =============================
# Coverage audit (missing clause types)
# =============================
BASE_RATES_PATH = "results/clause_base_rates.json"

# Per-contract-type base rates are only reported for contract types with at
# least this many contracts in CUAD; smaller groups are too noisy
MIN_CONTRACTS_PER_TYPE = 15

# A clause type counts as present only if one clause reaches this confidence
PRESENCE_MIN_CONFIDENCE = 0.5

# A missing clause type is only worth reporting if contracts usually have it.
# The base rate decides how serious the omission is.
MISSING_SEVERITY = [
    (0.65, "High"),
    (0.40, "Medium"),
    (0.20, "Low"),
]

# Measured by src/eval/coverage_eval.py; the app uses it to flag clause types
# whose "missing" findings are least reliable
DETECTION_METRICS_PATH = "results/coverage_detection_metrics.json"
LOW_RECALL = 0.8

# =============================
# Calibration and abstention
# =============================
# Written by src/eval/calibrate.py. Missing means temperature 1.0, i.e. the model's
# own probabilities, so inference never depends on calibration having been run.
CALIBRATION_PATH = "results/calibration.json"

# A clause whose calibrated confidence is below this is shown as "needs review"
# instead of being given a label. Chosen on the validation contracts.
ABSTAIN_CONFIDENCE = 0.5

# =============================
# Upload limits for the public demo
# =============================
# A free container has about 1 GB of memory and classifies on CPU, so an
# unbounded PDF is both an out-of-memory risk and a long wait with no end.
MAX_PDF_PAGES = 60
MAX_DOCUMENT_CHARS = 400_000
