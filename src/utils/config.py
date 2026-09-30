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
