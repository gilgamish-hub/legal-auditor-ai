import os
import random
import pandas as pd
from src.data.label_mapping import ENTITY_CATEGORIES, map_label
from src.utils.text import clean_text, split_with_offsets
from src.utils.config import (
    PROCESSED_DIR, SEED, MIN_SAMPLES_PER_CLASS, MIN_CLAUSE_CHARS,
    VAL_FRACTION, TEST_FRACTION, OTHER_LABEL, OTHER_PER_CONTRACT,
)


# Labels come from CUAD's own annotations, never from keywords in the text
def preprocess(samples):
    df = pd.DataFrame(samples)

    df = df[~df["category"].isin(ENTITY_CATEGORIES)].copy()
    df["label"] = df["category"].map(map_label)
    df["text"] = df["text"].map(clean_text)

    df = df[df["text"].str.len() > MIN_CLAUSE_CHARS]
    df = df.drop_duplicates(subset=["contract", "text", "label"])

    # The same text can be annotated under two clause types.
    # A single-label classifier cannot learn those, so they are removed.
    types_per_text = df.groupby("text")["label"].nunique()
    ambiguous = types_per_text[types_per_text > 1].index
    print(f"Removed {df['text'].isin(ambiguous).sum()} clauses annotated under more than one clause type")
    df = df[~df["text"].isin(ambiguous)]

    # Keep clause types with enough examples
    counts = df["label"].value_counts()
    small = counts[counts < MIN_SAMPLES_PER_CLASS]
    print(f"Dropped {len(small)} clause types with fewer than {MIN_SAMPLES_PER_CLASS} clauses: {list(small.index)}")
    df = df[df["label"].isin(counts[counts >= MIN_SAMPLES_PER_CLASS].index)]

    return df[["contract", "text", "label"]]


# The app classifies every sentence of a contract, and most sentences are not
# one of the annotated clause types. "Other" teaches the model to say so.
def sample_other(samples, contract_texts):
    rng = random.Random(SEED)

    annotated = {}
    for s in samples:
        annotated.setdefault(s["contract"], []).append((s["start"], s["end"]))

    rows = []
    for contract in sorted(contract_texts):
        text = contract_texts[contract]
        spans = annotated.get(contract, [])

        free = [
            (start, end) for start, end in split_with_offsets(text)
            if not any(start < a_end and a_start < end for a_start, a_end in spans)
        ]

        for start, end in rng.sample(free, min(OTHER_PER_CONTRACT, len(free))):
            rows.append({
                "contract": contract,
                "text": clean_text(text[start:end]),
                "label": OTHER_LABEL,
            })

    return pd.DataFrame(rows)


# Split by contract, so clauses of one contract never appear on both sides
def split_by_contract(df):
    contracts = sorted(df["contract"].unique())
    random.Random(SEED).shuffle(contracts)

    n_test = int(len(contracts) * TEST_FRACTION)
    n_val = int(len(contracts) * VAL_FRACTION)

    test_contracts = set(contracts[:n_test])
    val_contracts = set(contracts[n_test:n_test + n_val])

    test = df[df["contract"].isin(test_contracts)]
    val = df[df["contract"].isin(val_contracts)]
    train = df[~df["contract"].isin(test_contracts | val_contracts)]

    # Standard wording is reused across contracts. Identical text must not
    # be in train and also in validation or test.
    train = train.drop_duplicates(subset=["text"])
    val = val.drop_duplicates(subset=["text"])
    test = test.drop_duplicates(subset=["text"])
    val = val[~val["text"].isin(train["text"])]
    test = test[~test["text"].isin(train["text"]) & ~test["text"].isin(val["text"])]

    return train, val, test


def save_dataset(train, val, test):
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    for name, part in [("train", train), ("val", val), ("test", test)]:
        path = os.path.join(PROCESSED_DIR, f"{name}.csv")
        part.to_csv(path, index=False)
        print(f"Saved {len(part)} clauses to {path}")
