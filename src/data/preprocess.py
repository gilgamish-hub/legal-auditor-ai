import pandas as pd
from collections import Counter
from src.utils.config import PROCESSED_DATA_PATH, MIN_SAMPLES_PER_CLASS


# 🔹 Normalize labels from CUAD questions
# def normalize_label(label):
#     label = label.lower()

#     if "payment" in label:
#         return "Payment"
#     elif "termination" in label:
#         return "Termination"
#     elif "confidential" in label:
#         return "Confidentiality"
#     elif "liability" in label or "indemn" in label:
#         return "Liability"
#     elif "law" in label or "dispute" in label:
#         return "Legal"
#     else:
#         return None


def normalize_label(label, text):
    label = label.lower()
    text = text.lower()

    if "terminate" in text:
        return "Termination"
    elif "payment" in label or "pay" in text:
        return "Payment"
    elif "confidential" in text:
        return "Confidentiality"
    elif "liability" in text or "indemn" in text:
        return "Liability"
    elif "law" in text or "dispute" in text:
        return "Legal"
    else:
        return None


# 🔹 Main preprocessing
def preprocess(samples):
    df = pd.DataFrame(samples)

    df["label"] = df.apply(lambda row: normalize_label(row["label"], row["text"]), axis=1)

    df = df.dropna()

    df = df[df["text"].str.len() > 30]

    return df


# 🔹 Balance dataset
def balance_dataset(df):
    # Get minimum class size
    min_count = df["label"].value_counts().min()

    # Cap samples per class
    MAX_SAMPLES = 500  # you can tweak later

    balanced_df = []

    for label in df["label"].unique():
        subset = df[df["label"] == label]

        # take equal samples
        subset = subset.sample(min(len(subset), MAX_SAMPLES), random_state=42)

        balanced_df.append(subset)

    df_balanced = pd.concat(balanced_df)

    return df_balanced


# 🔹 Save dataset
def save_dataset(df):
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Saved dataset to {PROCESSED_DATA_PATH}")