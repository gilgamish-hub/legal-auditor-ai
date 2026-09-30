import json
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score
from src.utils.config import PROCESSED_DIR, RESULTS_DIR


def load_split(name):
    df = pd.read_csv(os.path.join(PROCESSED_DIR, f"{name}.csv"))
    return df["text"], df["label"]


def evaluate(model, vectorizer, texts, labels):
    preds = model.predict(vectorizer.transform(texts))
    return preds, {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "weighted_f1": f1_score(labels, preds, average="weighted"),
    }


def train_baseline():
    print("Loading dataset...")
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")

    print("Vectorizing text (TF-IDF)...")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
    X_train_vec = vectorizer.fit_transform(X_train)

    print("Training Logistic Regression...")
    model = LogisticRegression(max_iter=2000, class_weight="balanced")
    model.fit(X_train_vec, y_train)

    print("Evaluating model...")
    _, val_metrics = evaluate(model, vectorizer, X_val, y_val)
    test_preds, test_metrics = evaluate(model, vectorizer, X_test, y_test)

    print("\nValidation:", val_metrics)
    print("Test:", test_metrics)
    print("\nClassification Report (test):\n")
    print(classification_report(y_test, test_preds, zero_division=0))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "baseline_metrics.json"), "w") as f:
        json.dump({"model": "TF-IDF + Logistic Regression", "val": val_metrics, "test": test_metrics}, f, indent=2)


if __name__ == "__main__":
    train_baseline()
