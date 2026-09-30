"""
Fine-tunes LegalBERT to classify contract clauses and evaluates it on the test contracts.

Needs a GPU. It was run on Kaggle with data/processed uploaded as a dataset.
Local run from the repository root:  python src/models/train_legalbert.py
"""
import argparse
import inspect
import json
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

MODEL_NAME = "nlpaueb/legal-bert-base-uncased"
MAX_LENGTH = 256
EPOCHS = 4
LEARNING_RATE = 2e-5
BATCH_SIZE = 16
SEED = 42


def find_default_dirs():
    # On Kaggle the dataset is mounted somewhere under /kaggle/input
    for root, _, files in os.walk("/kaggle/input"):
        if "train.csv" in files:
            return root, "/kaggle/working"
    return "data/processed", "."


def load_split(data_dir, name, label2id):
    df = pd.read_csv(os.path.join(data_dir, f"{name}.csv"))
    df["labels"] = df["label"].map(label2id)
    return df


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "weighted_f1": float(f1_score(labels, preds, average="weighted")),
    }


def save_confusion_matrix(y_true, y_pred, names, path):
    matrix = confusion_matrix(y_true, y_pred, normalize="true")

    fig, ax = plt.subplots(figsize=(11, 10))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90)
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("LegalBERT on test contracts (each row sums to 1)")
    fig.colorbar(image, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    default_data, default_out = find_default_dirs()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=default_data)
    parser.add_argument("--output-dir", default=default_out)
    args = parser.parse_args()

    set_seed(SEED)
    print("torch", torch.__version__, "| GPU:", torch.cuda.is_available())

    # Labels
    labels = sorted(pd.read_csv(os.path.join(args.data_dir, "train.csv"))["label"].unique())
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}

    train_df = load_split(args.data_dir, "train", label2id)
    val_df = load_split(args.data_dir, "val", label2id)
    test_df = load_split(args.data_dir, "test", label2id)
    print(f"train {len(train_df)} | val {len(val_df)} | test {len(test_df)} | classes {len(labels)}")

    # Tokenize (padding is done per batch by the collator)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    def to_dataset(df):
        dataset = Dataset.from_pandas(df[["text", "labels"]], preserve_index=False)
        return dataset.map(tokenize, batched=True, remove_columns=["text"])

    train_dataset = to_dataset(train_df)
    val_dataset = to_dataset(val_df)
    test_dataset = to_dataset(test_df)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    # This argument was renamed between transformers versions
    params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"

    training_args = TrainingArguments(
        output_dir=os.path.join(tempfile.gettempdir(), "legalbert_checkpoints"),
        **{eval_key: "epoch"},
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=32,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        warmup_ratio=0.1,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        report_to="none",
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # The best epoch is chosen on validation; the test set is used once, here
    val_output = trainer.predict(val_dataset)
    test_output = trainer.predict(test_dataset)
    val_metrics = compute_metrics((val_output.predictions, val_output.label_ids))
    test_metrics = compute_metrics((test_output.predictions, test_output.label_ids))
    test_preds = np.argmax(test_output.predictions, axis=1)

    print("Validation:", val_metrics)
    print("Test:", test_metrics)
    report = classification_report(test_df["labels"], test_preds, target_names=labels, zero_division=0)
    print(report)

    # Save results
    results_dir = os.path.join(args.output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    with open(os.path.join(results_dir, "legalbert_metrics.json"), "w") as f:
        json.dump({
            "model": MODEL_NAME,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "max_length": MAX_LENGTH,
            "val": val_metrics,
            "test": test_metrics,
        }, f, indent=2)

    with open(os.path.join(results_dir, "legalbert_classification_report.txt"), "w") as f:
        f.write(report)

    save_confusion_matrix(test_df["labels"], test_preds, labels,
                          os.path.join(results_dir, "legalbert_confusion_matrix.png"))

    test_df.assign(predicted=[id2label[i] for i in test_preds])[["text", "label", "predicted"]].to_csv(
        os.path.join(results_dir, "legalbert_test_predictions.csv"), index=False)

    # Save model for the app
    model_dir = os.path.join(args.output_dir, "legal_model")
    trainer.save_model(model_dir)
    tokenizer.save_pretrained(model_dir)
    print("Saved model to", model_dir)


if __name__ == "__main__":
    main()
