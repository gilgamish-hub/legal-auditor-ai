"""Does the clause classifier aggregate into correct contract-level findings?

The coverage audit claims a clause type is missing from a contract. That claim
is only as good as the step from clause labels to a contract-level "present or
absent", so it is measured here on the 76 test contracts, which were never used
for training or model selection.

For every contract and clause type:
  truth = the lawyers annotated at least one clause of that type
  found = the model predicted that type for at least one clause, at or above
          the confidence threshold

Recall is what matters most: a type the model fails to find is reported to the
user as missing, which is a false alarm.

    python -m src.eval.coverage_eval
"""

import json
import os

import numpy as np
import pandas as pd

from src.inference.predict import clause_labels, predict_probs
from src.utils.config import (
    PROCESSED_DIR, RESULTS_DIR, OTHER_LABEL, PRESENCE_MIN_CONFIDENCE,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THRESHOLDS = [0.0, 0.3, 0.5, 0.7, 0.9]

SCORES_PATH = os.path.join(ROOT, RESULTS_DIR, "test_clause_scores.csv")
REPORT_PATH = os.path.join(ROOT, RESULTS_DIR, "coverage_detection_report.txt")
METRICS_PATH = os.path.join(ROOT, RESULTS_DIR, "coverage_detection_metrics.json")


def score_test_clauses():
    """Predicted type and confidence for every test clause, cached on disk."""
    if os.path.exists(SCORES_PATH):
        print(f"Reusing {SCORES_PATH}")
        return pd.read_csv(SCORES_PATH)

    test = pd.read_csv(os.path.join(ROOT, PROCESSED_DIR, "test.csv"))
    print(f"Scoring {len(test)} test clauses from {test['contract'].nunique()} contracts...")

    probs = predict_probs(test["text"].tolist())
    best = probs.argmax(axis=1)

    scored = pd.DataFrame({
        "contract": test["contract"],
        "label": test["label"],
        "predicted": [clause_labels()[int(i)] for i in best],
        "confidence": probs[np.arange(len(best)), best],
    })

    scored.to_csv(SCORES_PATH, index=False)
    print(f"Saved {SCORES_PATH}")

    return scored


def presence_sets(scored, threshold):
    """Clause types annotated, and clause types found, per contract."""
    truth, found = {}, {}

    for contract, rows in scored.groupby("contract"):
        truth[contract] = set(rows["label"]) - {OTHER_LABEL}

        confident = rows[rows["confidence"] >= threshold]
        found[contract] = set(confident["predicted"]) - {OTHER_LABEL}

    return truth, found


def score_presence(scored, threshold, clause_types):
    truth, found = presence_sets(scored, threshold)
    contracts = sorted(truth)

    per_type = {}
    for clause_type in clause_types:
        tp = sum(1 for c in contracts if clause_type in truth[c] and clause_type in found[c])
        fp = sum(1 for c in contracts if clause_type not in truth[c] and clause_type in found[c])
        fn = sum(1 for c in contracts if clause_type in truth[c] and clause_type not in found[c])

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

        per_type[clause_type] = {
            "precision": precision, "recall": recall, "f1": f1,
            "support": tp + fn, "false_alarms": fp, "missed": fn,
        }

    tp = sum(v["support"] - v["missed"] for v in per_type.values())
    fp = sum(v["false_alarms"] for v in per_type.values())
    fn = sum(v["missed"] for v in per_type.values())

    micro_p = tp / (tp + fp) if tp + fp else 0.0
    micro_r = tp / (tp + fn) if tp + fn else 0.0

    return {
        "threshold": threshold,
        "per_type": per_type,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0,
        "macro_f1": float(np.mean([v["f1"] for v in per_type.values()])),
        "n_contracts": len(contracts),
    }


def main():
    scored = score_test_clauses()
    clause_types = sorted(set(scored["label"]) - {OTHER_LABEL})

    sweep = [score_presence(scored, t, clause_types) for t in THRESHOLDS]
    main_run = next(s for s in sweep if s["threshold"] == PRESENCE_MIN_CONFIDENCE)

    lines = [
        "Contract-level clause presence detection",
        "=" * 72,
        f"{main_run['n_contracts']} held-out test contracts, {len(clause_types)} clause types,",
        f"{len(scored)} clauses. A type counts as found when at least one clause is",
        f"predicted as that type with confidence >= {PRESENCE_MIN_CONFIDENCE}.",
        "",
        "Confidence threshold sweep",
        "-" * 72,
        f"{'threshold':>10}  {'precision':>10}  {'recall':>8}  {'micro F1':>9}  {'macro F1':>9}",
    ]

    for run in sweep:
        lines.append(f"{run['threshold']:>10.2f}  {run['micro_precision']:>10.3f}  "
                     f"{run['micro_recall']:>8.3f}  {run['micro_f1']:>9.3f}  {run['macro_f1']:>9.3f}")

    lines += [
        "",
        f"Per clause type at threshold {PRESENCE_MIN_CONFIDENCE}",
        "-" * 72,
        f"{'clause type':<28} {'prec':>6} {'recall':>7} {'F1':>6} {'contracts':>10} {'missed':>7} {'false':>6}",
    ]

    ranked = sorted(main_run["per_type"].items(), key=lambda kv: -kv[1]["support"])
    for clause_type, m in ranked:
        lines.append(f"{clause_type:<28} {m['precision']:>6.2f} {m['recall']:>7.2f} "
                     f"{m['f1']:>6.2f} {m['support']:>10} {m['missed']:>7} {m['false_alarms']:>6}")

    lines += [
        "",
        "Note: the test clauses are the lawyer-annotated spans plus sampled 'Other'",
        "text, not every sentence of each contract. This measures the step from",
        "clause labels to a contract-level finding, not clause splitting on a raw PDF.",
    ]

    report = "\n".join(lines)
    print("\n" + report)

    os.makedirs(os.path.join(ROOT, RESULTS_DIR), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report + "\n")

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump({"sweep": sweep, "min_confidence": PRESENCE_MIN_CONFIDENCE}, f, indent=2)

    print(f"\nSaved {REPORT_PATH}\nSaved {METRICS_PATH}")


if __name__ == "__main__":
    main()
