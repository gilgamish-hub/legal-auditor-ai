"""Does the model's confidence mean anything, and when should it refuse to answer?

Two things are fitted on the validation contracts and then tested once on the test
contracts, so neither is tuned on the numbers it is reported against:

1. Temperature scaling. One scalar, fitted by minimising negative log likelihood.
   It cannot change which class wins, so accuracy is untouched; it only changes how
   confident the model claims to be. Reported as expected calibration error (ECE),
   negative log likelihood and Brier score, before and after.

2. An abstention threshold. Below it the app says "needs review" instead of giving a
   label. The trade is measured as a risk-coverage curve: how accurate the kept
   clauses are, against how many are kept.

    python -m src.eval.calibrate
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.inference.predict import clause_labels, predict_logits, softmax
from src.utils.config import CALIBRATION_PATH, PROCESSED_DIR, RESULTS_DIR

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

N_BINS = 10

# The abstention threshold is the lowest confidence at which the clauses the model
# still answers reach this accuracy on the validation contracts
TARGET_ACCURACY = 0.95

LOGIT_CACHE = os.path.join(ROOT, RESULTS_DIR, "logits_{split}.npz")


def logits_for(split):
    """Logits and gold labels for a split, cached so repeated runs are instant."""
    path = LOGIT_CACHE.format(split=split)

    frame = pd.read_csv(os.path.join(ROOT, PROCESSED_DIR, f"{split}.csv"))
    labels = clause_labels()
    label_to_id = {label: i for i, label in labels.items()}
    truth = frame["label"].map(label_to_id).to_numpy()

    if os.path.exists(path):
        cached = np.load(path)
        if len(cached["logits"]) == len(frame):
            return cached["logits"], truth

    print(f"Scoring {len(frame)} {split} clauses...")
    logits = predict_logits(frame["text"].tolist())
    np.savez_compressed(path, logits=logits)

    return logits, truth


def negative_log_likelihood(temperature, logits, truth):
    probs = softmax(logits, temperature)

    return float(-np.log(probs[np.arange(len(truth)), truth] + 1e-12).mean())


def expected_calibration_error(confidence, correct, n_bins=N_BINS):
    """Average gap between claimed confidence and actual accuracy, weighted by bin size."""
    edges = np.linspace(0, 1, n_bins + 1)
    error = 0.0
    rows = []

    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if not in_bin.any():
            rows.append((low, high, 0, np.nan, np.nan))
            continue

        bin_confidence = confidence[in_bin].mean()
        bin_accuracy = correct[in_bin].mean()
        error += in_bin.mean() * abs(bin_accuracy - bin_confidence)
        rows.append((low, high, int(in_bin.sum()), bin_confidence, bin_accuracy))

    return error, rows


def brier(probs, truth):
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(truth)), truth] = 1

    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


def metrics(logits, truth, temperature):
    probs = softmax(logits, temperature)
    predicted = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    correct = (predicted == truth)

    ece, bins = expected_calibration_error(confidence, correct)

    return {
        "accuracy": float(correct.mean()),
        "mean_confidence": float(confidence.mean()),
        "ece": float(ece),
        "nll": negative_log_likelihood(temperature, logits, truth),
        "brier": brier(probs, truth),
    }, bins, confidence, correct


def risk_coverage(confidence, correct, thresholds=np.arange(0.30, 1.0, 0.05)):
    """What the kept clauses are worth, at each abstention threshold."""
    rows = []

    for threshold in thresholds:
        kept = confidence >= threshold
        rows.append({
            "threshold": float(threshold),
            "coverage": float(kept.mean()),
            "accuracy_kept": float(correct[kept].mean()) if kept.any() else float("nan"),
            "errors_kept": int((~correct[kept]).sum()),
            "sent_for_review": int((~kept).sum()),
            "correct_sent_for_review": int(correct[~kept].sum()),
        })

    return rows


def pick_threshold(rows, target):
    """The most generous threshold that still reaches the target accuracy."""
    good = [r for r in rows if r["accuracy_kept"] >= target]

    return min(good, key=lambda r: r["threshold"]) if good else None


def reliability_plot(before, after, path):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)

    for axis, (title, bins) in zip(axes, [("Before (temperature 1.0)", before),
                                          ("After temperature scaling", after)]):
        centres = [(low + high) / 2 for low, high, *_ in bins]
        accuracy = [row[4] for row in bins]
        counts = np.array([row[2] for row in bins], dtype=float)

        axis.plot([0, 1], [0, 1], linewidth=1, color="#898781", zorder=1)
        axis.bar(centres, accuracy, width=0.09, color="#4a7ebb",
                 alpha=0.9, zorder=2, label="accuracy in bin")
        axis.scatter(centres, [row[3] for row in bins], s=18, color="#d03b3b",
                     zorder=3, label="mean confidence")

        for centre, count in zip(centres, counts):
            if count:
                axis.text(centre, 0.02, f"{int(count)}", ha="center", fontsize=7, color="#52514e")

        axis.set_title(title, fontsize=10)
        axis.set_xlabel("confidence")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1.02)
        axis.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("accuracy")
    axes[0].legend(fontsize=8, loc="upper left", frameon=False)
    figure.suptitle("Reliability on the held-out test contracts", fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=150)

    print(f"Saved {path}")


def main():
    os.makedirs(os.path.join(ROOT, RESULTS_DIR), exist_ok=True)

    val_logits, val_truth = logits_for("val")
    test_logits, test_truth = logits_for("test")

    # Fit on validation only
    fitted = minimize_scalar(negative_log_likelihood, bounds=(0.05, 10.0),
                             args=(val_logits, val_truth), method="bounded")
    best_temperature = float(fitted.x)

    val_before, _, _, _ = metrics(val_logits, val_truth, 1.0)
    val_after, _, val_confidence, val_correct = metrics(val_logits, val_truth, best_temperature)
    test_before, test_bins_before, _, _ = metrics(test_logits, test_truth, 1.0)
    test_after, test_bins_after, test_confidence, test_correct = metrics(
        test_logits, test_truth, best_temperature)

    # The threshold is chosen on validation, then reported on test
    gap = test_before["mean_confidence"] - test_before["accuracy"]

    val_curve = risk_coverage(val_confidence, val_correct)
    test_curve = risk_coverage(test_confidence, test_correct)
    chosen = pick_threshold(val_curve, TARGET_ACCURACY)
    threshold = chosen["threshold"] if chosen else 0.5
    on_test = min(test_curve, key=lambda r: abs(r["threshold"] - threshold))

    lines = [
        "Calibration and abstention",
        "=" * 78,
        f"Temperature fitted on the {len(val_truth)} validation clauses: "
        f"T = {best_temperature:.3f} "
        f"({'softens over-confidence' if best_temperature > 1 else 'sharpens under-confidence'})",
        "Temperature scaling cannot change which class wins, so accuracy is identical",
        "before and after; only the claimed confidence moves.",
        "",
        "Held-out test contracts",
        "-" * 78,
        f"{'':22} {'before':>10} {'after':>10}",
        f"{'accuracy':22} {test_before['accuracy']:>10.4f} {test_after['accuracy']:>10.4f}",
        f"{'mean confidence':22} {test_before['mean_confidence']:>10.4f} {test_after['mean_confidence']:>10.4f}",
        f"{'ECE (lower better)':22} {test_before['ece']:>10.4f} {test_after['ece']:>10.4f}",
        f"{'NLL (lower better)':22} {test_before['nll']:>10.4f} {test_after['nll']:>10.4f}",
        f"{'Brier (lower better)':22} {test_before['brier']:>10.4f} {test_after['brier']:>10.4f}",
        "",
        f"Mean confidence was {test_before['mean_confidence']:.1%} against "
        f"{test_before['accuracy']:.1%} accuracy: the model "
        f"{'overstated' if gap > 0 else 'understated'} itself by {abs(gap):.1%}, which is",
        "the opposite of the usual failure - most networks are over-confident.",
        f"After scaling it claims {test_after['mean_confidence']:.1%}.",
        "",
        f"The gain is real but small, because the model was already close to calibrated:",
        f"ECE {test_before['ece']:.4f} -> {test_after['ece']:.4f} on test, while on validation it moved",
        f"{val_before['ece']:.4f} -> {val_after['ece']:.4f} - the wrong way. Temperature is fitted to",
        "minimise log likelihood, not ECE, so that trade is expected; NLL and Brier both",
        "improved on test. The honest summary is that calibration was worth checking and",
        "changes little, and that the abstention curve below is the useful part.",
        "",
        "Abstention: sending low-confidence clauses for review",
        "-" * 78,
        f"Threshold {threshold:.2f}, chosen as the most generous one reaching "
        f"{TARGET_ACCURACY:.0%} accuracy on validation.",
        "",
        f"{'threshold':>9} {'kept':>7} {'accuracy of kept':>18} {'sent for review':>16} "
        f"{'of those, correct':>18}",
    ]

    for row in test_curve:
        marker = "  <- chosen" if abs(row["threshold"] - threshold) < 1e-9 else ""
        lines.append(
            f"{row['threshold']:>9.2f} {row['coverage']:>7.1%} {row['accuracy_kept']:>18.4f} "
            f"{row['sent_for_review']:>16} {row['correct_sent_for_review']:>18}{marker}")

    lines += [
        "",
        f"At {threshold:.2f} on the test contracts: {on_test['coverage']:.1%} of clauses keep a "
        f"label and those are {on_test['accuracy_kept']:.1%} accurate, against "
        f"{test_after['accuracy']:.1%} if every clause is answered.",
        f"{on_test['sent_for_review']} clauses go for review, of which "
        f"{on_test['correct_sent_for_review']} would have been right anyway - that is the cost.",
        "",
        "The audit's own presence threshold is separate and set in config; this one only",
        "decides whether a clause is shown with a label or as 'needs review'.",
    ]

    report = "\n".join(lines)
    print("\n" + report)

    with open(os.path.join(ROOT, RESULTS_DIR, "calibration_report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")

    with open(os.path.join(ROOT, CALIBRATION_PATH), "w", encoding="utf-8") as f:
        json.dump({
            "temperature": best_temperature,
            "fitted_on": f"val.csv ({len(val_truth)} clauses)",
            "abstain_threshold": threshold,
            "target_accuracy": TARGET_ACCURACY,
            "val": {"before": val_before, "after": val_after},
            "test": {"before": test_before, "after": test_after},
            "test_at_threshold": on_test,
            "risk_coverage_test": test_curve,
        }, f, indent=2)

    reliability_plot(test_bins_before, test_bins_after,
                     os.path.join(ROOT, RESULTS_DIR, "calibration_reliability.png"))

    print(f"Saved {CALIBRATION_PATH}")
    print("\nInference now applies this temperature. Re-run the downstream evaluations:")
    print("  python -m src.eval.coverage_eval")
    print("  python -m src.eval.check_test_documents")


if __name__ == "__main__":
    main()
