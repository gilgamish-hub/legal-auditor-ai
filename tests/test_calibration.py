"""Temperature scaling and the abstention threshold."""

import json
import os

import numpy as np
import pytest

from src.eval.calibrate import brier, expected_calibration_error, pick_threshold, risk_coverage
from src.inference.predict import ROOT, softmax
from src.utils.config import CALIBRATION_PATH

LOGITS = np.array([
    [4.0, 1.0, 0.0],
    [0.6, 0.5, 0.4],
    [2.0, 2.0, 1.0],
])


def test_softmax_is_a_distribution():
    probs = softmax(LOGITS)

    assert np.allclose(probs.sum(axis=1), 1)
    assert (probs > 0).all()


def test_temperature_cannot_change_the_prediction():
    """The whole point: calibration moves confidence, never the label."""
    cold = softmax(LOGITS, 0.5).argmax(axis=1)
    warm = softmax(LOGITS, 3.0).argmax(axis=1)

    assert (cold == softmax(LOGITS, 1.0).argmax(axis=1)).all()
    assert (warm == cold).all()


def test_higher_temperature_lowers_confidence():
    assert softmax(LOGITS, 3.0).max(axis=1).mean() < softmax(LOGITS, 1.0).max(axis=1).mean()
    assert softmax(LOGITS, 0.5).max(axis=1).mean() > softmax(LOGITS, 1.0).max(axis=1).mean()


def test_softmax_survives_large_logits():
    """Subtracting the row max keeps exp() from overflowing."""
    probs = softmax(np.array([[1000.0, 999.0, -1000.0]]))

    assert np.isfinite(probs).all()
    assert np.isclose(probs.sum(), 1)


def test_perfect_calibration_scores_zero_error():
    confidence = np.array([0.95] * 100)
    correct = np.array([True] * 95 + [False] * 5)

    error, _ = expected_calibration_error(confidence, correct)
    assert error < 0.01


def test_overconfidence_is_measured():
    confidence = np.array([0.99] * 100)
    correct = np.array([True] * 60 + [False] * 40)

    error, _ = expected_calibration_error(confidence, correct)
    assert error == pytest.approx(0.39, abs=0.01)


def test_brier_rewards_the_confident_and_correct():
    truth = np.array([0, 0])
    sure = np.array([[0.99, 0.01], [0.99, 0.01]])
    unsure = np.array([[0.51, 0.49], [0.51, 0.49]])

    assert brier(sure, truth) < brier(unsure, truth)


def test_abstaining_trades_coverage_for_accuracy():
    rng = np.random.RandomState(0)
    confidence = rng.uniform(0.3, 1.0, 500)
    # Correctness that rises with confidence, as a working model's does
    correct = rng.uniform(size=500) < confidence

    rows = risk_coverage(confidence, correct)

    assert rows[0]["coverage"] > rows[-1]["coverage"]
    assert rows[0]["accuracy_kept"] < rows[-1]["accuracy_kept"]
    assert all(0 <= row["coverage"] <= 1 for row in rows)


def test_threshold_is_the_most_generous_one_that_hits_the_target():
    rows = [
        {"threshold": 0.5, "accuracy_kept": 0.90},
        {"threshold": 0.7, "accuracy_kept": 0.95},
        {"threshold": 0.9, "accuracy_kept": 0.98},
    ]

    assert pick_threshold(rows, 0.95)["threshold"] == 0.7
    assert pick_threshold(rows, 0.99) is None


def test_the_published_calibration_is_sane():
    path = os.path.join(ROOT, CALIBRATION_PATH)
    if not os.path.exists(path):
        pytest.skip("calibration.json not built")

    with open(path, encoding="utf-8") as f:
        fitted = json.load(f)

    assert 0.05 < fitted["temperature"] < 10
    assert 0 < fitted["abstain_threshold"] < 1

    # Accuracy must be identical before and after, or the scaling is wrong
    assert fitted["test"]["before"]["accuracy"] == fitted["test"]["after"]["accuracy"]

    # And the kept clauses must beat answering everything
    assert fitted["test_at_threshold"]["accuracy_kept"] > fitted["test"]["after"]["accuracy"]
