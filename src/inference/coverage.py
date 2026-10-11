"""Which clause types a contract is missing.

The classifier answers "what is this clause?". A contract review also needs the
opposite question: "what should be here and is not?". A distribution agreement
with no Limitation of Liability and no Audit Rights is unusual, and that is the
kind of finding a per-clause label cannot express.

"Unusual" is measured against the 510 lawyer-annotated CUAD contracts
(results/clause_base_rates.json, built by src/data/clause_base_rates.py), either
across all of them or within the same contract type.
"""

import functools
import json
import os
import re

from src.utils.config import (
    BASE_RATES_PATH, DETECTION_METRICS_PATH, OTHER_LABEL,
    PRESENCE_MIN_CONFIDENCE, MISSING_SEVERITY, LOW_RECALL,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ALL_CONTRACTS = "all contracts"

# The lowest base rate that is still worth reporting as missing
MIN_REPORTED_RATE = min(rate for rate, _ in MISSING_SEVERITY)


@functools.lru_cache(maxsize=1)
def load_base_rates(path=None):
    path = path or os.path.join(ROOT, BASE_RATES_PATH)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{BASE_RATES_PATH} is missing. Build it with: python -m src.data.clause_base_rates"
        )

    with open(path, encoding="utf-8") as f:
        return json.load(f)


@functools.lru_cache(maxsize=1)
def detection_recall():
    """How often the model finds each clause type in a contract that has it.

    Measured on the held-out test contracts by src/eval/coverage_eval.py. A type
    the model only finds in 70% of the contracts that contain it will sometimes
    be reported as missing when it is not, and the app says so.
    """
    path = os.path.join(ROOT, DETECTION_METRICS_PATH)
    if not os.path.exists(path):
        return {}

    with open(path, encoding="utf-8") as f:
        metrics = json.load(f)

    # The run whose threshold matches the one the audit uses
    runs = metrics["sweep"]
    run = min(runs, key=lambda r: abs(r["threshold"] - metrics["min_confidence"]))

    return {label: m["recall"] for label, m in run["per_type"].items()}


def contract_types():
    """Contract types that have their own base rates, most contracts first."""
    by_type = load_base_rates()["by_contract_type"]
    return sorted(by_type, key=lambda name: -by_type[name]["n_contracts"])


def guess_contract_type(text, window=400):
    """Find a known contract type in the opening lines, usually the title."""
    head = " ".join(text[:window].split()).upper()

    # Longest name first, so "TRADEMARK LICENSE AGREEMENT" wins over "LICENSE AGREEMENT"
    for name in sorted(contract_types(), key=len, reverse=True):
        words = name.replace(" AGREEMENT", "").split()
        # Match each word by its stem, so "DISTRIBUTION AGREEMENT" finds the rates
        # of "DISTRIBUTOR AGREEMENT" and "LICENSING" finds "LICENSE"
        stems = [re.escape(word[:6]) + r"\w*" for word in words]
        if re.search(r"\b" + r"\s+".join(stems) + r"\s+AGREEMENT", head):
            return name

    return None


def describe_basis(basis, n_contracts):
    """'23 endorsement agreements' or 'all 510 CUAD contracts', for captions."""
    if basis == ALL_CONTRACTS:
        return f"all {n_contracts} CUAD contracts"

    return f"{n_contracts} {basis.lower()}s"


def rates_for(contract_type):
    base = load_base_rates()

    if contract_type and contract_type in base["by_contract_type"]:
        group = base["by_contract_type"][contract_type]
        return contract_type, group["n_contracts"], group["rates"]

    return ALL_CONTRACTS, base["n_contracts"], base["overall"]


def severity_for(rate):
    for threshold, level in MISSING_SEVERITY:
        if rate >= threshold:
            return level
    return None


def audit_coverage(results, contract_type=None, min_confidence=PRESENCE_MIN_CONFIDENCE):
    """Compare the clause types found in a document with what is usual.

    `results` is the output of audit_document(). A clause type counts as found
    only if one clause reaches `min_confidence`; a type that was predicted only
    below it is reported as unconfirmed rather than missing, because a weak
    detection is not evidence of absence.
    """
    basis, n_contracts, rates = rates_for(contract_type)

    best = {}
    counts = {}
    for r in results:
        label = r["category"]
        if label == OTHER_LABEL:
            continue
        best[label] = max(best.get(label, 0.0), r["confidence"])
        counts[label] = counts.get(label, 0) + 1

    found = {label for label, confidence in best.items() if confidence >= min_confidence}

    present = [
        {
            "type": label,
            "n_clauses": counts[label],
            "confidence": best[label],
            "base_rate": rates.get(label, 0.0),
        }
        for label in sorted(found, key=lambda l: -rates.get(l, 0.0))
    ]

    recall = detection_recall()

    missing, unconfirmed = [], []
    for label, rate in sorted(rates.items(), key=lambda kv: -kv[1]):
        if label in found or rate < MIN_REPORTED_RATE:
            continue

        row = {
            "type": label,
            "base_rate": rate,
            "severity": severity_for(rate),
            "detection_recall": recall.get(label),
            # The model misses this type often enough that "missing" may be its mistake
            "weak_detector": recall.get(label, 1.0) < LOW_RECALL,
        }

        # Predicted, but never confidently: not a confirmed omission
        if label in best:
            row["confidence"] = best[label]
            unconfirmed.append(row)
        else:
            missing.append(row)

    expected = {label: rate for label, rate in rates.items() if rate >= MIN_REPORTED_RATE}
    total = sum(expected.values())
    covered = sum(rate for label, rate in expected.items() if label in found)

    return {
        "basis": basis,
        "n_contracts": n_contracts,
        "min_confidence": min_confidence,
        "present": present,
        "missing": missing,
        "unconfirmed": unconfirmed,
        "n_expected": len(expected),
        "coverage_score": (covered / total) if total else 0.0,
    }
