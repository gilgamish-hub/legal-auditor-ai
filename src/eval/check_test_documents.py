"""Check the app's findings on whole contracts against the lawyers' annotations.

src/eval/coverage_eval.py measures the step from clause labels to a contract-level
finding, but it starts from clauses the annotators had already marked out. This script
starts from the **raw contract text**, so clause splitting is included: the same path a
real upload takes.

For each test document: run the audit, then compare the clause types found against the
types the CUAD lawyers marked in that contract.

  hit          the lawyers marked it and the app found it
  false alarm  the lawyers marked it and the app reported it missing  <- the one that hurts
  extra        the app found a type the lawyers did not mark

    python -m src.eval.check_test_documents
"""

import json
import os
import re
import sys

import pandas as pd

from src.eval.make_test_documents import OUT_DIR, slug
from src.inference.coverage import audit_coverage, describe_basis, guess_contract_type
from src.inference.predict import audit_document
from src.utils.config import OTHER_LABEL, PROCESSED_DIR, RAW_DATA_PATH, RESULTS_DIR

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORT_PATH = os.path.join(ROOT, RESULTS_DIR, "document_level_report.txt")


def load_gold():
    """Clause types the lawyers marked, per contract, keyed by file slug."""
    test = pd.read_csv(os.path.join(ROOT, PROCESSED_DIR, "test.csv"))
    annotated = test[test["label"] != OTHER_LABEL]

    return {
        slug(contract): (contract, set(part["label"]))
        for contract, part in annotated.groupby("contract")
    }


def check_document(path, gold_types):
    text = open(path, encoding="utf-8").read()

    results = audit_document(text)
    contract_type = guess_contract_type(text)
    coverage = audit_coverage(results, contract_type)

    found = {row["type"] for row in coverage["present"]}
    unconfirmed = {row["type"] for row in coverage["unconfirmed"]}
    reported_missing = {row["type"] for row in coverage["missing"]}

    return {
        "clauses": len(results),
        "contract_type": contract_type,
        "basis": describe_basis(coverage["basis"], coverage["n_contracts"]),
        "coverage_score": coverage["coverage_score"],
        "hits": sorted(gold_types & found),
        "false_alarms": sorted(gold_types & reported_missing),
        "weak_but_seen": sorted(gold_types & unconfirmed),
        "extras": sorted(found - gold_types),
        "missing_calls": sorted(reported_missing),
    }


def main():
    gold = load_gold()
    documents = sorted(f for f in os.listdir(OUT_DIR) if f.endswith(".txt"))

    if not documents:
        sys.exit("No test documents. Run: python -m src.eval.make_test_documents")

    lines = [
        "Document-level check on whole contracts",
        "=" * 74,
        "Raw contract text in, clause types out, compared with the CUAD annotations.",
        "Clause splitting is included here, unlike results/coverage_detection_report.txt.",
        "",
    ]

    totals = {"hits": 0, "false_alarms": 0, "extras": 0, "weak_but_seen": 0, "gold": 0}

    for filename in documents:
        name = filename[:-4]
        if name not in gold:
            print(f"Skipping {filename}: not in the test split")
            continue

        contract, gold_types = gold[name]
        print(f"Classifying {filename}...")
        outcome = check_document(os.path.join(OUT_DIR, filename), gold_types)

        totals["hits"] += len(outcome["hits"])
        totals["false_alarms"] += len(outcome["false_alarms"])
        totals["extras"] += len(outcome["extras"])
        totals["weak_but_seen"] += len(outcome["weak_but_seen"])
        totals["gold"] += len(gold_types)

        recall = len(outcome["hits"]) / len(gold_types) if gold_types else 0.0

        lines += [
            "-" * 74,
            f"{outcome['contract_type'] or 'contract type not detected'}  ({filename})",
            f"  {outcome['clauses']} clauses  |  compared with {outcome['basis']}"
            f"  |  coverage score {outcome['coverage_score']:.0%}",
            f"  annotated clause types found: {len(outcome['hits'])}/{len(gold_types)}"
            f"  ({recall:.0%})",
            f"    found        : {', '.join(outcome['hits']) or '-'}",
            f"    FALSE ALARMS : {', '.join(outcome['false_alarms']) or 'none'}",
            f"    seen weakly  : {', '.join(outcome['weak_but_seen']) or 'none'}",
            f"    extra        : {', '.join(outcome['extras']) or 'none'}",
            f"    called missing: {', '.join(outcome['missing_calls']) or 'none'}",
            "",
        ]

    recall = totals["hits"] / totals["gold"] if totals["gold"] else 0.0
    precision = (totals["hits"] / (totals["hits"] + totals["extras"])
                 if totals["hits"] + totals["extras"] else 0.0)

    lines += [
        "=" * 74,
        f"Across {len(documents)} contracts and {totals['gold']} annotated clause types:",
        f"  found                 {totals['hits']:3d}  ({recall:.0%} recall)",
        f"  reported missing      {totals['false_alarms']:3d}  <- false alarms",
        f"  seen below threshold  {totals['weak_but_seen']:3d}  (reported as unconfirmed, not missing)",
        f"  extra types found     {totals['extras']:3d}  ({precision:.0%} precision against the annotations)",
        "",
        "An 'extra' is not always wrong: the annotators marked what they were asked about,",
        "so a type they left unmarked can still be in the contract. False alarms are the",
        "unambiguous errors, because the lawyers did mark those types.",
    ]

    report = "\n".join(lines)
    print("\n" + report)

    os.makedirs(os.path.join(ROOT, RESULTS_DIR), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nSaved {REPORT_PATH}")


if __name__ == "__main__":
    main()
