"""Test documents with an answer key, so the app can be checked without legal training.

Picks whole contracts from the held-out test split, writes each one as a .txt and a
.pdf to upload, and writes ANSWER_KEY.md: the clause types the CUAD lawyers marked in
that contract, and the types the coverage audit should therefore report as missing.

Checking the app is then a comparison, not a legal judgement. Nothing here is the
model's own output - the key comes from the annotations only.

    python -m src.eval.make_test_documents
"""

import json
import os
import re

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate

from src.data.clause_base_rates import contract_type
from src.inference.coverage import (
    MIN_REPORTED_RATE, contract_types, describe_basis, rates_for, severity_for,
)
from src.utils.config import PROCESSED_DIR, RAW_DATA_PATH, OTHER_LABEL

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "data", "test_documents")

# Enough clause types to be worth checking, short enough to classify on a CPU
MIN_TYPES = 5
MAX_CHARS = 20000
MAX_DOCUMENTS = 6


def slug(title):
    name = re.sub(r"[^A-Za-z0-9]+", "-", title.split("-")[0]).strip("-").lower()
    return name[:40] or "contract"


def pick_contracts(gold, texts):
    """One contract per contract type that has its own base rates, shortest first."""
    picked = []

    for name in contract_types():
        candidates = sorted(
            (len(texts[c]), c) for c, labels in gold.items()
            if contract_type(c) == name and len(labels) >= MIN_TYPES and len(texts[c]) <= MAX_CHARS
        )
        if candidates:
            picked.append((name, candidates[0][1]))

        if len(picked) == MAX_DOCUMENTS:
            break

    return picked


def write_pdf(path, text):
    """A text PDF, so the upload path is exercised too."""
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["Normal"], fontSize=9, leading=13)

    doc = SimpleDocTemplate(
        path, pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
    )

    flow = []
    for block in text.split("\n\n"):
        block = " ".join(block.split())
        if not block:
            continue
        # The standard PDF fonts are latin-1; a test fixture does not need more
        safe = block.encode("latin-1", "replace").decode("latin-1")
        flow.append(Paragraph(safe.replace("&", "&amp;").replace("<", "&lt;"), body))

    doc.build(flow)


def answer_key(picked, gold, counts, texts):
    lines = [
        "# Answer key for the test documents",
        "",
        "Every clause type below comes from the **CUAD lawyers' annotations**, not from the",
        "model. These contracts are in the held-out test split, so the model was never",
        "trained or tuned on them.",
        "",
        "How to use this: open the app, load one document, and compare.",
        "",
        "1. **Clause types the lawyers marked** should appear under *Found in this document*.",
        "   A type listed here but reported as missing by the app is a **false alarm**.",
        "2. **Clause types the app should report as missing** are listed per document below.",
        "   They are the types that are usual for this contract type and that the lawyers",
        "   did not mark anywhere in this contract.",
        "3. Anything the app finds that is *not* in the lawyers' list is either a **false",
        "   positive** or a clause the annotators did not cover. Note it and move on; the",
        "   per-clause numbers in the README already measure this properly.",
        "",
        "`python -m src.eval.check_test_documents` does this comparison automatically.",
        "",
        "> The annotations mark what is present. Treating an unmarked clause type as absent",
        "> is an assumption, and it is the same one the evaluation in the README makes.",
        "",
    ]

    for name, contract in picked:
        labels = gold[contract]
        basis, n_contracts, rates = rates_for(name)
        missing = sorted(
            ((label, rate) for label, rate in rates.items()
             if label not in labels and rate >= MIN_REPORTED_RATE),
            key=lambda kv: -kv[1],
        )

        lines += [
            "---",
            "",
            f"## {name.title()}",
            "",
            f"* Files: `{slug(contract)}.txt` and `{slug(contract)}.pdf`",
            f"* CUAD contract: `{contract}`",
            f"* {len(texts[contract]):,} characters",
            f"* Compared against **{describe_basis(basis, n_contracts)}** in CUAD",
            f"* In the app, set *Compare against* to **{name}** (or leave it on detect)",
            "",
            f"### Should be found ({len(labels)} clause types the lawyers marked)",
            "",
            "| Clause type | Clauses marked | Usual in this contract type |",
            "| --- | --- | --- |",
        ]
        for label in sorted(labels):
            lines.append(f"| {label} | {counts[(contract, label)]} | {rates.get(label, 0):.0%} |")

        lines += [
            "",
            f"### Should be reported as missing ({len(missing)})",
            "",
        ]
        if missing:
            lines += ["| Clause type | Usual in this contract type | Expected severity |",
                      "| --- | --- | --- |"]
            lines += [f"| {label} | {rate:.0%} | {severity_for(rate)} |" for label, rate in missing]
        else:
            lines.append("Nothing: this contract has every clause type that is usual here.")
        lines.append("")

    return "\n".join(lines)


def main():
    test = pd.read_csv(os.path.join(ROOT, PROCESSED_DIR, "test.csv"))
    annotated = test[test["label"] != OTHER_LABEL]

    gold = {c: set(part["label"]) for c, part in annotated.groupby("contract")}
    counts = annotated.groupby(["contract", "label"]).size().to_dict()

    with open(os.path.join(ROOT, RAW_DATA_PATH), encoding="utf-8") as f:
        data = json.load(f)
    texts = {item["title"]: item["paragraphs"][0]["context"] for item in data["data"]}

    picked = pick_contracts(gold, texts)
    os.makedirs(OUT_DIR, exist_ok=True)

    for name, contract in picked:
        base = os.path.join(OUT_DIR, slug(contract))

        with open(f"{base}.txt", "w", encoding="utf-8") as f:
            f.write(texts[contract])
        write_pdf(f"{base}.pdf", texts[contract])

        print(f"{name:30s} {len(gold[contract]):2d} clause types  ->  {slug(contract)}.txt/.pdf")

    key_path = os.path.join(OUT_DIR, "ANSWER_KEY.md")
    with open(key_path, "w", encoding="utf-8") as f:
        f.write(answer_key(picked, gold, counts, texts))

    print(f"\n{len(picked)} documents and the answer key in {OUT_DIR}")


if __name__ == "__main__":
    main()
