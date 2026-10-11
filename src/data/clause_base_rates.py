"""How often each clause type appears in the 510 CUAD contracts.

The app uses these rates to report clause types that are *missing* from a
contract: a contract with no Limitation of Liability is unusual, and that is a
finding the per-clause classifier alone cannot produce.

Writes results/clause_base_rates.json, which is small enough to commit, so the
app never needs the 40 MB cuad.json at runtime.

    python -m src.data.clause_base_rates
"""

import json
import os
import re
from collections import Counter

from src.data.load_cuad import load_cuad, extract_clauses
from src.data.preprocess import preprocess
from src.utils.config import RESULTS_DIR, BASE_RATES_PATH, MIN_CONTRACTS_PER_TYPE

# CUAD titles end with the contract type:
# 'ADAMSGOLFINC_03_21_2005-EX-10.17-ENDORSEMENT AGREEMENT'
# 'LohaCompanyltd_20191209_F-1_EX-10.16_11917878_EX-10.16_Supply Agreement'
TITLE_TAIL = re.compile(r"[-_]([^-_]+)$")

# Same contract type, different wording in the file name
TYPE_ALIASES = {
    "SERVICES AGREEMENT": "SERVICE AGREEMENT",
    "DISTRIBUTION AGREEMENT": "DISTRIBUTOR AGREEMENT",
    "TRANSPORTATION AGREEMENT": "TRANSPORTATION SERVICE AGREEMENT",
}


def contract_type(title):
    match = TITLE_TAIL.search(title)
    tail = match.group(1) if match else title

    # File names leave exhibit numbers behind: '10.16 Supply Agreement'
    tail = re.sub(r"[^A-Za-z ]+", " ", tail)
    name = " ".join(tail.split()).upper()

    return TYPE_ALIASES.get(name, name)


def presence_rates(df, contracts):
    """Fraction of `contracts` that contain at least one clause of each type."""
    n = len(contracts)
    if n == 0:
        return {}

    in_scope = df[df["contract"].isin(contracts)]
    counts = Counter(in_scope.drop_duplicates(["contract", "label"])["label"])

    return {label: round(count / n, 4) for label, count in counts.most_common()}


def build():
    data = load_cuad()
    samples = extract_clauses(data)

    # The same filters as training, so the clause types match the model's labels
    df = preprocess(samples)

    all_contracts = sorted({item["title"] for item in data["data"]})
    types = {title: contract_type(title) for title in all_contracts}

    by_contract_type = {}
    for name, count in Counter(types.values()).most_common():
        if count < MIN_CONTRACTS_PER_TYPE:
            continue
        members = [t for t in all_contracts if types[t] == name]
        by_contract_type[name] = {
            "n_contracts": count,
            "rates": presence_rates(df, members),
        }

    out = {
        "source": "CUAD v1 annotations",
        "n_contracts": len(all_contracts),
        "clause_types": sorted(df["label"].unique()),
        "min_contracts_per_type": MIN_CONTRACTS_PER_TYPE,
        "overall": presence_rates(df, all_contracts),
        "by_contract_type": by_contract_type,
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(BASE_RATES_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\nClause presence across {out['n_contracts']} contracts:")
    for label, rate in out["overall"].items():
        print(f"  {rate:6.1%}  {label}")

    print(f"\nContract types with at least {MIN_CONTRACTS_PER_TYPE} contracts: "
          f"{len(by_contract_type)} ({sum(v['n_contracts'] for v in by_contract_type.values())} contracts)")
    print(f"Saved {BASE_RATES_PATH}")


if __name__ == "__main__":
    build()
