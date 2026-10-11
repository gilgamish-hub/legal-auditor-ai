"""The coverage audit: what it claims is missing, and what it refuses to claim."""

import pytest

from src.inference.coverage import (
    ALL_CONTRACTS, audit_coverage, contract_types, guess_contract_type, load_base_rates,
)
from src.utils.config import OTHER_LABEL


def clause(category, confidence, risk="Low"):
    return {"clause": "text", "category": category, "confidence": confidence, "risk": risk}


def test_base_rates_cover_every_clause_type():
    base = load_base_rates()

    assert base["n_contracts"] == 510
    assert set(base["overall"]) == set(base["clause_types"])
    assert all(0 < rate <= 1 for rate in base["overall"].values())


def test_common_clause_types_are_the_common_ones():
    rates = load_base_rates()["overall"]

    # Governing Law is in almost every commercial contract; Warranty Duration is not
    assert rates["Governing Law"] > rates["Limitation of Liability"] > rates["Warranty Duration"]


@pytest.mark.parametrize("text, expected", [
    ("ENDORSEMENT AGREEMENT\n\nThis Agreement...", "ENDORSEMENT AGREEMENT"),
    ("EXCLUSIVE DISTRIBUTION AGREEMENT dated...", "DISTRIBUTOR AGREEMENT"),
    ("MASTER SERVICES AGREEMENT", "SERVICE AGREEMENT"),
    ("A memorandum about nothing in particular", None),
])
def test_contract_type_is_read_from_the_title(text, expected):
    assert guess_contract_type(text) == expected


def test_unknown_contract_type_falls_back_to_all_contracts():
    audit = audit_coverage([clause("Governing Law", 0.99)], contract_type="SHIPPING AGREEMENT")

    assert audit["basis"] == ALL_CONTRACTS
    assert audit["n_contracts"] == 510


def test_contract_type_narrows_the_comparison():
    audit = audit_coverage([clause("Governing Law", 0.99)], contract_type="SUPPLY AGREEMENT")

    group = load_base_rates()["by_contract_type"]["SUPPLY AGREEMENT"]

    assert audit["basis"] == "SUPPLY AGREEMENT"
    assert audit["n_contracts"] == group["n_contracts"] < 510

    # Insurance is far more usual in supply agreements than in contracts at large
    overall = load_base_rates()["overall"]["Insurance"]
    assert group["rates"]["Insurance"] > overall


def test_a_common_clause_type_is_reported_as_missing():
    audit = audit_coverage([clause("Insurance", 0.99)])

    missing = {row["type"]: row for row in audit["missing"]}
    assert "Governing Law" in missing
    assert missing["Governing Law"]["severity"] == "High"
    assert "Insurance" not in missing


def test_a_rare_clause_type_is_not_reported_as_missing():
    audit = audit_coverage([clause("Governing Law", 0.99)])

    # Warranty Duration is in 15% of contracts, so its absence is not a finding
    assert "Warranty Duration" not in {row["type"] for row in audit["missing"]}


def test_a_weak_match_is_unconfirmed_rather_than_missing():
    audit = audit_coverage([clause("Governing Law", 0.2)], min_confidence=0.5)

    assert "Governing Law" in {row["type"] for row in audit["unconfirmed"]}
    assert "Governing Law" not in {row["type"] for row in audit["missing"]}
    assert audit["present"] == []


def test_other_never_counts_as_a_clause_type():
    audit = audit_coverage([clause(OTHER_LABEL, 0.99)])

    assert audit["present"] == []
    assert audit["coverage_score"] == 0.0


def test_missing_findings_carry_their_measured_recall():
    audit = audit_coverage([clause("Governing Law", 0.99)])

    for row in audit["missing"]:
        assert 0 <= row["detection_recall"] <= 1
        assert row["weak_detector"] == (row["detection_recall"] < 0.8)


def test_coverage_score_rises_as_more_types_are_found():
    one = audit_coverage([clause("Governing Law", 0.99)])
    two = audit_coverage([clause("Governing Law", 0.99), clause("Term and Renewal", 0.99)])

    assert 0 < one["coverage_score"] < two["coverage_score"] < 1


def test_every_published_contract_type_has_enough_contracts():
    by_type = load_base_rates()["by_contract_type"]

    assert contract_types()
    assert all(by_type[name]["n_contracts"] >= 15 for name in contract_types())
