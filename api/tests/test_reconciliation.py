import json
import re

import pytest

KNOWN_DISCREPANCIES = [
    "rng.philox_variant",                      # docs say Philox-4x32, code uses PHILOX_M2x32
    "tests.python_total",                      # 37/42/58/62 claimed vs 63 test functions
    "tests.python_modules",                    # 12 modules claimed vs 14
    "phase7.speedup_10k",                      # "1.17x" vs 0.38x in gpu_acceleration_results
    "milestone3.min_orders_per_sec_10k",       # "exceeds 150k" vs min 147,632.8
    "threshold.ncrit.sell_shock_2_5.phase14",  # N_crit 2 claimed vs 1 in the data
]
KNOWN_CONSISTENT = ["rng.philox_rounds", "threshold.ncrit.sell_shock_2_5.phase10"]


@pytest.fixture(scope="module")
def report(fresh):
    return json.loads(fresh["reconciliation.json"])


@pytest.fixture(scope="module")
def facts(report):
    return {f["id"]: f for f in report["facts"]}


def test_no_locator_failed(report):
    failed = [f["id"] for f in report["facts"] if f["status"] == "extraction_failed"]
    assert not failed, f"document locators matched nothing: {failed}"


def test_fact_ids_are_unique(report):
    ids = [f["id"] for f in report["facts"]]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("fact_id", KNOWN_DISCREPANCIES)
def test_known_discrepancy_reported(facts, fact_id):
    assert facts[fact_id]["status"] == "discrepancy"


@pytest.mark.parametrize("fact_id", KNOWN_CONSISTENT)
def test_known_consistent(facts, fact_id):
    assert facts[fact_id]["status"] == "consistent"


def test_status_follows_observations(report):
    for f in report["facts"]:
        refs = [o for o in f["observations"] if o["role"] == "reference"]
        claims = [o for o in f["observations"] if o["role"] == "claim"]
        assert claims, f["id"]
        if f["status"] == "discrepancy":
            assert any(c["agrees"] is False for c in claims), f["id"]
        elif f["status"] == "consistent":
            assert refs and all(c["agrees"] is True for c in claims), f["id"]
        elif f["status"] == "unverified":
            assert not refs or refs[0]["value"] is None, f["id"]


def test_counts_add_up(report):
    total = {k: 0 for k in report["counts"]}
    for f in report["facts"]:
        total[f["status"]] += 1
    assert total == report["counts"]


def _norm(s: str) -> str:
    return re.sub(r"[\s|*`]+", "", s)


def test_every_cited_line_contains_its_excerpt(repo, report):
    cited = 0
    for f in report["facts"]:
        for o in f["observations"]:
            src = o["source"]
            if src["kind"] not in ("doc", "code") or src["line"] is None or not src["excerpt"]:
                continue
            lines = (repo / src["path"]).read_text(encoding="utf-8").splitlines()
            line = lines[src["line"] - 1]
            assert _norm(src["excerpt"])[:150] in _norm(line), f"{f['id']}: {src['path']}:{src['line']}"
            cited += 1
    assert cited > 100


def test_claims_cite_scanned_documents(report):
    scanned = set(report["documents_scanned"])
    for f in report["facts"]:
        for o in f["observations"]:
            if o["role"] == "claim" and o["source"]["kind"] == "doc":
                assert o["source"]["path"] in scanned, f["id"]
