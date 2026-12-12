import json
from pathlib import Path

import pytest

from api import ingest
from api.sources import IntegrityError
from api.stats import Z_95, infer_k, wilson_interval

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "wilson_cases.json").read_text())


def test_fixture_z_matches():
    assert Z_95 == FIXTURE["z"]


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: f"{c['k']}/{c['n']}")
def test_wilson_matches_fixture(case):
    lo, hi = wilson_interval(case["k"], case["n"])
    assert abs(lo - case["lo"]) <= FIXTURE["tolerance"]
    assert abs(hi - case["hi"]) <= FIXTURE["tolerance"]
    if case["published"]:
        assert (round(lo, 3), round(hi, 3)) == tuple(case["published"])


def test_wilson_rejects_bad_counts():
    with pytest.raises(ValueError):
        wilson_interval(6, 5)
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: f"{c['k']}/{c['n']}")
def test_infer_k_roundtrip(case):
    assert infer_k(case["k"] / case["n"], case["n"]) == case["k"]


@pytest.mark.parametrize("case", FIXTURE["not_k_over_n"], ids=lambda c: f"{c['p']}@{c['n']}")
def test_infer_k_rejects_non_multiples(case):
    with pytest.raises(ValueError):
        infer_k(case["p"], case["n"])


def test_ingest_wilson_computes_when_missing():
    lo, hi, source = ingest.wilson(11, 25, None, None, "test")
    assert source == "computed"
    assert (lo, hi) == wilson_interval(11, 25)


def test_ingest_wilson_accepts_file_values_and_snaps_bounds():
    lo, hi, source = ingest.wilson(0, 5, 1e-17, 0.4345, "test")
    assert source == "file" and lo == 0.0 and hi == 0.4345


def test_ingest_wilson_rejects_wrong_file_values():
    with pytest.raises(IntegrityError, match="does not match"):
        ingest.wilson(11, 25, 0.30, 0.629, "test")


def test_ingest_k_of_rejects_non_k_over_n():
    with pytest.raises(IntegrityError, match="not k/n"):
        ingest.k_of(0.3, 25, "test")
