"""End-to-end ingest: committed output is fresh, every contract rule holds, and corrupted inputs fail."""
import csv
import io
import json
import re

import pytest

from api import ingest
from api import schemas as S
from api.sources import IntegrityError, SourceSchemaError
from api.stats import wilson_interval


def _docs(files):
    return {name: json.loads(text) for name, text in files.items()}


# --------------------------------------------------------------------------- committed output


def test_committed_output_is_fresh(fresh):
    """Fails when raw data, ingest code or the contract changed without re-running ingest."""
    problems = ingest.diff_against(ingest.DEFAULT_OUT, fresh)
    assert not problems, "run `python api/ingest.py`:\n" + "\n".join(problems)


def test_contract_schema_file_matches_models(repo):
    on_disk = json.loads((repo / "frontend/public/data/contract.schema.json").read_text(encoding="utf-8"))
    assert on_disk == S.contract_json_schema()


def test_every_output_validates(fresh):
    docs = _docs(fresh)
    manifest = S.Manifest.model_validate(docs["manifest.json"])
    S.ReconciliationReport.model_validate(docs["reconciliation.json"])
    for entry in manifest.datasets:
        env = S.DatasetEnvelope.model_validate(docs[f"{entry.id}.json"])
        assert env.row_schema == entry.row_schema
        assert len(env.rows) == entry.row_count
        model = S.ROW_MODELS[entry.row_schema]
        for row in env.rows:
            model.model_validate(row)
            assert set(row) == set(model.model_fields), "every field must be present (null when missing)"


def test_manifest_provenance_is_complete(fresh):
    manifest = json.loads(fresh["manifest.json"])
    for d in manifest["datasets"]:
        assert re.fullmatch(r"[0-9a-f]{64}", d["source"]["sha256"]), d["id"]
        assert d["generating_script"], d["id"]
        assert d["generated_at"]["value"], d["id"]
        assert d["generated_at"]["source"], d["id"]
        assert d["git_commit"]["source"] or d["git_commit"]["value"] is None, d["id"]
        if d["seed_range"]:
            assert d["seed_range"]["min"] <= d["seed_range"]["max"]


def test_commit_comes_from_experiment_manifest_when_listed(repo, fresh):
    exp = json.loads((repo / ingest.EXP_MANIFEST).read_text(encoding="utf-8"))
    listed = set(exp["artifacts"].values())
    datasets = json.loads(fresh["manifest.json"])["datasets"]
    assert any(d["source"]["path"] in listed for d in datasets)
    for d in datasets:
        if d["source"]["path"] in listed:
            assert d["git_commit"] == {"value": exp["git_commit"], "source": ingest.EXP_MANIFEST}, d["id"]
        else:
            assert d["git_commit"]["source"] != ingest.EXP_MANIFEST, d["id"]


def test_cells_are_k_over_n_with_wilson(fresh):
    docs = _docs(fresh)
    checked = 0
    for entry in docs["manifest.json"]["datasets"]:
        if entry["row_schema"] not in ("SweepCell", "AblationRow"):
            continue
        for row in docs[f"{entry['id']}.json"]["rows"]:
            assert row["collapse_prob"] * row["n"] == pytest.approx(row["k"], abs=1e-9)
            lo, hi = wilson_interval(row["k"], row["n"])
            assert row["wilson_lo"] == pytest.approx(lo, abs=1e-4)
            assert row["wilson_hi"] == pytest.approx(hi, abs=1e-4)
            checked += 1
    assert checked > 200


def test_telemetry_depth_levels_are_declared_unavailable(fresh):
    manifest = json.loads(fresh["manifest.json"])
    for d in manifest["datasets"]:
        if d["row_schema"] == "TickTelemetry":
            for side in ("bid", "ask"):
                for lvl in range(1, 6):
                    assert f"{side}_depth_l{lvl}" in d["unavailable_fields"]


# --------------------------------------------------------------------------- corrupted inputs


def _edit_json(fn):
    def apply(text):
        doc = json.loads(text)
        fn(doc)
        return json.dumps(doc, indent=2)
    return apply


def _edit_csv(fn):
    def apply(text):
        rows = list(csv.reader(io.StringIO(text)))
        fn(rows)
        out = io.StringIO()
        csv.writer(out, lineterminator="\n").writerows(rows)
        return out.getvalue()
    return apply


def _first_ablation(doc):
    return doc["ablation_study"][next(iter(doc["ablation_study"]))]


CORRUPTIONS = {
    "csv column dropped": (ingest.S4_CSV, _edit_csv(lambda rows: [r.pop() for r in rows]),
                           SourceSchemaError, "column drift"),
    "csv column renamed": (ingest.S1_EP, _edit_csv(lambda rows: rows[0].__setitem__(0, "regime")),
                           SourceSchemaError, "column drift"),
    "json key renamed": (ingest.S4_JSON,
                         _edit_json(lambda d: d["sweep_results"][0].__setitem__("collapse_probability",
                                                                                 d["sweep_results"][0].pop("collapse_prob"))),
                         SourceSchemaError, "shape drift"),
    "json key added": (ingest.S3_JSON, _edit_json(lambda d: d["meta"].__setitem__("schema_version", 2)),
                       SourceSchemaError, "shape drift"),
    "unknown regime": (ingest.S1_EP, _edit_csv(lambda rows: rows[1].__setitem__(0, "FLASH_CRASH")),
                       SourceSchemaError, "unknown regime"),
    "collapse_prob not k/n": (ingest.S4_JSON, _edit_json(lambda d: _first_ablation(d).__setitem__("collapse_prob", 0.5)),
                              IntegrityError, "not k/n"),
    "wilson CI wrong": (ingest.S4_JSON,
                        _edit_json(lambda d: _first_ablation(d).__setitem__(
                            "collapse_ci", [_first_ablation(d)["collapse_ci"][0] + 0.05, _first_ablation(d)["collapse_ci"][1]])),
                        IntegrityError, "Wilson CI in file"),
    "csv/json twins disagree": (ingest.S4_CSV, _edit_csv(lambda rows: rows[1].__setitem__(7, "123.456")),
                                IntegrityError, "CSV .* != JSON"),
    "critical threshold not reproducible": (
        ingest.S3_JSON,
        _edit_json(lambda d: d["critical_thresholds"][next(iter(d["critical_thresholds"]))].__setitem__(
            "critical_mm_threshold", 999)),
        IntegrityError, "critical_thresholds"),
    "generating script changed": (ingest.S4_SCRIPT, lambda t: t.replace("seed=50000 + run_count", "seed=60000 + run_count"),
                                  SourceSchemaError, "expected code pattern not found"),
}


@pytest.mark.parametrize("name", list(CORRUPTIONS))
def test_corrupted_input_fails_ingest(mirror, corrupt, name):
    rel, fn, exc, message = CORRUPTIONS[name]
    corrupt(rel, fn)
    with pytest.raises(exc, match=message):
        ingest.run(mirror, now="2000-01-01T00:00:00Z")


def test_main_exits_2_and_writes_nothing_on_drift(mirror, corrupt, tmp_path, capsys):
    rel, fn, _, _ = CORRUPTIONS["csv column dropped"]
    corrupt(rel, fn)
    out = tmp_path / "out"
    assert ingest.main(["--root", str(mirror), "--out", str(out)]) == 2
    assert not out.exists()
    assert "SourceSchemaError" in capsys.readouterr().err


def test_mirror_ingests_cleanly(mirror, tmp_path):
    """Guards the corruption tests: the untouched copy must ingest without errors."""
    out = tmp_path / "out"
    assert ingest.main(["--root", str(mirror), "--out", str(out)]) == 0
    assert (out / "manifest.json").is_file()


def test_check_flags_stale_output(fresh, tmp_path):
    ingest.write(tmp_path, fresh)
    assert ingest.diff_against(tmp_path, fresh) == []
    (tmp_path / "s4_ablation.json").write_text("{}", encoding="utf-8")
    (tmp_path / "leftover.json").write_text("{}", encoding="utf-8")
    assert sorted(ingest.diff_against(tmp_path, fresh)) == ["stale s4_ablation.json", "unexpected leftover.json"]
