"""Raw-file drift: every registered source must fail loudly when its shape changes."""
import json
from pathlib import Path

import pytest

from api.sources import CSV_SPECS, JSON_MAP_MODELS, JSON_MODELS, SourceSchemaError, read_csv, read_json


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")


def _head(repo: Path, rel: str) -> tuple[list[str], list[str]]:
    lines = (repo / rel).read_text(encoding="utf-8").splitlines()
    return lines[0].split(","), lines[1:3]


def _mutations(header: list[str]):
    yield "dropped", header[:-1]
    yield "added", header + ["unexpected_column"]
    yield "renamed", [header[0] + "_v2", *header[1:]]
    yield "duplicated", header + [header[0]]


@pytest.mark.parametrize("rel", sorted(CSV_SPECS))
def test_csv_spec_matches_file_on_disk(repo, rel):
    header, _ = _head(repo, rel)
    assert tuple(header) == CSV_SPECS[rel].columns


@pytest.mark.parametrize("rel", sorted(CSV_SPECS))
def test_csv_column_drift_is_rejected(repo, tmp_path, rel):
    header, body = _head(repo, rel)
    for what, mutated in _mutations(header):
        root = tmp_path / what
        _write(root, rel, "\n".join([",".join(mutated), *body]) + "\n")
        with pytest.raises(SourceSchemaError):
            read_csv(root, rel)


def test_csv_ragged_row_is_rejected(repo, tmp_path):
    rel = next(iter(CSV_SPECS))
    header, body = _head(repo, rel)
    _write(tmp_path, rel, "\n".join([",".join(header), body[0] + ",extra"]) + "\n")
    with pytest.raises(SourceSchemaError, match="expected"):
        read_csv(tmp_path, rel)


@pytest.mark.parametrize("rel", sorted(JSON_MODELS))
def test_json_shape_drift_is_rejected(repo, tmp_path, rel):
    payload = json.loads((repo / rel).read_text(encoding="utf-8"))
    model = JSON_MODELS[rel]
    required = [k for k, f in model.model_fields.items() if f.is_required()]
    assert required, f"{model.__name__} has no required fields to drop"

    added = {**payload, "unexpected_key": 1}
    renamed = {(k + "_v2" if k == required[0] else k): v for k, v in payload.items()}
    for what, mutated in (("added", added), ("renamed", renamed)):
        _write(tmp_path / what, rel, json.dumps(mutated))
        with pytest.raises(SourceSchemaError):
            read_json(tmp_path / what, rel)


@pytest.mark.parametrize("rel", sorted(JSON_MAP_MODELS))
def test_json_map_entry_drift_is_rejected(repo, tmp_path, rel):
    payload = json.loads((repo / rel).read_text(encoding="utf-8"))
    key = next(iter(payload))
    entry = payload[key]
    first = next(iter(entry))

    added = {**payload, key: {**entry, "unexpected_key": 1}}
    dropped = {**payload, key: {k: v for k, v in entry.items() if k != first}}
    for what, mutated in (("added", added), ("dropped", dropped)):
        _write(tmp_path / what, rel, json.dumps(mutated))
        with pytest.raises(SourceSchemaError):
            read_json(tmp_path / what, rel)


def test_every_registered_json_parses(repo):
    for rel in [*JSON_MODELS, *JSON_MAP_MODELS]:
        read_json(repo, rel)
