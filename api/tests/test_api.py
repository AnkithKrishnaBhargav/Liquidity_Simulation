import json
import shutil

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from api.ingest import DEFAULT_OUT
from api.main import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(DEFAULT_OUT)) as c:
        yield c


def _file(name):
    return json.loads((DEFAULT_OUT / name).read_text(encoding="utf-8"))


def test_manifest_matches_static_file(client):
    res = client.get("/manifest")
    assert res.status_code == 200
    assert res.json() == _file("manifest.json")


def test_reconciliation_matches_static_file(client):
    res = client.get("/reconciliation")
    assert res.status_code == 200
    assert res.json() == _file("reconciliation.json")


def test_datasets_lists_manifest_entries(client):
    res = client.get("/datasets")
    assert res.status_code == 200
    assert res.json() == _file("manifest.json")["datasets"]


def test_every_dataset_matches_static_file(client):
    for entry in _file("manifest.json")["datasets"]:
        res = client.get(f"/datasets/{entry['id']}")
        assert res.status_code == 200, entry["id"]
        assert res.json() == _file(f"{entry['id']}.json"), entry["id"]


@pytest.mark.parametrize("bad_id", ["nope", "manifest", "..%2Fmanifest", "contract.schema"])
def test_unknown_dataset_is_404(client, bad_id):
    assert client.get(f"/datasets/{bad_id}").status_code == 404


def test_cors_allows_vite_dev_server(client):
    res = client.get("/manifest", headers={"Origin": "http://localhost:5173"})
    assert res.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_live_websocket_is_a_phase3_stub(client):
    with client.websocket_connect("/ws/live") as ws:
        msg = ws.receive_json()
        assert msg["status"] == "not_implemented"
        assert msg["phase"] == 3
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 1000


def test_invalid_data_file_is_500(tmp_path):
    shutil.copytree(DEFAULT_OUT, tmp_path / "data")
    path = tmp_path / "data" / "s4_ablation.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["rows"][0]["unexpected"] = 1
    path.write_text(json.dumps(doc), encoding="utf-8")
    with TestClient(create_app(tmp_path / "data")) as c:
        res = c.get("/datasets/s4_ablation")
    assert res.status_code == 500
    assert "data contract" in res.json()["detail"]


def test_missing_data_dir_is_503(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        assert c.get("/manifest").status_code == 503
