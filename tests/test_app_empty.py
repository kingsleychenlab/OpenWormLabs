"""A fresh install: no videos and no results yet. Every page opens and says what to do next."""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    for name in ("VIDEO_ROOT", "OUTPUTS_ROOT", "LABELS_ROOT"):
        (tmp_path / name).mkdir()
        monkeypatch.setenv(f"OPENWORMLABS_{name}", str(tmp_path / name))
    from openwormlabs.app.server import app
    return TestClient(app)


def test_fresh_install_opens_and_explains(client):
    for page in ("/", "/results"):
        assert client.get(page).status_code == 200
    assert client.get("/api/videos").json() == []
    r = client.get("/api/page")
    assert r.status_code == 404 and "press Run" in r.json()["detail"]
    assert client.get("/download/worm_features.csv").status_code == 404
