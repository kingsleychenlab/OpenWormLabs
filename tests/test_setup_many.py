"""Setting up many videos at once (Videos page): only the fields given change, a strain goes to every well, wells that
were never checked are not confirmed by it, and nothing is saved unless every selected video ends up valid."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from openwormlabs import meta, synth, videosetup
from openwormlabs.app import videos

NEW = {"assay": "CRAWL", "prep_date": "2026-01-02", "strain": "CB4856", "use_in_comparisons": True}
WELLS = [{"well": k, "status": "analysed", "cx": 100.0 * k, "cy": 100.0, "r": 40.0} for k in (1, 2)]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Three small videos; plate_B_v3 was tracked as a two-well swimming video and set up well by well."""
    for folder, env in (("videos", "VIDEO_ROOT"), ("outputs", "OUTPUTS_ROOT"), ("labels", "LABELS_ROOT")):
        (tmp_path / folder).mkdir()
        monkeypatch.setenv(f"OPENWORMLABS_{env}", str(tmp_path / folder))
    for rel in ("plate A/v1", "plate A/v2", "plate B/v3"):
        (tmp_path / "videos" / rel).parent.mkdir(parents=True, exist_ok=True)
        synth.write_video([np.full((32, 40), 150, np.uint8)] * 6, tmp_path / "videos" / f"{rel}.avi", 10)
    roi = tmp_path / "outputs" / "pipeline" / "plate_B_v3" / "roi.json"
    roi.parent.mkdir(parents=True)
    roi.write_text(json.dumps({"assay": "SWIM", "shape": [200, 300], "wells": WELLS}))
    videosetup.write("plate_B_v3", {"assay": "SWIM", "prep_date": "2026-01-05", "note": "bubble in well 2",
                                    "scale": {"p1": [0, 0], "p2": [0, 500], "length_mm": 9.0},
                                    "wells": {"1": {"strain": "N2", "include": True},
                                              "2": {"strain": "N2", "include": False}}}, meta.region_places("plate_B_v3"))
    from openwormlabs.app.server import app

    videos._metas["at"] = -1e9
    yield TestClient(app)
    videos._metas["at"] = -1e9


def put(client, ids, changes):
    return client.put("/api/setup", json={"video_ids": ids, "changes": changes})


def test_new_videos_are_set_up_together(client):
    r = put(client, ["plate_A_v1", "plate_A_v2"], NEW)
    assert r.status_code == 200 and r.json() == {"saved": 2}
    for v in ("plate_A_v1", "plate_A_v2"):
        m = meta.get(v)
        assert m.ready and (m.assay, m.strain, m.group) == ("CRAWL", "CB4856", "CB4856_2026-01-02")


def test_nothing_is_saved_unless_every_video_is_valid(client, tmp_path):
    before = videosetup.setup_path("plate_B_v3").read_text()
    r = put(client, ["plate_A_v1", "plate_A_v2", "plate_B_v3"], {"prep_date": "2026-03-04"})
    assert r.status_code == 422
    assert r.json()["detail"] == "nothing was saved. plate A/v1, plate A/v2: choose crawling or swimming"
    assert videosetup.setup_path("plate_B_v3").read_text() == before
    assert not videosetup.setup_path("plate_A_v1").exists()


def test_only_the_fields_given_change(client):
    assert put(client, ["plate_B_v3"], {"prep_date": "2026-03-04", "strain": ""}).status_code == 200  # "" = keep
    s = videosetup.read("plate_B_v3")
    assert s["prep_date"] == "2026-03-04" and s["note"] == "bubble in well 2" and s["scale"]["length_mm"] == 9.0
    assert s["wells"] == {"1": {"strain": "N2", "include": True}, "2": {"strain": "N2", "include": False}}
    assert meta.get("plate_B_v3").wells_checked


def test_a_strain_goes_to_every_well_and_exclusions_stay(client):
    assert put(client, ["plate_B_v3"], {"strain": "unc-13"}).status_code == 200
    assert videosetup.read("plate_B_v3")["wells"] == {"1": {"strain": "unc-13", "include": True},
                                                      "2": {"strain": "unc-13", "include": False}}


def test_wells_that_moved_are_not_confirmed_without_a_strain(client, tmp_path):
    roi = tmp_path / "outputs" / "pipeline" / "plate_B_v3" / "roi.json"
    moved = [{**w, "cx": w["cx"] + 60} for w in WELLS]  # the ROI stage found the wells elsewhere
    roi.write_text(json.dumps({"assay": "SWIM", "shape": [200, 300], "wells": moved}))
    r = put(client, ["plate_B_v3"], {"prep_date": "2026-03-04"})
    assert r.status_code == 422 and "not been checked" in r.json()["detail"]
    assert put(client, ["plate_B_v3"], {"strain": "unc-13"}).status_code == 200
    s = videosetup.read("plate_B_v3")  # an exclusion made for the old wells does not carry over to the new ones
    assert s["wells"] == {"1": {"strain": "unc-13", "include": True}, "2": {"strain": "unc-13", "include": True}}


@pytest.mark.parametrize("body, code, detail", [
    ({"video_ids": ["plate_A_v1"], "changes": {}}, 422, "fill in at least one field"),
    ({"video_ids": [], "changes": NEW}, 422, "select videos"),
    ({"video_ids": ["nope"], "changes": NEW}, 404, "unknown video"),
    ({"video_ids": ["plate_A_v1"], "changes": {**NEW, "scale": None, "note": "x"}}, 422, "cannot set note"),
    ({"video_ids": ["plate_A_v1"], "changes": {**NEW, "prep_date": "02/01/2026"}}, 422, "YYYY-MM-DD"),
    ({"video_ids": "plate_A_v1", "changes": NEW}, 422, "a list"),
])
def test_bad_requests_are_refused(client, body, code, detail):
    r = client.put("/api/setup", json=body)
    assert r.status_code == code and detail in r.json()["detail"]
