"""Videos, Review and Setup screens: the API shows the pipeline's stored outputs and video frames unchanged, and
writes nothing but hand-entered setup and labels (here into a temporary labels folder). Runs on the real outputs;
skipped if no video has been tracked."""

import io
import json

import numpy as np
import pytest
from PIL import Image

from openwormlabs import meta, quality
from openwormlabs.app import videos
from openwormlabs.io.video import VideoReader


def _tracked_swim_video():
    try:
        ms = meta.load_all()
    except Exception:  # noqa: BLE001 - no videos or outputs here
        return None
    ids = [v for v, m in ms.items() if m.assay == "SWIM" and videos.tracked(v) and len(meta.regions(v)) > 1]
    return ids[0] if ids else None


VID = _tracked_swim_video()
pytestmark = pytest.mark.skipif(VID is None, reason="no tracked multi-well video in outputs/")


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from openwormlabs.app.server import app
    monkeypatch.setenv("OPENWORMLABS_VIDEO_ROOT", str(meta.video_root()))  # same videos, empty labels folder
    monkeypatch.setenv("OPENWORMLABS_LABELS_ROOT", str(tmp_path))
    videos._metas["at"] = -1e9  # forget metadata read with the real labels folder
    yield TestClient(app)
    videos._metas["at"] = -1e9


def test_video_list_matches_metadata_and_quality(client):
    rows = {r["video_id"]: r for r in client.get("/api/videos").json()}
    ms = meta.load_all()
    assert set(rows) == set(ms)
    for v, r in rows.items():
        q = quality.read(v)
        assert r["flags"] == (q["flags"] if q else [])
        assert (r["assay"], r["strain"], r["n_frames"]) == (ms[v].assay, ms[v].strain, ms[v].n_frames)
        assert r["n_labels"] == 0 and not r["setup_confirmed"]


def test_video_info_shows_roi_wells(client):
    info = client.get(f"/api/video/{VID}").json()
    roi = json.loads((meta.outputs_root() / "pipeline" / VID / "roi.json").read_text())
    assert [info["height"], info["width"]] == roi["shape"]
    assert info["regions"] == meta.regions(VID)
    stored = {w["well"]: w for w in roi["wells"]}
    for w in info["wells"]:
        assert (w["cx"], w["cy"], w["r"]) == (stored[w["well"]]["cx"], stored[w["well"]]["cy"], stored[w["well"]]["r"])
    assert info["setup"] == meta.blank_setup(VID)  # not set up: an empty form, nothing pre-filled
    assert client.get("/api/video/no_such_video").status_code == 404
    assert client.get("/video/no_such_video").status_code == 404


def test_frame_is_the_video_frame(client):
    m = meta.get(VID)
    with VideoReader(m.path) as r:
        img = r.frame(37).image
    x0, y0, x1, y1 = 400, 300, 720, 540
    jpg = client.get(f"/api/video/{VID}/frame/37.jpg?x0={x0}&y0={y0}&x1={x1}&y1={y1}&w={x1 - x0}")
    assert jpg.status_code == 200 and jpg.headers["content-type"] == "image/jpeg"
    got = np.asarray(Image.open(io.BytesIO(jpg.content)).convert("L"), float)
    assert got.shape == (y1 - y0, x1 - x0)
    assert np.abs(got - img[y0:y1, x0:x1]).mean() < 3  # JPEG compression only
    assert client.get(f"/api/video/{VID}/frame/{m.n_frames}.jpg").status_code == 404


def test_overlay_is_the_stored_tracking(client):
    from openwormlabs.headtail import load_headtail
    from openwormlabs.skeleton import load_skeletons
    from openwormlabs.track import load_tracks
    import h5py

    d = meta.outputs_root() / "pipeline" / VID
    with h5py.File(d / "detections.h5") as f:
        det = f["det"][:]
    det_track = load_tracks(d / "tracks.h5")["det_track"]
    skel = load_skeletons(d / "skeletons.h5")["skel"]
    H = load_headtail(d / "headtail.h5")
    cls = np.load(d / "classes.npz")["track_class"]
    out = client.get(f"/api/video/{VID}/overlay?start=100&stop=110").json()
    assert out["start"] == 100 and len(out["frames"]) == 10
    pts = np.linspace(0, skel.shape[1] - 1, videos.SKELETON_POINTS).round().astype(int)
    for k, objs in enumerate(out["frames"]):
        idx = np.flatnonzero(det["frame"] == 100 + k)
        assert sorted(o["t"] for o in objs) == sorted(det_track[idx].tolist())
        for o, i in zip(objs, idx[np.argsort(det["frame"][idx], kind="stable")]):
            assert o["t"] == det_track[i] and o["c"] == videos.CLASS_CODE[bytes(cls[det_track[i]])]
            if o["k"] is not None:
                assert np.allclose(np.reshape(o["k"], (-1, 2)), skel[i][pts], atol=0.051)
            if o["h"]:
                assert o["h"] == H["head_is_first"][i] and o["p"] == round(float(H["p_head"][i]), 3)


def test_labels_round_trip_into_the_labels_folder(client, tmp_path):
    body = {"kind": "notworm", "frame": 3, "x": 10.0, "y": 12.0}
    r = client.post(f"/api/video/{VID}/labels", json=body)
    assert r.status_code == 200 and r.json()["id"] == 1
    assert (tmp_path / "review" / f"{VID}.csv").exists()
    assert [x["kind"] for x in client.get(f"/api/video/{VID}/labels").json()] == ["notworm"]
    bad = client.post(f"/api/video/{VID}/labels", json={**body, "frame": 10 ** 7})
    assert bad.status_code == 422 and "frame" in bad.json()["detail"]
    assert client.get(f"/api/video/{VID}/score").status_code == 200
    assert client.delete(f"/api/video/{VID}/labels/1").status_code == 200
    assert client.delete(f"/api/video/{VID}/labels/1").status_code == 404


def test_setup_is_validated_and_saved(client, tmp_path):
    regions = meta.regions(VID)
    wells = {str(r): {"strain": "N2", "include": True} for r in regions}
    bad = client.put(f"/api/video/{VID}/setup", json={"assay": "SWIM", "prep_date": "2026-13-01", "wells": wells})
    assert bad.status_code == 422 and "YYYY-MM-DD" in bad.json()["detail"]
    wells[str(regions[0])]["include"] = False
    ok = client.put(f"/api/video/{VID}/setup", json={"assay": "SWIM", "prep_date": "2026-01-05", "wells": wells,
                                                      "use_in_comparisons": True, "note": "test"})
    assert ok.status_code == 200 and ok.json()["confirmed"]
    assert (tmp_path / "setup" / f"{VID}.json").exists()
    info = client.get(f"/api/video/{VID}").json()
    assert info["setup_confirmed"] and info["wells_checked"] and info["setup"]["wells"][str(regions[0])]["include"] is False
