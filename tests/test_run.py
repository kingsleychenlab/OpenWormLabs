"""`openwormlabs run` and the app's Run button: each set-up video restarts at the first stage it still needs, and a
run started from the app is a separate process whose progress is read from its log."""

import json
import os
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from openwormlabs import synth, videosetup
from openwormlabs.__main__ import STAGES, first_stage_needed, plan

SETUP = {"assay": "CRAWL", "prep_date": "2026-01-02", "use_in_comparisons": True, "note": "",
         "wells": {"1": {"strain": "N2", "include": True}}}


@pytest.fixture()
def project(tmp_path, monkeypatch):
    for folder, env in (("videos", "VIDEO_ROOT"), ("outputs", "OUTPUTS_ROOT"), ("labels", "LABELS_ROOT")):
        (tmp_path / folder).mkdir()
        monkeypatch.setenv(f"OPENWORMLABS_{env}", str(tmp_path / folder))
    return tmp_path


def _video(root, name):
    (root / "videos" / name).parent.mkdir(parents=True, exist_ok=True)
    synth.write_video([np.full((32, 40), 150, np.uint8)] * 6, root / "videos" / f"{name}.avi", 10)


def _outputs(root, vid, stages, assay="CRAWL"):
    d = root / "outputs" / "pipeline" / vid
    d.mkdir(parents=True, exist_ok=True)
    for st in stages:
        (d / f"{st}.json").write_text(json.dumps({"assay": assay} if st == "roi" else {}))
    if "features" in stages:
        (d / "features_tracks.csv").write_text("video_id\n")


def test_each_video_restarts_where_it_left_off(project):
    for v in ("new", "half", "done", "changed", "other_assay", "not_set_up"):
        _video(project, v)
    _outputs(project, "half", STAGES[:3])
    _outputs(project, "changed", STAGES)
    _outputs(project, "other_assay", STAGES, assay="SWIM")
    for v in ("new", "half", "done", "changed", "other_assay"):
        videosetup.write(v, SETUP, {1: None})
    _outputs(project, "done", STAGES)  # features computed after the setup
    feats = project / "outputs" / "pipeline" / "changed" / "features_tracks.csv"
    os.utime(feats, (1, 1))  # features computed before the setup was changed
    assert plan() == {"new": 0, "half": STAGES.index("skeleton"), "changed": STAGES.index("features"), "other_assay": 0}
    assert first_stage_needed("done", "CRAWL") is None


def _wait(runner, timeout=120):
    t0 = time.time()
    while runner.running():
        assert time.time() - t0 < timeout, "run did not finish"
        time.sleep(0.3)


def test_run_button_starts_a_run_and_reports_it(project):
    from openwormlabs.app import runner
    from openwormlabs.app.server import app

    client = TestClient(app)
    st = client.get("/api/run").json()
    assert st["running"] is False and st["last_run"] is None and st["todo_track"] == 0 and not st["analysis_needed"]
    assert client.post("/api/run").status_code == 200
    _wait(runner)
    last = client.get("/api/run").json()["last_run"]
    assert last["finished"] and last["failed"] == [] and last["steps_total"] == 0
    assert last["log_tail"].startswith("Plan: track 0 video(s), update 0 (0 steps)")
    assert not (project / "outputs" / "analysis" / "analysis_report.json").exists()  # nothing set up: nothing to compare


def test_run_progress_and_failures_come_from_the_log(project):
    from openwormlabs.app import runner

    runner.log_path().parent.mkdir(parents=True)
    runner.log_path().write_text("Plan: track 1 video(s), update 0 (7 steps), then the analysis\n"
                                 "roi a {}\ndetect a {}\n--- detect b failed:\nTraceback\n")
    last = runner.status()["last_run"]
    assert (last["steps_done"], last["steps_total"], last["failed"], last["finished"]) == (2, 7, ["b"], False)


def test_video_folder_api(project, monkeypatch):
    from openwormlabs.app.server import app

    monkeypatch.delenv("OPENWORMLABS_VIDEO_ROOT")
    client = TestClient(app)
    assert client.get("/api/folder").json() == {"video_root": None, "exists": False, "can_pick": False}
    assert client.post("/api/folder/pick").status_code == 404  # no folder dialog outside the Mac app
    assert client.get("/api/videos").json() == []
    assert client.post("/api/run").status_code == 409  # no folder yet
    bad = client.put("/api/folder", json={"path": "videos"})
    assert bad.status_code == 422 and "full path" in bad.json()["detail"]
    _video(project, "plate 1/a")
    ok = client.put("/api/folder", json={"path": str(project / "videos")})
    assert ok.json() == {"video_root": str((project / "videos").resolve()), "exists": True, "can_pick": False}
    assert [v["video_id"] for v in client.get("/api/videos").json()] == ["plate_1_a"]


def test_folder_dialog_of_the_mac_app(project, monkeypatch):
    from openwormlabs.app import server

    (project / "other").mkdir()
    client = TestClient(server.app)
    answers = iter([None, str(project / "other")])  # cancelled, then a folder chosen
    monkeypatch.setattr(server, "pick_folder", lambda: next(answers))
    assert client.get("/api/folder").json()["can_pick"] is True
    assert client.post("/api/folder/pick").json()["picked"] is False
    assert client.get("/api/folder").json()["video_root"] == str(project / "videos")  # unchanged (set by the env)
    monkeypatch.delenv("OPENWORMLABS_VIDEO_ROOT")
    r = client.post("/api/folder/pick").json()
    assert r["picked"] is True and r["video_root"] == str((project / "other").resolve())


def test_the_mac_app_runs_the_pipeline_with_its_own_executable(monkeypatch):
    from openwormlabs.app import runner

    assert runner.command()[1:] == ["-m", "openwormlabs", "run"]
    monkeypatch.setattr(runner, "FROZEN", True)
    assert runner.command() == [runner.sys.executable, "run"]
