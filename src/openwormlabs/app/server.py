"""OpenWormLabs web app (FastAPI). Three pages, all static HTML/CSS/JS in ./static (Plotly vendored):

  /                 Videos: the video folder, the Run button, and every video with its setup status, quality
                    warnings and label count
  /video/<id>       one video: Review (tracking drawn on the video, one-click fixes saved as labels) and Setup
  /results          Results: the strain comparison, read from the pipeline's analysis outputs

The JSON API below only reads pipeline outputs and video files. It writes nothing but what is entered in the app
(the video folder, setups and labels); the Run button starts the pipeline in its own process (runner.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from openwormlabs import meta
from openwormlabs.app import data, runner, videos
from openwormlabs.videosetup import SetupError

STATIC = Path(__file__).parent / "static"
NO_STORE = {"Cache-Control": "no-store"}
app = FastAPI(title="OpenWormLabs", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _known(video_id: str) -> None:
    if video_id not in videos.all_meta():
        raise HTTPException(404, f"unknown video {video_id}")


# --------------------------------------------------------------------------- pages
@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC / "home.html", headers=NO_STORE)


@app.get("/video/{video_id}")
def video_page(video_id: str) -> FileResponse:
    _known(video_id)
    return FileResponse(STATIC / "video.html", headers=NO_STORE)


@app.get("/results")
def results() -> FileResponse:
    return FileResponse(STATIC / "results.html", headers=NO_STORE)


# --------------------------------------------------------------------------- video folder and the Run button
pick_folder: Callable[[], str | None] | None = None  # the Mac app sets this to its folder dialog (None: cancelled)


def _folder() -> dict:
    root = meta.video_root()
    return {"video_root": str(root) if root else None, "exists": bool(root and root.is_dir()),
            "can_pick": pick_folder is not None}


def _set_folder(path: str) -> dict:
    if runner.running():
        raise HTTPException(409, "Wait for the run to finish before changing the folder.")
    try:
        meta.set_video_root(path)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    videos.all_meta(0)
    return _folder()


@app.get("/api/folder")
def api_folder() -> dict:
    return _folder()


@app.put("/api/folder")
def api_set_folder(body: dict = Body(...)) -> dict:
    return _set_folder(str(body.get("path", "")))


@app.post("/api/folder/pick")
def api_pick_folder() -> dict:
    """Open the computer's own folder dialog (Mac app only) and use the folder chosen in it."""
    if pick_folder is None:
        raise HTTPException(404, "No folder dialog here: paste the folder's full path.")
    if runner.running():
        raise HTTPException(409, "Wait for the run to finish before changing the folder.")
    path = pick_folder()
    return {**_folder(), "picked": False} if path is None else {**_set_folder(path), "picked": True}


@app.get("/api/run")
def api_run_status() -> dict:
    return runner.status()


@app.post("/api/run")
def api_run() -> dict:
    try:
        runner.start()
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from None
    return runner.status()


@app.post("/api/run/stop")
def api_run_stop() -> dict:
    runner.stop()
    return runner.status()


# --------------------------------------------------------------------------- videos, review, setup
@app.get("/api/videos")
def api_videos() -> list[dict]:
    return videos.video_list()


@app.get("/api/video/{video_id}")
def api_video(video_id: str) -> dict:
    _known(video_id)
    return videos.video_info(video_id)


@app.get("/api/video/{video_id}/frame/{i}.jpg")
def api_frame(video_id: str, i: int, x0: int = 0, y0: int = 0, x1: int = 100000, y1: int = 100000,
              w: int = Query(1200, ge=16, le=2400)) -> Response:
    _known(video_id)
    try:
        jpg = videos.frame_jpeg(video_id, i, x0, y0, x1, y1, w)
    except IndexError:
        raise HTTPException(404, f"no frame {i}") from None
    return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/api/video/{video_id}/overlay")
def api_overlay(video_id: str, start: int = Query(0, ge=0), stop: int = Query(200, ge=0)) -> dict:
    _known(video_id)
    return videos.overlay(video_id, start, stop)


@app.get("/api/video/{video_id}/labels")
def api_labels(video_id: str) -> list[dict]:
    _known(video_id)
    return videos.labels(video_id)


@app.post("/api/video/{video_id}/labels")
def api_add_label(video_id: str, body: dict = Body(...)) -> dict:
    _known(video_id)
    try:
        return videos.add_label(video_id, body)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


@app.delete("/api/video/{video_id}/labels/{label_id}")
def api_delete_label(video_id: str, label_id: int) -> dict:
    _known(video_id)
    if not videos.delete_label(video_id, label_id):
        raise HTTPException(404, f"no label {label_id}")
    return {"deleted": label_id}


@app.get("/api/video/{video_id}/score")
def api_score(video_id: str) -> dict | None:
    _known(video_id)
    return videos.score(video_id)


@app.put("/api/video/{video_id}/setup")
def api_setup(video_id: str, body: dict = Body(...)) -> dict:
    _known(video_id)
    try:
        return videos.save_setup(video_id, body)
    except SetupError as e:
        raise HTTPException(422, str(e)) from None


@app.put("/api/setup")
def api_setup_many(body: dict = Body(...)) -> dict:
    """The same setup fields for many videos: {"video_ids": [...], "changes": {"assay": ..., "prep_date": ...,
    "strain": ..., "use_in_comparisons": ...}}. All or nothing."""
    ids, changes = body.get("video_ids"), body.get("changes")
    if not isinstance(ids, list) or not isinstance(changes, dict):
        raise HTTPException(422, "send video_ids (a list) and changes (an object)")
    for v in ids:
        _known(str(v))
    try:
        return videos.save_setups([str(v) for v in ids], changes)
    except SetupError as e:
        raise HTTPException(422, str(e)) from None


# --------------------------------------------------------------------------- results
NO_RESULTS = "No results yet. Set up your videos on the Videos page, then press Run."


@app.get("/api/page")
def page() -> dict:
    if not data.has_results():
        raise HTTPException(404, NO_RESULTS)
    return data.page()


@app.get("/download/worm_features.csv")
def worms_csv() -> FileResponse:
    """The pipeline's per-worm table, byte for byte."""
    if not data.worms_csv().exists():
        raise HTTPException(404, NO_RESULTS)
    return FileResponse(data.worms_csv(), media_type="text/csv", filename="worm_features.csv")
