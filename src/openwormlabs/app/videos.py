"""Backend of the Videos, Review and Setup screens: video list, frame images, tracking overlays, labels, setup.

Everything shown is read from the pipeline's outputs (outputs/pipeline/<video_id>/) and the video files, which are
only ever opened for reading. The only files written are hand-entered: labels/setup/<id>.json (videosetup.py)
and labels/review/<id>.csv (labelkit.py).
"""

from __future__ import annotations

import io
import json
import threading
import time
from collections import OrderedDict
from typing import Any

import h5py
import numpy as np
from PIL import Image

from openwormlabs import labelkit, meta, quality, videosetup
from openwormlabs.io.video import VideoReader

SKELETON_POINTS = 13  # points sent per skeleton for drawing (of 49)
CHUNK_MAX = 400  # frames per overlay request
CLASS_CODE = {b"worm": "w", b"immobile": "w", b"blob": "b", b"short": "o", b"debris": "o"}


def _lru_get(cache: OrderedDict, key, make, size: int):
    """Keep the `size` most recently used values. An evicted value is not closed: another request may still be
    using it, and it is freed (files closed) once nobody holds it."""
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    val = make()
    cache[key] = val
    while len(cache) > size:
        cache.popitem(last=False)
    return val


# --------------------------------------------------------------------------- video list and info
_metas: dict[str, Any] = {"at": -1e9, "all": {}}
_metas_lock = threading.Lock()


def all_meta(max_age_s: float = 2.0) -> dict[str, meta.VideoMeta]:
    """meta.load_all(), re-read at most every couple of seconds (frame requests arrive many times a second)."""
    with _metas_lock:
        if time.monotonic() - _metas["at"] > max_age_s:
            _metas["all"], _metas["at"] = meta.load_all(), time.monotonic()
        return _metas["all"]


def get_meta(video_id: str) -> meta.VideoMeta:
    m = all_meta().get(video_id)
    if m is None:
        raise KeyError(video_id)
    return m


def _stage(video_id: str, name: str):
    return meta.outputs_root() / "pipeline" / video_id / name


tracked = labelkit.tracked


def needs_rerun(m: meta.VideoMeta) -> bool:
    """The setup was confirmed after the features were computed: features and analysis must be re-run to use it."""
    return meta.features_outdated(m.video_id)


def _summary(m: meta.VideoMeta) -> dict[str, Any]:
    q = quality.read(m.video_id)
    feats = _stage(m.video_id, "features.json")
    return {"video_id": m.video_id, "label": m.label, "folder": m.folder, "assay": m.assay, "strain": m.strain, "group": m.group,
            "n_frames": m.n_frames, "fps": float(m.nominal_fps), "duration_s": m.duration_s,
            "setup_confirmed": m.setup_confirmed, "wells_checked": m.wells_checked, "ready": m.ready,
            "wells_to_check": m.setup_confirmed and bool(meta.regions(m.video_id)) and not m.wells_checked,
            "tracked": tracked(m.video_id),
            "needs_rerun": needs_rerun(m), "flags": q["flags"] if q else [],
            "n_worms": json.loads(feats.read_text())["n_worm"] if feats.exists() else None,
            "n_labels": len(labelkit.read_review(m.video_id))}


def video_list() -> list[dict[str, Any]]:
    return [_summary(m) for m in all_meta(0).values()]


def _roi(video_id: str) -> dict[str, Any]:
    p = _stage(video_id, "roi.json")
    return json.loads(p.read_text()) if p.exists() else {}


def video_info(video_id: str) -> dict[str, Any]:
    m = all_meta(0)[video_id]
    roi = _roi(video_id)
    if roi.get("shape"):
        height, width = roi["shape"]
    else:
        with VideoReader(m.path) as r:
            height, width = r.height, r.width
    regions = meta.regions(video_id)
    wells = [{"well": int(w["well"]), "cx": w["cx"], "cy": w["cy"], "r": w["r"]}
             for w in roi.get("wells", []) if int(w["well"]) in regions]
    cal = roi.get("calibration", {})
    return {**_summary(m), "width": width, "height": height, "regions": regions, "wells": wells,
            "roi_assay": roi.get("assay"), "setup": videosetup.read(video_id) or meta.blank_setup(video_id),
            "estimated_scale": {"mm_per_px": cal.get("mm_per_px"), "how": cal.get("assumption")} if cal.get("mm_per_px") else None,
            "mm_per_px": m.mm_per_px, "calibration_source": m.calibration_source,
            "quality": quality.read(video_id), "assumptions": m.assumptions}


def save_setup(video_id: str, body: dict[str, Any]) -> dict[str, Any]:
    get_meta(video_id)
    out = videosetup.write(video_id, body, meta.region_places(video_id))
    all_meta(0)  # re-read now, so the next request sees the new setup
    return out


def save_setups(video_ids: list[str], changes: dict[str, Any]) -> dict[str, int]:
    """Set the same fields for many videos at once (videosetup.apply_changes). Empty fields are left as they are.
    Every video is checked first: if any setup would be incomplete or invalid, nothing is saved."""
    allm = all_meta(0)
    for v in video_ids:
        get_meta(v)
    changes = {k: v for k, v in changes.items() if v not in ("", None)}
    if not video_ids or not changes:
        raise videosetup.SetupError("select videos and fill in at least one field")
    todo, problems = {}, {}
    for v in dict.fromkeys(video_ids):
        m, places = allm[v], meta.region_places(v)
        try:
            s = videosetup.apply_changes(videosetup.read(v), changes, list(places), m.wells_checked)
            videosetup.validate(s, list(places))
        except videosetup.SetupError as e:
            problems.setdefault(str(e), []).append(f"{m.folder}/{m.label}" if m.folder else m.label)
        else:
            todo[v] = (s, places)
    if problems:
        raise videosetup.SetupError("nothing was saved. " + ". ".join(
            f"{', '.join(names[:3])}{f' and {len(names) - 3} more' if len(names) > 3 else ''}: {msg}"
            for msg, names in problems.items()))
    for v, (s, places) in todo.items():
        videosetup.write(v, s, places)
    all_meta(0)
    return {"saved": len(todo)}


# --------------------------------------------------------------------------- frames
class FrameSource:
    """Decodes frames of one video for display. Sequential requests (playback) continue decoding where the last one
    stopped instead of seeking again."""

    def __init__(self, path):
        self.reader = VideoReader(path, threads=2)
        self.lock = threading.Lock()
        self._it, self._next = None, -1
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def _decode(self, i: int) -> np.ndarray:
        if self._it is None or not (self._next <= i <= self._next + 30):
            if self._it is not None:
                self._it.close()
            self._it = self.reader.frames(i)
        for fr in self._it:
            self._next = fr.index + 1
            if fr.index == i:
                return fr.image
        self._it = None
        raise IndexError(i)

    def get(self, i: int) -> np.ndarray:
        with self.lock:
            return _lru_get(self._cache, i, lambda: self._decode(i), 6)


_sources: OrderedDict[str, FrameSource] = OrderedDict()
_sources_lock = threading.Lock()


def frame_jpeg(video_id: str, i: int, x0: int, y0: int, x1: int, y1: int, w: int) -> bytes:
    """Frame i, cropped to [x0, x1) x [y0, y1) (clamped to the image) and resized to width w, as JPEG."""
    m = get_meta(video_id)
    if not 0 <= i < m.n_frames:
        raise IndexError(i)
    with _sources_lock:
        src = _lru_get(_sources, video_id, lambda: FrameSource(m.path), 2)
    img = src.get(i)
    H, W = img.shape
    x0, x1 = sorted((max(0, min(W, x0)), max(0, min(W, x1))))
    y0, y1 = sorted((max(0, min(H, y0)), max(0, min(H, y1))))
    if x1 - x0 < 2 or y1 - y0 < 2:
        x0, y0, x1, y1 = 0, 0, W, H
    crop = Image.fromarray(img[y0:y1, x0:x1])
    w = max(16, min(int(w), 2400))
    h = max(1, round(w * (y1 - y0) / (x1 - x0)))
    if (w, h) != crop.size:
        crop = crop.resize((w, h), Image.BILINEAR if w > crop.size[0] else Image.BOX)
    buf = io.BytesIO()
    crop.save(buf, "JPEG", quality=85)
    return buf.getvalue()


# --------------------------------------------------------------------------- tracking overlay
class Overlay:
    """The tracking result of one video, indexed by frame, for drawing."""

    def __init__(self, video_id: str):
        from openwormlabs.headtail import load_headtail
        from openwormlabs.skeleton import load_skeletons
        from openwormlabs.track import load_tracks

        d = meta.outputs_root() / "pipeline" / video_id
        with h5py.File(d / "detections.h5", "r") as f:
            self.D = {"det": f["det"][:], "masks": f["masks"][:]}
        det = self.D["det"]
        self.order = np.argsort(det["frame"], kind="stable")
        self.frame_start = np.searchsorted(det["frame"][self.order], np.arange(int(det["frame"].max(initial=-1)) + 2))
        self.det_track = load_tracks(d / "tracks.h5")["det_track"]
        self.track_class = np.load(d / "classes.npz")["track_class"]
        sk = load_skeletons(d / "skeletons.h5")["skel"]
        self.skel = sk[:, np.linspace(0, sk.shape[1] - 1, SKELETON_POINTS).round().astype(int)]
        self.mid = sk[:, sk.shape[1] // 2]
        H = load_headtail(d / "headtail.h5")
        self.head, self.p_head = H["head_is_first"], H["p_head"]

    def _anchor(self, i: int) -> tuple[float, float]:
        """A point that lies on the object: the skeleton middle, else the mask pixel nearest the centroid."""
        if np.all(np.isfinite(self.mid[i])):
            return float(self.mid[i][0]), float(self.mid[i][1])
        from openwormlabs.detect import det_mask

        r = self.D["det"][i]
        yy, xx = np.nonzero(det_mask(self.D, i))
        if not len(xx):
            return float(r["cx"]), float(r["cy"])
        k = int(np.argmin((xx + r["x0"] - r["cx"]) ** 2 + (yy + r["y0"] - r["cy"]) ** 2))
        return float(xx[k] + r["x0"]), float(yy[k] + r["y0"])

    def frames(self, start: int, stop: int) -> list[list[dict[str, Any]]]:
        out = []
        det = self.D["det"]
        n = len(self.frame_start) - 1
        for f in range(start, stop):
            objs = []
            if f < n:
                for i in self.order[self.frame_start[f]: self.frame_start[f + 1]]:
                    tid = int(self.det_track[i])
                    sk = self.skel[i]
                    ok = bool(np.all(np.isfinite(sk)))
                    called = self.head[i] != 0 and np.nan_to_num(self.p_head[i]) > 0.5 + 1e-6
                    ax, ay = self._anchor(i)
                    objs.append({"t": tid, "c": CLASS_CODE.get(bytes(self.track_class[tid]), "o"),
                                 "x": round(float(det["cx"][i]), 1), "y": round(float(det["cy"][i]), 1),
                                 "r": round(float(np.sqrt(det["area"][i])), 1), "ax": round(ax, 1), "ay": round(ay, 1),
                                 "k": np.round(sk.astype(float), 1).ravel().tolist() if ok else None,
                                 "h": int(self.head[i]) if (ok and called) else 0,
                                 "p": round(float(self.p_head[i]), 3) if (ok and called) else None})
            out.append(objs)
        return out


_overlays: OrderedDict[tuple, Overlay] = OrderedDict()
_overlays_lock = threading.Lock()


def overlay(video_id: str, start: int, stop: int) -> dict[str, Any]:
    m = get_meta(video_id)
    if not tracked(video_id):
        return {"start": start, "frames": []}
    start = max(0, start)
    stop = min(m.n_frames, stop, start + CHUNK_MAX)
    d = meta.outputs_root() / "pipeline" / video_id
    key = (video_id, tuple((d / f).stat().st_mtime for f in labelkit.TRACKING_FILES))  # re-read after a re-run
    with _overlays_lock:
        ov = _lru_get(_overlays, key, lambda: Overlay(video_id), 2)
    return {"start": start, "frames": ov.frames(start, stop)}


# --------------------------------------------------------------------------- review labels
_labels_lock = threading.Lock()


def labels(video_id: str) -> list[dict[str, Any]]:
    return labelkit.read_review(video_id)


def add_label(video_id: str, body: dict[str, Any]) -> dict[str, Any]:
    m = get_meta(video_id)
    with _labels_lock:
        return labelkit.add_review(video_id, body, m.n_frames)


def delete_label(video_id: str, label_id: int) -> bool:
    with _labels_lock:
        return labelkit.delete_review(video_id, label_id)


def score(video_id: str) -> dict[str, Any] | None:
    return labelkit.score_review([video_id]) if tracked(video_id) else None
