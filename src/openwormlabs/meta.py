"""Per-video metadata: which videos exist, their frame rate, and what is in them.

Videos are the files in the video folder (video_root). What is in a video (assay, prep date, strain per well,
scale) comes only from its setup, entered by a person in the app (labels/setup/<video_id>.json, see videosetup.py).
A video without a setup is listed but not analysed. Nothing is read from file or folder names.

Frame rate and frame count come from the video file (a quick probe, cached in outputs/videos/probe.json).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from openwormlabs import videosetup
from openwormlabs.config import data_path, load_config

ASSAYS = videosetup.ASSAYS


@dataclass
class VideoMeta:
    video_id: str
    path: Path
    strain: str  # the one strain in the video, "mixed" if wells differ, "" if not set up
    label: str  # file name without extension (display only, never parsed)
    folder: str  # folder of the file below the video folder (display only, never parsed)
    assay: str  # CRAWL, SWIM, or "" if not set up
    group: str  # biological replicate (strain + prep date) of single-strain videos
    nominal_fps: Fraction
    n_frames: int
    duration_s: float
    strain_stats: bool  # counts in strain comparisons
    note: str
    mm_per_px: float | None = None
    calibration_source: str = "none: pixels and body lengths only"
    assumptions: list[str] = field(default_factory=list)
    setup_confirmed: bool = False
    wells_checked: bool = False  # the setup names a strain (or exclusion) for every well the ROI stage found
    prep_date: str = ""  # YYYY-MM-DD
    well_strains: dict[int, str] = field(default_factory=dict)  # region -> strain (included wells only)
    excluded_wells: list[int] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        """True when the pipeline knows enough to analyse the video (it has a setup)."""
        return self.assay in ASSAYS

    def strain_of(self, region: int) -> str:
        """Strain of the worms in a region; "" if the region is excluded or its strain is unknown."""
        if region in self.well_strains:
            return self.well_strains[region]
        if region in self.excluded_wells or self.strain == "mixed":
            return ""
        return self.strain

    def group_of(self, region: int) -> str:
        """Biological replicate of the worms in a region: their strain + the prep date."""
        if not self.setup_confirmed:
            return ""
        return videosetup.group_name(self.strain_of(region), self.prep_date)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["path"] = str(self.path)
        d["nominal_fps"] = str(self.nominal_fps)
        d["ready"] = self.ready
        return d


# --------------------------------------------------------------------------- folders
def outputs_root() -> Path:
    return data_path("outputs_root")


def settings_path() -> Path:
    """What the app remembers between sessions (the video folder chosen in it)."""
    return videosetup.labels_root() / "settings.json"


def _settings() -> dict[str, Any]:
    p = settings_path()
    return json.loads(p.read_text()) if p.exists() else {}


def video_root() -> Path | None:
    """The video folder: OPENWORMLABS_VIDEO_ROOT if set, else the folder chosen in the app, else video_root in
    configs/paths.yaml. None until one is chosen."""
    if not os.environ.get("OPENWORMLABS_VIDEO_ROOT") and _settings().get("video_root"):
        return Path(_settings()["video_root"])
    return data_path("video_root")


def set_video_root(folder: str) -> Path:
    """Remember the video folder chosen in the app. The folder is only ever read."""
    p = Path(folder.strip()).expanduser()
    if not p.is_absolute() or not p.is_dir():
        raise ValueError(f"Not a folder on this computer: {folder.strip() or '(empty)'}. Paste the full path of the "
                         "folder that holds your videos.")
    videosetup.write_atomic(settings_path(), json.dumps({**_settings(), "video_root": str(p.resolve())}, indent=1))
    return p.resolve()


def stage_dir(video_id: str) -> Path:
    d = outputs_root() / "pipeline" / video_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def region_places(video_id: str) -> dict[int, list[float] | None]:
    """Regions the ROI stage found -> [cx, cy, r] in px: analysed wells for swimming, {1: None} (the plate) for
    crawling; {} before ROI."""
    p = outputs_root() / "pipeline" / video_id / "roi.json"
    if not p.exists():
        return {}
    roi = json.loads(p.read_text())
    if "wells" in roi:
        return {int(w["well"]): [w["cx"], w["cy"], w["r"]] for w in sorted(roi["wells"], key=lambda w: int(w["well"]))
                if w.get("status") == "analysed"}
    return {1: None}


def regions(video_id: str) -> list[int]:
    return list(region_places(video_id))


def same_places(saved: dict[str, list[float]], places: dict[int, list[float] | None]) -> bool:
    """True if every well is where it was when the setup was confirmed (within half a well radius), so a strain
    can never move to another well when the ROI stage renumbers wells."""
    for r, place in places.items():
        if place is None:
            continue
        old = saved.get(str(r))
        if not old or math.hypot(old[0] - place[0], old[1] - place[1]) > 0.5 * place[2]:
            return False
    return True


def features_outdated(video_id: str) -> bool:
    """The setup was saved after the features were computed, so they still carry the old strains."""
    s, f = videosetup.setup_path(video_id), outputs_root() / "pipeline" / video_id / "features_tracks.csv"
    return s.exists() and f.exists() and s.stat().st_mtime > f.stat().st_mtime


# --------------------------------------------------------------------------- which videos exist
def find_videos(root: Path, extensions: list[str]) -> list[Path]:
    """All video files under ``root`` (sorted), skipping hidden files and folders (such as macOS ``._*`` copies)."""
    exts = {e.lower() for e in extensions}
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts
                  and not any(part.startswith(".") for part in p.relative_to(root).parts))


def base_id(rel: Path) -> str:
    """Video id from the path below the video folder, so it never depends on which other files exist:
    "plate A/day 1.avi" -> "plate_A_day_1"."""
    return re.sub(r"[^A-Za-z0-9-]+", "_", str(rel.with_suffix(""))).strip("_") or "video"


def _video_files() -> dict[str, dict[str, Any]]:
    """video_id -> {path, label, folder, nominal_fps, n_frames, duration_s} for every readable video file."""
    from openwormlabs.io.video import VideoReader

    root = video_root()
    if root is None or not root.is_dir():
        return {}
    cache_path = outputs_root() / "videos" / "probe.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    found = []
    changed = False
    for p in find_videos(root, load_config("paths")["video_extensions"]):
        st = p.stat()
        key = f"{p.relative_to(root)}|{st.st_size}|{int(st.st_mtime)}"
        if key not in cache:
            try:
                with VideoReader(p) as r:
                    t = r.times()
                    fps = r.nominal_fps or (Fraction((len(t) - 1) / t[-1]).limit_denominator(1000) if len(t) > 1 else Fraction(0))
            except Exception as e:  # half-copied or corrupt file: leave it out, keep the others usable
                print(f"skipping unreadable video {p}: {e}", file=sys.stderr)
                continue
            cache[key] = {"nominal_fps": str(fps), "n_frames": int(len(t)),
                          "duration_s": float(t[-1]) + 1 / float(fps) if len(t) and fps else 0.0}
            changed = True
        found.append((p, cache[key]))
    ids = {p: base_id(p.relative_to(root)) for p, _ in found}
    out: dict[str, dict[str, Any]] = {}
    for p, c in found:
        vid = ids[p]
        if list(ids.values()).count(vid) > 1:  # names that differ only in punctuation: add a short hash of the path
            vid = f"{vid}-{hashlib.sha1(str(p.relative_to(root)).encode()).hexdigest()[:6]}"
        rel_folder = p.parent.relative_to(root)
        out[vid] = {"path": p, "label": p.stem, "folder": "" if rel_folder == Path(".") else str(rel_folder),
                    "nominal_fps": Fraction(c["nominal_fps"]), "n_frames": c["n_frames"], "duration_s": c["duration_s"]}
    if changed:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=1))
    return out


# --------------------------------------------------------------------------- metadata
def blank_setup(video_id: str) -> dict[str, Any]:
    """The empty Setup form of a video that has not been set up: every value is entered by a person."""
    return {"assay": "", "prep_date": "", "strain": "",
            "wells": {str(r): {"strain": "", "include": True} for r in regions(video_id)},
            "scale": None, "use_in_comparisons": True, "note": ""}


def _roi_calibration(video_id: str) -> dict[str, Any]:
    p = outputs_root() / "pipeline" / video_id / "roi.json"
    return json.loads(p.read_text()).get("calibration", {}) if p.exists() else {}


def load_all() -> dict[str, VideoMeta]:
    files = _video_files()
    metas: dict[str, VideoMeta] = {}
    for vid in sorted(files):
        f, s = files[vid], videosetup.read(vid)
        m = VideoMeta(video_id=vid, path=f["path"], strain="", label=f["label"], folder=f["folder"], assay="",
                      group="", nominal_fps=f["nominal_fps"], n_frames=f["n_frames"], duration_s=f["duration_s"],
                      strain_stats=False, note="")
        m.assumptions.append("fps = nominal container rate; true acquisition rate unverified")
        if s:
            wells = {int(r): w for r, w in s["wells"].items()}
            m.setup_confirmed, m.assay, m.prep_date = True, s["assay"], s["prep_date"]
            m.well_strains = {r: w["strain"] for r, w in wells.items() if w["include"]}
            m.excluded_wells = sorted(r for r, w in wells.items() if not w["include"])
            places = region_places(vid)
            plate = places == {1: None}  # a crawling plate is one region: the strain given for the video is its strain
            m.wells_checked = bool(places) and (set(wells) == set(places) or (plate and not wells)) and \
                same_places(s.get("well_places", {}), places)
            strains = set(m.well_strains.values()) or {s.get("strain", "")}
            m.strain = strains.pop() if len(strains) == 1 else "mixed"
            m.group = videosetup.group_name(m.strain, m.prep_date)
            m.strain_stats, m.note = s["use_in_comparisons"], s["note"]
            m.assumptions.append(f"setup confirmed {s['confirmed']}")
        else:
            m.assumptions.append("not set up: not analysed until its setup is entered in the app")
        scale = videosetup.scale_mm_per_px(s.get("scale")) if s else None
        cal = _roi_calibration(vid)
        if scale:
            m.mm_per_px, m.calibration_source = scale, "scale line in setup"
        elif cal.get("mm_per_px"):
            m.mm_per_px, m.calibration_source = float(cal["mm_per_px"]), cal["source"]
            m.assumptions.append(cal["assumption"])
        metas[vid] = m
    return metas


def get(video_id: str) -> VideoMeta:
    metas = load_all()
    if video_id not in metas:
        raise KeyError(f"unknown video_id {video_id}; known: {', '.join(metas)}")
    return metas[video_id]
