"""Video setup: what a person confirmed about each video in the app (assay, prep date, strain per well, scale).

One JSON file per video in labels/setup/<video_id>.json. The pipeline reads strain, group, wells and scale from here,
so nothing about the biology is guessed from file names once a video is set up. Example:

    {"assay": "SWIM", "prep_date": "2026-01-05",
     "wells": {"1": {"strain": "N2", "include": true}, "2": {"strain": "unc-13", "include": false}},
     "scale": {"p1": [100, 200], "p2": [900, 200], "length_mm": 9.0},
     "use_in_comparisons": true, "note": "", "confirmed": "2026-12-06T10:00:00"}

Wells are the regions the ROI stage found ("1" is the whole plate for crawling videos). A new video has no wells
until the pipeline's first stage has run: its setup then gives one `strain` for the whole video and `wells` is {},
and the wells are checked later. `scale` is optional: two points on the image and the real distance between them.
`group` (the biological replicate) is strain + prep date. `well_places` (added on saving) records where each well
was, so the setup counts as checked only while the wells stay in the same places.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from openwormlabs.config import data_path

ASSAYS = ("CRAWL", "SWIM")
STRAIN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 .+\-()]{0,39}$")  # also used in file names: no _ / ? : *
MIN_SCALE_PX = 10.0  # a scale line shorter than this is too imprecise to use


class SetupError(ValueError):
    """The setup is incomplete or invalid; the message says what to fix."""


def labels_root() -> Path:
    """configs/paths.yaml labels_root (OPENWORMLABS_LABELS_ROOT overrides it)."""
    return data_path("labels_root")


def setup_path(video_id: str) -> Path:
    return labels_root() / "setup" / f"{video_id}.json"


def group_name(strain: str, prep_date: str) -> str:
    """The biological replicate: worms of one strain from one plate prep."""
    return f"{strain}_{prep_date}"


def scale_mm_per_px(scale: dict[str, Any] | None) -> float | None:
    if not scale:
        return None
    (x1, y1), (x2, y2) = scale["p1"], scale["p2"]
    return float(scale["length_mm"]) / math.hypot(x2 - x1, y2 - y1)


def validate(s: dict[str, Any], regions: list[int]) -> dict[str, Any]:
    """Check a setup against the video's regions and return it normalised. Raises SetupError."""
    if not isinstance(s, dict):
        raise SetupError("setup must be an object")
    if s.get("assay") not in ASSAYS:
        raise SetupError("choose crawling or swimming")
    try:
        prep = dt.date.fromisoformat(str(s.get("prep_date", "")))
    except ValueError:
        raise SetupError("enter the prep date as YYYY-MM-DD") from None
    wells_in = s.get("wells") or {}
    strain_all = str(s.get("strain") or "").strip()
    if strain_all and not STRAIN_RE.match(strain_all):
        raise SetupError("enter a strain name (letters, digits, space, - . + ( ))")
    if not regions:  # wells not found yet: one strain for the whole video
        if wells_in:
            raise SetupError("the wells are not known yet; give one strain for the whole video")
        if not strain_all:
            raise SetupError("enter the strain")
    elif not isinstance(wells_in, dict) or {str(r) for r in regions} != set(wells_in):
        raise SetupError(f"give every well ({', '.join(map(str, regions))}) a strain or exclude it")
    wells = {}
    for r in regions:
        w = wells_in[str(r)]
        if not isinstance(w, dict) or not isinstance(w.get("include"), bool):
            raise SetupError(f"well {r}: missing include")
        strain = str(w.get("strain", "")).strip()
        if w["include"] and not STRAIN_RE.match(strain):
            raise SetupError(f"well {r}: enter a strain name (letters, digits, space, - . + ( ))")
        wells[str(r)] = {"strain": strain, "include": w["include"]}
    if regions and not any(w["include"] for w in wells.values()):
        raise SetupError("include at least one well")
    scale = s.get("scale")
    if scale is not None:
        try:
            p1 = [float(v) for v in scale["p1"]]
            p2 = [float(v) for v in scale["p2"]]
            length = float(scale["length_mm"])
        except (KeyError, TypeError, ValueError):
            raise SetupError("scale needs two points and a length in mm") from None
        if len(p1) != 2 or len(p2) != 2 or not all(map(math.isfinite, p1 + p2)):
            raise SetupError("scale points must be two numbers each")
        if not (math.isfinite(length) and length > 0):
            raise SetupError("scale length must be a positive number of mm")
        if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < MIN_SCALE_PX:
            raise SetupError(f"draw the scale line longer than {MIN_SCALE_PX:.0f} px")
        scale = {"p1": p1, "p2": p2, "length_mm": length}
    if not isinstance(s.get("use_in_comparisons", True), bool):
        raise SetupError("use_in_comparisons must be true or false")
    note = str(s.get("note", "")).strip()
    if len(note) > 500:
        raise SetupError("keep the note under 500 characters")
    return {"assay": s["assay"], "prep_date": prep.isoformat(), "strain": strain_all, "wells": wells, "scale": scale,
            "use_in_comparisons": s.get("use_in_comparisons", True), "note": note}


CHANGEABLE = ("assay", "prep_date", "strain", "use_in_comparisons")  # what can be set for many videos at once


def apply_changes(current: dict[str, Any] | None, changes: dict[str, Any], regions: list[int],
                  wells_checked: bool) -> dict[str, Any]:
    """One video's setup after a change made to many videos at once (Set up on the Videos page). Only the fields in
    `changes` change; the scale and the note stay. A strain becomes the strain of every well, each well staying
    included or excluded as it was. Without a strain the wells stay as they are, which is refused when wells were
    found or moved after the setup was confirmed: those must be checked on the video's own page."""
    unknown = set(changes) - set(CHANGEABLE)
    if unknown:
        raise SetupError(f"cannot set {', '.join(sorted(unknown))} for many videos at once")
    s = {"assay": "", "prep_date": "", "strain": "", "wells": {}, "scale": None, "use_in_comparisons": True,
         "note": "", **(current or {})}
    for k in ("assay", "prep_date", "use_in_comparisons"):
        if k in changes:
            s[k] = changes[k]
    if "strain" in changes:
        old = s["wells"] if wells_checked else {}  # wells kept their places: same numbers, same wells
        s["strain"] = changes["strain"]
        s["wells"] = {str(r): {"strain": changes["strain"], "include": old.get(str(r), {}).get("include", True)}
                      for r in regions}
    elif regions and not wells_checked:
        raise SetupError("its wells have not been checked yet; give a strain, or set it up on its own page")
    return s


def read(video_id: str) -> dict[str, Any] | None:
    p = setup_path(video_id)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def write_atomic(path: Path, text: str) -> None:
    """Write via a uniquely named temporary file, so a crash or two saves at once never leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def write(video_id: str, s: dict[str, Any], places: dict[int, list[float] | None]) -> dict[str, Any]:
    """Validate and save a confirmed setup. places = meta.region_places (region -> [cx, cy, r]); the well centres
    are stored so that a later renumbering of the wells is noticed instead of moving strains between wells."""
    out = validate(s, list(places))
    out["well_places"] = {str(r): [round(v[0], 1), round(v[1], 1)] for r, v in places.items() if v is not None}
    out["confirmed"] = dt.datetime.now().replace(microsecond=0).isoformat()
    write_atomic(setup_path(video_id), json.dumps(out, indent=1))
    return out
