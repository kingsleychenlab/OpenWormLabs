"""Quality flags: warnings that a video's numbers may not be trustworthy, from outputs the pipeline already wrote.

  python -m openwormlabs quality [all|CRAWL|SWIM|<video_id> ...]   -> outputs/pipeline/<video_id>/quality.json

Four checks, each with its limit in configs/pipeline.yaml (quality):
  flicker    share of frames whose overall brightness jumps from the previous frame by more than `flicker_jump`
  blur       edge blur of worm outlines (px, estimated from the contrast step and its steepest slope) relative to
             the worms' width
  crowding   share of worm sightings where worms touch each other (touching worms are not measured)
  detection  share of frames in which fewer than half of the video's usual number of worms is detected, and
             whether any worm was measured at all
A flag is a warning to look at the video in the app, not a verdict: no video is removed from the analysis.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from openwormlabs import meta
from openwormlabs.config import load_config

N_BLUR_SAMPLES = 300  # worm outlines measured per video (evenly spaced over the video)


def edge_blur_px(crop: np.ndarray, mask: np.ndarray) -> float:
    """Gaussian-equivalent blur of one outline: a step of height A blurred by sigma has steepest slope
    A / (sigma * sqrt(2 pi)). A = 90th percentile of contrast inside the worm, slope = 90th percentile of the
    gradient on the outline. Reads about 0.25 px above the true blur on synthetic worms (their own soft edge)."""
    if mask.sum() < 10:
        return float("nan")
    a = float(np.percentile(crop[mask], 90))
    band = ndi.binary_dilation(mask) & ~ndi.binary_erosion(mask)
    gy, gx = np.gradient(crop)
    g = float(np.percentile(np.hypot(gx, gy)[band], 90))
    return a / (g * np.sqrt(2 * np.pi)) if g > 0 else float("nan")


def measure(video_id: str) -> dict[str, Any]:
    """The four quality measurements of one video, from its stage outputs."""
    from openwormlabs.detect import det_crop, det_mask, load_detections
    from openwormlabs.skeleton import load_skeletons
    from openwormlabs.track import load_tracks

    d = meta.stage_dir(video_id)
    D, T = load_detections(d / "detections.h5"), load_tracks(d / "tracks.h5")
    C = np.load(d / "classes.npz")
    det, frames = D["det"], D["frames"]
    det_cls = C["track_class"][T["det_track"]]
    single = np.isin(det_cls, [b"worm", b"short", b"immobile"])
    touching = det_cls == b"blob"  # a blob holds two or more worms; counted as two
    jump = load_config("pipeline")["quality"]["flicker_jump"]
    m: dict[str, Any] = {}

    # flicker: frame-to-frame change of the overall brightness (the detection stage's per-frame gain)
    gain = frames["gain"].astype(float)
    jumps = np.abs(gain[1:] / gain[:-1] - 1) if len(gain) > 1 else np.zeros(0)
    m["flicker_frac"] = float(np.mean(jumps > jump)) if len(jumps) else 0.0

    # blur: outlines of worms on good skeleton frames, evenly spaced over the video
    good = np.flatnonzero((det_cls == b"worm") & (load_skeletons(d / "skeletons.h5")["flags"] == 0))
    pick = good[np.linspace(0, len(good) - 1, min(N_BLUR_SAMPLES, len(good))).astype(int)] if len(good) else good
    blur = np.array([edge_blur_px(det_crop(D, i), det_mask(D, i)) for i in pick])
    widths = C["width"][T["det_track"][pick]]
    m["blur_px"] = float(np.nanmedian(blur)) if np.isfinite(blur).any() else None
    m["worm_width_px"] = float(np.nanmedian(widths)) if len(widths) else None

    # crowding: worm sightings that are part of a touching group
    n_single, n_touch = int(single.sum()), 2 * int(touching.sum())
    m["crowding_frac"] = n_touch / (n_single + n_touch) if n_single + n_touch else 0.0

    # detection: frames where most worms disappear, and whether any worm was measured
    n_frames = len(frames)
    per_frame = (np.bincount(det["frame"][single], minlength=n_frames)
                 + 2 * np.bincount(det["frame"][touching], minlength=n_frames))[:n_frames]
    usual = float(np.median(per_frame)) if n_frames else 0.0
    m["usual_worms_per_frame"] = usual
    m["dropout_frac"] = float(np.mean(per_frame < 0.5 * usual)) if usual > 0 else 1.0
    feats = d / "features.json"
    m["n_worms_measured"] = json.loads(feats.read_text())["n_worm"] if feats.exists() else None
    return m


def decide(m: dict[str, Any], q: dict[str, Any]) -> list[dict[str, str]]:
    """Warnings for the measurements m under the limits q (configs/pipeline.yaml quality)."""
    flags = []
    if m["flicker_frac"] > q["flicker_max_frac"]:
        flags.append({"key": "flicker", "label": "Flicker", "message":
                      f"Brightness jumps more than {q['flicker_jump']:.0%} between frames in {m['flicker_frac']:.1%} of frames"})
    if m["blur_px"] and m["worm_width_px"] and m["blur_px"] > q["blur_max_width_frac"] * m["worm_width_px"]:
        flags.append({"key": "blur", "label": "Blur", "message":
                      f"Worm outlines are blurred by about {m['blur_px']:.1f} px, more than "
                      f"{q['blur_max_width_frac']:.0%} of the worm width ({m['worm_width_px']:.1f} px)"})
    if m["crowding_frac"] > q["crowding_max_frac"]:
        flags.append({"key": "crowding", "label": "Crowding", "message":
                      f"{m['crowding_frac']:.0%} of worm sightings are worms touching each other, which are not measured"})
    if m["n_worms_measured"] == 0 or m["usual_worms_per_frame"] == 0:
        flags.append({"key": "detection", "label": "No worms", "message": "No worm was tracked long enough to measure"})
    elif m["dropout_frac"] > q["dropout_max_frac"]:
        flags.append({"key": "detection", "label": "Low detection", "message":
                      f"In {m['dropout_frac']:.0%} of frames fewer than half of the usual "
                      f"{m['usual_worms_per_frame']:.0f} worms are detected"})
    return flags


def check(video_id: str) -> dict[str, Any]:
    q = load_config("pipeline")["quality"]
    m = measure(video_id)
    flags = decide(m, q)
    out = {"video_id": video_id, "flags": flags, "metrics": m, "limits": q}
    (meta.stage_dir(video_id) / "quality.json").write_text(json.dumps(out, indent=1))
    return {"video_id": video_id, "flags": [f["key"] for f in flags]}


def read(video_id: str) -> dict[str, Any] | None:
    p = meta.outputs_root() / "pipeline" / video_id / "quality.json"
    return json.loads(p.read_text()) if p.exists() else None


def main(argv: list[str]) -> None:
    from openwormlabs.parallel import run_many
    run_many(check, argv, "quality")


if __name__ == "__main__":
    main(sys.argv[1:])
