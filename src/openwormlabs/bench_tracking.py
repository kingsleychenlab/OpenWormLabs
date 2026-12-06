"""Synthetic multi-worm benchmark: detection, identity, skeleton. VALIDATION seeds 2000+ for development, TEST
seeds 7000+ for reporting only (3000-3005 were used while diagnosing swaps and are retired).

Metrics (per assay):
  recall_isolated    fraction of GT worm-frames whose worm is isolated (no other worm within 1.2 widths + 3 px)
                     and inside the ROI, matched (centroid within 0.3 L) to a detection of a non-merged track.
  precision          fraction of detections in non-merged, non-short tracks that match a GT worm.
  identity_swaps     changes of the matched GT worm within one non-merged track where neither detection mask
                     covers both worms: one ID jumping between separate animals; per 30 worm-minutes (PLAN gate <= 1).
  contact_identity_changes  EPISODES (flips within 1 s grouped) where the track's detection mask covers both GT
                     bodies (an unflagged merge: one detection held two worms) rather than a jump; reported separately.
  frac_kept_frames_multi_worm(_unflagged)  share of kept-track frames whose detection holds >= 2 worms (and of those,
                     the ones whose skeleton is unflagged, i.e. that reach the features).
  fragmentations     GT worm's matched track ID changes because a track ended (merge/loss) and a new one began.
                     By design (merges are flagged, identities not guessed); reported separately.
  skeleton_err_bl    median 49-point error / body length on unflagged frames of isolated worms.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from openwormlabs import synth
from openwormlabs.bench import BITS_PER_PIXEL, pipeline_on_frames
from openwormlabs.meta import outputs_root


def scene_spec(seed: int, assay: str) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    if assay == "CRAWL":
        return {"seed": seed, "assay": assay, "fps": 7.5, "n": 8, "size": 700, "dur": 60.0,
                "L": float(rng.choice([50, 70, 95]))}
    return {"seed": seed, "assay": assay, "fps": 30.0 if seed % 2 else 14.0, "n": 8, "size": 420, "dur": 20.0,
            "L": float(rng.choice([35, 50, 70]))}


def render_scene(spec: dict[str, Any]):
    rng = np.random.default_rng(spec["seed"])
    n_frames = int(spec["dur"] * spec["fps"])
    truths = []
    for _ in range(spec["n"]):
        f = synth.crawl_params if spec["assay"] == "CRAWL" else synth.swim_params
        p = f(rng, spec["L"] * rng.uniform(0.8, 1.2))
        p.width_px = p.length_px / (10 if spec["assay"] == "CRAWL" else 13)
        sched = synth.random_schedule(spec["assay"], spec["dur"] + 2, rng)
        xy = (rng.uniform(0.2, 0.8) * spec["size"], rng.uniform(0.2, 0.8) * spec["size"])
        truths.append(synth.simulate_worm(p, sched, spec["fps"], n_frames, xy, rng.uniform(0, 2 * np.pi), rng))
    sp = synth.SceneParams(height=spec["size"], width=spec["size"], noise_sd=2.0, blur_sigma=0.7, vignette=0.15)
    frames = list(synth.render_frames(truths, sp, rng))
    import tempfile
    from pathlib import Path

    from openwormlabs.io.video import VideoReader
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "s.avi"
        synth.write_video(frames, path, spec["fps"], bit_rate=int(BITS_PER_PIXEL * spec["size"] ** 2 * spec["fps"]))
        with VideoReader(path) as r:
            frames = [f.image for f in r.frames()]
    bg = synth.background_image(sp).astype(np.float32)
    roi = np.zeros((spec["size"], spec["size"]), np.uint8)
    roi[6:-6, 6:-6] = 1
    return frames, truths, bg, roi


def evaluate_scene(spec: dict[str, Any]) -> dict[str, Any]:
    frames, truths, bg, roi = render_scene(spec)
    out = pipeline_on_frames(frames, bg, roi, spec["fps"], spec["assay"], None)
    det, det_track, tracks = out["det"], out["det_track"], out["tracks"]
    fps, n_frames = spec["fps"], len(frames)
    min_track = int(round(2.0 * fps))
    bad_track = {t.id for t in tracks if t.merged or len(t.frames) < min_track}
    H, W = roi.shape
    match = -np.ones(len(det), int)  # det -> GT worm
    gt_track = -np.ones((len(truths), n_frames), int)
    isolated = np.zeros((len(truths), n_frames), bool)
    skel_err = []
    for k in range(n_frames):
        ii = np.flatnonzero(det["frame"] == k)
        cents = [w.skel[k].mean(0) - 0.5 for w in truths]
        for a, w in enumerate(truths):
            g = w.skel[k] - 0.5
            inside = (g[:, 0].min() > 8) & (g[:, 0].max() < W - 8) & (g[:, 1].min() > 8) & (g[:, 1].max() < H - 8)
            iso = inside
            for b, w2 in enumerate(truths):
                if b != a:
                    dmin = np.min(np.linalg.norm(g[:, None] - (w2.skel[k] - 0.5)[None], axis=2))
                    if dmin < 1.2 * (w.params.width_px + w2.params.width_px) / 2 + 3:
                        iso = False
            isolated[a, k] = iso
            if not len(ii):
                continue
            d = np.hypot(det["cx"][ii] - cents[a][0], det["cy"][ii] - cents[a][1])
            j = ii[np.argmin(d)]
            if d.min() <= 0.3 * w.params.length_px and match[j] < 0:
                match[j] = a
                if det_track[j] not in bad_track:
                    gt_track[a, k] = det_track[j]
                s = out["skel"][j]
                if iso and out["flags"][j] == 0 and np.isfinite(s[0, 0]):
                    e = min(np.linalg.norm(s - g, axis=1).mean(), np.linalg.norm(s[::-1] - g, axis=1).mean())
                    skel_err.append(e / w.params.length_px)
    recall = float(np.mean(gt_track[isolated] >= 0)) if isolated.any() else float("nan")
    good_det = np.array([det_track[i] not in bad_track for i in range(len(det))])
    precision = float(np.mean(match[good_det] >= 0)) if good_det.any() else float("nan")
    def covers_both(i_: int, a: int, b: int) -> bool:
        """Does detection i_'s mask contain >= 20% of the skeleton points of both GT worms a and b?"""
        y0, x0, m = out["masks"][i_]
        k = int(det["frame"][i_])
        frac = []
        for w in (truths[a], truths[b]):
            g = np.rint(w.skel[k] - 0.5).astype(int)
            rr, cc = g[:, 1] - y0, g[:, 0] - x0
            ok = (rr >= 0) & (rr < m.shape[0]) & (cc >= 0) & (cc < m.shape[1])
            frac.append(float(np.mean(m[rr[ok], cc[ok]])) * ok.mean() if ok.any() else 0.0)
        return min(frac) >= 0.2

    swaps = contact_changes = 0
    for t in tracks:
        if t.id in bad_track:
            continue
        seq = [(int(det["frame"][i]), int(match[i]), i) for i in t.dets if match[i] >= 0]
        last_contact = -10 ** 9
        for (f0, a, i0), (f1, b, i1) in zip(seq[:-1], seq[1:]):
            if a == b:
                continue
            # contact: at either frame the track's detection MASK covers both GT bodies (an unflagged merge)
            touch = any(covers_both(i_, a, b) for i_ in (i0, i1))
            if touch:
                if f1 - last_contact > fps:  # label flips within 1 s of each other = one contact EPISODE
                    contact_changes += 1
                last_contact = f1
            else:
                swaps += 1
    # contamination: kept-track detections whose mask covers >= 2 GT worms, and those with an unflagged skeleton
    multi = multi_unflagged = kept = 0
    for i in range(len(det)):
        if det_track[i] < 0 or det_track[i] in bad_track:
            continue
        kept += 1
        k = int(det["frame"][i])
        y0, x0, m = out["masks"][i]
        n_in = 0
        for w in truths:
            g = np.rint(w.skel[k] - 0.5).astype(int)
            rr, cc = g[:, 1] - y0, g[:, 0] - x0
            ok = (rr >= 0) & (rr < m.shape[0]) & (cc >= 0) & (cc < m.shape[1])
            if ok.any() and np.mean(m[rr[ok], cc[ok]]) * ok.mean() >= 0.2:
                n_in += 1
        if n_in >= 2:
            multi += 1
            multi_unflagged += int(out["flags"][i] == 0)
    frag = 0
    for a in range(len(truths)):
        seq = [x for x in gt_track[a] if x >= 0]
        frag += sum(1 for u, v in zip(seq[:-1], seq[1:]) if u != v)
    worm_min = float(np.sum(gt_track >= 0) / fps / 60)
    return {"spec": spec, "recall_isolated": recall, "precision": precision, "identity_swaps": swaps,
            "contact_identity_changes": contact_changes, "kept_frames": kept, "kept_frames_multi_worm": multi,
            "kept_frames_multi_worm_unflagged": multi_unflagged,
            "fragmentations": frag, "worm_minutes_tracked": worm_min,
            "skeleton_err_median_bl": float(np.median(skel_err)) if skel_err else float("nan"),
            "skeleton_err_p90_bl": float(np.percentile(skel_err, 90)) if skel_err else float("nan"),
            "n_isolated_worm_frames": int(isolated.sum())}


SCENE_SEEDS = {"VALIDATION": 2000, "TEST": 7000}  # seeds 3000-3005 were used to diagnose swaps: retired


def tracking_eval(partition: str = "TEST", n_scenes: int = 6, workers: int = 5) -> dict[str, Any]:
    specs = [scene_spec(SCENE_SEEDS[partition] + k, a) for a in ("CRAWL", "SWIM") for k in range(n_scenes)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(evaluate_scene, specs))
    summary: dict[str, Any] = {"scenes": res}
    for a in ("CRAWL", "SWIM"):
        R = [r for r in res if r["spec"]["assay"] == a]
        wm = sum(r["worm_minutes_tracked"] for r in R)
        summary[a] = {"n_scenes": len(R), "recall_isolated_mean": float(np.mean([r["recall_isolated"] for r in R])),
                      "precision_mean": float(np.mean([r["precision"] for r in R])),
                      "identity_swaps": int(sum(r["identity_swaps"] for r in R)),
                      "identity_swaps_per_30_worm_min": float(sum(r["identity_swaps"] for r in R) / wm * 30) if wm else None,
                      "contact_identity_changes_per_30_worm_min": float(sum(r["contact_identity_changes"] for r in R) / wm * 30) if wm else None,
                      "frac_kept_frames_multi_worm": float(sum(r["kept_frames_multi_worm"] for r in R) / max(1, sum(r["kept_frames"] for r in R))),
                      "frac_kept_frames_multi_worm_unflagged": float(sum(r["kept_frames_multi_worm_unflagged"] for r in R) / max(1, sum(r["kept_frames"] for r in R))),
                      "fragmentations_per_30_worm_min": float(sum(r["fragmentations"] for r in R) / wm * 30) if wm else None,
                      "worm_minutes": wm,
                      "skeleton_err_median_bl": float(np.nanmedian([r["skeleton_err_median_bl"] for r in R]))}
    d = outputs_root() / "bench"
    d.mkdir(parents=True, exist_ok=True)
    summary["partition"] = partition
    (d / f"tracking_summary_{partition.lower()}.json").write_text(json.dumps(summary, indent=1))
    return {k: v for k, v in summary.items() if k != "scenes"}
