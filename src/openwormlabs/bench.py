"""Synthetic benchmarks with exact ground truth.

Clips are rendered by openwormlabs.synth, passed through a real MPEG-4 Part 2 encode/decode round trip at a
real-data bit rate, then through the SAME detection, tracking, skeleton and head/tail code as real videos.

Partitions (fixed seeds, never mixed): TRAIN seeds 1000+, VALIDATION 2000+, TEST 7000+ (3000+ retired). Head/tail weights are
fitted on TRAIN only; reported numbers are TEST only.

CLI:
  python -m openwormlabs.bench headtail-fit [--from-saved]  # TRAIN runs -> per-assay weights -> configs/headtail_model.json
  python -m openwormlabs.bench headtail-eval     # TEST: per-method and combined accuracy by bucket -> outputs/bench/
  python -m openwormlabs.bench tracking-eval     # multi-worm scenes: detection, ID switches, skeleton error
  python -m openwormlabs.bench break-model       # break structure of YOUR tracked videos -> outputs/bench/break_model.json
                                                 # (needed by the 'real breaks' variants; skipped without it)
"""

from __future__ import annotations

import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from openwormlabs import detect, headtail, skeleton, synth, track
from openwormlabs.config import CONFIG_DIR, load_config
from openwormlabs.io.video import VideoReader
from openwormlabs.meta import outputs_root

# TEST was 3000+ until 2026-11-11; its results were looked at before the weight strategy was chosen on VALIDATION,
# so it is retired and replaced by fresh seeds 7000+.
PARTITION_SEED = {"TRAIN": 1000, "VALIDATION": 2000, "TEST": 7000}
BITS_PER_PIXEL = 0.27  # real data: 0.19-0.34 bits/pixel


@dataclass
class ClipSpec:
    seed: int
    assay: str
    fps: float
    length_px: float
    duration_s: float
    n_worms: int = 1
    taper: str = "normal"  # normal | weak | conflicting
    swing: str = "normal"  # normal | none | conflicting
    size: int = 0  # canvas px (0 = auto)
    codec: bool = True
    schedule: str = "default"  # default | long_reversal (synth.long_reversal_schedule)
    breaks: str = "natural"  # natural (pipeline flags only) | real (resampled real break structure) | transitions

    @property
    def bucket(self) -> str:
        b = f"{self.assay}|fps{self.fps:g}|L{self.length_px:g}|taper-{self.taper}|swing-{self.swing}"
        if self.schedule != "default":
            b += f"|sched-{self.schedule}"
        if self.breaks != "natural":
            b += f"|breaks-{self.breaks}"
        return b

    @property
    def adversarial(self) -> bool:
        return self.taper == "conflicting" or self.swing == "conflicting"


def make_params(spec: ClipSpec, rng: np.random.Generator) -> synth.WormParams:
    f = synth.crawl_params if spec.assay == "CRAWL" else synth.swim_params
    p = f(rng, spec.length_px)
    p.width_px = spec.length_px / (rng.uniform(9, 11) if spec.assay == "CRAWL" else rng.uniform(12, 15))
    if spec.taper == "weak":  # GT log width ratio (points 2-6 vs 42-46) +0.15 vs +0.92 normal, -1.22 conflicting
        p.head_blunt, p.tail_len, p.tail_tip = 0.6, 0.15, 0.3
    elif spec.taper == "conflicting":  # pointed head, blunt tail
        p.head_blunt, p.head_len, p.tail_len, p.tail_tip = 0.0, 0.25, 0.08, 0.7
    if spec.swing == "none":
        p.head_swing = 0.0
    elif spec.swing == "conflicting":
        p.head_swing = -0.45  # head sweeps LESS than the rest of the body
    return p


def render_clip(spec: ClipSpec) -> tuple[list[np.ndarray], list[synth.WormTruth], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(spec.seed)
    n_frames = int(round(spec.duration_s * spec.fps))
    # crawlers travel ~0.2 L/s: a 7 L canvas keeps a centre-started worm in view for most of a 30 s clip
    size = spec.size or int(max(160, (7.0 if spec.assay == "CRAWL" else 2.6) * spec.length_px))
    size -= size % 2  # the MPEG-4 round trip needs even frame sizes (all earlier benchmark sizes were even)
    truths = []
    for k in range(spec.n_worms):
        p = make_params(spec, rng)
        sched = (synth.long_reversal_schedule if spec.schedule == "long_reversal" else synth.random_schedule)(
            spec.assay, spec.duration_s + 2, rng)
        xy = (rng.uniform(0.35, 0.65) * size, rng.uniform(0.35, 0.65) * size) if spec.n_worms == 1 else \
            (rng.uniform(0.2, 0.8) * size, rng.uniform(0.2, 0.8) * size)
        truths.append(synth.simulate_worm(p, sched, spec.fps, n_frames, xy, rng.uniform(0, 2 * np.pi), rng))
    sp = synth.SceneParams(height=size, width=size, noise_sd=rng.uniform(1.5, 3.0),
                           blur_sigma=rng.uniform(0.5, 0.9), vignette=rng.uniform(0.05, 0.2),
                           flicker_sd=0.003)
    frames = list(synth.render_frames(truths, sp, rng))
    if spec.codec:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "clip.avi"
            synth.write_video(frames, path, spec.fps, bit_rate=int(BITS_PER_PIXEL * size * size * spec.fps))
            with VideoReader(path) as r:
                frames = [f.image for f in r.frames()]
    bg = synth.background_image(sp).astype(np.float32)
    roi = np.zeros((size, size), np.uint8)
    roi[4:-4, 4:-4] = 1
    return frames, truths, bg, roi


INJECTED = 64  # skeleton flag bit set only by synthetic break injection (not used by real-data stages)


def break_model_path() -> Path:
    """Break structure measured on this computer's tracked videos (python -m openwormlabs.bench break-model)."""
    return outputs_root() / "bench" / "break_model.json"


def break_model_from_real(max_good: int = 600, max_gap: int = 120) -> dict[str, Any]:
    """Empirical break structure of real worm tracks (set-up videos): histograms of good-frame run lengths and
    flagged/missing gap lengths, per assay -> outputs/bench/break_model.json. Used to give synthetic clips the same
    segment structure as real data. Reads real-video pipeline outputs, never labels."""
    from openwormlabs import meta as _meta
    from openwormlabs.detect import load_detections
    from openwormlabs.skeleton import load_skeletons
    from openwormlabs.track import load_tracks

    out: dict[str, Any] = {}
    for assay in ("CRAWL", "SWIM"):
        G, B = [], []
        for vid, m in sorted(_meta.load_all().items()):
            if m.assay != assay:
                continue
            d = _meta.stage_dir(vid)
            det = load_detections(d / "detections.h5")["det"]
            dt = load_tracks(d / "tracks.h5")["det_track"]
            S = load_skeletons(d / "skeletons.h5")
            C = np.load(d / "classes.npz")
            for tid in np.flatnonzero(C["track_class"] == b"worm"):
                idx = np.flatnonzero(dt == tid)
                idx = idx[np.argsort(det["frame"][idx])]
                fr = det["frame"][idx]
                good = np.zeros(fr[-1] - fr[0] + 1, bool)
                good[fr - fr[0]] = (S["flags"][idx] == 0) & np.isfinite(S["skel"][idx, 0, 0])
                edges = np.r_[0, np.flatnonzero(np.diff(good.astype(int))) + 1, len(good)]
                for a, b in zip(edges[:-1], edges[1:]):
                    (G if good[a] else B).append(int(b - a))
        out[assay] = {"good_hist": np.bincount(np.minimum(G, max_good), minlength=max_good + 1).tolist(),
                      "gap_hist": np.bincount(np.minimum(B, max_gap), minlength=max_gap + 1).tolist(),
                      "n_good_runs": len(G), "n_gaps": len(B),
                      "frac_flagged": float(np.sum(B) / max(1, np.sum(B) + np.sum(G)))}
    out["note"] = ("histograms (index = length in frames, last bin = capped) of good-frame runs and flagged gaps in "
                   "worm tracks of set-up videos; generated by `python -m openwormlabs.bench break-model`")
    break_model_path().parent.mkdir(parents=True, exist_ok=True)
    break_model_path().write_text(json.dumps(out))
    return {a: {k: v for k, v in out[a].items() if not k.endswith("hist")} for a in ("CRAWL", "SWIM")}


def break_mask(n_frames: int, spec: "ClipSpec", rng: np.random.Generator, states: np.ndarray | None = None) -> np.ndarray:
    """Frames to flag (True) for spec.breaks: 'real' = alternating renewal process resampling the real good-run and
    gap length histograms (start at a random point of a good run); 'transitions' = 2 frames flagged at every
    change of the true behavioural state (breaks exactly at reversal onset and end: the worst case for
    letting a short run's motion decide its head)."""
    m = np.zeros(n_frames, bool)
    if spec.breaks == "real":
        if not break_model_path().exists():
            raise FileNotFoundError(f"{break_model_path()} missing: measure the break structure of your tracked videos "
                                    "first with `python -m openwormlabs.bench break-model`")
        bm = json.loads(break_model_path().read_text())[spec.assay]
        g = np.array(bm["good_hist"], float)
        b = np.array(bm["gap_hist"], float)
        g[0] = b[0] = 0
        g /= g.sum()
        b /= b.sum()
        g0 = int(rng.choice(len(g), p=g))
        k = g0 - int(rng.integers(0, g0))  # remaining part of the good run the clip starts in (>= 1 frame)
        while k < n_frames:
            gl = int(rng.choice(len(b), p=b))
            m[k: k + gl] = True
            k += gl + int(rng.choice(len(g), p=g))
    elif spec.breaks == "transitions":
        assert states is not None
        ch = np.flatnonzero(states[1:] != states[:-1]) + 1
        for c in ch:
            m[max(0, c - 1): min(n_frames, c + 1)] = True
    return m


def pipeline_on_frames(frames: list[np.ndarray], bg: np.ndarray, roi: np.ndarray, fps: float, assay: str,
                       model: headtail.Model | None, inject: np.ndarray | None = None,
                       ht_override: dict[str, Any] | None = None) -> dict[str, Any]:
    """Detection -> tracking -> skeleton -> head/tail in memory (same functions as the stages).
    The synthetic background is estimated exactly like real data (closing + temporal percentile).
    inject: per-frame bool, frames whose skeletons get the INJECTED flag (synthetic break structure).
    ht_override: head/tail parameters replacing pipeline.yaml values (A/B comparisons only)."""
    P = load_config("pipeline")
    pd, pt, ps, ph = P["detect"], P["track"], P["skeleton"], {**P["headtail"], **(ht_override or {})}
    n = len(frames)
    stack = np.stack(frames[:: max(1, n // 25)])
    bg_est, _ = __import__("openwormlabs.roi", fromlist=["background"]).background(
        stack, P["background"]["closing_size_px"], P["background"]["temporal_percentile"], roi > 0)
    med = np.median(stack, 0).astype(np.float32)
    sample = detect.sample_pixels(roi)
    th = detect.estimate_thresholds([frames[i] for i in range(0, n, max(1, n // 9))], bg_est, roi, pd, sample)
    box, eb = detect.roi_box(roi), detect.roi_edge_band(roi)
    c_static = detect.contrast(med, bg_est, detect.frame_gain(med, bg_est, sample))
    recs_all, rows = [], []
    t = np.arange(n) / fps
    for k, img in enumerate(frames):
        recs, g = detect.components(img, bg_est, roi, th, pd, sample, box, eb, c_static)
        for r in recs:
            rows.append((k, t[k], r["region"], r["y0"], r["x0"], r["h"], r["w"], r["area"], r["cy"], r["cx"],
                         r["mean_c"], r["max_c"], r["sum_c"], r["edge"], r["n_holes"], r["static_frac"], 0, 0))
            recs_all.append(r)
    det = np.array(rows, dtype=detect.DET_DTYPE)
    tracks, det_track = track.link(det, pt)
    tracks = track.split_contact_episodes(tracks, det_track, det, pt, fps)
    skel = np.full((len(det), 49, 2), np.nan)
    width = np.full((len(det), 49), np.nan)
    length = np.full(len(det), np.nan)
    flags = np.zeros(len(det), np.uint16)
    for i, r in enumerate(recs_all):
        tr = tracks[det_track[i]]
        if tr.merged:
            flags[i] |= skeleton.MERGED
            continue
        res = skeleton.skeletonize_one(r["mask"], r["crop"], ps)
        if not res["ok"]:
            flags[i] |= skeleton.FAIL
            continue
        skel[i] = np.c_[res["skel_rc"][:, 1] + r["x0"], res["skel_rc"][:, 0] + r["y0"]]
        width[i], length[i] = res["width"], res["length"]
        if r["n_holes"] > 0:
            flags[i] |= skeleton.HOLES
        if res["branch_px"] > ps["branch_frac"] * res["length"]:
            flags[i] |= skeleton.BRANCHED
        if r["edge"]:
            flags[i] |= skeleton.EDGE
    for tr in tracks:
        idx = np.array(tr.dets)
        okk = idx[(flags[idx] == 0) & np.isfinite(length[idx])]
        if len(okk):
            med_l = np.median(length[okk])
            flags[idx[np.isfinite(length[idx]) & (length[idx] < ps["short_frac"] * med_l)]] |= skeleton.SHORT
    if inject is not None:
        flags[inject[det["frame"]]] |= INJECTED
    out = {"det": det, "det_track": det_track, "tracks": tracks, "skel": skel, "width": width, "length": length,
           "masks": [(r["y0"], r["x0"], r["mask"]) for r in recs_all], "flags": flags, "threshold": th}
    return apply_headtail(out, fps, model, ph)


def apply_headtail(out: dict[str, Any], fps: float, model: headtail.Model | None, ph: dict[str, Any]) -> dict[str, Any]:
    """Head/tail on the in-memory skeletons of pipeline_on_frames (re-runnable with other models/parameters)."""
    det, tracks, flags, skel, width = out["det"], out["tracks"], out["flags"], out["skel"], out["width"]
    head_first = np.zeros(len(det), np.int8)
    p_head = np.full(len(det), np.nan)
    run_of = -np.ones(len(det), int)
    runs_out = []
    for tr in tracks:
        if tr.merged or len(tr.dets) < 2:
            continue
        idx = np.array(tr.dets)
        good = (flags[idx] == 0) & np.isfinite(skel[idx, 0, 0])
        if good.sum() < 2:
            continue
        res = headtail.orient_track(det["frame"][idx], det["t"][idx], skel[idx], width[idx], good, fps, model, ph)
        head_first[idx], p_head[idx] = res["head_is_first"], res["p_head"]
        for r in res["runs"]:
            run_of[idx[r.idx]] = len(runs_out)
            runs_out.append({"track": tr.id, "det_idx": idx[r.idx], "flip": res["flip"][r.idx], "run": r})
    return {**out, "head_first": head_first, "p_head": p_head, "runs": runs_out, "run_of": run_of}


def match_truth(out: dict[str, Any], truths: list[synth.WormTruth]) -> dict[str, np.ndarray]:
    """Per detection: matched GT worm (-1 none), skeleton error / L (orientation-free), and truth of
    'point 0 is the head' (+1/-1, 0 if skeleton missing/bad). GT coordinates are converted to pixel-index
    units (synthetic pixel j spans [j, j+1); detected pixel centres are integers)."""
    det = out["det"]
    n = len(det)
    gt_id = -np.ones(n, int)
    err = np.full(n, np.nan)
    truth0 = np.zeros(n, np.int8)
    for k in np.unique(det["frame"]):
        ii = np.flatnonzero(det["frame"] == k)
        for w_id, w in enumerate(truths):
            g = w.skel[k] - 0.5
            gc = g.mean(0)
            L = w.params.length_px
            d = np.hypot(det["cx"][ii] - gc[0], det["cy"][ii] - gc[1])
            j = ii[np.argmin(d)]
            if d.min() > 0.35 * L or gt_id[j] >= 0:
                continue
            gt_id[j] = w_id
            s = out["skel"][j]
            if np.isfinite(s[0, 0]):
                e1 = np.linalg.norm(s - g, axis=1).mean()
                e2 = np.linalg.norm(s[::-1] - g, axis=1).mean()
                err[j] = min(e1, e2) / L
                if min(e1, e2) / L < 0.1:
                    truth0[j] = 1 if e1 < e2 else -1
    return {"gt_id": gt_id, "skel_err": err, "truth0": truth0}


def run_records(out: dict[str, Any], gt: dict[str, np.ndarray], spec: ClipSpec, motion_min_s: float = 0.0,
                motion_cues: tuple[str, ...] = headtail.MOTION_CUES) -> list[dict[str, Any]]:
    """One record per segment ('run' in the record names): features, aligned truth (is aligned point 0 the
    head?), per-frame scoring. Raw cue scores and duration are stored so fits can recompute features for any
    motion window."""
    recs = []
    for ro in out["runs"]:
        idx, flip, r = ro["det_idx"], ro["flip"], ro["run"]
        t0 = gt["truth0"][idx] * flip  # truth in the run's aligned frame: +1 = aligned point 0 is head
        known = t0 != 0
        if known.sum() < max(2, 0.5 * len(idx)):
            continue
        label = 1 if np.mean(t0[known] > 0) >= 0.5 else 0
        recs.append({"bucket": spec.bucket, "assay": spec.assay, "fps": spec.fps, "adversarial": spec.adversarial,
                     "seed": spec.seed, "n": len(idx), "dur_s": len(idx) / spec.fps,
                     "x": headtail.features(r, spec.fps, motion_min_s, motion_cues).tolist(), "scores": dict(r.scores), "label": label,
                     "consistency": float(np.mean((t0[known] > 0) == bool(label))),
                     "frames_correct_if_label": int(np.sum((t0[known] > 0) == bool(label))),
                     "frames_known": int(known.sum()),
                     "posterior": r.posterior, "pred_frames_correct": int(np.sum(  # p_head 0.5 = no call: never correct
                         (out["head_first"][idx][known] * gt["truth0"][idx][known] > 0)
                         & (np.nan_to_num(out["p_head"][idx][known]) > headtail.DECIDED)))})
    return recs


def headtail_specs(partition: str, n_per_bucket: int, crawl_factor: float = 1.0, breaks: str = "natural",
                   long_reversal: bool = False) -> list[ClipSpec]:
    """crawl_factor: CRAWL clips yield fewer runs (long runs), so more clips per bucket can be requested.
    breaks: break structure of every clip (ClipSpec.breaks). long_reversal: add two buckets per grid point with
    synth.long_reversal_schedule (taper normal and weak; swing normal)."""
    base = PARTITION_SEED[partition]
    specs = []
    k = 0
    grid = []
    for L in (40, 70, 100):
        grid.append(("CRAWL", 7.5, L, 30.0))
    for fps in (14.0, 30.0):
        for L in (35, 50, 70):
            grid.append(("SWIM", fps, L, 15.0 if fps == 30 else 25.0))
    grid.append(("SWIM", 14.0, 140, 25.0))
    for assay, fps, L, dur in grid:
        combos = [("normal", "normal", "default"), ("weak", "normal", "default"), ("normal", "none", "default"),
                  ("weak", "none", "default"), ("conflicting", "normal", "default"), ("normal", "conflicting", "default")]
        if long_reversal:
            combos += [("normal", "normal", "long_reversal"), ("weak", "normal", "long_reversal")]
        for taper, swing, sched in combos:
            for _ in range(int(round(n_per_bucket * (crawl_factor if assay == "CRAWL" else 1)))):
                specs.append(ClipSpec(seed=base + k, assay=assay, fps=fps, length_px=L, duration_s=dur,
                                      taper=taper, swing=swing, schedule=sched, breaks=breaks))
                k += 1
    # seeds of a partition must stay below the reversal clips (+800) and the next partition (+1000)
    assert k <= 800, f"headtail_specs: {k} clips overflow the seed range of partition {partition}"
    return specs


def clip_breaks(spec: ClipSpec, n_frames: int, truths: list[synth.WormTruth]) -> np.ndarray | None:
    """Injected break mask for a clip (seeded from the clip seed, so identical across methods compared)."""
    if spec.breaks == "natural":
        return None
    return break_mask(n_frames, spec, np.random.default_rng(spec.seed + 99991), truths[0].state)


def _eval_clip(args) -> list[dict[str, Any]]:
    spec, use_model = args[:2]
    opts = args[2] if len(args) > 2 else {}
    frames, truths, bg, roi = render_clip(spec)
    model = None
    if use_model:
        model = headtail.load_model(spec.assay, opts.get("model_path"))
    out = pipeline_on_frames(frames, bg, roi, spec.fps, spec.assay, model, clip_breaks(spec, len(frames), truths),
                             opts.get("ht_override"))
    gt = match_truth(out, truths)
    recs = run_records(out, gt, spec, model.motion_min_s if model is not None else 0.0,
                       model.motion_cues if model is not None else headtail.MOTION_CUES)
    good = gt["gt_id"] >= 0
    hf = np.where(np.nan_to_num(out["p_head"]) > headtail.DECIDED, out["head_first"], 0)  # p = 0.5: no call
    tk = gt["truth0"] != 0
    summary = {"spec": spec.__dict__, "bucket": spec.bucket, "n_gt_frames": len(frames) * spec.n_worms,
               "n_matched": int(good.sum()), "median_skel_err": float(np.nanmedian(gt["skel_err"])),
               "frames_with_truth": int((gt["truth0"] != 0).sum()),
               "frames_assigned_correct": int(((hf * gt["truth0"]) > 0).sum()),
               "frames_assigned_wrong": int(((hf * gt["truth0"]) < 0).sum()),
               "p_head": out["p_head"][tk & (hf != 0)].tolist(),
               "correct": ((hf * gt["truth0"])[tk & (hf != 0)] > 0).tolist()}
    return [{"runs": recs, "clip": summary}]


def collect(specs: list[ClipSpec], use_model: bool, workers: int = 6, opts: dict[str, Any] | None = None) -> tuple[list[dict], list[dict]]:
    runs, clips = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_eval_clip, [(s, use_model, opts or {}) for s in specs], chunksize=1):
            for r in res:
                runs.extend(r["runs"])
                clips.append(r["clip"])
    return runs, clips


def run_x(r: dict[str, Any], motion_min_s: float, motion_cues: tuple[str, ...] = headtail.MOTION_CUES) -> np.ndarray:
    """Model inputs of a saved segment record for a given motion window (same as headtail.features)."""
    x = np.array([r["scores"][c] for c in headtail.CUES]) * np.sqrt(r["dur_s"])
    if r["dur_s"] < motion_min_s:
        for c in motion_cues:
            x[headtail.CUES.index(c)] = 0.0
    return x


def fit_weights(runs: list[dict[str, Any]], assay: str, l2: float = 1.0, include_adversarial: bool = True,
                motion_min_s: float = 0.0, motion_cues: tuple[str, ...] = headtail.MOTION_CUES) -> np.ndarray:
    """Odd logistic model with NON-NEGATIVE weights (each cue is signed so that > 0 means 'point 0 is the head';
    a negative weight would mean the cue is used against its rationale, which only overfitting produces).
    Fit on (x, y) and (-x, 1-y), no intercept, L2 penalty l2/2 |w|^2, frame-weighted.
    include_adversarial=True (chosen on VALIDATION): TRAIN buckets where taper or swing is reversed by
    construction (1/3 of clips) teach the model that shape cues can fail, as they do on real worms; clean-only
    fitting let taper dominate and was confidently wrong (VALIDATION adversarial CRAWL accuracy 0.47, ECE 0.45)."""
    from scipy.optimize import minimize

    R = [r for r in runs if r["assay"] == assay and (include_adversarial or not r["adversarial"])]
    X = np.array([run_x(r, motion_min_s, motion_cues) for r in R])
    y = np.array([r["label"] for r in R], float)
    sw = np.array([r["frames_known"] for r in R], float)
    sw = sw / sw.mean()
    s = 2 * y - 1  # +1 / -1; the odd model's likelihood is symmetric, so augmentation is implicit

    def nll(w):
        z = s * (X @ w)
        loss = np.sum(sw * np.logaddexp(0, -z)) + 0.5 * l2 * w @ w
        g = -(X * (sw * s * (1 / (1 + np.exp(np.clip(z, -50, 50)))))[:, None]).sum(0) + l2 * w
        return loss, g

    res = minimize(nll, np.full(X.shape[1], 0.1), jac=True, method="L-BFGS-B", bounds=[(0, None)] * X.shape[1])
    return res.x


# Motion window per assay (headtail.features): chosen on VALIDATION with the reversal benchmark.
MOTION_MIN_S = {"CRAWL": 10.0, "SWIM": 10.0}
MOTION_CANDIDATES = (0.0, 5.0, 10.0, 20.0)


def headtail_fit(n_per_bucket: int = 4, from_saved: bool = False) -> dict[str, Any]:
    """TRAIN segments (real break structure + long-reversal buckets) -> weights for every candidate
    motion window (outputs/bench/headtail_model_m<window>.json, for selection on VALIDATION) and the deployed
    model with MOTION_MIN_S -> configs/headtail_model.json."""
    specs = headtail_specs("TRAIN", n_per_bucket, crawl_factor=2.5, breaks="real", long_reversal=True)
    out_dir = outputs_root() / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    if from_saved:  # refit from the saved TRAIN runs (same cue code; no re-rendering)
        runs = json.loads((out_dir / "headtail_train_runs.json").read_text())
    else:
        runs, clips = collect(specs, use_model=False)
        (out_dir / "headtail_train_runs.json").write_text(json.dumps(runs))

    def fit(mw: dict[str, float], mc: tuple[str, ...] = headtail.MOTION_CUES) -> dict[str, Any]:
        model = {}
        for assay in ("CRAWL", "SWIM"):
            w = fit_weights(runs, assay, motion_min_s=mw[assay], motion_cues=mc)
            model[assay] = {"weights": w.round(5).tolist(), "features": headtail.FEATURE_NAMES,
                            "shape_weight": SHAPE_WEIGHT[assay], "motion_min_s": mw[assay], "motion_cues": list(mc),
                            "n_train_runs": sum(r["assay"] == assay for r in runs),
                            "note": f"fitted on ALL synthetic TRAIN segments incl. adversarial and long-reversal buckets, "
                                    f"real break structure, seeds {PARTITION_SEED['TRAIN']}+ ({len(specs)} clips), "
                                    f"non-negative weights, L2=1, frame-weighted; motion cues {'/'.join(mc)} only for "
                                    f"segments >= {mw[assay]:g} s; strategy and window chosen on VALIDATION"}
        return model

    for m in MOTION_CANDIDATES:
        (out_dir / f"headtail_model_m{m:g}.json").write_text(json.dumps(fit({"CRAWL": m, "SWIM": m}), indent=1))
        # reference variant: swing treated as anatomical (as in the simulator; not deployable)
        (out_dir / f"headtail_model_m{m:g}_swinganat.json").write_text(json.dumps(fit({"CRAWL": m, "SWIM": m}, ("wave", "travel")), indent=1))
    model = fit(MOTION_MIN_S)
    (CONFIG_DIR / "headtail_model.json").write_text(json.dumps(model, indent=1))
    return model


SHAPE_WEIGHT = {"CRAWL": 2.0, "SWIM": 2.0}


def headtail_eval(partition: str = "TEST", n_per_bucket: int = 3) -> dict[str, Any]:
    """Every standard bucket twice: natural breaks and the real break structure (same seeds). Without a break model
    (python -m openwormlabs.bench break-model) only natural breaks."""
    specs = headtail_specs(partition, n_per_bucket)
    if break_model_path().exists():
        specs += headtail_specs(partition, n_per_bucket, breaks="real")
    else:
        print(f"no {break_model_path()}: natural breaks only (run `python -m openwormlabs.bench break-model` first)")
    runs, clips = collect(specs, use_model=True)
    out_dir = outputs_root() / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"headtail_{partition.lower()}_runs.json").write_text(json.dumps(runs))
    (out_dir / f"headtail_{partition.lower()}_clips.json").write_text(json.dumps(clips))
    return summarize_headtail(runs, clips)


def summarize_headtail(runs: list[dict], clips: list[dict]) -> dict[str, Any]:
    """Per bucket: frame-level accuracy of each single cue (sign of its score, applied to the run's frames)
    and of the full combination; ECE of the combination's frame confidence."""
    out: dict[str, Any] = {}
    buckets = sorted({r["bucket"] for r in runs})
    agg = [f"ALL-{a}{n}{br}" for br in ("", "|breaks-real") for a in ("CRAWL", "SWIM") for n in ("", "-nonadv")]

    def brk(bucket: str) -> str:
        """Aggregates take exactly the standard schedule with natural or real breaks; anything else (other break
        modes, long-reversal schedule) belongs to no ALL-* row."""
        if "|sched-" in bucket:
            return "other"
        if bucket.endswith("|breaks-real"):
            return "real"
        return "natural" if "|breaks-" not in bucket else "other"

    for b in buckets + agg:
        if b.startswith("ALL-"):
            head, _, br = b.partition("|breaks-")
            br = br or "natural"
            assay = head.split("-")[1]
            nonadv = head.endswith("nonadv")
            R = [r for r in runs if r["assay"] == assay and brk(r["bucket"]) == br and (not nonadv or not r["adversarial"])]
            Cc = [c for c in clips if c["spec"]["assay"] == assay and brk(c["bucket"]) == br and (not nonadv or
                  not (c["spec"]["taper"] == "conflicting" or c["spec"]["swing"] == "conflicting"))]
        else:
            R = [r for r in runs if r["bucket"] == b]
            Cc = [c for c in clips if c["bucket"] == b]
        if not R:
            continue
        res = {"n_runs": len(R), "n_frames": int(sum(r["frames_known"] for r in R))}
        for cue in list(headtail.CUES) + ["shape"]:
            corr = sum(r["frames_correct_if_label"] if np.sign(r["scores"].get(cue, 0)) == (1 if r["label"] else -1)
                       else r["frames_known"] - r["frames_correct_if_label"] for r in R if r["scores"].get(cue, 0) != 0)
            tot = sum(r["frames_known"] for r in R if r["scores"].get(cue, 0) != 0)
            res[f"acc_{cue}"] = round(corr / tot, 4) if tot else None
        fr_c = sum(c["frames_assigned_correct"] for c in Cc)
        fr_w = sum(c["frames_assigned_wrong"] for c in Cc)
        fr_t = sum(c["frames_with_truth"] for c in Cc)
        res["acc_combined_assigned"] = round(fr_c / max(fr_c + fr_w, 1), 4)
        res["coverage"] = round((fr_c + fr_w) / max(fr_t, 1), 4)
        res["acc_combined_all_frames"] = round(fr_c / max(fr_t, 1), 4)
        p = np.concatenate([np.array(c["p_head"], float) for c in Cc]) if Cc else np.zeros(0)
        y = np.concatenate([np.array(c["correct"], bool) for c in Cc]) if Cc else np.zeros(0, bool)
        ok = np.isfinite(p)
        res["ece"] = round(ece(p[ok], y[ok]), 4) if ok.any() else None
        res["median_skel_err_bl"] = round(float(np.nanmedian([c["median_skel_err"] for c in Cc])), 4) if Cc else None
        # segment-level accuracy of the combination with a Wilson 95% interval (frames within a segment are not
        # independent); segments with no evidence (posterior 0.5) make no call and are counted separately
        Rd = [r for r in R if abs(r["posterior"] - 0.5) > 1e-6]
        k = sum(1 for r in Rd if (r["posterior"] > 0.5) == bool(r["label"]))
        res["run_acc_combined"] = round(k / len(Rd), 4) if Rd else None
        res["run_acc_ci95"] = [round(x, 4) for x in wilson(k, len(Rd))]
        res["n_runs_no_evidence"] = len(R) - len(Rd)
        res["n_clips"] = len({r["seed"] for r in R})
        out[b] = res
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (float(c - h), float(c + h))


def ece(p: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of confidence p in [0.5, 1] vs correctness (10 equal-width bins on [0.5,1])."""
    if len(p) == 0:
        return float("nan")
    edges = np.linspace(0.5, 1.0, bins + 1)
    k = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = k == b
        if m.any():
            tot += m.sum() * abs(correct[m].mean() - p[m].mean())
    return float(tot / len(p))


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else ""
    if cmd == "headtail-fit":
        print(json.dumps(headtail_fit(from_saved="--from-saved" in argv), indent=1))
    elif cmd == "headtail-eval":
        part = argv[1] if len(argv) > 1 else "TEST"
        res = headtail_eval(part)
        (outputs_root() / "bench" / f"headtail_{part.lower()}_summary.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    elif cmd == "break-model":
        print(json.dumps(break_model_from_real(), indent=1))
    elif cmd == "tracking-eval":
        from openwormlabs.bench_tracking import tracking_eval
        print(json.dumps(tracking_eval(argv[1] if len(argv) > 1 else "TEST"), indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
