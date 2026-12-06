"""Synthetic head/tail-vs-reversal benchmark.

Question: do the motion cues (body-wave direction, travel direction) absorb reversals as head flips, so that
backward time is lost? Clips use synth.long_reversal_schedule (forward and 4-12 s reverse bouts alternate when
crawling, 2-6 s when swimming), WEAK taper (true log width ratio +0.15) and three break structures applied to the
SAME rendered clip and skeletons:
  natural      pipeline flags only (synthetic skeletons are rarely flagged: long runs)
  real         plus breaks resampled from the good-run / gap length histograms of your own tracked videos
               (outputs/bench/break_model.json; skipped until `python -m openwormlabs.bench break-model` has run)
  transitions  plus 2 flagged frames at every true state change (each bout isolated: worst case)
Every head/tail variant runs on identical skeletons, so differences are due to the method only.

Metrics per variant (frames of matched, non-merged tracks):
  acc_all / coverage_all  head/tail accuracy on assigned frames (any true state) / share of frames assigned
  acc_fwd / acc_rev       head/tail accuracy on assigned frames whose true state is forward / reverse
  oriented_acc_rev        same for frames used by the features (p_head >= features.min_head_conf)
  rev_recall              P(Yemini state backward | true reverse), among frames with a forward/backward state
  fwd_recall              P(Yemini state forward  | true forward), same frames
  backward_share          pipeline backward / (forward + backward) frames vs the true reverse share on those frames
  coverage_motion         frames with a forward/backward state / frames truly forward or reverse

CLI: python -m openwormlabs.bench_reversal [VALIDATION|TEST] [--standard N] [variant ...]
     --standard N: the standard head/tail buckets (N clips each) instead of the long-reversal clips
     variant = name=model_path[:carry] where carry is 'v1' (no continuity segments) or 'cfg' (pipeline.yaml)
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from openwormlabs import bench, features, headtail
from openwormlabs.config import load_config
from openwormlabs.meta import outputs_root

SEED_OFFSET = 800  # reversal clips use partition seed + 800.. (no overlap with headtail_specs / tracking scenes)
BREAK_MODES = ("natural", "real", "transitions")
V1_OVERRIDE = {"carry_gap_frames": 0}  # disables continuity segments (v1 behaviour)


def reversal_specs(partition: str, n_per_bucket: int) -> list[bench.ClipSpec]:
    base = bench.PARTITION_SEED[partition] + SEED_OFFSET
    grid = [("CRAWL", 7.5, L, 90.0) for L in (50, 70, 95)] + [("SWIM", f, L, 30.0) for f in (14.0, 30.0) for L in (50, 70)]
    specs, k = [], 0
    for assay, fps, L, dur in grid:
        for _ in range(n_per_bucket):
            specs.append(bench.ClipSpec(seed=base + k, assay=assay, fps=fps, length_px=L, duration_s=dur, taper="weak",
                                        swing="normal", schedule="long_reversal"))
            k += 1
    assert k <= 1000 - SEED_OFFSET, f"reversal_specs: {k} clips overflow into the next partition's seeds"
    return specs


def parse_variant(v: str) -> tuple[str, str | None, dict[str, Any]]:
    name, rest = v.split("=", 1)
    path, _, carry = rest.partition(":")
    return name, (path or None), (V1_OVERRIDE if carry == "v1" else {})


def _metrics(out: dict[str, Any], gt: dict[str, np.ndarray], truths, fps: float, PF: dict[str, Any]) -> dict[str, Any]:
    det = out["det"]
    states = np.array([truths[g].state[f] if g >= 0 else "" for g, f in zip(gt["gt_id"], det["frame"])])
    hf, ph, t0 = out["head_first"], out["p_head"], gt["truth0"]
    good_tr = {t.id for t in out["tracks"] if not t.merged and len(t.frames) >= int(2 * fps)}
    in_tr = np.array([tid in good_tr for tid in out["det_track"]])
    res: dict[str, Any] = {}
    for lab, st in (("fwd", "forward"), ("rev", "reverse"), ("all", None)):
        sel = in_tr & (t0 != 0) & ((states == st) if st else True)
        asg = sel & (hf != 0) & (np.nan_to_num(ph) > headtail.DECIDED)  # p = 0.5: no head call
        res[f"n_{lab}"] = int(sel.sum())
        res[f"assigned_{lab}"] = int(asg.sum())
        res[f"correct_{lab}"] = int(((hf * t0) > 0)[asg].sum())
        ori = asg & (np.nan_to_num(ph) >= PF["min_head_conf"])
        res[f"oriented_{lab}"] = int(ori.sum())
        res[f"oriented_correct_{lab}"] = int(((hf * t0) > 0)[ori].sum())
    # Yemini states through the real feature code, per kept track
    conf = np.zeros((2, 2), int)  # rows: true forward / reverse; cols: pipeline forward / backward
    n_true_motion = 0
    for tr in out["tracks"]:
        if tr.id not in good_tr:
            continue
        idx = np.array(tr.dets)
        idx = idx[np.argsort(det["frame"][idx])]
        g = gt["gt_id"][idx]
        if not (g >= 0).any():
            continue
        L = float(np.nanmedian(out["length"][idx]))
        if not np.isfinite(L):
            continue
        ts = features.track_timeseries(det["frame"][idx], det["t"][idx], out["skel"][idx], out["flags"][idx],
                                       out["head_first"][idx], out["p_head"][idx], L, fps, PF)
        w = truths[int(np.bincount(g[g >= 0]).argmax())]
        st_true = w.state[ts["frame"]]
        n_true_motion += int(np.isin(st_true, ("forward", "reverse")).sum())
        for i, s_t in enumerate(("forward", "reverse")):
            for j, code in enumerate((features.STATE_CODES["forward"], features.STATE_CODES["backward"])):
                conf[i, j] += int(np.sum((st_true == s_t) & (ts["state"] == code)))
    res["conf"] = conf.tolist()
    res["n_true_motion"] = n_true_motion
    return res


def _clip(args) -> dict[str, Any]:
    spec, variants = args
    PF = load_config("pipeline")["features"]
    PH = load_config("pipeline")["headtail"]
    frames, truths, bg, roi = bench.render_clip(spec)
    base = bench.pipeline_on_frames(frames, bg, roi, spec.fps, spec.assay, None)
    gt = bench.match_truth(base, truths)
    flags0 = base["flags"].copy()
    out_all: dict[str, Any] = {"spec": spec.__dict__, "results": {}}
    for mode in [b for b in BREAK_MODES if b != "real" or bench.break_model_path().exists()]:
        s2 = bench.ClipSpec(**{**spec.__dict__, "breaks": mode})
        inj = bench.clip_breaks(s2, len(frames), truths)
        flags = flags0.copy()
        if inj is not None:
            flags[inj[base["det"]["frame"]]] |= bench.INJECTED
        pre = {**base, "flags": flags}
        for name, path, override in variants:
            model = headtail.load_model(spec.assay, Path(path) if path else None)
            out = bench.apply_headtail(pre, spec.fps, model, {**PH, **override})
            out_all["results"][f"{mode}|{name}"] = _metrics(out, gt, truths, spec.fps, PF)
    return out_all


def summarize(clips: list[dict[str, Any]]) -> dict[str, Any]:
    keys = sorted({k for c in clips for k in c["results"]})
    summ: dict[str, Any] = {}
    for assay in ("CRAWL", "SWIM"):
        C = [c for c in clips if c["spec"]["assay"] == assay]
        for k in keys:
            R = [c["results"][k] for c in C if k in c["results"]]
            if not R:
                continue
            tot = {f: sum(r[f] for r in R) for f in R[0] if f != "conf"}
            conf = np.sum([r["conf"] for r in R], axis=0)
            known = conf.sum()
            def q(a, b):
                return None if b == 0 else a / b
            row = {"n_clips": len(R),
                   "acc_all": q(tot["correct_all"], tot["assigned_all"]),
                   "coverage_all": q(tot["assigned_all"], tot["n_all"]),
                   "oriented_acc_all": q(tot["oriented_correct_all"], tot["oriented_all"]),
                   "oriented_frac_all": q(tot["oriented_all"], tot["n_all"]),
                   "acc_fwd": q(tot["correct_fwd"], tot["assigned_fwd"]),
                   "acc_rev": q(tot["correct_rev"], tot["assigned_rev"]),
                   "coverage_rev": q(tot["assigned_rev"], tot["n_rev"]),
                   "oriented_acc_fwd": q(tot["oriented_correct_fwd"], tot["oriented_fwd"]),
                   "oriented_acc_rev": q(tot["oriented_correct_rev"], tot["oriented_rev"]),
                   "oriented_frac_rev": q(tot["oriented_rev"], tot["n_rev"]),
                   "rev_recall": q(conf[1, 1], conf[1].sum()),
                   "fwd_recall": q(conf[0, 0], conf[0].sum()),
                   "backward_share_pipeline": q(conf[:, 1].sum(), known),
                   "backward_share_true": q(conf[1].sum(), known),
                   "coverage_motion": q(known, tot["n_true_motion"]),
                   # clips are the independent unit: how many clips get most reverse frames wrong
                   "clips_rev_acc_below_0.5": int(sum(r["correct_rev"] < 0.5 * r["assigned_rev"] for r in R if r["assigned_rev"]))}
            summ[f"{assay}|{k}"] = {a: (None if b is None else round(float(b), 4) if isinstance(b, (float, np.floating))
                                        else int(b)) for a, b in row.items()}
    return summ


def reversal_eval(partition: str, variants: list[tuple[str, str | None, dict]], n_per_bucket: int = 3,
                  workers: int = 5, standard: int = 0) -> dict[str, Any]:
    """standard > 0: evaluate the standard head/tail buckets (bench.headtail_specs, default schedule, all taper /
    swing combinations) instead of the long-reversal clips, with `standard` clips per bucket."""
    specs = bench.headtail_specs(partition, standard) if standard else reversal_specs(partition, n_per_bucket)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        clips = list(ex.map(_clip, [(s, variants) for s in specs], chunksize=1))
    d = outputs_root() / "bench"
    d.mkdir(parents=True, exist_ok=True)
    tag = ("standard_" if standard else "") + "_".join(v[0] for v in variants)
    (d / f"reversal_{partition.lower()}_{tag}_clips.json").write_text(json.dumps(clips))
    summ = summarize(clips)
    summ["_variants"] = [[n, p, o] for n, p, o in variants]
    (d / f"reversal_{partition.lower()}_{tag}_summary.json").write_text(json.dumps(summ, indent=1))
    return summ


def main(argv: list[str]) -> None:
    part = argv[0] if argv else "VALIDATION"
    std = 0
    if "--standard" in argv:
        i = argv.index("--standard")
        std = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    vs = [parse_variant(v) for v in argv[1:]] or [("deployed", None, {})]
    res = reversal_eval(part, vs, standard=std)
    for k, v in res.items():
        if not k.startswith("_"):
            print(k, json.dumps(v))


if __name__ == "__main__":
    main(sys.argv[1:])
