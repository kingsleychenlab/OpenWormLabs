"""Stage 5: head/tail assignment.

1. Alignment. Within a track, each good skeleton is put in the order (or reversed order) that is closer to the
   previous good skeleton. A RUN is a maximal stretch of good frames where every step is unambiguous
   (gap <= max_gap_frames and relative margin |d_flip - d_same| / L >= min_margin).
2. Segments (endpoint continuity). Consecutive runs whose break is short (gap <= carry_gap_frames) and
   clear (alignment margin across the break >= carry_margin) are joined into one SEGMENT: the skeleton order is
   carried across the flagged frames, so the whole segment shares one orientation. Real data: 28% of worm-track
   frames are flagged (mostly 1-3 frame gaps), runs last a median 0.3-0.4 s, and anatomical taper keeps its sign
   across such breaks in 96-100% of cases, while wave/travel flip when the worm reverses.
3. Cues per segment (each a signed score; > 0 means "point 0 is the head"):
   a. head swing  - the head end sweeps more: log ratio of the RMS angular speed of the bend between body
                    segments 2-7 and 8-15 vs the mirrored tail-side bend (tips excluded).
   b. wave        - MOTION cue: curvature waves travel head -> tail during forward locomotion: sign of the lagged
                    cross-correlation of curvature between neighbouring body positions.
   c. travel      - MOTION cue: worms move toward the head most of the time (forward bias): mean projection of
                    centroid velocity on the body axis toward point 0, normalised by mean speed.
   d. taper       - ANATOMY: head is blunt, tail tapers: log ratio of equivalent width near each end.
   e. shape       - per-track consistency: correlation of the segment's mean width profile with the track
                    template built from the OTHER segments (oriented by their current posterior), minus the same
                    for the reversed profile. Links segments across breaks.
   Motion cues say where the worm is going, not where its head is: during a reversal they point at the tail. They
   are therefore used only over LONG windows (segments >= motion_min_s), where forward bias makes the net direction
   informative; a short segment (e.g. a reversal isolated by flagged frames) is decided by anatomy (taper, shape)
   and by its links to neighbouring segments, never by its own direction of motion. Head swing is treated as
   motion-coupled too (pipeline.yaml headtail.motion_cues): on real worms it keeps its sign across reversals far less
   often than taper does, and it is inverted for thin crawlers; synthetic swing is purely anatomical.
4. Combination. Per segment: log-odds = sum_m w_m * x_m (no intercept, so reversing a segment negates its evidence),
   NON-NEGATIVE weights (each cue's sign is fixed by its biological rationale) fitted by logistic
   regression on synthetic TRAIN segments per assay (bench.py). Across segments of a track: two-state chain
   (orientation of each segment), forward-backward with P(same orientation as previous segment) from the alignment
   margin across the break. Output: per frame P(point 0 is head), head index and confidence. Frames with no
   segment (flagged) get no head assignment. A segment with NO evidence (posterior exactly 0.5, e.g. a short
   swimming segment with no continuity link) keeps the carried skeleton order with p_head = 0.5: that is not a head
   call (every metric and direction-dependent feature requires p_head > 0.5, features >= 0.8), but orientation-free
   features need a consistent order inside the segment.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from typing import Any

import h5py
import numpy as np

from openwormlabs import meta
from openwormlabs.config import CONFIG_DIR, load_config

CUES = ("swing", "wave", "travel", "taper")
DECIDED = 0.5 + 1e-6  # p_head above this is a head call; p_head = 0.5 means no evidence (module doc)


# ------------------------------------------------------------------------------------------ geometry


def seg_angles(sk: np.ndarray) -> np.ndarray:
    """(T, 49, 2) -> (T, 48) tangent angles, unwrapped along the body."""
    d = np.diff(sk, axis=-2)
    return np.unwrap(np.arctan2(d[..., 1], d[..., 0]), axis=-1)


def curvature(sk: np.ndarray) -> np.ndarray:
    """(T, 49, 2) -> (T, 47) turning angle between consecutive segments (rad per segment)."""
    a = seg_angles(sk)
    return np.diff(a, axis=-1)


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------------------------------------ runs


@dataclass
class Run:
    idx: np.ndarray  # positions (into the track arrays) of the frames in this run
    break_margin: float  # alignment margin to the previous run's last frame (nan if none / too far)
    scores: dict[str, float] = field(default_factory=dict)
    n_pairs: int = 0
    logodds: float = 0.0
    posterior: float = 0.5  # P(point 0 is head) for this run's (aligned) orientation


def align(frames: np.ndarray, skel: np.ndarray, good: np.ndarray, p: dict[str, Any]) -> tuple[np.ndarray, list[Run]]:
    """Flip skeletons in place to a consistent order; return flip flags (+1 kept, -1 reversed) and runs.
    frames: (T,) frame indices; skel: (T,49,2) (modified in place); good: (T,) bool."""
    T = len(frames)
    flip = np.zeros(T, np.int8)
    runs: list[Run] = []
    cur: list[int] = []
    last = -1
    brk = np.nan
    for k in range(T):
        if not good[k]:
            continue
        if last < 0:
            flip[k] = 1
            cur = [k]
            last = k
            continue
        L = float(np.linalg.norm(np.diff(skel[last], axis=0), axis=1).sum()) or 1.0
        d_same = float(np.linalg.norm(skel[k] - skel[last], axis=1).mean())
        d_flip = float(np.linalg.norm(skel[k][::-1] - skel[last], axis=1).mean())
        if d_flip < d_same:
            skel[k] = skel[k][::-1]
            flip[k] = -1
        else:
            flip[k] = 1
        margin = abs(d_flip - d_same) / L
        gap = frames[k] - frames[last]
        if gap > p["max_gap_frames"] or margin < p["min_margin"]:
            runs.append(Run(np.array(cur), brk))
            cur = []
            brk = margin if gap <= p["max_link_gap_frames"] else np.nan
        cur.append(k)
        last = k
    if cur:
        runs.append(Run(np.array(cur), brk))
    return flip, runs


def segments(frames: np.ndarray, runs: list[Run], p: dict[str, Any]) -> list[Run]:
    """Join consecutive runs whose break is short and clear (endpoint continuity; see module doc, step 2).
    align() already carries the skeleton order across every break, so joining only changes which frames share
    one orientation decision. carry_gap_frames <= max_gap_frames disables joining (v1 behaviour)."""
    out: list[Run] = []
    for r in runs:
        if out:
            gap = int(frames[r.idx[0]] - frames[out[-1].idx[-1]])
            m = r.break_margin
            if gap <= p["carry_gap_frames"] and np.isfinite(m) and m >= p["carry_margin"]:
                out[-1] = Run(np.r_[out[-1].idx, r.idx], out[-1].break_margin)
                continue
        out.append(Run(r.idx.copy(), r.break_margin))
    return out


# ------------------------------------------------------------------------------------------ cues


def cue_scores(run: Run, frames: np.ndarray, t: np.ndarray, skel: np.ndarray, width: np.ndarray,
               centroid: np.ndarray) -> dict[str, float]:
    """Signed scores (> 0: point 0 is head) for one run. Skeletons are already aligned."""
    ii = run.idx
    sk = skel[ii]
    out = {c: 0.0 for c in CUES}
    # consecutive pairs (frame gap 1) for time derivatives
    fr = frames[ii]
    pair = np.flatnonzero(np.diff(fr) == 1)
    run.n_pairs = len(pair)
    ang = seg_angles(sk)  # (n, 48)
    # a. swing: bend between segments 2-7 and 8-15 (and mirrored at the other end). The extreme tips (0-1,
    #    46-47) are left out: their angle reflects how far the skeleton reaches into a pointed/blunt end.
    bA = _wrap(ang[:, 2:8].mean(1) - ang[:, 8:16].mean(1))
    bB = _wrap(ang[:, 40:46].mean(1) - ang[:, 32:40].mean(1))
    if len(pair) >= 3:
        dt = np.diff(t[ii])[pair]
        vA = np.sqrt(np.mean((_wrap(np.diff(bA)[pair]) / dt) ** 2))
        vB = np.sqrt(np.mean((_wrap(np.diff(bB)[pair]) / dt) ** 2))
        out["swing"] = float(np.log((vA + 1e-6) / (vB + 1e-6)))
        # b. wave direction: kappa(s,t) kappa(s+d,t+1) - kappa(s,t+1) kappa(s+d,t), midbody segments
        kap = np.diff(ang, axis=1)[:, 4:43]  # (n, 39)
        kap = kap - kap.mean(1, keepdims=True)
        dsh = 3
        a0, a1 = kap[pair], kap[pair + 1]
        num = np.sum(a0[:, :-dsh] * a1[:, dsh:] - a1[:, :-dsh] * a0[:, dsh:])
        den = np.sum(a0 ** 2) + 1e-12
        out["wave"] = float(num / den)
        # c. travel: centroid velocity projected on the axis toward point 0
        c = centroid[ii]
        v = (c[pair + 1] - c[pair]) / dt[:, None]
        axis = sk[pair, :9].mean(1) - sk[pair, 40:].mean(1)  # end-to-end (odd under reversal)
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
        sp = np.linalg.norm(v, axis=1)
        out["travel"] = float(np.sum(v * axis) / (np.sum(sp) + 1e-9))
    w = width[ii]
    wa, wb = np.nanmean(w[:, 2:7], axis=1), np.nanmean(w[:, 42:47], axis=1)
    okw = (wa > 0) & (wb > 0)
    if okw.any():
        out["taper"] = float(np.median(np.log(wa[okw] / wb[okw])))
    return out


MOTION_CUES = tuple(load_config("pipeline")["headtail"]["motion_cues"])  # default for fitting


def features(run: Run, fps: float, motion_min_s: float = 0.0, motion_cues: tuple[str, ...] = MOTION_CUES) -> np.ndarray:
    """Model inputs: each cue score x sqrt(segment duration in s) (evidence from a time-averaged score grows
    with the number of independent samples; sqrt is the conservative choice). Motion(-coupled) cues are zeroed
    for segments shorter than motion_min_s (module doc, step 3)."""
    dur = len(run.idx) / fps
    x = np.array([run.scores[c] for c in CUES]) * np.sqrt(dur)
    if dur < motion_min_s:
        for c in motion_cues:
            x[CUES.index(c)] = 0.0
    return x


FEATURE_NAMES = [c + "*sqrt(s)" for c in CUES]


# ------------------------------------------------------------------------------------------ combination


def chain_posterior(logodds: np.ndarray, p_same: np.ndarray) -> np.ndarray:
    """Forward-backward over runs. State 1 = run's point 0 is head. p_same[r] = P(state_r == state_{r-1})
    (p_same[0] ignored). Returns P(state_r = 1)."""
    R = len(logodds)
    if R == 0:
        return np.zeros(0)
    e1 = 1 / (1 + np.exp(-np.clip(logodds, -50, 50)))
    E = np.c_[1 - e1, e1]
    fwd = np.zeros((R, 2))
    fwd[0] = E[0] * 0.5
    fwd[0] /= fwd[0].sum()
    for r in range(1, R):
        ps = p_same[r]
        M = np.array([[ps, 1 - ps], [1 - ps, ps]])
        fwd[r] = (fwd[r - 1] @ M) * E[r]
        fwd[r] /= fwd[r].sum()
    bwd = np.ones((R, 2))
    for r in range(R - 2, -1, -1):
        ps = p_same[r + 1]
        M = np.array([[ps, 1 - ps], [1 - ps, ps]])
        bwd[r] = M @ (E[r + 1] * bwd[r + 1])
        bwd[r] /= bwd[r].sum()
    post = fwd * bwd
    return post[:, 1] / post.sum(1)


def p_same_from_margin(m: float, p: dict[str, Any]) -> float:
    if not np.isfinite(m):
        return 0.5
    return float(0.5 + (p["link_p_max"] - 0.5) * np.tanh(m / p["link_margin_scale"]))


def shape_scores(runs: list[Run], width: np.ndarray, post: np.ndarray) -> np.ndarray:
    """Leave-one-out template correlation (e. shape consistency)."""
    profs = []
    for r in runs:
        w = np.nanmedian(width[r.idx], axis=0)
        w = (w - np.nanmean(w)) / (np.nanstd(w) + 1e-9)
        profs.append(np.nan_to_num(w))
    profs = np.array(profs)
    out = np.zeros(len(runs))
    if len(runs) < 2:
        return out
    oriented = np.array([pr if po >= 0.5 else pr[::-1] for pr, po in zip(profs, post)])
    wts = np.abs(post - 0.5) * 2 * np.array([len(r.idx) for r in runs])
    for k in range(len(runs)):
        ww = wts.copy()
        ww[k] = 0
        if ww.sum() <= 0:
            continue
        tpl = (oriented * ww[:, None]).sum(0) / ww.sum()
        out[k] = float(np.dot(profs[k], tpl) - np.dot(profs[k][::-1], tpl)) / len(tpl)
    return out


@dataclass
class Model:
    assay: str
    weights: np.ndarray  # over FEATURE_NAMES
    shape_weight: float
    note: str = ""

    motion_min_s: float = 0.0
    motion_cues: tuple[str, ...] = ("wave", "travel")

    def logodds(self, run: Run, fps: float) -> float:
        return float(features(run, fps, self.motion_min_s, self.motion_cues) @ self.weights)


def model_fingerprint(model: Model) -> str:
    """Hash of the deployed weights, stored with each head/tail output so outputs made with other weights are noticed."""
    import hashlib

    d = {"w": [round(float(x), 6) for x in model.weights], "s": round(model.shape_weight, 6)}
    if model.motion_min_s:
        d["m"] = round(model.motion_min_s, 6)
        d["mc"] = list(model.motion_cues)
    payload = json.dumps(d)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def load_model(assay: str, path=None) -> Model:
    path = path or CONFIG_DIR / "headtail_model.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m openwormlabs.bench headtail-fit` first")
    d = json.loads(path.read_text())[assay]
    w = np.array(d["weights"], float)
    note = d.get("note", "")
    if assay == "SWIM" and load_config("pipeline")["headtail"]["disable_taper_swim"]:
        w[FEATURE_NAMES.index("taper*sqrt(s)")] = 0.0
        note += "; taper disabled for SWIM (pipeline.yaml headtail.disable_taper_swim)"
    return Model(assay, w, float(d["shape_weight"]), note, float(d.get("motion_min_s", 0.0)),
                 tuple(d.get("motion_cues", ("wave", "travel"))))


def orient_track(frames: np.ndarray, t: np.ndarray, skel: np.ndarray, width: np.ndarray, good: np.ndarray,
                 fps: float, model: Model | None, p: dict[str, Any]) -> dict[str, Any]:
    """Head/tail for one track. skel is (T,49,2) in original detection order (not modified).
    Returns per-frame head_is_first (+1/-1/0), p_head (confidence in that choice), run id, and run table."""
    sk = skel.copy()
    flip, runs = align(frames, sk, good, p)
    runs = segments(frames, runs, p)
    centroid = sk.mean(1)
    wal = width_aligned(width, flip)
    for r in runs:
        r.scores = cue_scores(r, frames, t, sk, wal, centroid)
    post = np.full(len(runs), 0.5)
    if model is not None and runs:
        base = np.array([model.logodds(r, fps) for r in runs])
        p_same = np.array([p_same_from_margin(r.break_margin, p) for r in runs])
        post = chain_posterior(base, p_same)
        for _ in range(2):  # shape consistency refinement
            sh = shape_scores(runs, wal, post)
            for r, s in zip(runs, sh):
                r.scores["shape"] = float(s)
            post = chain_posterior(base + model.shape_weight * sh * np.sqrt([len(r.idx) / fps for r in runs]), p_same)
        for r, b, po in zip(runs, base, post):
            r.logodds, r.posterior = float(b), float(po)
    T = len(frames)
    head_first = np.zeros(T, np.int8)
    p_head = np.full(T, np.nan, np.float32)
    run_id = -np.ones(T, np.int32)
    for k, r in enumerate(runs):
        po = r.posterior
        sign = 1 if po >= 0.5 else -1
        head_first[r.idx] = flip[r.idx] * sign  # in the ORIGINAL skeleton order
        p_head[r.idx] = max(po, 1 - po)
        run_id[r.idx] = k
    return {"head_is_first": head_first, "p_head": p_head, "run_id": run_id, "runs": runs, "flip": flip}


def width_aligned(width: np.ndarray, flip: np.ndarray) -> np.ndarray:
    w = width.copy()
    w[flip == -1] = w[flip == -1][:, ::-1]
    return w


# ------------------------------------------------------------------------------------------ stage


def run(video_id: str) -> dict[str, Any]:
    from openwormlabs.detect import load_detections
    from openwormlabs.skeleton import load_skeletons
    from openwormlabs.track import load_tracks

    m = meta.get(video_id)
    p = load_config("pipeline")["headtail"]
    d = meta.stage_dir(video_id)
    D = load_detections(d / "detections.h5")
    T = load_tracks(d / "tracks.h5")
    S = load_skeletons(d / "skeletons.h5")
    C = dict(np.load(d / "classes.npz"))
    det, det_track = D["det"], T["det_track"]
    fps = float(m.nominal_fps)
    model = load_model(m.assay)
    n = len(det)
    head_first = np.zeros(n, np.int8)
    p_head = np.full(n, np.nan, np.float32)
    run_ids = -np.ones(n, np.int32)
    rows = []
    order = np.argsort(det_track, kind="stable")
    bounds = np.searchsorted(det_track[order], np.arange(len(C["track_class"]) + 1))
    for tid, cls in enumerate(C["track_class"]):
        if cls not in (b"worm", b"immobile"):
            continue
        idx = order[bounds[tid]: bounds[tid + 1]]
        idx = idx[np.argsort(det["frame"][idx])]
        good = (S["flags"][idx] == 0) & np.isfinite(S["skel"][idx, 0, 0])
        if good.sum() < 2:
            continue
        res = orient_track(det["frame"][idx], det["t"][idx], S["skel"][idx].astype(np.float64),
                           S["width"][idx].astype(np.float64), good, fps, model, p)
        head_first[idx], p_head[idx] = res["head_is_first"], res["p_head"]
        base = len(rows)
        run_ids[idx] = np.where(res["run_id"] >= 0, res["run_id"] + base, -1)
        for k, r in enumerate(res["runs"]):
            rows.append((base + k, tid, int(det["frame"][idx][r.idx[0]]), int(det["frame"][idx][r.idx[-1]]), len(r.idx),
                         r.scores.get("swing", 0), r.scores.get("wave", 0), r.scores.get("travel", 0),
                         r.scores.get("taper", 0), r.scores.get("shape", 0), r.logodds, r.posterior,
                         r.break_margin if np.isfinite(r.break_margin) else -1))
    dt = np.dtype([("run", "i4"), ("track", "i4"), ("first", "i4"), ("last", "i4"), ("n", "i4"), ("swing", "f4"),
                   ("wave", "f4"), ("travel", "f4"), ("taper", "f4"), ("shape", "f4"), ("logodds", "f4"),
                   ("posterior", "f4"), ("break_margin", "f4")])
    with h5py.File(d / "headtail.h5", "w") as f:
        f.create_dataset("head_is_first", data=head_first, compression="gzip")
        f.create_dataset("p_head", data=p_head, compression="gzip")
        f.create_dataset("run_id", data=run_ids, compression="gzip")
        f.create_dataset("runs", data=np.array(rows, dtype=dt))
        f.attrs["params"] = json.dumps(p)
        f.attrs["model"] = json.dumps({"assay": model.assay, "weights": model.weights.tolist(),
                                       "shape_weight": model.shape_weight, "features": FEATURE_NAMES,
                                       "motion_min_s": model.motion_min_s, "motion_cues": list(model.motion_cues)})
        f.attrs["model_fingerprint"] = model_fingerprint(model)
    runs_arr = np.array(rows, dtype=dt)
    assigned = (head_first != 0) & (np.nan_to_num(p_head) > DECIDED)
    info = {"video_id": video_id, "n_runs": len(rows), "frames_assigned": int(assigned.sum()),
            "frames_no_evidence": int(((head_first != 0) & ~assigned).sum()),
            "median_p_head": float(np.nanmedian(p_head[assigned])) if assigned.any() else None,
            "frac_frames_p_ge_0.9": float(np.mean(p_head[assigned] >= 0.9)) if assigned.any() else None,
            "cue_agreement": cue_agreement(runs_arr)}
    (d / "headtail.json").write_text(json.dumps(info, indent=1))
    return info


def cue_agreement(runs: np.ndarray, min_n: int = 10) -> dict[str, Any]:
    """Pairwise sign agreement between cues on runs with >= min_n frames (unvalidated real-data check)."""
    r = runs[runs["n"] >= min_n] if len(runs) else runs
    out: dict[str, Any] = {"n_runs": int(len(r))}
    names = list(CUES) + ["shape"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ok = (r[a] != 0) & (r[b] != 0)
            if ok.sum():
                out[f"{a}~{b}"] = round(float(np.mean(np.sign(r[a][ok]) == np.sign(r[b][ok]))), 3)
        ok = (r[a] != 0) & (np.abs(r["posterior"] - 0.5) > 1e-6)  # undecided segments make no call
        if ok.sum():
            out[f"{a}~final"] = round(float(np.mean(np.sign(r[a][ok]) == np.sign(r["posterior"][ok] - 0.5))), 3)
    return out


def load_headtail(path) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as f:
        return {k: f[k][:] for k in ("head_is_first", "p_head", "run_id", "runs")}


def main(argv: list[str]) -> None:
    from openwormlabs.parallel import run_many
    run_many(run, argv, "headtail")


if __name__ == "__main__":
    main(sys.argv[1:])
