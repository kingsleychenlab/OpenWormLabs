"""Stage 4: 49-point skeletons, width profiles and per-frame flags.

Per detection mask: morphological skeleton (scikit-image) -> longest geodesic path (double-sweep Dijkstra,
Kulpa-weighted steps not needed here: the path is resampled by Euclidean arc length) -> both ends extended
along their end tangents to the mask boundary (a skeleton stops ~half a width short of each tip) -> Gaussian
smoothing of the path (odd reflection at the ends keeps end positions) -> 49 points equally spaced in arc
length. Width at each point = integral of positive contrast along the normal / midbody peak contrast
("equivalent width"; insensitive to blur for the integral, biased up for thin worms as the peak drops), only
within the dilated mask so neighbours do not leak in.

Coordinates are (x, y) in full-frame pixel-index units (pixel centres at integers).
Flags (bit field): HOLES (mask encloses a hole: coil/self-contact), BRANCHED (a side branch longer than
15% of the length: crossing/overlap/irregular shape), SHORT (length < 75% of the track median: coil, omega
or foreshortening), EDGE (touches the ROI boundary), MERGED (blob of >= 2 worms), FAIL (no usable path).
A frame is GOOD when no flag is set; flagged frames keep their (possibly wrong) skeleton for QC but are not
used for features or head/tail evidence.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import h5py
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from openwormlabs import meta
from openwormlabs.config import load_config
from openwormlabs.detect import det_crop, det_mask, load_detections
from openwormlabs.track import load_tracks

N = 49
HOLES, BRANCHED, SHORT, EDGE, MERGED, FAIL = 1, 2, 4, 8, 16, 32
FLAG_NAMES = {HOLES: "holes", BRANCHED: "branched", SHORT: "short", EDGE: "edge", MERGED: "merged", FAIL: "fail"}


def longest_path(sk: np.ndarray) -> tuple[np.ndarray, int]:
    """Ordered (row, col) pixels of the longest geodesic path through a skeleton, and the number of
    skeleton pixels in side branches longer than the end region."""
    ys, xs = np.nonzero(sk)
    n = len(ys)
    if n < 2:
        return np.c_[ys, xs], 0
    idx = -np.ones(sk.shape, np.int64)
    idx[ys, xs] = np.arange(n)
    rows, cols, wts = [], [], []
    for dy, dx, w in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, np.sqrt(2)), (1, -1, np.sqrt(2))):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 < sk.shape[0]) & (x2 >= 0) & (x2 < sk.shape[1])
        j = idx[y2[ok], x2[ok]]
        hit = j >= 0
        rows.append(np.flatnonzero(ok)[hit]); cols.append(j[hit]); wts.append(np.full(int(hit.sum()), w))
    g = csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    d0 = dijkstra(g, directed=False, indices=0)
    a = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
    da, pred = dijkstra(g, directed=False, indices=a, return_predecessors=True)
    b = int(np.argmax(np.where(np.isfinite(da), da, -1)))
    path = [b]
    while path[-1] != a:
        path.append(int(pred[path[-1]]))
    on = np.zeros(n, bool)
    on[path] = True
    # side-branch size: skeleton pixels connected to the component but off the main path
    n_off = int((~on & np.isfinite(da)).sum())
    return np.c_[ys[path], xs[path]], n_off


def _resample(pts: np.ndarray, n: int | None = None, step: float | None = None) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] <= 0:
        return np.repeat(pts[:1], n or 2, axis=0)
    t = np.linspace(0, s[-1], n) if n else np.arange(0, s[-1] + 1e-9, step)
    if n is None and t[-1] < s[-1]:
        t = np.append(t, s[-1])
    return np.c_[np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])]


def _smooth_open(pts: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing of an open curve with odd (point) reflection at both ends."""
    if len(pts) < 5 or sigma <= 0:
        return pts
    k = int(min(len(pts) - 1, 3 * sigma + 1))
    head = 2 * pts[0] - pts[1: k + 1][::-1]
    tail = 2 * pts[-1] - pts[-k - 1: -1][::-1]
    ext = np.vstack([head, pts, tail])
    out = ndi.gaussian_filter1d(ext, sigma, axis=0, mode="nearest")
    return out[k: k + len(pts)]


def _extend(pts: np.ndarray, mask: np.ndarray, back: int, step: float = 0.25, max_len: float = 15.0) -> np.ndarray:
    """Extend the end pts[-1] along the end tangent while inside the mask (nearest pixel)."""
    j = max(0, len(pts) - 1 - back)
    u = pts[-1] - pts[j]
    nrm = np.linalg.norm(u)
    if nrm == 0:
        return pts
    u = u / nrm
    p = pts[-1].copy()
    added = []
    for _ in range(int(max_len / step)):
        q = p + u * step
        r, c = int(round(q[0])), int(round(q[1]))
        if not (0 <= r < mask.shape[0] and 0 <= c < mask.shape[1]) or not mask[r, c]:
            break
        p = q
        added.append(p.copy())
    if added:
        # the boundary lies ~half a pixel beyond the last inside sample
        added.append(p + u * 0.5)
        return np.vstack([pts, np.array(added)])
    return pts


def skeletonize_one(mask: np.ndarray, crop: np.ndarray, p: dict[str, Any]) -> dict[str, Any]:
    """Skeleton of one detection, in crop (row, col) coordinates."""
    m = mask.copy()
    holes = ndi.binary_fill_holes(m) & ~m
    if holes.any():
        hl, nh = ndi.label(holes)
        small = np.bincount(hl.ravel())[1:] <= p["fill_hole_px"]
        m |= np.isin(hl, np.flatnonzero(small) + 1)
    sk = skeletonize(m)
    path, n_off = longest_path(sk)
    if len(path) < p["min_path_px"]:
        return {"ok": False}
    pts = _resample(path.astype(float), step=1.0)
    pts = _smooth_open(pts, p["smooth_sigma_px"])
    back = max(2, min(5, len(pts) // 4))
    pts = _extend(pts, m, back)
    pts = _extend(pts[::-1], m, back)[::-1]
    pts = _resample(pts, step=1.0)
    pts = _smooth_open(pts, p["smooth_sigma_px"] / 2)
    sk49 = _resample(pts, n=N)
    length = float(np.linalg.norm(np.diff(_resample(pts, step=0.5), axis=0), axis=1).sum())
    width, peak = width_profile(sk49, crop, ndi.binary_dilation(mask, iterations=2), p["normal_half_px"])
    return {"ok": True, "skel_rc": sk49, "length": length, "width": width, "peak": peak, "branch_px": n_off}


def width_profile(sk_rc: np.ndarray, crop: np.ndarray, region: np.ndarray, half: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.gradient(sk_rc, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    nrm = np.c_[-t[:, 1], t[:, 0]]
    offs = np.arange(-half, half + 1e-9, 0.5)
    R = sk_rc[:, 0, None] + nrm[:, 0, None] * offs[None, :]
    C = sk_rc[:, 1, None] + nrm[:, 1, None] * offs[None, :]
    val = ndi.map_coordinates(np.clip(crop, 0, None) * region, [R.ravel(), C.ravel()], order=1, mode="constant",
                              cval=0.0).reshape(R.shape)
    peak = val.max(1)
    ref = float(np.median(peak[12:37])) or 1.0
    width = val.sum(1) * 0.5 / ref
    return width.astype(np.float32), peak.astype(np.float32)


def run(video_id: str) -> dict[str, Any]:
    m = meta.get(video_id)
    p = load_config("pipeline")["skeleton"]
    d = meta.stage_dir(video_id)
    D = load_detections(d / "detections.h5")
    T = load_tracks(d / "tracks.h5")
    det, det_track = D["det"], T["det_track"]
    tr = {int(r["id"]): r for r in T["tracks"]}
    fps = float(m.nominal_fps)
    n = len(det)
    skel = np.full((n, N, 2), np.nan, np.float32)
    width = np.full((n, N), np.nan, np.float32)
    peak = np.full((n, N), np.nan, np.float32)
    length = np.full(n, np.nan, np.float32)
    flags = np.zeros(n, np.uint16)
    min_frames = int(round(p["min_track_s"] * fps))
    todo = [i for i in range(n) if det_track[i] >= 0 and tr[int(det_track[i])]["n"] >= min_frames]

    def skel_one(i: int) -> None:
        res = skeletonize_one(det_mask(D, i), det_crop(D, i), p)
        if not res["ok"]:
            flags[i] |= FAIL
            return
        y0, x0 = int(det["y0"][i]), int(det["x0"][i])
        skel[i] = np.c_[res["skel_rc"][:, 1] + x0, res["skel_rc"][:, 0] + y0]
        width[i], peak[i], length[i] = res["width"], res["peak"], res["length"]
        if det["n_holes"][i] > 0:
            flags[i] |= HOLES
        if res["branch_px"] > p["branch_frac"] * res["length"]:
            flags[i] |= BRANCHED
        if det["edge"][i]:
            flags[i] |= EDGE

    def short_flags(idx_all: list[int]) -> None:
        """SHORT relative to each track's median length over unflagged frames (recomputed from scratch)."""
        by_track: dict[int, list[int]] = {}
        for i in idx_all:
            by_track.setdefault(int(det_track[i]), []).append(i)
        for idx in by_track.values():
            idx = np.array(idx)
            flags[idx] &= ~np.uint16(SHORT)
            okk = idx[(flags[idx] == 0) & np.isfinite(length[idx])]
            if len(okk):
                med = float(np.median(length[okk]))
                flags[idx[np.isfinite(length[idx]) & (length[idx] < p["short_frac"] * med)]] |= SHORT

    # pass 1: every frame of non-static tracks; static tracks (debris or worms that stay in place) every n-th frame
    for i in todo:
        r = tr[int(det_track[i])]
        if r["merged"]:
            flags[i] |= MERGED
            continue
        if r["static"] and (int(det["frame"][i]) % p["static_every_n"]):
            continue
        skel_one(i)
    short_flags(todo)
    pc = load_config("pipeline")["classify"]
    cls = classify_tracks(det, det_track, T["tracks"], length, flags, pc, fps)
    # pass 2: tracks classified worm or immobile get EVERY frame (a static worm thrashing in place, or an immobile
    # worm, was subsampled in pass 1); then flags and classes are recomputed and only then everything is written
    keep = set(np.flatnonzero(np.isin(cls["track_class"], [b"worm", b"immobile"])).tolist())
    fill = [i for i in todo if int(det_track[i]) in keep and not np.isfinite(length[i]) and not (flags[i] & (FAIL | MERGED))]
    for i in fill:
        skel_one(i)
    if fill:
        short_flags(todo)
        cls = classify_tracks(det, det_track, T["tracks"], length, flags, pc, fps)
    keep = set(np.flatnonzero(np.isin(cls["track_class"], [b"worm", b"immobile"])).tolist())
    n_skipped = int(sum(1 for i in todo if int(det_track[i]) in keep and not np.isfinite(length[i])
                        and not (flags[i] & (FAIL | MERGED))))
    with h5py.File(d / "skeletons.h5", "w") as f:
        f.create_dataset("skel", data=skel, compression="gzip")
        f.create_dataset("width", data=width, compression="gzip")
        f.create_dataset("peak", data=peak, compression="gzip")
        f.create_dataset("length", data=length, compression="gzip")
        f.create_dataset("flags", data=flags, compression="gzip")
        f.attrs["params"] = json.dumps(p)
        f.attrs["flag_names"] = json.dumps({str(k): v for k, v in FLAG_NAMES.items()})
    np.savez_compressed(d / "classes.npz", **cls)
    if n_skipped:
        raise RuntimeError(f"{video_id}: {n_skipped} frames of worm/immobile tracks were not skeletonized")
    done = np.isfinite(length)
    names, counts = np.unique(cls["track_class"], return_counts=True)
    info = {"video_id": video_id, "n_filled_second_pass": len(fill), "n_skipped_worm_frames": n_skipped, "track_classes": {n.decode() if isinstance(n, bytes) else str(n): int(c) for n, c in zip(names, counts)}, "n_det": n, "n_skeletonized": int(done.sum()),
            "good_frac": float(((flags == 0) & done).sum() / max(done.sum(), 1)),
            "flag_counts": {v: int(((flags & k) > 0).sum()) for k, v in FLAG_NAMES.items()}}
    (d / "skeleton.json").write_text(json.dumps(info, indent=1))
    return info


def classify_tracks(det: np.ndarray, det_track: np.ndarray, tracks: np.ndarray, length: np.ndarray, flags: np.ndarray,
                    p: dict[str, Any], fps: float) -> dict[str, np.ndarray]:
    """Per-track class: 'worm' (moving, worm-shaped), 'immobile' (worm-shaped, never leaves its spot: dead,
    paralysed or a worm-like fibre - excluded from behaviour statistics), 'blob' (merged worms), 'debris'
    (everything else), 'short' (< min duration). Shape is judged on unflagged skeleton frames."""
    nmax = int(tracks["id"].max()) + 1 if len(tracks) else 0
    out = {k: np.full(nmax, np.nan, np.float32) for k in ("length", "width", "elong", "static_frac", "contrast", "disp_bl")}
    cls = np.array([b"none"] * nmax, dtype="S8")
    order = np.argsort(det_track, kind="stable")
    bounds = np.searchsorted(det_track[order], np.arange(nmax + 1))
    min_n = int(round(p["min_track_s"] * fps))
    for r in tracks:
        tid = int(r["id"])
        idx = order[bounds[tid]: bounds[tid + 1]]
        if r["merged"]:
            cls[tid] = b"blob"
            continue
        if len(idx) < min_n:
            cls[tid] = b"short"
            continue
        good = idx[(flags[idx] == 0) & np.isfinite(length[idx])]
        if len(good) < 3:
            cls[tid] = b"debris"
            continue
        L = float(np.median(length[good]))
        w = float(np.median(det["area"][good] / length[good]))
        c = np.c_[det["cy"][idx], det["cx"][idx]]
        out["length"][tid], out["width"][tid], out["elong"][tid] = L, w, L / max(w, 1e-6)
        out["static_frac"][tid] = float(np.nanmedian(det["static_frac"][idx]))
        out["contrast"][tid] = float(np.median(det["mean_c"][idx]))
        out["disp_bl"][tid] = float(np.percentile(np.linalg.norm(c - np.median(c, 0), axis=1), 95) / L)
        wormlike = L >= p["min_length_px"] and out["elong"][tid] >= p["min_elongation"]
        if not wormlike:
            cls[tid] = b"debris"
        elif out["static_frac"][tid] < p["static_frac_max"]:
            cls[tid] = b"worm"
        else:
            cls[tid] = b"immobile"
    # contrast relative to this video's moving worms: faint worm-shaped static things are fibres
    wc = out["contrast"][cls == b"worm"]
    if len(wc):
        ref = float(np.median(wc))
        faint = (cls == b"immobile") & (out["contrast"] < p["min_rel_contrast"] * ref)
        cls[faint] = b"debris"
        out["ref_contrast"] = np.array([ref], np.float32)
    out["track_class"] = cls
    return out


def load_skeletons(path) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as f:
        return {k: f[k][:] for k in ("skel", "width", "peak", "length", "flags")}


def main(argv: list[str]) -> None:
    from openwormlabs.parallel import run_many
    run_many(run, argv, "skeleton")


if __name__ == "__main__":
    main(sys.argv[1:])
