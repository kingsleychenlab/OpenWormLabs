"""Stage 1: analysis regions, background and calibration.

CRAWL: the open plate (pixels brighter than a fraction of the plate brightness, minus a border band).
SWIM: well interiors. Circles from a Hough transform on a downscaled median image, then refined per well by
casting rays from the centre to the first dark drop (meniscus/wall) and refitting a circle (Kasa fit,
outliers removed). Only wells fully inside the frame are analysed. Calibration: mm/px = 9.0 mm well pitch /
median distance between orthogonally adjacent well centres. If fewer than two wells are found (zoomed view),
pitch = interior radius / (median interior-radius-to-pitch ratio of the other SWIM videos), flagged.

Background (both assays): per sampled frame a grey closing with a square larger than any worm width removes
every thin dark object (moving OR paused worms, also fibres); the per-pixel temporal percentile of these
closings (each gain-normalised) removes moving clumps. Thin static objects therefore appear as foreground
and are dealt with later by the static-object test (tracks that never move or change shape).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.feature import canny
from skimage.transform import hough_circle, hough_circle_peaks

from openwormlabs import meta
from openwormlabs.config import load_config
from openwormlabs.io.video import VideoReader


def sample_frames(reader: VideoReader, n: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.unique(np.linspace(0, reader.n_frames - 1, n).round().astype(int))
    frames = np.stack([f.image for f in reader.frames(0, None, 1) if f.index in set(idx)]) if len(idx) > reader.n_frames // 4 \
        else np.stack([reader.frame(int(i)).image for i in idx])
    return idx, frames


def kasa_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Algebraic least-squares circle (Kasa 1976). Returns cx, cy, r."""
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    (cx, cy, c), *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    return float(cx), float(cy), float(np.sqrt(c + cx * cx + cy * cy))


def refine_well(med: np.ndarray, cx: float, cy: float, r0: float, n_rays: int, frac: float) -> dict[str, Any]:
    """Cast rays from (cx, cy); edge = first point beyond 0.4 r0 below frac x interior level; refit circle."""
    th = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    rs = np.arange(0, 1.5 * r0, 1.0)
    X, Y = cx + np.outer(np.cos(th), rs), cy + np.outer(np.sin(th), rs)
    inside = (X >= 0) & (X <= med.shape[1] - 1) & (Y >= 0) & (Y <= med.shape[0] - 1)
    P = ndi.map_coordinates(med, [Y.ravel(), X.ravel()], order=1, mode="nearest").reshape(X.shape)
    P = ndi.gaussian_filter1d(P, 2, axis=1)
    start = int(0.4 * r0)
    level = float(np.median(P[:, :start][inside[:, :start]]))
    ex, ey = [], []
    for i in range(n_rays):
        below = np.nonzero(P[i, start:] < frac * level)[0]
        if len(below) and inside[i, start + below[0]]:
            ex.append(X[i, start + below[0]])
            ey.append(Y[i, start + below[0]])
    ex, ey = np.array(ex), np.array(ey)
    if len(ex) < 10:
        return {"ok": False, "coverage": len(ex) / n_rays}
    inl = ransac_circle(ex, ey, inlier_px=3.0, n_iter=400, seed=0)
    cx2, cy2, r2 = kasa_fit(ex[inl], ey[inl])
    resid = np.hypot(ex[inl] - cx2, ey[inl] - cy2) - r2
    return {"ok": True, "cx": cx2, "cy": cy2, "r": r2, "coverage": int(inl.sum()) / n_rays,
            "fit_sd_px": float(np.std(resid)), "interior_level": level}


def ransac_circle(x: np.ndarray, y: np.ndarray, inlier_px: float, n_iter: int, seed: int) -> np.ndarray:
    """Inlier mask of the circle (through 3 random points, then refit) supported by most points."""
    rng = np.random.default_rng(seed)
    best = np.zeros(len(x), bool)
    for _ in range(n_iter):
        i = rng.choice(len(x), 3, replace=False)
        try:
            c = kasa_fit(x[i], y[i])
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(c)):
            continue
        inl = np.abs(np.hypot(x - c[0], y - c[1]) - c[2]) < inlier_px
        if inl.sum() > best.sum():
            c2 = kasa_fit(x[inl], y[inl])
            inl2 = np.abs(np.hypot(x - c2[0], y - c2[1]) - c2[2]) < inlier_px
            best = inl2 if inl2.sum() >= inl.sum() else inl
    return best


def detect_wells(med: np.ndarray, p: dict[str, Any]) -> list[dict[str, Any]]:
    k = p["hough_downscale"]
    H, W = med.shape
    ds = med[: H // k * k, : W // k * k].reshape(H // k, k, W // k, k).mean((1, 3))
    radii = np.arange(p["hough_radius_min_px"] // k, p["hough_radius_max_px"] // k + 1)
    acc = hough_circle(canny(ds, sigma=1.5), radii)
    a, cx, cy, rr = hough_circle_peaks(acc, radii, min_xdistance=int(radii[0] * 0.8),
                                       min_ydistance=int(radii[0] * 0.8), total_num_peaks=30)
    wells: list[dict[str, Any]] = []
    for ai, x, y, r in zip(a, cx, cy, rr):
        if ai < p["hough_min_accumulator"]:
            continue
        w = refine_well(med, (x + 0.5) * k, (y + 0.5) * k, r * k, p["n_rays"], p["edge_fraction"])
        w.update(hough_acc=float(ai), hough=[int(x * k), int(y * k), int(r * k)])
        moved = w["ok"] and np.hypot(w["cx"] - (x + 0.5) * k, w["cy"] - (y + 0.5) * k) > 0.25 * w["r"]
        if not w["ok"] or moved or w["coverage"] < p["min_ray_coverage"] or w["fit_sd_px"] > p["max_fit_sd_px"]:
            w["status"] = "rejected_fit"
        elif any(np.hypot(w["cx"] - o["cx"], w["cy"] - o["cy"]) < 0.5 * w["r"] for o in wells if o.get("ok")):
            w["status"] = "duplicate"
        else:
            m = p["edge_margin_px"]
            full = (w["cx"] - w["r"] >= m and w["cy"] - w["r"] >= m and w["cx"] + w["r"] <= W - 1 - m
                    and w["cy"] + w["r"] <= H - 1 - m)
            w["status"] = "analysed" if full else "partial"
        wells.append(w)
    good = sorted([w for w in wells if w["status"] in ("analysed", "partial")], key=lambda w: (round(w["cy"] / 300), w["cx"]))
    for i, w in enumerate(good):
        w["well"] = i + 1
    return wells


def well_pitch(wells: list[dict[str, Any]], tol: float) -> tuple[float | None, int, str]:
    """Pitch from orthogonally adjacent well centres (plates are axis-aligned within a few degrees).
    Pairs are orthogonal if min(|dx|, |dy|) < 0.25 d, diagonal if both > 0.5 d (pitch = d / sqrt 2).
    Only the nearest separations (within tol of the smallest) are used. Returns (pitch, n_pairs, kind)."""
    c = np.array([[w["cx"], w["cy"]] for w in wells if w["status"] in ("analysed", "partial")])
    if len(c) < 2:
        return None, 0, "none"
    i, j = np.triu_indices(len(c), 1)
    dx, dy = np.abs(c[i, 0] - c[j, 0]), np.abs(c[i, 1] - c[j, 1])
    d = np.hypot(dx, dy)
    ortho = np.minimum(dx, dy) < 0.25 * d
    diag = np.minimum(dx, dy) > 0.5 * d
    if ortho.any():
        do = d[ortho]
        nn = do[do <= do.min() * (1 + tol)]
        return float(np.median(nn)), int(len(nn)), "orthogonal"
    if diag.any():
        dd = d[diag]
        nn = dd[dd <= dd.min() * (1 + tol)] / np.sqrt(2)
        return float(np.median(nn)), int(len(nn)), "diagonal/sqrt2"
    return None, 0, "none"


def background(frames: np.ndarray, size: int, pct: float, sample_mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Gain-normalised temporal percentile of per-frame grey closings. Returns (bg, gains)."""
    sel = sample_mask if sample_mask is not None else np.ones(frames.shape[1:], bool)
    meds = np.array([np.median(f[sel][::17]) for f in frames], dtype=np.float64)
    gains = meds / np.median(meds)
    closed = np.stack([ndi.grey_closing(f, size=(size, size)).astype(np.float32) / g for f, g in zip(frames, gains)])
    return np.percentile(closed, pct, axis=0).astype(np.float32), gains


def crawl_mask(bg: np.ndarray, frac: float, border: int) -> np.ndarray:
    m = bg > frac * np.percentile(bg, 95)
    m = ndi.binary_opening(m, iterations=3)
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == 1 + int(np.argmax(sizes))
    m = ndi.binary_fill_holes(m)
    m[:border], m[-border:], m[:, :border], m[:, -border:] = False, False, False, False
    return m


def label_image(shape: tuple[int, int], wells: list[dict[str, Any]], margin: float) -> np.ndarray:
    lab = np.zeros(shape, np.uint8)
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    for w in wells:
        if w["status"] == "analysed":
            lab[(yy - w["cy"]) ** 2 + (xx - w["cx"]) ** 2 <= (w["r"] - margin) ** 2] = w["well"]
    return lab


def run(video_id: str, ratio_fallback: float | None = None) -> dict[str, Any]:
    m = meta.get(video_id)
    cfg = load_config("pipeline")
    p, pb = cfg["roi"], cfg["background"]
    with VideoReader(m.path) as r:
        idx, frames = sample_frames(r, p["n_sample_frames"])
    med = np.median(frames, axis=0).astype(np.float32)
    out: dict[str, Any] = {"video_id": video_id, "assay": m.assay, "sample_frames": idx.tolist(),
                           "shape": list(med.shape)}
    if m.assay == "SWIM":
        wells = detect_wells(med, p)
        lab = label_image(med.shape, wells, p["interior_margin_px"])
        pitch, n_pairs, kind = well_pitch(wells, p["pitch_neighbour_tolerance"])
        analysed = [w for w in wells if w["status"] == "analysed"]
        cal: dict[str, Any] = {"n_neighbour_pairs": n_pairs, "pair_kind": kind}
        if pitch is not None:
            cal.update(pitch_px=pitch, mm_per_px=p["well_pitch_mm"] / pitch, source="well pitch",
                       assumption=f"mm/px from 9.0 mm well pitch over {n_pairs} {kind} well pairs (interior-centre "
                                  "distances; plate-plane perspective error of a few % not corrected)")
        elif analysed and ratio_fallback:
            pitch = float(np.median([w["r"] for w in analysed])) / ratio_fallback
            cal.update(pitch_px=pitch, mm_per_px=p["well_pitch_mm"] / pitch, source="interior-radius ratio",
                       assumption=f"only one well visible: pitch = interior radius / {ratio_fallback:.4f} (median "
                                  "radius/pitch of the other SWIM videos); uncertainty ~ the ratio's spread")
        else:
            cal.update(mm_per_px=None, source="none", assumption="no calibration")
        if analysed:
            cal["interior_radius_over_pitch"] = (float(np.median([w["r"] for w in analysed])) / pitch) if pitch else None
        out.update(wells=wells, calibration=cal)
    else:
        lab = None
    sample_mask = (lab > 0) if lab is not None else None
    bg, gains = background(frames, pb["closing_size_px"], pb["temporal_percentile"], sample_mask)
    if m.assay == "CRAWL":
        lab = crawl_mask(bg, p["crawl_plate_fraction"], p["crawl_border_px"]).astype(np.uint8)
        out["calibration"] = {"mm_per_px": None, "source": "none",
                              "assumption": "open plate: no in-image scale; lengths in px and body lengths"}
    out["roi_area_px"] = int((lab > 0).sum())
    out["sample_gains"] = gains.round(5).tolist()
    d = meta.stage_dir(video_id)
    np.savez_compressed(d / "roi.npz", bg=bg.astype(np.float16), label=lab, median=med.astype(np.float16))
    (d / "roi.json").write_text(json.dumps(out, indent=1))
    qc_image(med, lab, out, d / "qc_roi.png")
    return out


def qc_image(med: np.ndarray, lab: np.ndarray, info: dict[str, Any], path: Path) -> None:
    k = 3
    img = Image.fromarray(np.clip(med[::k, ::k], 0, 255).astype(np.uint8)).convert("RGB")
    over = np.array(img)
    edge = (lab > 0) ^ ndi.binary_erosion(lab > 0, iterations=2)
    over[edge[::k, ::k]] = (0, 220, 0)
    img = Image.fromarray(over)
    d = ImageDraw.Draw(img)
    for w in info.get("wells", []):
        if "cx" not in w:
            continue
        col = {"analysed": (0, 200, 0), "partial": (255, 160, 0)}.get(w["status"], (255, 0, 0))
        x, y, r = w["cx"] / k, w["cy"] / k, w["r"] / k
        d.ellipse([x - r, y - r, x + r, y + r], outline=col, width=2)
        d.text((x - 20, y), f"{w.get('well', '-')} {w['status']}", fill=col)
    cal = info.get("calibration", {})
    d.text((5, 5), f"{info['video_id']} {info['assay']} mm/px={cal.get('mm_per_px')} ({cal.get('source')})", fill=(255, 0, 0))
    img.save(path)


def _run_plain(vid: str) -> dict[str, Any]:
    info = run(vid)
    return {"assay": info["assay"], **{k: info["calibration"].get(k) for k in ("mm_per_px", "source", "interior_radius_over_pitch")}}


def main(argv: list[str]) -> None:
    """SWIM videos first (in parallel); videos without a measurable pitch are then redone with the median
    interior-radius/pitch ratio of the others; CRAWL videos last."""
    from functools import partial

    from openwormlabs.parallel import resolve_ids, run_many

    ids = resolve_ids(argv)
    res = run_many(_run_plain, ids, "roi")
    ratios = [r["interior_radius_over_pitch"] for r in res.values() if r["source"] == "well pitch" and r["interior_radius_over_pitch"]]
    pending = [v for v, r in res.items() if r["assay"] == "SWIM" and r["mm_per_px"] is None]
    if pending and ratios:
        rf = float(np.median(ratios))
        print(f"ratio fallback {rf:.4f} from {len(ratios)} videos (range {min(ratios):.4f}-{max(ratios):.4f})")
        run_many(partial(run, ratio_fallback=rf), pending, "roi-fallback")


if __name__ == "__main__":
    main(sys.argv[1:])
