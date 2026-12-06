"""Stage 2: per-frame detection and segmentation.

contrast c = 1 - I / (g_t * B), where B is the ROI-stage background (closing-based, so paused worms are NOT
part of it) and g_t the frame's gain (ratio of medians over ROI pixels; removes flicker). Pixels are
foreground by hysteresis: connected regions above `low` that contain at least one pixel above `high`.
Thresholds are per video: max(fixed floor, k x robust SD of c over the ROI in sampled frames).

Every component above a minimum area is kept with its measurements, mask and contrast crop; deciding what is
a worm (vs debris, fibre, merged pair) is left to tracking/QC, where time is available.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from typing import Any, Iterable, Iterator

import h5py
import numpy as np
from scipy import ndimage as ndi

from openwormlabs import meta
from openwormlabs.config import load_config
from openwormlabs.io.video import VideoReader

DET_DTYPE = np.dtype([
    ("frame", "i4"), ("t", "f8"), ("region", "i2"), ("y0", "i4"), ("x0", "i4"), ("h", "i2"), ("w", "i2"),
    ("area", "i4"), ("cy", "f4"), ("cx", "f4"), ("mean_c", "f4"), ("max_c", "f4"), ("sum_c", "f4"),
    ("edge", "?"), ("n_holes", "i2"), ("static_frac", "f4"), ("crop_off", "i8"), ("mask_off", "i8"),
])


@dataclass
class Thresholds:
    low: float
    high: float
    noise_sd: float


def frame_gain(img: np.ndarray, bg: np.ndarray, sample: tuple[np.ndarray, np.ndarray]) -> float:
    return float(np.median(img[sample]) / np.median(bg[sample]))


def contrast(img: np.ndarray, bg: np.ndarray, gain: float) -> np.ndarray:
    return 1.0 - img.astype(np.float32) / (gain * bg)


def estimate_thresholds(frames: Iterable[np.ndarray], bg: np.ndarray, roi: np.ndarray, p: dict[str, Any],
                        sample: tuple[np.ndarray, np.ndarray]) -> Thresholds:
    sds = []
    for img in frames:
        c = contrast(img, bg, frame_gain(img, bg, sample))[sample]
        sds.append(1.4826 * np.median(np.abs(c - np.median(c))))
    sd = float(np.median(sds))
    return Thresholds(low=max(p["low_floor"], p["low_k_sd"] * sd), high=max(p["high_floor"], p["high_k_sd"] * sd), noise_sd=sd)


def segment(c: np.ndarray, roi: np.ndarray, th: Thresholds, min_area: int):
    """Hysteresis segmentation inside roi. Returns (labels, n, keep_ids)."""
    weak = (c > th.low) & roi
    lab, n = ndi.label(weak, structure=np.ones((3, 3)))
    if n == 0:
        return lab, 0, np.array([], int)
    seeded = np.unique(lab[(c > th.high) & weak])
    area = np.bincount(lab.ravel(), minlength=n + 1)
    seeded = seeded[seeded > 0]
    return lab, n, seeded[area[seeded] >= min_area]


def components(img: np.ndarray, bg: np.ndarray, roi_lab: np.ndarray, th: Thresholds, p: dict[str, Any],
               sample: tuple[np.ndarray, np.ndarray], box: tuple[int, int, int, int],
               edge_band: np.ndarray, c_static: np.ndarray | None = None) -> tuple[list[dict], float]:
    """Detect in the bounding box `box` = (y0, y1, x0, x1) of the ROI. Returns (records, gain).
    edge_band: ROI-boundary pixels (full frame). c_static: contrast of the temporal-median image (full frame);
    static_frac = mean c_static / mean c over the component (~0 moving, ~1 static at this spot)."""
    y0b, y1b, x0b, x1b = box
    g = frame_gain(img, bg, sample)
    sub = img[y0b:y1b, x0b:x1b]
    c = contrast(sub, bg[y0b:y1b, x0b:x1b], g)
    roi = roi_lab[y0b:y1b, x0b:x1b]
    lab, n, keep = segment(c, roi > 0, th, p["min_area_px"])
    out = []
    if len(keep) == 0:
        return out, g
    objs = ndi.find_objects(lab)
    eb = edge_band[y0b:y1b, x0b:x1b]
    cs = c_static[y0b:y1b, x0b:x1b] if c_static is not None else None
    pad = p["crop_pad_px"]
    for k in keep:
        sl = objs[k - 1]
        ys, xs = sl
        y0, y1 = max(0, ys.start - pad), min(lab.shape[0], ys.stop + pad)
        x0, x1 = max(0, xs.start - pad), min(lab.shape[1], xs.stop + pad)
        m = lab[y0:y1, x0:x1] == k
        cc = c[y0:y1, x0:x1]
        vals = cc[m]
        yy, xx = np.nonzero(m)
        w = np.clip(vals, 0, None)
        sw = float(w.sum()) or 1.0
        n_holes = 0
        if m.sum() >= 40:
            holes = ndi.binary_fill_holes(m) & ~m
            n_holes = int(ndi.label(holes)[1]) if holes.any() else 0
        out.append({
            "region": int(np.bincount(roi[y0:y1, x0:x1][m]).argmax()),
            "y0": y0 + y0b, "x0": x0 + x0b, "h": y1 - y0, "w": x1 - x0, "area": int(m.sum()),
            "cy": float((yy * w).sum() / sw + y0 + y0b), "cx": float((xx * w).sum() / sw + x0 + x0b),
            "mean_c": float(vals.mean()), "max_c": float(vals.max()), "sum_c": float(vals.sum()),
            "edge": bool(eb[y0:y1, x0:x1][m].any()), "n_holes": n_holes,
            "static_frac": float(cs[y0:y1, x0:x1][m].mean() / max(vals.mean(), 1e-6)) if cs is not None else np.nan,
            "crop": np.clip(np.rint(cc * 255), 0, 255).astype(np.uint8), "mask": m,
        })
    return out, g


def roi_edge_band(roi_lab: np.ndarray, width: int = 2) -> np.ndarray:
    """Pixels of each region within `width` px of its boundary."""
    r = roi_lab > 0
    return r & ~ndi.binary_erosion(r, iterations=width, border_value=0)


def roi_box(roi_lab: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(roi_lab.any(1))[0], np.nonzero(roi_lab.any(0))[0]
    return int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1


def sample_pixels(roi_lab: np.ndarray, step: int = 7) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(roi_lab > 0)
    return ys[::step], xs[::step]


class DetectionWriter:
    def __init__(self, path, attrs: dict[str, Any]):
        self.f = h5py.File(path, "w")
        for k, v in attrs.items():
            self.f.attrs[k] = json.dumps(v) if not isinstance(v, (int, float, str)) else v
        self.rows: list[tuple] = []
        self.crops: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        self.crop_off = 0
        self.mask_off = 0
        self.frames: list[tuple[int, float, float, int]] = []

    def add(self, frame: int, t: float, gain: float, recs: list[dict]) -> None:
        for r in recs:
            crop, mask = r["crop"].ravel(), np.packbits(r["mask"].ravel())
            self.rows.append((frame, t, r["region"], r["y0"], r["x0"], r["h"], r["w"], r["area"], r["cy"], r["cx"],
                              r["mean_c"], r["max_c"], r["sum_c"], r["edge"], r["n_holes"], r["static_frac"],
                              self.crop_off, self.mask_off))
            self.crops.append(crop)
            self.masks.append(mask)
            self.crop_off += crop.size
            self.mask_off += mask.size
        self.frames.append((frame, t, gain, len(recs)))

    def close(self) -> None:
        f = self.f
        f.create_dataset("det", data=np.array(self.rows, dtype=DET_DTYPE), compression="gzip")
        f.create_dataset("crops", data=np.concatenate(self.crops) if self.crops else np.zeros(0, np.uint8),
                         compression="gzip", chunks=True)
        f.create_dataset("masks", data=np.concatenate(self.masks) if self.masks else np.zeros(0, np.uint8),
                         compression="gzip", chunks=True)
        f.create_dataset("frames", data=np.array(self.frames, dtype=[("frame", "i4"), ("t", "f8"), ("gain", "f4"), ("n", "i4")]))
        f.close()


def load_detections(path) -> dict[str, Any]:
    with h5py.File(path, "r") as f:
        out = {"det": f["det"][:], "crops": f["crops"][:], "masks": f["masks"][:], "frames": f["frames"][:],
               "attrs": {k: f.attrs[k] for k in f.attrs}}
    return out


def det_mask(D: dict[str, Any], i: int) -> np.ndarray:
    r = D["det"][i]
    n = int(r["h"]) * int(r["w"])
    bits = D["masks"][r["mask_off"]: r["mask_off"] + (n + 7) // 8]
    return np.unpackbits(bits)[:n].reshape(int(r["h"]), int(r["w"])).astype(bool)


def det_crop(D: dict[str, Any], i: int) -> np.ndarray:
    r = D["det"][i]
    n = int(r["h"]) * int(r["w"])
    return D["crops"][r["crop_off"]: r["crop_off"] + n].reshape(int(r["h"]), int(r["w"])).astype(np.float32) / 255.0


def detect_stream(frames: Iterator[tuple[int, float, np.ndarray]], bg: np.ndarray, roi_lab: np.ndarray,
                  th: Thresholds, p: dict[str, Any], writer: DetectionWriter, med: np.ndarray | None = None) -> int:
    sample = sample_pixels(roi_lab)
    box = roi_box(roi_lab)
    eb = roi_edge_band(roi_lab)
    c_static = contrast(med, bg, frame_gain(med, bg, sample)) if med is not None else None
    n = 0
    for idx, t, img in frames:
        recs, g = components(img, bg, roi_lab, th, p, sample, box, eb, c_static)
        writer.add(idx, t, g, recs)
        n += 1
    return n


def run(video_id: str, threads: int = 2) -> dict[str, Any]:
    m = meta.get(video_id)
    p = load_config("pipeline")["detect"]
    d = meta.stage_dir(video_id)
    z = np.load(d / "roi.npz")
    bg, roi_lab, med = z["bg"].astype(np.float32), z["label"], z["median"].astype(np.float32)
    t0 = time.time()
    with VideoReader(m.path, threads=threads) as r:
        sample = sample_pixels(roi_lab)
        idx = np.linspace(0, r.n_frames - 1, min(p["n_threshold_frames"], r.n_frames)).round().astype(int)
        th = estimate_thresholds((r.frame(int(i)).image for i in np.unique(idx)), bg, roi_lab, p, sample)
        attrs = {"video_id": video_id, "assay": m.assay, "low": th.low, "high": th.high, "noise_sd": th.noise_sd,
                 "params": p, "n_frames_video": r.n_frames}
        w = DetectionWriter(d / "detections.h5", attrs)
        n = detect_stream(((f.index, f.t, f.image) for f in r.frames()), bg, roi_lab, th, p, w, med)
        w.close()
    info = {"video_id": video_id, "frames": n, "n_det": len(w.rows), "low": th.low, "high": th.high,
            "noise_sd": th.noise_sd, "seconds": round(time.time() - t0, 1)}
    (d / "detect.json").write_text(json.dumps(info, indent=1))
    return info


def main(argv: list[str]) -> None:
    from openwormlabs.parallel import run_many
    run_many(run, argv, "detect")


if __name__ == "__main__":
    main(sys.argv[1:])
