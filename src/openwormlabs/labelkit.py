"""Blinded head/tail labelling kit (no UI: images + a CSV to fill in), and scoring of the pipeline against it.

  python -m openwormlabs.labelkit export [--n 240] [--seed 0]
      Samples worm-track runs from all videos, stratified by assay x fps x worm width x model confidence, and writes
      outputs/label_queue/headtail/<item>.png: three frames of the run at 3x zoom with the two body ends marked A (red)
      and B (blue). Which end is A is RANDOM (seeded), and the pipeline's call is NOT shown, so labels are blind.
      Also writes labels/headtail_labels_TEMPLATE.csv (item, label, notes) and, separately,
      outputs/label_queue/headtail/key.json (pixel positions of ends A and B per frame, and the pipeline's call at
      export; the labeller should not open it). Labels refer to physical body ends, so `score` re-derives the
      CURRENT pipeline's call from headtail.h5 and they stay valid when head/tail is improved.
  Labelling: copy the template to labels/headtail_labels.csv and enter A, B or unsure per item (the head end).
  python -m openwormlabs.labelkit score
      Real head/tail accuracy overall and per bucket (assay, fps, width, confidence), coverage of 'unsure',
      reliability -> outputs/reports/headtail_real.md and .json. Also scores the review labels (below).

Review labels (made in the app's review screen, one CSV per video in labels/review/<video_id>.csv). Each row states
a fact about physical positions in the video, so it scores any later pipeline version:
  head       at `frame` the head is at (x, y) and the tail at (x2, y2)
  same       the worm at (frame, x, y) and the worm at (frame2, x2, y2) are the same animal
  different  they are different animals (an identity switch)
  notworm    the object at (frame, x, y) is not a worm
  python -m openwormlabs.labelkit review   -> outputs/reports/review_labels.md and .json
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from PIL import Image, ImageDraw

from openwormlabs import meta
from openwormlabs.io.video import VideoReader
from openwormlabs.videosetup import labels_root, write_atomic

WIDTH_BINS = ((0, 5), (5, 8), (8, 11), (11, 40))
MATCH_FRAC = 0.3  # current_call: max summed end distance, as a fraction of the labelled end-to-end distance
CONF_BINS = ((0.5, 0.8), (0.8, 0.95), (0.95, 1.01))


def _bin(x: float, bins) -> str:
    for lo, hi in bins:
        if lo <= x < hi:
            return f"{lo}-{hi}"
    return "other"


def pipeline_letter(a_is_head: bool) -> str:
    """Letter (A/B) of the end the pipeline calls the head, given whether end A was drawn at the pipeline's head."""
    return "A" if a_is_head else "B"


def candidates() -> list[dict[str, Any]]:
    from openwormlabs.headtail import load_headtail

    out = []
    for vid, m in sorted(meta.load_all().items()):
        d = meta.stage_dir(vid)
        H = load_headtail(d / "headtail.h5")
        C = np.load(d / "classes.npz")
        runs = H["runs"]
        runs = runs[(runs["n"] >= 10) & (C["track_class"][runs["track"]] == b"worm")]
        for r in runs:
            out.append({"video_id": vid, "assay": m.assay, "fps": float(m.nominal_fps), "run": int(r["run"]),
                        "track": int(r["track"]), "n": int(r["n"]), "width": float(C["width"][r["track"]]),
                        "conf": float(max(r["posterior"], 1 - r["posterior"]))})
    return out


def export(n: int = 240, seed: int = 0) -> Path:
    from openwormlabs.detect import load_detections
    from openwormlabs.headtail import load_headtail
    from openwormlabs.skeleton import load_skeletons

    rng = np.random.default_rng(seed)
    cand = candidates()
    strata: dict[tuple, list] = {}
    for c in cand:
        strata.setdefault((c["assay"], c["fps"], _bin(c["width"], WIDTH_BINS), _bin(c["conf"], CONF_BINS)), []).append(c)
    per = max(1, n // max(1, len(strata)))
    chosen = []
    for k in sorted(strata):
        pool = strata[k]
        for i in rng.permutation(len(pool))[:per]:
            chosen.append(pool[i])
    chosen = [chosen[i] for i in rng.permutation(len(chosen))[:n]]
    for k, c in enumerate(chosen):
        c["item"] = f"{k:04d}"  # item ids follow the shuffled order; processing below goes video by video
    qdir = meta.outputs_root() / "label_queue" / "headtail"
    qdir.mkdir(parents=True, exist_ok=True)
    key = {}
    cache: dict[str, Any] = {}
    for c in sorted(chosen, key=lambda c: (c["video_id"], c["item"])):
        vid = c["video_id"]
        if vid not in cache:
            d = meta.stage_dir(vid)
            cache = {vid: (load_detections(d / "detections.h5")["det"], load_headtail(d / "headtail.h5"),
                           load_skeletons(d / "skeletons.h5")["skel"])}
        det, H, skel = cache[vid]
        idx = np.flatnonzero(H["run_id"] == c["run"])
        idx = idx[np.argsort(det["frame"][idx])]
        pick = idx[[0, len(idx) // 2, -1]]
        # blind: A is the pipeline's head end in half of the items (random). Ends are defined through the per-frame
        # head_is_first, which is consistent within a run (skeleton order itself may flip between frames).
        a_is_head = bool(rng.random() < 0.5)
        tiles = []
        a_xy, b_xy = [], []
        with VideoReader(meta.get(vid).path) as rd:
            for i in pick:
                sk = skel[i].astype(float)
                head, tail = (sk[0], sk[-1]) if H["head_is_first"][i] > 0 else (sk[-1], sk[0])
                pa, pb = (head, tail) if a_is_head else (tail, head)
                a_xy.append([round(float(pa[0]), 2), round(float(pa[1]), 2)])
                b_xy.append([round(float(pb[0]), 2), round(float(pb[1]), 2)])
                cxy = sk.mean(0)
                half = int(0.6 * np.ptp(sk, axis=0).max() + 25)
                y0, x0 = max(0, int(cxy[1]) - half), max(0, int(cxy[0]) - half)
                img = rd.frame(int(det["frame"][i])).image[y0: y0 + 2 * half, x0: x0 + 2 * half]
                sc = 3.0
                im = Image.fromarray(img).resize((int(img.shape[1] * sc), int(img.shape[0] * sc)), Image.BICUBIC).convert("RGB")
                dr = ImageDraw.Draw(im)
                for (px, py), col, lab in ((pa, (230, 30, 30), "A"), (pb, (30, 90, 230), "B")):
                    X, Y = (px - x0) * sc, (py - y0) * sc
                    dr.ellipse([X - 9, Y - 9, X + 9, Y + 9], outline=col, width=2)
                    dr.text((X + 11, Y - 7), lab, fill=col)
                tiles.append(im)
        h = max(t.height for t in tiles)
        strip = Image.new("RGB", (sum(t.width for t in tiles) + 8 * 2, h + 18), (255, 255, 255))
        x = 0
        for t in tiles:
            strip.paste(t, (x, 18))
            x += t.width + 8
        item = c["item"]
        ImageDraw.Draw(strip).text((4, 2), f"item {item}: which end is the HEAD? (frames span {len(idx)} frames)", fill=(0, 0, 0))
        strip.save(qdir / f"{item}.png")
        pipeline_says = pipeline_letter(a_is_head)
        key[item] = {**c, "frames": det["frame"][pick].tolist(), "a_xy": a_xy, "b_xy": b_xy,
                     "pipeline_head_at_export": pipeline_says, "pipeline_conf_at_export": float(H["p_head"][pick[1]])}
    (qdir / "key.json").write_text(json.dumps(key, indent=1))
    tpl = labels_root() / "headtail_labels_TEMPLATE.csv"
    with tpl.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "label", "notes"])
        for item in sorted(key):
            w.writerow([item, "", ""])
    return qdir


def current_call(k: dict[str, Any], cache: dict[str, Any]) -> tuple[str | None, float]:
    """The CURRENT pipeline's head call for a labelled item: at each of the item's frames, find the detection whose
    skeleton ends match the stored A/B positions, take its current head end, and say which of A/B it is (majority
    over the frames). Labels describe physical body ends, so they score any later head/tail version."""
    from openwormlabs.detect import load_detections
    from openwormlabs.headtail import load_headtail
    from openwormlabs.skeleton import load_skeletons

    vid = k["video_id"]
    if vid not in cache:
        d = meta.stage_dir(vid)
        cache.clear()
        cache[vid] = (load_detections(d / "detections.h5")["det"], load_headtail(d / "headtail.h5"),
                      load_skeletons(d / "skeletons.h5")["skel"])
    det, H, skel = cache[vid]
    votes, confs = [], []
    for f, a, b in zip(k["frames"], k["a_xy"], k["b_xy"]):
        hit = head_at(det, H, skel, f, a, b)
        if hit:
            votes.append(hit[0])
            confs.append(hit[1])
    if not votes or votes.count("A") == votes.count("B"):
        return None, float("nan")  # no call, or a tie between frames: not scored
    return max(("A", "B"), key=votes.count), float(np.median(confs))


def head_at(det: np.ndarray, H: dict[str, np.ndarray], skel: np.ndarray, f: int, a, b) -> tuple[str, float, int] | None:
    """The pipeline's head call at frame f for the worm whose body ends are at a and b: ('A' if the head is at a,
    else 'B', p_head, head/tail run id), or None if no detection matches those ends or there is no head call."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ii = np.flatnonzero(det["frame"] == f)
    if not len(ii):
        return None
    sk = skel[ii].astype(float)
    e0, e1 = sk[:, 0], sk[:, -1]
    cost = np.minimum(np.linalg.norm(e0 - a, axis=1) + np.linalg.norm(e1 - b, axis=1),
                      np.linalg.norm(e0 - b, axis=1) + np.linalg.norm(e1 - a, axis=1))
    cost = np.where(np.isfinite(cost), cost, np.inf)
    j = int(np.argmin(cost))
    # the matched skeleton's ends must lie on the labelled ends (summed distance <= MATCH_FRAC x end-to-end
    # distance); otherwise the labelled worm has no matching detection now (re-tracked, merged, missing)
    if not np.isfinite(cost[j]) or cost[j] > MATCH_FRAC * max(np.linalg.norm(a - b), 1.0):
        return None
    if H["head_is_first"][ii[j]] == 0 or not np.nan_to_num(H["p_head"][ii[j]]) > 0.5 + 1e-6:
        return None  # no head call here (p_head 0.5 = no evidence)
    head = e0[j] if H["head_is_first"][ii[j]] > 0 else e1[j]
    run = int(H["run_id"][ii[j]]) if "run_id" in H else -1
    return ("A" if np.linalg.norm(head - a) < np.linalg.norm(head - b) else "B"), float(H["p_head"][ii[j]]), run


def score(labels_csv: Path | None = None) -> dict[str, Any]:
    labels_csv = labels_csv or labels_root() / "headtail_labels.csv"
    key = json.loads((meta.outputs_root() / "label_queue" / "headtail" / "key.json").read_text())
    rows = list(csv.DictReader(labels_csv.open()))
    recs = []
    cache: dict[str, Any] = {}
    for r in sorted(rows, key=lambda r: (key.get(r["item"], {}).get("video_id", ""), r["item"])):
        lab = r["label"].strip().upper()
        if r["item"] not in key or lab not in ("A", "B", "UNSURE"):
            continue
        k = key[r["item"]]
        call, conf = current_call(k, cache)
        # conf = the CURRENT pipeline's confidence (nan when it makes no call): export-time values are not mixed in
        recs.append({**k, "conf": conf, "label": lab, "no_call_now": call is None,
                     "correct": None if (lab == "UNSURE" or call is None) else (lab == call)})

    def summ(sel: list[dict]) -> dict[str, Any]:
        scored = [x for x in sel if x["correct"] is not None]
        kk = sum(x["correct"] for x in scored)
        from openwormlabs.bench import wilson
        return {"n_labelled": len(sel), "n_scored": len(scored),
                "n_labeller_unsure": sum(x["label"] == "UNSURE" for x in sel),
                "n_pipeline_no_call": sum(bool(x["no_call_now"]) for x in sel),
                "accuracy": kk / len(scored) if scored else None,
                "ci95": wilson(kk, len(scored)) if scored else None}

    out: dict[str, Any] = {"ALL": summ(recs)}
    for name, fn in (("assay", lambda x: x["assay"]), ("fps", lambda x: x["fps"]), ("width_px", lambda x: _bin(x["width"], WIDTH_BINS)),
                     ("model_conf", lambda x: "no call" if x["no_call_now"] else _bin(x["conf"], CONF_BINS))):
        for v in sorted({fn(x) for x in recs}, key=str):
            out[f"{name}={v}"] = summ([x for x in recs if fn(x) == v])
    rep = meta.outputs_root() / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "headtail_real.json").write_text(json.dumps(out, indent=1))
    lines = ["# Head/tail accuracy on hand-labelled real segments", "",
             "Scored = labelled A or B AND the current pipeline makes a head call there.", "",
             "| bucket | labelled | scored | accuracy | 95% CI | labeller unsure | pipeline no call |",
             "|---|---|---|---|---|---|---|"]
    for b, st in out.items():
        acc = "" if st["accuracy"] is None else "%.3f" % st["accuracy"]
        ci = "" if not st["ci95"] else "%.3f-%.3f" % tuple(st["ci95"])
        lines.append(f"| {b} | {st['n_labelled']} | {st['n_scored']} | {acc} | {ci} | {st['n_labeller_unsure']} | {st['n_pipeline_no_call']} |")
    (rep / "headtail_real.md").write_text("\n".join(lines) + "\n")
    return out


# --------------------------------------------------------------------------- review labels
KINDS = ("head", "same", "different", "notworm")
REVIEW_COLUMNS = ["id", "kind", "frame", "x", "y", "frame2", "x2", "y2", "blind", "created"]
POINT_TOL_PX = 3.0  # a labelled point matches an object if it lies within this distance of the object's mask


def review_path(video_id: str) -> Path:
    return labels_root() / "review" / f"{video_id}.csv"


def read_review(video_id: str) -> list[dict[str, Any]]:
    p = review_path(video_id)
    if not p.exists():
        return []
    rows = []
    with p.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({"id": int(r["id"]), "kind": r["kind"], "frame": int(r["frame"]), "x": float(r["x"]),
                         "y": float(r["y"]), "frame2": int(r["frame2"]) if r["frame2"] else None,
                         "x2": float(r["x2"]) if r["x2"] else None, "y2": float(r["y2"]) if r["y2"] else None,
                         "blind": r["blind"] == "1", "created": r["created"]})
    return rows


def _write_review(video_id: str, rows: list[dict[str, Any]]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(REVIEW_COLUMNS)
    for r in rows:
        w.writerow([r["id"], r["kind"], r["frame"], r["x"], r["y"], "" if r["frame2"] is None else r["frame2"],
                    "" if r["x2"] is None else r["x2"], "" if r["y2"] is None else r["y2"],
                    "1" if r["blind"] else "0", r["created"]])
    write_atomic(review_path(video_id), buf.getvalue())


def add_review(video_id: str, label: dict[str, Any], n_frames: int) -> dict[str, Any]:
    """Validate one label from the review screen and append it. Raises ValueError with a readable message."""
    kind = label.get("kind")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    pair = kind != "notworm"

    def num(key: str) -> float:
        v = label.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{key} must be a number")
        return float(v)

    def frame(key: str) -> int:
        v = num(key)
        if v != int(v) or not 0 <= v < n_frames:
            raise ValueError(f"{key} must be a frame between 0 and {n_frames - 1}")
        return int(v)

    row = {"kind": kind, "frame": frame("frame"), "x": round(num("x"), 2), "y": round(num("y"), 2),
           "frame2": None, "x2": None, "y2": None, "blind": bool(label.get("blind", False)),
           "created": dt.datetime.now().replace(microsecond=0).isoformat()}
    if pair:
        row.update(frame2=frame("frame2"), x2=round(num("x2"), 2), y2=round(num("y2"), 2))
        if kind == "head" and row["frame2"] != row["frame"]:
            raise ValueError("a head label needs both ends in the same frame")
        if row["frame2"] == row["frame"] and math.hypot(row["x2"] - row["x"], row["y2"] - row["y"]) < 1:
            raise ValueError("the two points are the same point")
    rows = read_review(video_id)
    row["id"] = max((r["id"] for r in rows), default=0) + 1
    _write_review(video_id, rows + [row])
    return row


def delete_review(video_id: str, label_id: int) -> bool:
    rows = read_review(video_id)
    keep = [r for r in rows if r["id"] != label_id]
    if len(keep) == len(rows):
        return False
    _write_review(video_id, keep)
    return True


TRACKING_FILES = ("detections.h5", "tracks.h5", "classes.npz", "skeletons.h5", "headtail.h5")


def tracked(video_id: str) -> bool:
    d = meta.outputs_root() / "pipeline" / video_id
    return all((d / f).exists() for f in TRACKING_FILES)


def _review_bundle(video_id: str) -> dict[str, Any]:
    from openwormlabs.headtail import load_headtail
    from openwormlabs.skeleton import load_skeletons
    from openwormlabs.track import load_tracks

    d = meta.outputs_root() / "pipeline" / video_id
    with h5py.File(d / "detections.h5", "r") as f:
        D = {"det": f["det"][:], "masks": f["masks"][:]}
    return {"D": D, "H": load_headtail(d / "headtail.h5"), "skel": load_skeletons(d / "skeletons.h5")["skel"],
            "det_track": load_tracks(d / "tracks.h5")["det_track"],
            "track_class": np.load(d / "classes.npz")["track_class"]}


def det_at(D: dict[str, Any], f: int, x: float, y: float, tol: float = POINT_TOL_PX) -> int | None:
    """Index of the detection in frame f whose mask lies closest to (x, y), within tol px; None if there is none."""
    from openwormlabs.detect import det_mask

    det = D["det"]
    best, best_d = None, tol
    for i in np.flatnonzero(det["frame"] == f):
        r = det[i]
        if not (r["x0"] - tol <= x <= r["x0"] + r["w"] + tol and r["y0"] - tol <= y <= r["y0"] + r["h"] + tol):
            continue
        yy, xx = np.nonzero(det_mask(D, i))
        dist = float(np.min(np.hypot(xx + r["x0"] - x, yy + r["y0"] - y))) if len(xx) else np.inf
        if dist <= best_d:
            best, best_d = int(i), dist
    return best


def score_review(video_ids: list[str] | None = None) -> dict[str, Any]:
    """How often the CURRENT pipeline agrees with the review labels. Head/tail is counted once per head/tail run
    (several labels on one run are one decision; majority, ties not scored), overall and for blind labels only."""
    from openwormlabs.bench import wilson

    root = labels_root() / "review"
    vids = video_ids if video_ids is not None else sorted(p.stem for p in root.glob("*.csv"))
    runs: dict[str, dict[tuple, list[bool]]] = {"all": {}, "blind": {}}
    pairs = {k: {"labels": 0, "scored": 0, "agree": 0} for k in ("same", "different", "notworm")}
    n_head, head_unscored, n_videos, untracked = 0, 0, 0, []
    for vid in vids:
        rows = read_review(vid)
        if not rows:
            continue
        if not tracked(vid):  # labels can exist before (or without) this computer's pipeline outputs
            untracked.append(vid)
            continue
        n_videos += 1
        B = _review_bundle(vid)
        for r in rows:
            if r["kind"] == "head":
                n_head += 1
                hit = head_at(B["D"]["det"], B["H"], B["skel"], r["frame"], (r["x"], r["y"]), (r["x2"], r["y2"]))
                if hit is None:
                    head_unscored += 1
                    continue
                for key in ("all", "blind") if r["blind"] else ("all",):
                    runs[key].setdefault((vid, hit[2]), []).append(hit[0] == "A")
                continue
            c = pairs[r["kind"]]
            c["labels"] += 1
            i = det_at(B["D"], r["frame"], r["x"], r["y"])
            if r["kind"] == "notworm":
                if i is not None:
                    c["scored"] += 1
                    c["agree"] += int(bytes(B["track_class"][B["det_track"][i]]) not in (b"worm", b"immobile"))
                continue
            j = det_at(B["D"], r["frame2"], r["x2"], r["y2"])
            if i is not None and j is not None:
                c["scored"] += 1
                same = bool(B["det_track"][i] == B["det_track"][j])
                c["agree"] += int(same if r["kind"] == "same" else not same)
    out: dict[str, Any] = {"videos": n_videos, "videos_not_tracked": untracked, "head_labels": n_head,
                           "head_labels_not_scored": head_unscored}
    for key, rr in runs.items():
        decided = [sum(v) > len(v) / 2 for v in rr.values() if sum(v) * 2 != len(v)]
        k = int(sum(decided))
        out[f"head_{key}"] = {"runs": len(decided), "correct": k, "accuracy": k / len(decided) if decided else None,
                              "ci95": wilson(k, len(decided)) if decided else None}
    for kind, c in pairs.items():
        out[kind] = {**c, "agreement": c["agree"] / c["scored"] if c["scored"] else None}
    return out


def write_review_report(out: dict[str, Any]) -> Path:
    rep = meta.outputs_root() / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "review_labels.json").write_text(json.dumps(out, indent=1))

    def pct(x):
        return "" if x is None else f"{100 * x:.1f}%"

    lines = ["# Pipeline versus review labels", "",
             f"{out['videos']} videos with labels. The pipeline is the current output in outputs/pipeline.", "",
             *([f"Not tracked yet, so not scored: {', '.join(out['videos_not_tracked'])}.", ""] if out["videos_not_tracked"] else []),
             "| check | labels | scored | pipeline agrees | agreement |", "|---|---|---|---|---|"]
    for key, name in (("head_all", "head/tail (runs, all labels)"), ("head_blind", "head/tail (runs, blind labels)")):
        h = out[key]
        ci = f" (95% CI {pct(h['ci95'][0])} to {pct(h['ci95'][1])})" if h["ci95"] else ""
        lines.append(f"| {name} | {out['head_labels']} | {h['runs']} | {h['correct']} | {pct(h['accuracy'])}{ci} |")
    for kind, name in (("same", "same worm (identity kept)"), ("different", "different worms (no switch)"),
                       ("notworm", "not a worm (excluded)")):
        c = out[kind]
        lines.append(f"| {name} | {c['labels']} | {c['scored']} | {c['agree']} | {pct(c['agreement'])} |")
    lines += ["", "Head/tail labels count once per head/tail run. A label is not scored when no current detection "
              "matches it, or (head/tail) when the pipeline makes no head call there."]
    (rep / "review_labels.md").write_text("\n".join(lines) + "\n")
    return rep / "review_labels.md"


def main(argv: list[str]) -> None:
    if argv[:1] == ["export"]:
        n = int(argv[argv.index("--n") + 1]) if "--n" in argv else 240
        seed = int(argv[argv.index("--seed") + 1]) if "--seed" in argv else 0
        print(export(n, seed))
    elif argv[:1] == ["score"]:
        if (meta.outputs_root() / "label_queue" / "headtail" / "key.json").exists() and (labels_root() / "headtail_labels.csv").exists():
            print(json.dumps(score(), indent=1))
        print(write_review_report(score_review()))
    elif argv[:1] == ["review"]:
        print(write_review_report(score_review()))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
