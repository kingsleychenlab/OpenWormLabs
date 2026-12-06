"""Stage 3: frame-to-frame linking with stable IDs; merges and splits are flagged, never guessed.

Per frame, active tracks (seen within `max_gap_frames`) are matched to detections in the same region (well)
by the Hungarian algorithm on predicted-centroid distance, gated at `gate_sqrt_area` x sqrt(track area)
(~0.6 body length for a 12:1 worm). After matching:
  * MERGE: a detection that holds the predicted centroid of a second recently seen track and whose area is
    >= `merge_area_factor` x the matched track's area ends BOTH tracks (end='merge') and starts a new track
    flagged `merged` (a blob of >= 2 worms). Blob frames get no skeleton and no features.
  * SPLIT: when a blob track's detection is replaced by >= 2 detections, the blob ends (end='split') and new
    tracks start (start='split'). Identities across a merge are NOT carried over (see `links`, which records
    which tracks entered and left each blob, for later identity resolution with stated confidence).
  * AREA GATE: a single-worm track may only take a detection between 1/area_gate_down and area_gate_up times its
    recent area (another worm joining roughly doubles it); blob tracks are exempt.
  * Unmatched detections start tracks; tracks unmatched for > max_gap frames end ('lost').
Identity is never carried across a flagged merge, but merges can be MISSED (e.g. a small worm touching a large one,
or worms that already touch when first seen): such detections hold two worms under one ID. The synthetic benchmark
(bench_tracking) measures how often.
Each track gets a static test afterwards (centroid hardly moves during the whole track): static objects
(fibres, debris, or immobile worms) are flagged and excluded from behaviour statistics.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

from openwormlabs import meta
from openwormlabs.config import load_config
from openwormlabs.detect import load_detections


@dataclass
class Track:
    id: int
    region: int
    start: int
    start_reason: str
    merged: bool = False
    frames: list[int] = field(default_factory=list)
    dets: list[int] = field(default_factory=list)
    cy: list[float] = field(default_factory=list)
    cx: list[float] = field(default_factory=list)
    areas: list[float] = field(default_factory=list)
    sf: list[float] = field(default_factory=list)  # per-detection static fraction
    end_reason: str = "video_end"
    parents: list[int] = field(default_factory=list)
    children: list[int] = field(default_factory=list)

    @property
    def last_frame(self) -> int:
        return self.frames[-1]

    def area_ref(self) -> float:
        return float(np.median(self.areas[-15:]))

    def is_static(self) -> bool:
        """Recent detections coincide with a dark object of the temporal-median image (debris/fibre/immobile)."""
        v = [x for x in self.sf[-15:] if np.isfinite(x)]
        return bool(v) and float(np.median(v)) >= 0.5

    def predict(self, frame: int, max_v: float) -> np.ndarray:
        p = np.array([self.cy[-1], self.cx[-1]])
        if len(self.frames) >= 3:
            k = min(len(self.frames) - 1, 4)
            dt = self.frames[-1] - self.frames[-1 - k]
            v = (p - np.array([self.cy[-1 - k], self.cx[-1 - k]])) / max(dt, 1)
            sp = np.linalg.norm(v)
            if sp > max_v:
                v *= max_v / sp
            p = p + v * (frame - self.frames[-1])
        return p


def link(det: np.ndarray, p: dict[str, Any]) -> tuple[list[Track], np.ndarray]:
    """Link detections (structured array). Returns tracks and det -> track id (-1 = none)."""
    det_track = -np.ones(len(det), np.int64)
    tracks: list[Track] = []
    active: list[Track] = []
    by_frame: dict[int, list[int]] = defaultdict(list)
    for i in np.argsort(det["frame"], kind="stable"):
        by_frame[int(det["frame"][i])].append(int(i))
    gate_k, max_gap = p["gate_sqrt_area"], p["max_gap_frames"]
    max_v_k = p["max_speed_sqrt_area"]
    bbox = lambda i, m=0: (det["y0"][i] - m, det["x0"][i] - m, det["y0"][i] + det["h"][i] + m, det["x0"][i] + det["w"][i] + m)
    inside = lambda pt, bb: bb[0] <= pt[0] <= bb[2] and bb[1] <= pt[1] <= bb[3]

    def box_overlap(j_prev: int, i: int) -> float:
        """Fraction of detection j_prev's box covered by detection i's box (robust to centroid jitter of
        thrashing worms, where velocity prediction overshoots)."""
        a, b = bbox(j_prev), bbox(i)
        ih = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        iw = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return ih * iw / max(1, (a[2] - a[0]) * (a[3] - a[1]))

    def add(t: Track, i: int, f: int) -> None:
        t.frames.append(f); t.dets.append(i); t.cy.append(float(det["cy"][i])); t.cx.append(float(det["cx"][i]))
        t.areas.append(float(det["area"][i]))
        t.sf.append(float(det["static_frac"][i]) if "static_frac" in det.dtype.names else np.nan)
        det_track[i] = t.id

    def start(i: int, f: int, reason: str, merged: bool = False, parents: list[Track] = ()) -> Track:
        t = Track(id=len(tracks), region=int(det["region"][i]), start=f, start_reason=reason, merged=merged,
                  parents=[o.id for o in parents])
        for o in parents:
            o.children.append(t.id)
        tracks.append(t)
        active.append(t)
        add(t, i, f)
        return t

    def single_areas(t: Track, depth: int = 0) -> list[float]:
        """Areas of the single-worm tracks a blob descends from (through earlier blobs)."""
        out: list[float] = []
        for q in t.parents:
            o = tracks[q]
            if not o.frames:
                continue
            if o.merged and depth < 20:
                out += single_areas(o, depth + 1)
            elif not o.merged:
                out.append(o.area_ref())
        return out

    def end(t: Track, reason: str) -> None:
        t.end_reason = reason
        if t in active:
            active.remove(t)

    for f in sorted(by_frame):
        for t in list(active):
            if f - t.last_frame > max_gap + 1:
                end(t, "lost")
        ids = by_frame[f]
        cand = list(active)
        preds = {t.id: t.predict(f, max_v_k * np.sqrt(t.area_ref())) for t in cand}
        assigned: dict[int, Track] = {}
        if cand:
            ida = np.array(ids)
            P = np.array([preds[t.id] for t in cand])
            G = np.array([gate_k * np.sqrt(t.area_ref()) * (1 + 0.25 * (f - t.last_frame - 1)) for t in cand])
            Rg = np.array([t.region for t in cand])
            D = np.hypot(P[:, 0, None] - det["cy"][ida][None, :], P[:, 1, None] - det["cx"][ida][None, :])
            ok = (D <= G[:, None]) & (Rg[:, None] == det["region"][ida][None, :])
            # area consistency for single-worm tracks (blobs may grow/shrink as members join/leave): a track may not
            # take a detection more than area_gate_up x or less than 1/area_gate_down x its recent area
            A = np.array([t.area_ref() for t in cand])
            Mg = np.array([t.merged for t in cand])
            ratio = det["area"][ida][None, :] / A[:, None]
            ok &= Mg[:, None] | ((ratio <= p["area_gate_up"]) & (ratio >= 1.0 / p["area_gate_down"]))
            rows_ok = np.flatnonzero(ok.any(1))
            cols_ok = np.flatnonzero(ok.any(0))
            if len(rows_ok) and len(cols_ok):
                sub = np.where(ok[np.ix_(rows_ok, cols_ok)], D[np.ix_(rows_ok, cols_ok)], 1e12)
                rr, cc = linear_sum_assignment(sub)
                for a, b in zip(rr, cc):
                    if sub[a, b] < 1e12:
                        assigned[ids[cols_ok[b]]] = cand[rows_ok[a]]
        taken = {t.id for t in assigned.values()}
        lonely = [t for t in cand if t.id not in taken and t.last_frame == f - 1]  # just lost their match
        # MERGE: a detection holding the predictions of >= 2 recent MOVING tracks, with an area of at least
        # merge_sum_frac x their summed areas. Static objects (debris) are never merge partners; a worm touching
        # SMALL debris keeps its ID (skeleton frames get flagged by shape), but contact with a large object can end
        # the ID through the area gate or the post-hoc contact rule (split_contact_episodes).
        for i in ids:
            t = assigned.get(i)
            bb = bbox(i, 2)
            a_i = float(det["area"][i])

            def established(o: Track) -> bool:
                # a fragment of the same worm (young, small piece) must not count as a second worm
                return (not o.is_static() and len(o.frames) >= p["merge_min_frames"]
                        and o.area_ref() >= p["merge_min_area_frac"] * a_i)

            partners = [o for o in lonely if o.region == det["region"][i] and established(o)
                        and (inside(preds[o.id], bb) or box_overlap(o.dets[-1], i) >= 0.5)]
            members = ([t] if t is not None and established(t) else []) + partners
            if len(members) < 2:
                continue
            if det["area"][i] < p["merge_sum_frac"] * sum(o.area_ref() for o in members):
                continue
            assigned.pop(i, None)
            for o in members:
                end(o, "merge")
            parents = list(members)
            if t is not None and t not in members:  # matched but not established (young/fragment): still a parent
                end(t, "merge")
                parents.append(t)
            lonely = [o for o in lonely if o not in partners]
            start(i, f, "merge", merged=True, parents=parents)
        # SPLIT: a blob whose old box now holds >= 2 detections
        free = [i for i in ids if i not in assigned and det_track[i] < 0]
        for i, t in list(assigned.items()):
            if not t.merged:
                continue
            j0 = t.dets[-1]
            bb = bbox(j0, int(0.5 * np.sqrt(t.area_ref())))
            pieces = [j for j in free if det["region"][j] == t.region and inside((det["cy"][j], det["cx"][j]), bb)
                      and not (det["static_frac"][j] >= 0.5)]
            if not pieces:
                continue
            del assigned[i]
            end(t, "split")
            # a piece that still holds >= 2 worms stays a blob: at least merge_sum_frac x the two smallest members
            # together AND at least split_blob_factor x the largest member (a big worm alone fails the second test)
            ma = sorted(single_areas(t))
            for j in [i] + pieces:
                a_j = float(det["area"][j])
                still = len(ma) >= 2 and a_j >= p["merge_sum_frac"] * (ma[0] + ma[1]) and a_j >= p["split_blob_factor"] * ma[-1]
                start(j, f, "split", merged=still, parents=[t])
            free = [j for j in free if j not in pieces]
        for i, t in assigned.items():
            add(t, i, f)
        for i in ids:
            if det_track[i] < 0:
                start(i, f, "new")
    return tracks, det_track


FIELDS = ("frames", "dets", "cy", "cx", "areas", "sf")


def split_contact_episodes(tracks: list[Track], det_track: np.ndarray, det: np.ndarray, p: dict[str, Any],
                           fps: float) -> list[Track]:
    """Post-hoc identity safety. In a single-worm track, frames whose area stays >= contact_ratio x the track's median
    area for >= contact_min_frames are a CONTACT episode: another worm or a large object joined and the merge was
    missed. (A two-level rule that also caught tracks BORN on touching pairs removed all synthetic swaps but flagged so
    many single worms that recall fell to 0.81-0.85 on VALIDATION, so it was rejected.) The track is cut into pieces: the first piece keeps the ID, every later piece gets a new
    ID (identity after a contact is not guessed), and contact pieces are merged blobs."""
    out = list(tracks)
    for t in list(tracks):
        if t.merged or len(t.frames) < 2 * p["contact_min_frames"]:
            continue
        a = np.array(t.areas, float)
        hi = a >= p["contact_ratio"] * float(np.median(a))
        eps = [(s0, s1) for s0, s1 in _true_runs(hi) if s1 - s0 >= p["contact_min_frames"]]
        if not eps:
            continue
        cuts = sorted({0, len(a)} | {x for e in eps for x in e})
        in_ep = lambda s0: any(e0 <= s0 < e1 for e0, e1 in eps)
        pieces = [(s0, s1, in_ep(s0)) for s0, s1 in zip(cuts[:-1], cuts[1:])]
        data = {k: list(getattr(t, k)) for k in FIELDS}
        old_end, old_children = t.end_reason, list(t.children)
        s0, s1, blob = pieces[0]
        for k in FIELDS:
            setattr(t, k, data[k][s0:s1])
        t.merged, t.end_reason, t.children = blob, "contact", []
        prev = t
        for s0, s1, blob in pieces[1:]:
            nt = Track(id=len(out), region=t.region, start=data["frames"][s0], start_reason="contact", merged=blob,
                       parents=[prev.id])
            for k in FIELDS:
                setattr(nt, k, data[k][s0:s1])
            for i in nt.dets:
                det_track[i] = nt.id
            prev.children.append(nt.id)
            out.append(nt)
            prev = nt
        prev.end_reason, prev.children = old_end, old_children
        for c in old_children:
            out[c].parents = [prev.id if q == t.id else q for q in out[c].parents]
    return out


def _true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def static_flags(tracks: list[Track], p: dict[str, Any], fps: float) -> dict[int, bool]:
    """Static = over the whole track (>= min duration) the centroid stays within `static_disp_sqrt_area`
    x sqrt(area) of its median position (95th percentile distance)."""
    out = {}
    for t in tracks:
        if len(t.frames) < p["static_min_s"] * fps:
            out[t.id] = False
            continue
        c = np.c_[t.cy, t.cx]
        d = np.linalg.norm(c - np.median(c, 0), axis=1)
        out[t.id] = bool(np.percentile(d, 95) < p["static_disp_sqrt_area"] * np.sqrt(np.median(t.areas)))
    return out


def write_tracks(path, tracks: list[Track], det_track: np.ndarray, static: dict[int, bool], attrs: dict[str, Any]) -> None:
    rows = []
    for t in tracks:
        if not t.frames:
            continue
        rows.append((t.id, t.region, t.frames[0], t.frames[-1], len(t.frames), t.start_reason, t.end_reason, t.merged,
                     static.get(t.id, False), float(np.median(t.areas)), json.dumps(t.parents), json.dumps(t.children)))
    dt = np.dtype([("id", "i4"), ("region", "i2"), ("first", "i4"), ("last", "i4"), ("n", "i4"), ("start", "S12"),
                   ("end", "S12"), ("merged", "?"), ("static", "?"), ("area", "f4"), ("parents", "S64"), ("children", "S64")])
    with h5py.File(path, "w") as f:
        f.create_dataset("tracks", data=np.array(rows, dtype=dt))
        f.create_dataset("det_track", data=det_track, compression="gzip")
        for k, v in attrs.items():
            f.attrs[k] = json.dumps(v) if not isinstance(v, (int, float, str)) else v


def load_tracks(path) -> dict[str, Any]:
    with h5py.File(path, "r") as f:
        return {"tracks": f["tracks"][:], "det_track": f["det_track"][:], "attrs": {k: f.attrs[k] for k in f.attrs}}


def run(video_id: str) -> dict[str, Any]:
    m = meta.get(video_id)
    p = load_config("pipeline")["track"]
    d = meta.stage_dir(video_id)
    D = load_detections(d / "detections.h5")
    tracks, det_track = link(D["det"], p)
    tracks = split_contact_episodes(tracks, det_track, D["det"], p, float(m.nominal_fps))
    static = static_flags(tracks, p, float(m.nominal_fps))
    write_tracks(d / "tracks.h5", tracks, det_track, static, {"video_id": video_id, "params": p})
    live = [t for t in tracks if t.frames]
    info = {"video_id": video_id, "n_tracks": len(live), "n_merged": sum(t.merged for t in live),
            "n_static": sum(static.values()), "ends": dict(sorted(_count(t.end_reason for t in live).items())),
            "n_tracks_ge_10s": sum(len(t.frames) >= 10 * float(m.nominal_fps) and not t.merged for t in live)}
    (d / "track.json").write_text(json.dumps(info, indent=1))
    return info


def _count(it) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for x in it:
        out[x] += 1
    return out


def main(argv: list[str]) -> None:
    from openwormlabs.parallel import run_many
    run_many(run, argv, "track")


if __name__ == "__main__":
    main(sys.argv[1:])
