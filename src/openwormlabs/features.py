"""Stage 6: per-frame kinematics, behaviour states and per-track features.

Definitions follow Yemini et al. 2013 (Nat Methods 10:877) as documented by the OpenWorm analysis toolbox
(docs/feature_descriptions: Locomotion.md, Posture.md, Path.md, which quote the Yemini supplement), except
where marked [OURS]. Thrashing follows Buckingham & Sattelle 2009 (BMC Neurosci 10:84): "a single thrash was
defined as a complete change in the direction of bending at the mid body".

Body parts on the 49-point head-first skeleton (0-based; Yemini fractions 1/6, 1/6, 1/3, 1/6, 1/6):
head 0-7, neck 8-15, midbody 16-32, hips 33-40, tail 41-48; head tip 0-3, tail tip 45-48.

Time is container pts (seconds): velocities, accelerations, frequencies and crossing-rate exposures use timestamp
differences. Window sizes and minimum state durations are set in frames from the nominal rate, which assumes evenly
spaced frames (variable-frame-rate videos would need them converted). Lengths are px, body lengths (BL = the track's
median skeleton length) and,
where a calibration exists (a scale line in the setup, or the 9 mm well pitch of swimming plates), mm. Frames without a good skeleton are NaN; nothing is
interpolated. Direction-dependent quantities use only frames whose head/tail confidence >= min_head_conf.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import contextlib
import warnings

import h5py
import numpy as np

from openwormlabs import meta
from openwormlabs.config import load_config

@contextlib.contextmanager
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


PARTS = {"head": slice(0, 8), "neck": slice(8, 16), "midbody": slice(16, 33), "hips": slice(33, 41),
         "tail": slice(41, 49)}
STATE_CODES = {"other": 0, "forward": 1, "backward": 2, "paused": 3, "turn": 4}


# ------------------------------------------------------------------------------- posture


def bend_angles(sk: np.ndarray, edge: int = 4) -> np.ndarray:
    """Signed supplementary bend angle (deg) at each point using edges of `edge` points (~1/12 of 49 points;
    Yemini: edges of 1/12 of the chain-code length). Straight = 0, folded back = +-180. (T,49,2)->(T,49)."""
    T = sk.shape[0]
    out = np.full((T, 49), np.nan)
    a = sk[:, edge:49 - edge] - sk[:, 0:49 - 2 * edge]
    b = sk[:, 2 * edge:49] - sk[:, edge:49 - edge]
    ang = np.arctan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], np.sum(a * b, -1))
    out[:, edge:49 - edge] = np.degrees(ang)
    return out


def tangent_angles(sk: np.ndarray) -> np.ndarray:
    d = np.diff(sk, axis=1)
    a = np.unwrap(np.arctan2(d[..., 1], d[..., 0]), axis=1)
    return a - a.mean(1, keepdims=True)


def curvature_bl(sk: np.ndarray, length: np.ndarray) -> np.ndarray:
    """Curvature (1/BL) at the 47 interior joints: turning angle / segment length x body length."""
    d = np.diff(sk, axis=1)
    a = np.unwrap(np.arctan2(d[..., 1], d[..., 0]), axis=1)
    seg = np.linalg.norm(d, axis=-1)
    ds = 0.5 * (seg[:, 1:] + seg[:, :-1])
    return np.diff(a, axis=1) / np.maximum(ds, 1e-9) * length[:, None]


def max_amplitude_ratio(sk: np.ndarray) -> np.ndarray:
    """Yemini 'max amplitude' (Cronin 2005): extent perpendicular to the principal axis, / length."""
    out = np.full(len(sk), np.nan)
    for k, s in enumerate(sk):
        if not np.isfinite(s).all():
            continue
        c = s - s.mean(0)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        y = c @ vt[1]
        L = np.linalg.norm(np.diff(s, axis=0), axis=1).sum()
        out[k] = np.ptp(y) / L
    return out


# ------------------------------------------------------------------------------- motion


def windowed_velocity(pos: np.ndarray, t: np.ndarray, frames: np.ndarray, half_s: float, fps: float) -> np.ndarray:
    """Velocity (units/s) from the positions half_s before and after each frame (Yemini: 1/2 s window).
    pos (T,2) on the track's frame grid (NaN where missing). Only exact frame offsets are used."""
    h = max(1, int(round(half_s * fps)))
    v = np.full_like(pos, np.nan)
    if len(pos) > 2 * h:
        dp = pos[2 * h:] - pos[:-2 * h]
        dt = (t[2 * h:] - t[:-2 * h])[:, None]
        v[h:-h] = dp / dt
    return v


def signed_speed(v: np.ndarray, body_dir: np.ndarray) -> np.ndarray:
    """|v| signed negative when moving toward the tail (angle to head direction > 90 deg)."""
    sp = np.linalg.norm(v, axis=1)
    dot = np.sum(v * body_dir, axis=1)
    return np.where(dot >= 0, sp, -sp)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) of True runs."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def motion_states(speed_bl: np.ndarray, pos_bl: np.ndarray, fps: float, p: dict[str, Any]) -> np.ndarray:
    """Yemini motion states from signed midbody speed in BL/s. Forward: speed >= 5% L/s in each frame for
    > 0.5 s, travelling >= 5% L; backward likewise with negative speed; paused: |speed| <= 2.5% L/s for > 0.5 s.
    Interruptions <= 0.25 s are bridged. Returns codes (0 other, 1 forward, 2 backward, 3 paused)."""
    T = len(speed_bl)
    out = np.zeros(T, np.int8)
    gap = int(np.floor(p["max_interrupt_s"] * fps + 1e-9))
    min_len = p["min_state_s"] * fps
    finite = np.isfinite(speed_bl)
    for code, cond in ((1, speed_bl >= p["move_bl_s"]), (2, speed_bl <= -p["move_bl_s"]),
                       (3, np.abs(speed_bl) <= p["pause_bl_s"])):
        c = cond & finite
        # bridge short interruptions
        runs = _runs(c)
        merged = []
        for a, b in runs:
            if merged and a - merged[-1][1] <= gap:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        for a, b in merged:
            if b - a <= min_len:
                continue
            if code in (1, 2):
                seg = pos_bl[a:b]
                ok = np.isfinite(seg).all(1)
                if ok.sum() < 2:
                    continue
                s2 = seg[ok]
                if np.linalg.norm(s2[-1] - s2[0]) < p["min_travel_bl"]:
                    continue
            out[a:b] = np.where(out[a:b] == 0, code, out[a:b])
    return out


def turn_events(sk: np.ndarray, coil: np.ndarray, good_any: np.ndarray, fps: float, p: dict[str, Any]) -> tuple[np.ndarray, int, int]:
    """[OURS] Turns from the end-to-end distance of the skeleton (deep bends), replacing the Yemini thirds rule
    (implemented first: in our data a normally propagating bend passes head -> mid -> tail third and satisfied
    it every cycle, giving ~2 omegas/min). omega: end-to-end distance < omega_e2e_bl x L for >= min_state_s, or a
    transient coil (no usable skeleton because the body touches itself) lasting min_coil_s..max_coil_s and
    bounded by uncoiled frames; upsilon: omega_e2e_bl <= e2e < upsilon_e2e_bl for >= min_state_s.
    Returns per-frame turn mask (omega frames), n_omega, n_upsilon."""
    T = len(sk)
    L = np.nansum(np.linalg.norm(np.diff(sk, axis=1), axis=2), axis=1)
    e2e = np.linalg.norm(sk[:, 0] - sk[:, -1], axis=1) / np.where(L > 0, L, np.nan)
    turn = np.zeros(T, bool)
    n_om = n_up = 0
    min_n = p["min_state_s"] * fps
    e = np.nan_to_num(e2e, nan=1.0)
    # each deep-bend episode (e2e < upsilon threshold) is counted ONCE: omega if it contains >= min_state_s below
    # the omega threshold (those frames are the turn state), else upsilon
    for a, b in _runs(e < p["upsilon_e2e_bl"]):
        deep = [(c, d) for c, d in _runs(e[a:b] < p["omega_e2e_bl"]) if d - c >= min_n]
        if deep:
            n_om += 1
            for c, d in deep:
                turn[a + c: a + d] = True
        elif b - a >= min_n:
            n_up += 1
    for a, b in _runs(coil):
        dur = (b - a) / fps
        bounded = a > 0 and b < T and good_any[:a].any() and good_any[b:].any()
        if p["min_coil_s"] <= dur <= p["max_coil_s"] and bounded:
            turn[a:b] = True
            n_om += 1
    return turn, n_om, n_up


def dominant_frequency(x: np.ndarray, t: np.ndarray, fmin: float, fmax: float, min_s: float) -> tuple[float, float]:
    """Power-weighted mean of per-segment FFT peak frequencies over finite segments >= min_s (Hz), and
    the total segment duration used. Segments are mean-subtracted and Hann-windowed (time step = median timestamp
    interval of the segment)."""
    freqs, wts = [], []
    for a, b in _runs(np.isfinite(x)):
        if b - a < 4:
            continue
        dur = t[b - 1] - t[a]
        if dur < min_s:
            continue
        seg = x[a:b] - np.mean(x[a:b])
        dt = np.median(np.diff(t[a:b]))
        n = len(seg)
        F = np.abs(np.fft.rfft(seg * np.hanning(n), n=max(n, 4 * n))) ** 2
        f = np.fft.rfftfreq(max(n, 4 * n), dt)
        ok = (f >= fmin) & (f <= fmax)
        if not ok.any():
            continue
        k = np.flatnonzero(ok)[np.argmax(F[ok])]
        freqs.append(f[k])
        wts.append(dur)
    if not freqs:
        return float("nan"), 0.0
    return float(np.average(freqs, weights=wts)), float(np.sum(wts))


def sign_changes(x: np.ndarray, hyst: float, min_len: int = 1, t: np.ndarray | None = None) -> tuple[int, int, float]:
    """Sign changes of x with hysteresis (from > +hyst to < -hyst or back) within finite runs of >= min_len
    samples. Counting starts once a sign is established in a run, and exposure is measured from that point, so
    short runs do not bias the rate down. Returns (count, exposure in samples, exposure in seconds from the
    timestamps t, or nan without t). Exposure in seconds = sum over runs of (t_last - t_start + one median frame
    interval)."""
    n, tot, tot_s = 0, 0, 0.0
    dt = float(np.median(np.diff(t))) if t is not None and len(t) > 1 else np.nan
    for a, b in _runs(np.isfinite(x)):
        if b - a < min_len:
            continue
        state, start = 0, None
        for k, v in enumerate(x[a:b]):
            s = 1 if v > hyst else (-1 if v < -hyst else 0)
            if s and state and s != state:
                n += 1
            if s:
                if start is None:
                    start = k
                state = s
        if start is not None:
            tot += (b - a) - start
            if t is not None:
                tot_s += float(t[b - 1] - t[a + start]) + dt
    return n, tot, (tot_s if t is not None else float("nan"))


def sparc(speed: np.ndarray, fs: float, fc: float = 10.0, amp_th: float = 0.05, padlevel: int = 4) -> float:
    """Spectral arc length (Balasubramanian et al. 2015, J NeuroEng Rehabil 12:112) of a speed profile.
    More negative = less smooth. [OURS] applied to windows of continuous locomotion, not single reaches."""
    n = len(speed)
    nfft = int(2 ** (np.ceil(np.log2(n)) + padlevel))
    f = np.arange(nfft) * fs / nfft
    M = np.abs(np.fft.fft(speed, nfft))
    if M.max() == 0:
        return float("nan")
    M = M / M.max()
    sel = f <= min(fc, fs / 2)
    f, M = f[sel], M[sel]
    above = np.flatnonzero(M >= amp_th)
    if len(above) < 2:
        return float("nan")
    f, M = f[: above[-1] + 1], M[: above[-1] + 1]
    df = np.diff(f) / (f[-1] - f[0])
    dM = np.diff(M)
    return float(-np.sum(np.sqrt(df ** 2 + dM ** 2)))


# ------------------------------------------------------------------------------- per track


def track_timeseries(frames: np.ndarray, t: np.ndarray, skel: np.ndarray, flags: np.ndarray, head_first: np.ndarray,
                     p_head: np.ndarray, length_px: float, fps: float, p: dict[str, Any]) -> dict[str, np.ndarray]:
    """Per-frame quantities on a regular frame grid from the track's first to last frame."""
    f0, f1 = int(frames[0]), int(frames[-1])
    n = f1 - f0 + 1
    pos = frames - f0
    grid_t = np.full(n, np.nan)
    grid_t[pos] = t
    # fill missing times from the nominal rate only for the time axis of absent frames (no data is created)
    miss = ~np.isfinite(grid_t)
    if miss.any():
        grid_t[miss] = np.interp(np.flatnonzero(miss), pos, t)
    sk = np.full((n, 49, 2), np.nan)
    good = (flags == 0) & np.isfinite(skel[:, 0, 0])
    oriented = good & (head_first != 0) & (np.nan_to_num(p_head) >= p["min_head_conf"])
    s = skel.copy()
    s[head_first == -1] = s[head_first == -1][:, ::-1]
    sk[pos[good]] = s[good]
    ori = np.zeros(n, bool)
    ori[pos[oriented]] = True
    coil = np.zeros(n, bool)
    from openwormlabs.skeleton import HOLES, SHORT
    coil[pos[(flags & (HOLES | SHORT)) > 0]] = True
    mid = sk[:, PARTS["midbody"]].mean(1)
    head_c, tail_c = sk[:, PARTS["head"]].mean(1), sk[:, PARTS["tail"]].mean(1)
    body_dir = head_c - tail_c
    v = windowed_velocity(mid, grid_t, np.arange(n), p["velocity_half_window_s"], fps)
    speed_abs = np.linalg.norm(v, axis=1) / length_px
    # direction needs the head at both window ends and now
    h = max(1, int(round(p["velocity_half_window_s"] * fps)))
    ori_ok = np.zeros(n, bool)
    if n > 2 * h:
        ori_ok[h:-h] = ori[h:-h] & ori[:-2 * h] & ori[2 * h:]
    ss = signed_speed(v, body_dir) / length_px
    ss[~ori_ok] = np.nan
    acc = np.full(n, np.nan)
    if n > 2 * h:
        acc[h:-h] = (ss[2 * h:] - ss[:-2 * h]) / (grid_t[2 * h:] - grid_t[:-2 * h])
    states = motion_states(ss, mid / length_px, fps, p)
    ba = bend_angles(sk)
    # body thirds (points 0-15, 16-32, 33-48); bend angles exist for points 4-44
    with np.errstate(all="ignore"), _quiet():
        thirds = np.c_[np.nanmean(ba[:, 4:16], 1), np.nanmean(ba[:, 16:33], 1), np.nanmean(ba[:, 33:45], 1)]
    turn, n_omega, n_ups = turn_events(sk, coil, np.isfinite(sk[:, 0, 0]), fps, p)
    states = np.where(turn, STATE_CODES["turn"], states).astype(np.int8)
    return {"frame": np.arange(f0, f1 + 1), "t": grid_t, "skel": sk, "mid": mid, "speed_abs_bl": speed_abs,
            "speed_bl": ss, "acc_bl": acc, "state": states, "bend": ba, "thirds": thirds, "oriented": ori,
            "coil": coil, "n_omega": n_omega, "n_upsilon": n_ups}


def bouts(states: np.ndarray, t: np.ndarray) -> list[tuple[int, float, float]]:
    """(state, start_s, duration_s) of maximal runs of equal state (including 'other')."""
    out = []
    a = 0
    for k in range(1, len(states) + 1):
        if k == len(states) or states[k] != states[a]:
            out.append((int(states[a]), float(t[a]), float(t[k - 1] - t[a] + np.median(np.diff(t)) if len(t) > 1 else 0)))
            a = k
    return out


def crawl_features(ts: dict[str, np.ndarray], length_px: float, fps: float, mm_per_px: float | None,
                   p: dict[str, Any]) -> dict[str, float]:
    t, st = ts["t"], ts["state"]
    dur = float(t[-1] - t[0] + 1 / fps)
    F: dict[str, float] = {"duration_s": dur, "length_px": length_px}
    valid = np.isfinite(ts["speed_abs_bl"])
    F["frac_frames_skeleton"] = float(np.mean(np.isfinite(ts["skel"][:, 0, 0])))
    F["frac_frames_oriented"] = float(np.mean(ts["oriented"]))
    sp = ts["speed_abs_bl"][valid]
    ssd = ts["speed_bl"][np.isfinite(ts["speed_bl"])]
    F["speed_abs_median_bl_s"] = float(np.median(sp)) if len(sp) else np.nan
    F["speed_abs_p90_bl_s"] = float(np.percentile(sp, 90)) if len(sp) else np.nan
    F["speed_signed_mean_bl_s"] = float(np.mean(ssd)) if len(ssd) else np.nan
    fw, bw = ssd[ssd > 0], ssd[ssd < 0]
    F["speed_forward_median_bl_s"] = float(np.median(fw)) if len(fw) else np.nan
    F["speed_backward_median_bl_s"] = float(np.median(bw)) if len(bw) else np.nan
    a = ts["acc_bl"][np.isfinite(ts["acc_bl"])]
    F["acc_abs_median_bl_s2"] = float(np.median(np.abs(a))) if len(a) else np.nan
    F["acc_abs_p90_bl_s2"] = float(np.percentile(np.abs(a), 90)) if len(a) else np.nan
    if mm_per_px:
        F["speed_abs_median_mm_s"] = F["speed_abs_median_bl_s"] * length_px * mm_per_px
    # state fractions over frames with a classified state or a valid speed
    known = st > 0
    F["frac_state_known"] = float(np.mean(known))
    enough = known.sum() >= p["min_state_known_s"] * fps  # else state-based features are NaN, never 0
    for name, code in STATE_CODES.items():
        if name != "other":
            F[f"frac_{name}"] = float(np.sum(st == code) / known.sum()) if enough else np.nan
    B = bouts(st, t) if enough else []
    minutes = F["frac_state_known"] * dur / 60 if enough else 0.0
    rev = [b for b in B if b[0] == STATE_CODES["backward"]]
    fwd = [b for b in B if b[0] == STATE_CODES["forward"]]
    F["reversal_rate_per_min"] = len(rev) / minutes if minutes > 0 else np.nan
    F["reversal_duration_median_s"] = float(np.median([b[2] for b in rev])) if rev else np.nan
    F["forward_bout_median_s"] = float(np.median([b[2] for b in fwd])) if fwd else np.nan
    # latency: forward bout duration before a reversal (forward bout immediately followed by backward)
    lat = [B[k][2] for k in range(len(B) - 1) if B[k][0] == 1 and B[k + 1][0] == 2]
    F["reversal_latency_median_s"] = float(np.median(lat)) if lat else np.nan
    first = next((b[1] - t[0] for b in B if b[0] == 2), np.nan)
    F["first_reversal_s"] = float(first) if enough else np.nan
    F["omega_rate_per_min"] = ts["n_omega"] / (dur / 60)
    F["upsilon_rate_per_min"] = ts["n_upsilon"] / (dur / 60)
    # transitions between bouts of known states (other excluded) -> 4x4 probabilities
    seq = [b[0] for b in B if b[0] > 0]
    Tm = np.zeros((4, 4))
    for x, y in zip(seq[:-1], seq[1:]):
        if x != y:
            Tm[x - 1, y - 1] += 1
    if not enough:
        Tm[:] = 0
    rows = Tm.sum(1, keepdims=True)
    P = np.divide(Tm, rows, out=np.full_like(Tm, np.nan), where=rows > 0)
    names = [k for k in STATE_CODES if k != "other"]
    for i, a_ in enumerate(names):
        for j, b_ in enumerate(names):
            if i != j:
                F[f"p_{a_}_to_{b_}"] = float(P[i, j])
    F.update(posture_features(ts, length_px, fps, p, assay="CRAWL"))
    F.update(path_features(ts, fps, p))
    return F


def posture_features(ts: dict[str, np.ndarray], length_px: float, fps: float, p: dict[str, Any], assay: str) -> dict[str, float]:
    F: dict[str, float] = {}
    sk, ba = ts["skel"], ts["bend"]
    ok = np.isfinite(sk[:, 0, 0])
    if ok.sum() < 3:
        return F
    ori = ok & ts["oriented"]
    for part, sl in PARTS.items():
        # head/neck/hips/tail depend on which end is the head: oriented frames only (p_head >= min_head_conf, as
        # every direction-dependent feature); the midbody is symmetric and uses every skeleton
        use = ok if part == "midbody" else ori
        vals = np.abs(ba[use][:, sl])
        F[f"bend_{part}_abs_mean_deg"] = float(np.nanmean(vals)) if use.sum() >= 3 and np.isfinite(vals).any() else np.nan
    kap = curvature_bl(sk[ok], np.full(ok.sum(), length_px))
    F["curvature_rms_1_per_bl"] = float(np.median(np.sqrt(np.nanmean(kap[:, 4:43] ** 2, axis=1))))
    F["max_amplitude_ratio"] = float(np.nanmedian(max_amplitude_ratio(sk[ok])))
    mid = ba[:, 24]  # midbody bend angle (point 24)
    fmax = p["crawl_fmax_hz"] if assay == "CRAWL" else min(p["swim_fmax_hz"], fps / 2)
    f, used = dominant_frequency(mid, ts["t"], p["fmin_hz"], fmax, p["min_freq_segment_s"])
    F["bend_freq_fft_hz"] = f
    F["bend_freq_fft_seconds_used"] = used
    n_sc, _, expo = sign_changes(mid, p["bend_hysteresis_deg"], int(round(p["min_cross_run_s"] * fps)), ts["t"])
    F["bend_freq_zero_cross_hz"] = (n_sc / 2) / expo if expo >= p["min_freq_segment_s"] else np.nan
    # bend consistency [OURS]: coefficient of variation of half-cycle peak |midbody bend|
    peaks = half_cycle_peaks(mid, p["bend_hysteresis_deg"])
    F["bend_amplitude_median_deg"] = float(np.median(peaks)) if len(peaks) else np.nan
    F["bend_amplitude_cv"] = float(np.std(peaks) / np.mean(peaks)) if len(peaks) >= 4 else np.nan
    return F


def half_cycle_peaks(x: np.ndarray, hyst: float) -> np.ndarray:
    """Peak |x| of each COMPLETE half cycle, with the same hysteresis as the bend counts: a half cycle runs from
    one established sign (|x| > hyst) to the next established opposite sign; partial first/last ones are dropped."""
    peaks = []
    for a, b in _runs(np.isfinite(x)):
        state, cur, complete = 0, 0.0, False
        for v in x[a:b]:
            s = 1 if v > hyst else (-1 if v < -hyst else 0)
            if s and state and s != state:
                if complete:
                    peaks.append(cur)
                complete, cur = True, 0.0
            if s:
                state = s
            if state:
                cur = max(cur, abs(v))
    return np.array(peaks)


def path_features(ts: dict[str, np.ndarray], fps: float, p: dict[str, Any]) -> dict[str, float]:
    """[OURS] tortuosity = path length / net displacement of the midbody centroid over windows of
    `path_window_s` (median over windows, >= 1); smoothness = SPARC of the speed profile per window."""
    F: dict[str, float] = {}
    mid = ts["mid"]
    W = int(round(p["path_window_s"] * fps))
    tort, smooth = [], []
    for a, b in _runs(np.isfinite(mid[:, 0])):
        for s0 in range(a, b - W + 1, W):
            seg = mid[s0: s0 + W]
            steps = np.linalg.norm(np.diff(seg, axis=0), axis=1)
            net = np.linalg.norm(seg[-1] - seg[0])
            path = steps.sum()
            if net > 0 and path > 0:
                tort.append(path / net)
            spd = ts["speed_abs_bl"][s0: s0 + W]
            if np.isfinite(spd).all():
                smooth.append(sparc(spd, fps))
    F["tortuosity_median"] = float(np.median(tort)) if tort else np.nan
    F["smoothness_sparc_median"] = float(np.nanmedian(smooth)) if smooth else np.nan
    return F


def swim_features(ts: dict[str, np.ndarray], length_px: float, fps: float, mm_per_px: float | None,
                  p: dict[str, Any]) -> dict[str, float]:
    t = ts["t"]
    dur = float(t[-1] - t[0] + 1 / fps)
    F: dict[str, float] = {"duration_s": dur, "length_px": length_px,
                           "frac_frames_skeleton": float(np.mean(np.isfinite(ts["skel"][:, 0, 0])))}
    mid = ts["bend"][:, 24]
    # thrashes: sign changes of the midbody bend with hysteresis (Buckingham & Sattelle 2009 definition)
    n_sc, _, expo = sign_changes(mid, p["bend_hysteresis_deg"], int(round(p["min_cross_run_s"] * fps)), t)
    F["thrash_rate_per_min"] = n_sc / expo * 60 if expo >= p["min_freq_segment_s"] else np.nan
    # activity [OURS]: RMS rate of change of the tangent angles (rad/s) over a ~0.1 s lag (fps-independent)
    ta = np.full((len(t), 48), np.nan)
    ok = np.isfinite(ts["skel"][:, 0, 0])
    ta[ok] = tangent_angles(ts["skel"][ok])
    lag = max(1, int(round(p["activity_lag_s"] * fps)))
    act = np.full(len(t), np.nan)
    if len(t) > lag:
        act[lag:] = np.sqrt(np.nanmean((ta[lag:] - ta[:-lag]) ** 2, axis=1)) / (t[lag:] - t[:-lag])
    F["activity_median_rad_s"] = float(np.nanmedian(act)) if np.isfinite(act).any() else np.nan
    pa = act < p["swim_pause_rad_s"]
    fin = np.isfinite(act)
    paused = np.zeros(len(act), bool)
    for a, b in _runs(pa & fin):
        if b - a > p["min_state_s"] * fps:
            paused[a:b] = True
    F["frac_paused"] = float(paused[fin].mean()) if fin.any() else np.nan
    F["frac_active"] = 1 - F["frac_paused"] if fin.any() else np.nan
    F.update(posture_features(ts, length_px, fps, p, assay="SWIM"))
    F["speed_abs_median_bl_s"] = float(np.nanmedian(ts["speed_abs_bl"])) if np.isfinite(ts["speed_abs_bl"]).any() else np.nan
    if mm_per_px:
        F["length_mm"] = length_px * mm_per_px
    return F


def run(video_id: str) -> dict[str, Any]:
    from openwormlabs.detect import load_detections
    from openwormlabs.headtail import load_headtail
    from openwormlabs.skeleton import load_skeletons
    from openwormlabs.track import load_tracks

    m = meta.get(video_id)
    p = load_config("pipeline")["features"]
    d = meta.stage_dir(video_id)
    D, T = load_detections(d / "detections.h5"), load_tracks(d / "tracks.h5")
    S, H = load_skeletons(d / "skeletons.h5"), load_headtail(d / "headtail.h5")
    C = dict(np.load(d / "classes.npz"))
    det, det_track = D["det"], T["det_track"]
    fps = float(m.nominal_fps)
    order = np.argsort(det_track, kind="stable")
    bounds = np.searchsorted(det_track[order], np.arange(len(C["track_class"]) + 1))
    rows = []
    ts_store = {}
    for tid, cls in enumerate(C["track_class"]):
        if cls not in (b"worm", b"immobile"):
            continue
        idx = order[bounds[tid]: bounds[tid + 1]]
        idx = idx[np.argsort(det["frame"][idx])]
        region = int(det["region"][idx[0]]) if len(idx) else 0
        if not m.strain_of(region):  # well excluded in the setup, or its strain is unknown
            continue
        dur = (det["t"][idx[-1]] - det["t"][idx[0]]) if len(idx) else 0
        if dur < p["min_track_s"]:
            continue
        L = float(C["length"][tid])
        with _quiet():
            ts = track_timeseries(det["frame"][idx], det["t"][idx], S["skel"][idx].astype(float), S["flags"][idx],
                                  H["head_is_first"][idx], H["p_head"][idx], L, fps, p)
            F = (crawl_features if m.assay == "CRAWL" else swim_features)(ts, L, fps, m.mm_per_px, p)
        hp = H["p_head"][idx]
        hp = hp[np.nan_to_num(hp) > 0.5 + 1e-6]  # frames with a head call (p_head 0.5 = no evidence, not a call)
        F.update({"video_id": video_id, "track": tid, "class": cls.decode(), "region": region,
                  "first_frame": int(det["frame"][idx[0]]), "last_frame": int(det["frame"][idx[-1]]),
                  "strain": m.strain_of(region), "assay": m.assay, "group": m.group_of(region), "fps": fps,
                  "head_conf_median": float(np.nanmedian(hp)) if len(hp) else np.nan,
                  "frac_frames_head_call": float(np.mean(np.nan_to_num(H["p_head"][idx]) > 0.5 + 1e-6)),
                  "mm_per_px": m.mm_per_px if m.mm_per_px else np.nan})
        rows.append(F)
        ts_store[tid] = ts
    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(d / "features_tracks.csv", index=False)
    with h5py.File(d / "timeseries.h5", "w") as f:
        for tid, ts in ts_store.items():
            g = f.create_group(str(tid))
            for k in ("frame", "t", "speed_bl", "speed_abs_bl", "state", "thirds", "oriented"):
                g.create_dataset(k, data=ts[k], compression="gzip")
            g.create_dataset("skel", data=ts["skel"].astype(np.float32), compression="gzip")
        f.attrs["state_codes"] = json.dumps(STATE_CODES)
    info = {"video_id": video_id, "n_tracks": len(df), "n_worm": int((df["class"] == "worm").sum()) if len(df) else 0,
            "worm_minutes": float(df.loc[df["class"] == "worm", "duration_s"].sum() / 60) if len(df) else 0}
    (d / "features.json").write_text(json.dumps(info, indent=1))
    return info


def main(argv: list[str]) -> None:
    from openwormlabs.parallel import run_many
    run_many(run, argv, "features")


if __name__ == "__main__":
    main(sys.argv[1:])
