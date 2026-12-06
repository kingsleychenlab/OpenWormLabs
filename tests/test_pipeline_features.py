"""Known-answer tests for head/tail combination and features."""

import numpy as np
import pytest

from openwormlabs import features as ft
from openwormlabs import headtail as ht
from openwormlabs import synth
from openwormlabs.config import load_config

P = load_config("pipeline")
PF = P["features"]


# ------------------------------------------------------------------------------ head/tail pieces


def test_chain_posterior_propagates_through_confident_links():
    lo = np.array([6.0, 0.0, 0.0, 0.0])
    post = ht.chain_posterior(lo, np.array([0.5, 0.99, 0.99, 0.99]))
    assert np.all(post > 0.95)
    post2 = ht.chain_posterior(lo, np.array([0.5, 0.5, 0.5, 0.5]))
    assert post2[0] > 0.99 and np.allclose(post2[1:], 0.5)
    # odd symmetry: negating all evidence mirrors the posterior
    lo3 = np.array([1.0, -0.5, 2.0])
    ps = np.array([0.5, 0.8, 0.7])
    np.testing.assert_allclose(ht.chain_posterior(-lo3, ps), 1 - ht.chain_posterior(lo3, ps))


def test_align_recovers_random_flips():
    rng = np.random.default_rng(0)
    w = synth.simulate_worm(synth.WormParams(length_px=60, width_px=5), [synth.Segment("forward", 100)], 7.5, 40,
                            (100, 100), 0.3, rng)
    sk = w.skel.copy()
    flips = rng.random(40) < 0.5
    sk[flips] = sk[flips][:, ::-1]
    frames = np.arange(40)
    flip, runs = ht.align(frames, sk, np.ones(40, bool), P["headtail"])
    assert len(runs) == 1
    # after alignment every frame has the same orientation as frame 0
    first_is_head = not flips[0]
    for k in range(40):
        head_now = sk[k][0] if first_is_head else sk[k][-1]
        np.testing.assert_allclose(head_now, w.skel[k][0])


def test_cues_point_to_head_on_clean_forward_crawl():
    rng = np.random.default_rng(1)
    p = synth.crawl_params(rng, 70.0)
    w = synth.simulate_worm(p, [synth.Segment("forward", 100)], 7.5, 120, (300, 300), 0.0, rng)
    frames, t = np.arange(120), np.arange(120) / 7.5
    sk = w.skel.copy()
    width = np.tile(2 * w.half_width, (120, 1))
    flip, runs = ht.align(frames, sk, np.ones(120, bool), P["headtail"])
    r = runs[0]
    r.scores = ht.cue_scores(r, frames, t, sk, width, sk.mean(1))
    for cue in ("swing", "wave", "travel", "taper"):
        assert r.scores[cue] > 0, cue
    # reversing the input negates every cue
    sk2 = w.skel[:, ::-1].copy()
    flip2, runs2 = ht.align(frames, sk2, np.ones(120, bool), P["headtail"])
    r2 = runs2[0]
    r2.scores = ht.cue_scores(r2, frames, t, sk2, width[:, ::-1], sk2.mean(1))
    for cue in ("swing", "wave", "travel", "taper"):
        assert r2.scores[cue] == pytest.approx(-r.scores[cue], rel=1e-6, abs=1e-9), cue


def _runs_from(lengths_and_gaps, margin=0.4):
    """Runs with given lengths separated by given gaps (frames); returns frames and runs."""
    runs, frames, k = [], [], 0
    pos = 0
    for n, gap, m in lengths_and_gaps:
        k += gap
        idx = np.arange(pos, pos + n)
        frames.extend(range(k, k + n))
        runs.append(ht.Run(idx, m if runs else np.nan))
        pos += n
        k += n
    return np.array(frames), runs


def test_segments_join_only_short_clear_breaks():
    p = dict(P["headtail"])
    frames, runs = _runs_from([(10, 0, np.nan), (5, 3, 0.4), (7, 2, 0.05), (6, 30, np.nan)])
    seg = ht.segments(frames, runs, p)
    # run 2 joins run 1 (gap 3 frames, margin 0.4); run 3 does not (margin 0.05 < carry_margin); run 4 neither
    # (gap 30 > carry_gap_frames, margin unknown)
    assert [len(s.idx) for s in seg] == [15, 7, 6]
    np.testing.assert_array_equal(seg[0].idx, np.arange(15))
    # carry disabled -> segments are the runs (v1 behaviour)
    seg1 = ht.segments(frames, runs, {**p, "carry_gap_frames": 0})
    assert [len(s.idx) for s in seg1] == [10, 5, 7, 6]


def test_motion_cues_need_long_segments():
    r = ht.Run(np.arange(30), np.nan, scores={"swing": 0.2, "wave": 0.5, "travel": 0.8, "taper": 0.3})
    x_short = ht.features(r, 7.5, motion_min_s=10.0)  # 4 s segment
    x_long = ht.features(r, 1.0, motion_min_s=10.0)  # 30 s segment
    i_w, i_t = ht.CUES.index("wave"), ht.CUES.index("travel")
    assert x_short[i_w] == 0 and x_short[i_t] == 0 and x_short[ht.CUES.index("taper")] > 0
    assert x_long[i_w] > 0 and x_long[i_t] > 0
    np.testing.assert_allclose(ht.features(r, 7.5), np.array([0.2, 0.5, 0.8, 0.3]) * np.sqrt(4.0))


def test_reversal_isolated_by_breaks_keeps_the_head():
    """Known answer: forward 12 s, REVERSE 8 s, forward 13 s, WEAK taper (bench preset), with 2 flagged
    frames at each transition (the reversal is its own run). Endpoint continuity carries the orientation across the
    breaks, so the head stays on the true head end through the reversal; v1 (each run decided by its own motion)
    flips the reversal run."""
    rng = np.random.default_rng(3)
    p = synth.crawl_params(rng, 70.0, head_blunt=0.6, tail_len=0.15, tail_tip=0.3)
    fps, n = 7.5, 240
    sched = [synth.Segment("forward", 12), synth.Segment("reverse", 8), synth.Segment("forward", 13)]
    w = synth.simulate_worm(p, sched, fps, n, (400, 400), 0.0, rng)
    frames, t = np.arange(n), np.arange(n) / fps
    good = np.ones(n, bool)
    ch = np.flatnonzero(w.state[1:] != w.state[:-1]) + 1
    for c in ch:
        good[c - 1: c + 1] = False
    sk = w.skel.copy()
    flips = rng.random(n) < 0.5  # detection order is arbitrary
    sk[flips] = sk[flips][:, ::-1]
    width = np.tile(2 * w.half_width, (n, 1))
    width[flips] = width[flips][:, ::-1]
    res = ht.orient_track(frames, t, sk, width, good, fps, ht.load_model("CRAWL"), P["headtail"])
    truth = np.where(flips, -1, 1)  # +1 when detected point 0 is the true head
    assigned = res["head_is_first"] != 0
    assert assigned[good].all()
    assert np.all(res["head_is_first"][assigned] == truth[assigned])
    rev = (w.state == "reverse") & assigned
    assert rev.sum() > 40
    # the features use frames with p_head >= min_head_conf: reverse frames must be oriented AND right
    usable = lambda r: (r["head_is_first"][rev] == truth[rev]) & (r["p_head"][rev] >= PF["min_head_conf"])
    assert np.mean(usable(res)) > 0.9
    # v1 behaviour (no continuity segments, each run's own motion counts): the reversal run's own evidence points
    # at the tail, so it is flipped or left below the confidence threshold -> its backward time is lost
    v1 = ht.orient_track(frames, t, sk, width, good, fps, ht.load_model("CRAWL", ht.CONFIG_DIR / "headtail_model_v1.json"),
                         {**P["headtail"], "carry_gap_frames": 0})
    assert np.mean(usable(v1)) < 0.5


# ------------------------------------------------------------------------------ features


def test_dominant_frequency_and_zero_crossings_exact():
    t = np.arange(0, 30, 1 / 7.5)
    x = 40 * np.sin(2 * np.pi * 0.37 * t)
    f, used = ft.dominant_frequency(x, t, 1 / 30, 1.0, 4.0)
    assert f == pytest.approx(0.37, rel=0.02)
    n, samp, expo = ft.sign_changes(x, 10, 1, t)
    assert (n / 2) / (samp / 7.5) == pytest.approx(0.37, rel=0.04)
    assert (n / 2) / expo == pytest.approx(0.37, rel=0.04)


def test_half_cycle_peaks_ignore_subthreshold_noise():
    """+-6 deg jitter (below the 10 deg hysteresis) must not split half cycles into small noise peaks."""
    t = np.arange(0, 30, 1 / 30)
    x = 40 * np.sin(2 * np.pi * 0.5 * t) + 6 * np.sign(np.sin(2 * np.pi * 7.3 * t))
    peaks = ft.half_cycle_peaks(x, 10)
    assert len(peaks) == 2 * 15 - 1 - 1  # 30 half cycles; first and last are partial
    assert peaks.min() > 40 and peaks.max() <= 46.0


def test_deep_bend_episode_counted_once_and_nan_states():
    p = dict(PF)
    fps = 10.0
    # head-tail distance: straight (1.0), dips through the upsilon band into the omega band and back out
    e2e = np.r_[np.full(20, 1.0), np.linspace(1.0, 0.3, 8), np.full(10, 0.3), np.linspace(0.3, 1.0, 8), np.full(20, 1.0)]
    sk = np.zeros((len(e2e), 49, 2))
    for k, e in enumerate(e2e):  # a V-shape with arm length 0.5 and the given end-to-end distance
        half = np.arcsin(min(e, 1.0))
        s = np.linspace(0, 0.5, 25)
        left = np.c_[-s * np.sin(half), s * np.cos(half)][::-1]
        right = np.c_[s[1:] * np.sin(half), s[1:] * np.cos(half)]
        sk[k] = np.vstack([left, right])
    turn, n_om, n_up = ft.turn_events(sk, np.zeros(len(e2e), bool), np.ones(len(e2e), bool), fps, p)
    assert n_om == 1 and n_up == 0
    # no known state at all -> state fractions are NaN, never 0
    ts = {"t": np.arange(50) / fps, "state": np.zeros(50, np.int8), "speed_abs_bl": np.full(50, np.nan),
          "speed_bl": np.full(50, np.nan), "acc_bl": np.full(50, np.nan), "skel": np.full((50, 49, 2), np.nan),
          "oriented": np.zeros(50, bool), "n_omega": 0, "n_upsilon": 0, "mid": np.full((50, 2), np.nan),
          "bend": np.full((50, 49), np.nan)}
    F = ft.crawl_features(ts, 50.0, fps, None, PF)
    assert all(np.isnan(F[f"frac_{s}"]) for s in ("forward", "backward", "paused", "turn"))
    assert np.isnan(F["reversal_rate_per_min"])


def test_motion_states_exact():
    """Yemini rules at 10 fps: >0.5 s, gaps <= 0.25 s bridged, >= 5% L travelled."""
    fps = 10.0
    sp = np.r_[np.full(20, 0.2), np.full(3, 0.01), np.full(20, 0.2), np.full(20, -0.15), np.full(20, 0.0),
               np.full(4, 0.2), np.full(10, 0.2), np.full(2, 0.0), np.full(10, 0.2)]
    pos = np.c_[np.cumsum(sp) / fps, np.zeros(len(sp))]
    st = ft.motion_states(sp, pos, fps, PF)
    exp = np.r_[np.full(20, 1), np.full(3, 0), np.full(20, 1), np.full(20, 2), np.full(20, 3), np.full(4, 0),
                np.full(10, 1), np.full(2, 1), np.full(10, 1)]
    # 0.3 s slow gap: not bridged, too short to be a pause -> other; 0.4 s burst: too short -> other... but it
    # is contiguous with the next 1.0 s forward run, so 4 + 10 frames form one forward bout
    exp[83:87] = 1
    np.testing.assert_array_equal(st, exp)


def _gt_timeseries(w, fps, rot=0.0, reverse=False):
    sk = w.skel.copy()
    if rot:
        R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
        sk = sk @ R.T
    n = len(sk)
    t = np.arange(n) / fps
    if reverse:
        sk = sk[::-1].copy()
    L = float(np.linalg.norm(np.diff(sk[0], axis=0), axis=1).sum())
    ts = ft.track_timeseries(np.arange(n), t, sk, np.zeros(n, np.uint16), np.ones(n, np.int8), np.ones(n), L, fps, PF)
    return ts, L


def test_gt_features_speed_frequency_and_invariance():
    rng = np.random.default_rng(2)
    p = synth.crawl_params(rng, 70.0)
    p.freq_hz = 0.4
    fps = 7.5
    w = synth.simulate_worm(p, [synth.Segment("forward", 100)], fps, 300, (500, 500), 0.0, rng)
    ts, L = _gt_timeseries(w, fps)
    F = ft.crawl_features(ts, L, fps, None, PF)
    assert F["bend_freq_fft_hz"] == pytest.approx(0.4, rel=0.02)
    assert F["frac_forward"] > 0.95 and F["reversal_rate_per_min"] == 0
    # midbody speed vs ground truth (same 0.5 s window on the GT midbody)
    mid = w.skel[:, 16:33].mean(1)
    gt = np.linalg.norm(mid[4:] - mid[:-4], axis=1) / (4 / fps) / L
    assert F["speed_abs_median_bl_s"] == pytest.approx(np.median(gt), rel=0.02)
    # rotation invariance
    ts2, _ = _gt_timeseries(w, fps, rot=np.pi / 2)
    F2 = ft.crawl_features(ts2, L, fps, None, PF)
    for k in ("speed_abs_median_bl_s", "bend_freq_fft_hz", "frac_forward", "curvature_rms_1_per_bl", "tortuosity_median"):
        assert F2[k] == pytest.approx(F[k], rel=1e-6), k
    # time reversal turns forward crawling into backward crawling
    ts3, _ = _gt_timeseries(w, fps, reverse=True)
    F3 = ft.crawl_features(ts3, L, fps, None, PF)
    assert F3["frac_backward"] > 0.95 and F3["speed_signed_mean_bl_s"] == pytest.approx(-F["speed_signed_mean_bl_s"], rel=0.01)


def test_swim_thrash_rate_matches_commanded_frequency():
    rng = np.random.default_rng(5)
    p = synth.swim_params(rng, 50.0)
    p.freq_hz = 1.8
    fps = 30.0
    w = synth.simulate_worm(p, [synth.Segment("forward", 100)], fps, 600, (300, 300), 0.0, rng)
    ts, L = _gt_timeseries(w, fps)
    F = ft.swim_features(ts, L, fps, None, PF)
    assert F["bend_freq_fft_hz"] == pytest.approx(1.8, rel=0.02)
    assert F["thrash_rate_per_min"] == pytest.approx(2 * 1.8 * 60, rel=0.04)  # 2 bend reversals per cycle
    assert F["frac_active"] > 0.95


def test_turn_detection_on_synthetic_schedule():
    """Forward crawling (realistic amplitude) gives no turns; a 2 s deep turn is found as one omega event."""
    rng = np.random.default_rng(7)
    p = synth.crawl_params(rng, 70.0)
    p.amp = 0.8  # curvature RMS ~6/BL, like the real crawlers (median 6.4/BL)
    fps = 7.5
    w = synth.simulate_worm(p, [synth.Segment("forward", 10), synth.Segment("turn", 2.0), synth.Segment("forward", 10)],
                            fps, 165, (500, 500), 0.0, rng)
    ts, L = _gt_timeseries(w, fps)
    truth = np.array([s == "turn" for s in w.state])
    assert ts["n_omega"] == 1
    det = ts["state"] == ft.STATE_CODES["turn"]
    assert det[truth].mean() > 0.5 and det[~truth].mean() < 0.05
    w2 = synth.simulate_worm(p, [synth.Segment("forward", 100)], fps, 165, (500, 500), 0.0, rng)
    ts2, _ = _gt_timeseries(w2, fps)
    assert ts2["n_omega"] == 0 and not np.any(ts2["state"] == ft.STATE_CODES["turn"])


def test_end_specific_bends_use_oriented_frames_only():
    """bend_head/neck/hips/tail need the head call; the midbody does not."""
    rng = np.random.default_rng(7)
    p = synth.crawl_params(rng, 70.0)
    w = synth.simulate_worm(p, [synth.Segment("forward", 100)], 7.5, 90, (300, 300), 0.0, rng)
    sk = w.skel.copy()
    ts = {"skel": sk, "bend": ft.bend_angles(sk), "t": np.arange(90) / 7.5, "oriented": np.zeros(90, bool)}
    F = ft.posture_features(ts, 70.0, 7.5, PF, assay="CRAWL")
    assert np.isnan(F["bend_head_abs_mean_deg"]) and np.isnan(F["bend_tail_abs_mean_deg"])
    assert np.isfinite(F["bend_midbody_abs_mean_deg"])
    ts["oriented"][:] = True
    F2 = ft.posture_features(ts, 70.0, 7.5, PF, assay="CRAWL")
    assert np.isfinite(F2["bend_head_abs_mean_deg"]) and F2["bend_midbody_abs_mean_deg"] == F["bend_midbody_abs_mean_deg"]
