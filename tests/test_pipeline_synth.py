"""Synthetic known-answer tests: body model, rendering, detection + skeleton accuracy, tracking events."""

import numpy as np
import pytest

from openwormlabs import detect, skeleton, synth, track
from openwormlabs.config import load_config

P = load_config("pipeline")


def _worm(seed=0, L=60.0, sched=None, fps=7.5, n=60, K=30.0, xy=(200, 200), heading=0.0, **kw):
    rng = np.random.default_rng(seed)
    p = synth.WormParams(length_px=L, width_px=L / 11, drag_ratio=K, **kw)
    return synth.simulate_worm(p, sched or [synth.Segment("forward", 100)], fps, n, xy, heading, rng)


def test_body_arc_length_and_head_first():
    w = _worm()
    L = np.linalg.norm(np.diff(w.skel, axis=1), axis=2).sum(1)
    assert np.all(np.abs(L / 60 - 1) < 0.003)  # chord sum of the 49-point polyline vs arc length
    assert w.half_width[0] < w.half_width[10] and w.half_width[-1] < w.half_width[30]


def test_forward_moves_toward_head_and_reverse_away():
    w = _worm(sched=[synth.Segment("forward", 4), synth.Segment("reverse", 4)], n=60)
    v = np.diff(w.centroid, axis=0)
    hd = w.skel[:-1, :8].mean(1) - w.skel[:-1, -8:].mean(1)
    proj = np.sum(v * hd, 1)
    assert np.mean(proj[2:26] > 0) > 0.95 and np.mean(proj[33:58] < 0) > 0.95


def test_time_reversal_swaps_states():
    w = _worm(sched=[synth.Segment("forward", 3), synth.Segment("reverse", 2), synth.Segment("pause", 3)], n=60)
    r = synth.time_reverse(w)
    assert np.array_equal(r.skel, w.skel[::-1])
    swap = {"forward": "reverse", "reverse": "forward"}
    assert list(r.state) == [swap.get(s, s) for s in w.state[::-1]]
    np.testing.assert_array_equal(r.freq_hz, -w.freq_hz[::-1])


def test_render_coverage_matches_polygon_area():
    w = _worm(L=80)
    cov, _ = synth.coverage(w.skel[0], w.half_width, (400, 400), ss=8)
    assert cov.sum() == pytest.approx(synth.mask_area(w.skel[0], w.half_width), rel=0.03)


def _detect_frames(frames, bg, roi):
    pd = P["detect"]
    th = detect.Thresholds(0.08, 0.2, 0.01)
    s, box, eb = detect.sample_pixels(roi), detect.roi_box(roi), detect.roi_edge_band(roi)
    return [detect.components(f, bg, roi, th, pd, s, box, eb)[0] for f in frames]


@pytest.mark.parametrize("L", [40.0, 80.0])
def test_skeleton_error_below_gate_on_synthetic(L):
    """Median 49-point error <= 3% of body length (PLAN gate), length within 5%."""
    rng = np.random.default_rng(int(L))
    errs, lerr = [], []
    for rep in range(4):
        p = synth.crawl_params(rng, L)
        w = synth.simulate_worm(p, [synth.Segment("forward", 10)], 7.5, 6, (80, 80), rng.uniform(0, 6.28), rng)
        sp = synth.SceneParams(height=160, width=160)
        frames = list(synth.render_frames([w], sp, rng))
        bg = synth.background_image(sp).astype(np.float32)
        roi = np.zeros((160, 160), np.uint8)
        roi[3:-3, 3:-3] = 1
        for k, recs in enumerate(_detect_frames(frames, bg, roi)):
            r = max(recs, key=lambda x: x["area"])
            res = skeleton.skeletonize_one(r["mask"], r["crop"], P["skeleton"])
            xy = np.c_[res["skel_rc"][:, 1] + r["x0"], res["skel_rc"][:, 0] + r["y0"]]
            g = w.skel[k] - 0.5
            errs.append(min(np.linalg.norm(xy - g, axis=1).mean(), np.linalg.norm(xy[::-1] - g, axis=1).mean()) / L)
            lerr.append(res["length"] / L - 1)
    assert np.median(errs) <= 0.03
    assert abs(np.median(lerr)) <= 0.05


def _det_array(frames_recs, fps):
    rows = []
    for k, recs in enumerate(frames_recs):
        for r in recs:
            rows.append((k, k / fps, r["region"], r["y0"], r["x0"], r["h"], r["w"], r["area"], r["cy"], r["cx"],
                         r["mean_c"], r["max_c"], r["sum_c"], r["edge"], r["n_holes"], r.get("static_frac", 0.0), 0, 0))
    return np.array(rows, dtype=detect.DET_DTYPE)


def test_crossing_is_flagged_as_merge_not_switched():
    """Two worms swim through each other: both tracks end with 'merge', a merged blob track follows, and
    the worms after the split get NEW ids (no identity is guessed)."""
    rng = np.random.default_rng(3)
    fps, n = 7.5, 70
    a = synth.simulate_worm(synth.WormParams(length_px=60, width_px=6, drag_ratio=30, amp=0.3),
                            [synth.Segment("forward", 100)], fps, n, (110, 150), 0.0, rng)
    b = synth.simulate_worm(synth.WormParams(length_px=60, width_px=6, drag_ratio=30, amp=0.3),
                            [synth.Segment("forward", 100)], fps, n, (250, 153), np.pi, rng)
    sp = synth.SceneParams(height=300, width=360)
    frames = list(synth.render_frames([a, b], sp, rng))
    bg = synth.background_image(sp).astype(np.float32)
    roi = np.zeros((300, 360), np.uint8)
    roi[3:-3, 3:-3] = 1
    det = _det_array(_detect_frames(frames, bg, roi), fps)
    tracks, det_track = track.link(det, P["track"])
    live = [t for t in tracks if t.frames]
    merged = [t for t in live if t.merged]
    assert merged, "the crossing must produce a merged blob track"
    starts = [t for t in live if t.start == 0]
    assert len(starts) == 2 and all(t.end_reason == "merge" for t in starts)
    assert all(t.children for t in starts)
    # every frame of every non-merged track holds exactly one GT worm (no track jumps between worms)
    for t in live:
        if t.merged:
            continue
        ids = set()
        for i in t.dets:
            k = det["frame"][i]
            d = [np.hypot(det["cx"][i] - (w.skel[k] - 0.5).mean(0)[0], det["cy"][i] - (w.skel[k] - 0.5).mean(0)[1])
                 for w in (a, b)]
            ids.add(int(np.argmin(d)))
        assert len(ids) == 1


def test_worm_touching_static_debris_keeps_its_id():
    rng = np.random.default_rng(4)
    fps, n = 7.5, 60
    w = synth.simulate_worm(synth.WormParams(length_px=60, width_px=6, drag_ratio=30, amp=0.3),
                            [synth.Segment("forward", 100)], fps, n, (100, 150), 0.0, rng)
    deb = (np.c_[np.linspace(170, 182, 49), np.full(49, 152.0)], np.full(49, 3.5))  # 12 px static speck
    sp = synth.SceneParams(height=300, width=360)
    frames = list(synth.render_frames([w], sp, rng, static_objects=[deb]))
    bg = synth.background_image(sp).astype(np.float32)
    roi = np.zeros((300, 360), np.uint8)
    roi[3:-3, 3:-3] = 1
    recs = _detect_frames(frames, bg, roi)
    med = np.median(np.stack(frames), 0)
    for k, rr in enumerate(recs):  # static fraction as in the stage: debris ~1, worm ~0
        for r in rr:
            ys, xs = np.nonzero(r["mask"])
            cs = 1 - med[ys + r["y0"], xs + r["x0"]] / bg[ys + r["y0"], xs + r["x0"]]
            r["static_frac"] = float(cs.mean() / max(r["mean_c"], 1e-6))
    det = _det_array(recs, fps)
    tracks, det_track = track.link(det, P["track"])
    worm_tracks = {det_track[i] for i in range(len(det)) if det["area"][i] > 150}
    assert len(worm_tracks) == 1
    assert not any(t.merged for t in tracks if t.frames)


def test_contact_episode_split_on_area_step():
    """A track whose area doubles for 5 frames (another worm attached) is cut: before = original ID, episode = blob,
    after = new ID; det_track is updated consistently."""
    from openwormlabs.track import Track, split_contact_episodes

    areas = [100.0] * 10 + [210.0] * 5 + [102.0] * 10
    t = Track(id=0, region=1, start=0, start_reason="new")
    for k, a in enumerate(areas):
        t.frames.append(k); t.dets.append(k); t.cy.append(0.0); t.cx.append(float(k)); t.areas.append(a); t.sf.append(0.0)
    det_track = np.zeros(len(areas), np.int64)
    out = split_contact_episodes([t], det_track, None, P["track"], 7.5)
    assert len(out) == 3
    assert [len(x.frames) for x in out] == [10, 5, 10]
    assert [x.merged for x in out] == [False, True, False]
    assert list(det_track) == [0] * 10 + [1] * 5 + [2] * 10
    assert out[1].parents == [0] and out[2].parents == [1] and out[0].end_reason == "contact"
    # a steady track is untouched
    t2 = Track(id=0, region=1, start=0, start_reason="new")
    for k in range(20):
        t2.frames.append(k); t2.dets.append(k); t2.cy.append(0.0); t2.cx.append(0.0); t2.areas.append(100.0 + (k % 3) * 10); t2.sf.append(0.0)
    assert len(split_contact_episodes([t2], np.zeros(20, np.int64), None, P["track"], 7.5)) == 1

