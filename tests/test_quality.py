"""Quality flags: the blur estimate against known optical blur, and the flag rules."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from openwormlabs import synth
from openwormlabs.config import load_config
from openwormlabs.detect import Thresholds, contrast, segment
from openwormlabs.quality import decide, edge_blur_px

Q = load_config("pipeline")["quality"]


def _blur_estimates(sigma: float, length: float) -> list[float]:
    rng = np.random.default_rng(1)
    est = []
    for _ in range(6):
        p = synth.crawl_params(rng, length)
        w = synth.simulate_worm(p, [synth.Segment("forward", 10)], 7.5, 3, (80, 80), rng.uniform(0, 6.28), rng)
        sp = synth.SceneParams(height=160, width=160, blur_sigma=sigma)
        bg = synth.background_image(sp).astype(np.float32)
        for img in synth.render_frames([w], sp, rng):
            c = contrast(img.astype(np.float32), bg, 1.0)
            lab, _, keep = segment(c, np.ones_like(c, bool), Thresholds(0.08, 0.2, 0.01), 30)
            for k in keep:
                ys, xs = ndi.find_objects(lab)[k - 1]
                y0, x0 = max(0, ys.start - 2), max(0, xs.start - 2)
                crop = np.clip(np.rint(c[y0: ys.stop + 2, x0: xs.stop + 2] * 255), 0, 255) / 255  # stored like detect
                est.append(edge_blur_px(crop, lab[y0: ys.stop + 2, x0: xs.stop + 2] == k))
    return est


@pytest.mark.parametrize("length", [80, 120])
def test_blur_estimate_tracks_true_optical_blur(length):
    """Within 0.3 px of the true blur + 0.25 px (the synthetic worm's own soft edge, see edge_blur_px)."""
    meds = []
    for sigma in (0.7, 1.0, 1.5, 2.0):
        med = float(np.nanmedian(_blur_estimates(sigma, length)))
        assert abs(med - (sigma + 0.25)) < 0.3, (sigma, med)
        meds.append(med)
    assert meds == sorted(meds)


OK = {"flicker_frac": 0.0, "blur_px": 1.0, "worm_width_px": 8.0, "crowding_frac": 0.05, "usual_worms_per_frame": 20.0,
      "dropout_frac": 0.0, "n_worms_measured": 12}


def test_clean_video_has_no_flags():
    assert decide(OK, Q) == []


@pytest.mark.parametrize("change, key", [
    ({"flicker_frac": 0.02}, "flicker"),
    ({"blur_px": 2.5}, "blur"),
    ({"crowding_frac": 0.3}, "crowding"),
    ({"dropout_frac": 0.2}, "detection"),
    ({"n_worms_measured": 0}, "detection"),
    ({"usual_worms_per_frame": 0.0, "dropout_frac": 1.0}, "detection"),
])
def test_each_problem_raises_its_flag(change, key):
    flags = decide({**OK, **change}, Q)
    assert [f["key"] for f in flags] == [key]
    assert flags[0]["message"]


def test_limits_are_exclusive():
    at = {**OK, "flicker_frac": Q["flicker_max_frac"], "crowding_frac": Q["crowding_max_frac"],
          "dropout_frac": Q["dropout_max_frac"], "blur_px": Q["blur_max_width_frac"] * OK["worm_width_px"]}
    assert decide(at, Q) == []
