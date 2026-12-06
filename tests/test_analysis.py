"""Known-answer tests for the statistics used in the strain comparison."""

import numpy as np
import pytest

from openwormlabs import analysis as an
from openwormlabs.bench import ece


def test_exact_permutation_p_and_min_attainable():
    a, b = np.array([1.0, 2.0, 3.0]), np.array([10.0, 11.0, 12.0, 13.0])
    p, pmin = an.exact_perm_p(a, b)
    assert pmin == pytest.approx(1 / 35) and p == pytest.approx(1 / 35)  # only the observed split is as extreme
    p2, pmin2 = an.exact_perm_p(np.array([1.0, 2.0]), np.array([3.0, 4.0]))
    assert pmin2 == pytest.approx(2 / 6) and p2 == pytest.approx(2 / 6)  # equal sizes: mirror split ties
    p3, _ = an.exact_perm_p(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert p3 == 1.0


def test_bh_matches_hand_computation():
    q = an.bh(np.array([0.01, 0.04, 0.03, 0.5]))
    # sorted 0.01, 0.03, 0.04, 0.5 -> 0.04, 0.06, 0.0533, 0.5 -> step-down minimum 0.04, 0.0533, 0.0533, 0.5
    np.testing.assert_allclose(q, [0.04, 0.16 / 3, 0.16 / 3, 0.5], rtol=1e-9)


def test_hedges_g_sign_and_value():
    a, b = np.array([0.0, 1.0, 2.0]), np.array([2.0, 3.0, 4.0])
    g = an.hedges_g(a, b)
    J = 1 - 3 / (4 * 6 - 9)
    assert g == pytest.approx(J * 2.0 / 1.0)
    assert np.isnan(an.hedges_g(np.array([0.0, 1.0]), b))  # 2 groups: not estimated


def test_weighted_median():
    assert an.wmedian(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 10.0])) == 3.0
    assert an.wmedian(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0])) == 2.0


def test_ece_perfect_and_overconfident():
    p = np.full(1000, 0.75)
    assert ece(p, np.r_[np.ones(750, bool), np.zeros(250, bool)]) == pytest.approx(0.0)
    assert ece(np.full(100, 0.95), np.r_[np.ones(50, bool), np.zeros(50, bool)]) == pytest.approx(0.45)


def test_per_video_pools_rates_instead_of_median():
    import pandas as pd
    df = pd.DataFrame({"video_id": ["v"] * 3, "strain": ["N2"] * 3, "group": ["g"] * 3, "assay": ["CRAWL"] * 3,
                       "duration_s": [60.0, 60.0, 60.0], "length_px": [70.0] * 3, "frac_state_known": [1.0, 1.0, 0.5],
                       "reversal_rate_per_min": [0.0, 0.0, 6.0], "speed_abs_median_bl_s": [0.1, 0.2, 0.3]})
    pv = an.per_video(df, ["reversal_rate_per_min", "speed_abs_median_bl_s"])
    # 3 reversals in 0.5 known minutes, 0 in 2 known minutes -> 3 / 2.5 min = 1.2 /min (the median would say 0)
    assert pv["reversal_rate_per_min"].iloc[0] == pytest.approx(1.2)
    assert pv["speed_abs_median_bl_s"].iloc[0] == pytest.approx(0.2)


def test_size_class_thresholds():
    import pandas as pd
    p = {"swim_large_min_mm": 0.45, "swim_max_mm": 1.5, "crawl_large_min_px": 45}
    df = pd.DataFrame({"assay": ["SWIM", "SWIM", "SWIM", "CRAWL", "CRAWL"],
                       "length_px": [30.0, 80.0, 170.0, 30.0, 80.0],
                       "mm_per_px": [0.0104, 0.0104, 0.0104, float("nan"), float("nan")]})
    assert list(an.size_class(df, p)) == ["small", "large", "oversize", "small", "large"]


def test_random_permutation_p_agrees_with_exact():
    rng = np.random.default_rng(3)
    a, b = rng.normal(0, 1, 8), rng.normal(0.8, 1, 9)  # 24310 relabelings
    exact, _ = an.exact_perm_p(a, b)
    assert an.perm_p(a, b, max_exact=10**6, n_random=1000, seed=0) == an.exact_perm_p(a, b)  # small: exact
    p, pmin = an.perm_p(a, b, max_exact=10, n_random=20000, seed=0)
    assert abs(p - exact) < 4 * np.sqrt(exact * (1 - exact) / 20000) and pmin == 1 / 20001
    assert an.perm_p(a, b, 10, 20000, 0) == (p, pmin)  # fixed seed: same input, same output


def test_comparisons_are_every_strain_pair_wild_type_first():
    import pandas as pd
    grp = pd.DataFrame({"strain": ["unc-13", "N2", "N2", "daf-2(e1370)"]})
    assert an.comparisons(grp) == [("N2", "daf-2(e1370)"), ("N2", "unc-13"), ("daf-2(e1370)", "unc-13")]
    assert an.comparisons(grp[grp.strain == "N2"]) == []
