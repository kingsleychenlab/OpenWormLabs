"""Stage 7: per-strain comparison WITHIN each assay.

Units of analysis. A "worm" here is a track segment (identity is not carried across merges, so one animal
can contribute several segments). Segments are summarised per video (duration-weighted median), videos per
biological group (strain + preparation date; same-plate re-recordings are one group), and the
GROUP is the independent unit for statistics. Worm-level numbers are shown descriptively only
(pseudo-replication).

Single features: exact two-sided permutation test of the difference in group means (all relabelings),
Hedges' g on group means, Benjamini-Hochberg FDR across features. With n groups the smallest attainable p is
2 / C(n1+n2, n1); it is reported so that "not significant" is not mistaken for "no difference". With many groups
(more relabelings than `perm_exact_max`) a fixed-seed random sample of relabelings is used instead.

Every pair of strains recorded in an assay is compared, the reference strain (analysis.reference_strain in
configs/pipeline.yaml) first.

Multi-feature separation: standardised L2 logistic regression on per-worm features, leave-one-GROUP-out
cross-validation; per-video prediction = mean worm probability; compared with the best single feature chosen
inside each training fold. Significance by group-label permutation (fixed seed).
"""

from __future__ import annotations

import itertools
import json
import math
import warnings
from typing import Any

import numpy as np
import pandas as pd

from openwormlabs import meta
from openwormlabs.config import load_config

CRAWL_FEATURES = [
    "speed_abs_median_bl_s", "speed_abs_p90_bl_s", "speed_forward_median_bl_s", "speed_backward_median_bl_s",
    "acc_abs_median_bl_s2", "frac_forward", "frac_backward", "frac_paused", "frac_turn", "reversal_rate_per_min",
    "reversal_duration_median_s", "forward_bout_median_s", "omega_rate_per_min", "upsilon_rate_per_min",
    "curvature_rms_1_per_bl", "max_amplitude_ratio", "bend_head_abs_mean_deg", "bend_midbody_abs_mean_deg",
    "bend_tail_abs_mean_deg", "bend_freq_fft_hz", "bend_amplitude_median_deg", "bend_amplitude_cv",
    "tortuosity_median", "smoothness_sparc_median",
    # transition probabilities (p_*) are in the CSVs but not tested: per segment they rest on 0-2 bouts and are mostly
    # exactly 0 or 1, so they cannot carry a group-level effect estimate at this n
]
SWIM_FEATURES = [
    # bend_freq_zero_cross_hz is exactly thrash_rate_per_min / 120 (same count) -> only one of them is tested
    "thrash_rate_per_min", "bend_freq_fft_hz", "frac_active", "activity_median_rad_s",
    "curvature_rms_1_per_bl", "max_amplitude_ratio", "bend_head_abs_mean_deg", "bend_midbody_abs_mean_deg",
    "bend_tail_abs_mean_deg", "bend_amplitude_median_deg", "bend_amplitude_cv", "speed_abs_median_bl_s",
]
REFERENCE_STRAIN = load_config("pipeline")["analysis"]["reference_strain"]  # listed first: effects read "other minus it"
OUTPUT_PATTERNS = ("per_video_*.csv", "per_group_*.csv", "tests_*.csv", "classification_*.csv", "eigenworms_*.json",
                   "per_worm_features.csv", "analysis_report.json")


def strain_order(strains) -> list[str]:
    return sorted(set(strains), key=lambda s: (s != REFERENCE_STRAIN, s))


def comparisons(grp: pd.DataFrame) -> list[tuple[str, str]]:
    """Every pair of strains that has at least one group, the reference strain first."""
    return list(itertools.combinations(strain_order(grp.strain), 2))


def comparison_key(assay: str, s1: str, s2: str, tag: str) -> str:
    """Report key and file-name stem (strain names never contain '_', see videosetup.STRAIN_RE)."""
    return f"{assay}_{s1}_vs_{s2}_{tag}"


def size_class(df: pd.DataFrame, p: dict[str, Any]) -> pd.Series:
    """'large' / 'small' / 'oversize' per segment. SWIM: length in mm (bimodal: larvae 0.1-0.45 mm, L4/adults
    0.5-1.3 mm); > swim_max_mm is likely a two-worm detection. CRAWL: px (no scale; one magnification assumed)."""
    out = pd.Series("large", index=df.index)
    sw = df.assay == "SWIM"
    lmm = df.length_px * df.mm_per_px
    out[sw & (lmm < p["swim_large_min_mm"])] = "small"
    out[sw & (lmm >= p["swim_max_mm"])] = "oversize"
    out[~sw & (df.length_px < p["crawl_large_min_px"])] = "small"
    return out


def load_features(include_immobile: bool = False, size: str = "large") -> pd.DataFrame:
    """Worm segments of set-up videos; size = 'large' (primary), 'small' or 'all' (oversize always excluded).
    A video whose setup changed after its features were computed is left out until its features are re-run."""
    metas = meta.load_all()
    frames = []
    for vid, m in sorted(metas.items()):
        if not m.ready:
            continue
        if meta.features_outdated(vid):
            print(f"leaving out {vid}: its setup changed after its features were computed (run: openwormlabs run)")
            continue
        f = meta.outputs_root() / "pipeline" / vid / "features_tracks.csv"
        if f.exists() and f.stat().st_size > 1:
            try:
                frames.append(pd.read_csv(f))
            except pd.errors.EmptyDataError:
                continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["strain_stats"] = df["video_id"].map(lambda v: metas[v].strain_stats)
    keep = df["class"].isin(["worm", "immobile"] if include_immobile else ["worm"])
    df = df[keep].copy()
    df["size_class"] = size_class(df, load_config("pipeline")["analysis"])
    if size == "all":
        return df[df.size_class != "oversize"].copy()
    return df[df.size_class == size].copy()


def wmedian(x: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return float("nan")
    x, w = x[ok], w[ok]
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


POOLED_PREFIXES = ("frac_", "p_")  # time fractions / transition probabilities: pooled over known-state time
POOLED_SUFFIXES = ("_rate_per_min",)  # event rates: total events / total exposure


def is_pooled(f: str) -> bool:
    return f.startswith(POOLED_PREFIXES) or f.endswith(POOLED_SUFFIXES)


def wmean(x: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return float(np.sum(x[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else float("nan")


def per_video(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Per-video value of each feature over its worm segments. Event rates, time fractions and transition
    probabilities are POOLED (weighted mean = total events / total exposure, weights = known-state time for CRAWL
    state features, segment duration otherwise); a median of zero-inflated per-segment rates would be 0 whenever
    most segments have no event. Other features: duration-weighted median."""
    rows = []
    for (vid, strain, group), g in df.groupby(["video_id", "strain", "group"]):  # one row per strain in mixed videos
        r = {"video_id": vid, "strain": strain, "group": group, "assay": g["assay"].iloc[0],
             "n_worm_segments": len(g), "worm_minutes": g["duration_s"].sum() / 60,
             "median_length_px": float(np.median(g["length_px"])),
             # duration-weighted, like the features (the unweighted median hid stage mixing)
             "length_wmedian_px": wmedian(g["length_px"].to_numpy(float), g["duration_s"].to_numpy(float))}
        dur = g["duration_s"].to_numpy(float)
        known = dur * g["frac_state_known"].to_numpy(float) if "frac_state_known" in g else dur
        for f in feats:
            if f not in g:
                continue
            x = g[f].to_numpy(float)
            if is_pooled(f):
                state_based = "frac_state_known" in g and (f.startswith(("frac_forward", "frac_backward", "frac_paused",
                                                                         "frac_turn", "p_")) or f in ("reversal_rate_per_min",))
                r[f] = wmean(x, known if state_based else dur)
            else:
                r[f] = wmedian(x, dur)
        rows.append(r)
    return pd.DataFrame(rows)


def per_group(pv: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    agg = {f: "mean" for f in feats if f in pv}
    agg.update({"n_worm_segments": "sum", "worm_minutes": "sum", "video_id": "count", "median_length_px": "mean"})
    g = pv.groupby(["strain", "group"]).agg(agg).reset_index().rename(columns={"video_id": "n_videos"})
    return g


def exact_perm_p(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sided exact permutation p for difference in means; returns (p, min attainable p)."""
    x = np.r_[a, b]
    n, na = len(x), len(a)
    obs = abs(a.mean() - b.mean())
    combos = list(itertools.combinations(range(n), na))
    cnt = 0
    for c in combos:
        m = np.zeros(n, bool)
        m[list(c)] = True
        if abs(x[m].mean() - x[~m].mean()) >= obs - 1e-12:
            cnt += 1
    # the observed labelling always counts; with equal group sizes its mirror image gives the same |diff|
    return cnt / len(combos), (2 if na == n - na else 1) / len(combos)


def perm_p(a: np.ndarray, b: np.ndarray, max_exact: int, n_random: int, seed: int) -> tuple[float, float]:
    """exact_perm_p when there are at most max_exact relabelings; otherwise n_random random relabelings (fixed
    seed) with p = (hits + 1) / (n_random + 1), which never reports p = 0."""
    if math.comb(len(a) + len(b), len(a)) <= max_exact:
        return exact_perm_p(a, b)
    x = np.r_[a, b]
    obs = abs(a.mean() - b.mean())
    perm = np.argsort(np.random.default_rng(seed).random((n_random, len(x))), axis=1)
    diff = np.abs(x[perm[:, :len(a)]].mean(axis=1) - x[perm[:, len(a):]].mean(axis=1))
    return (int(np.sum(diff >= obs - 1e-12)) + 1) / (n_random + 1), 1 / (n_random + 1)


def hedges_g(a: np.ndarray, b: np.ndarray, min_n: int = 3) -> float:
    """Hedges' g (b - a). NaN unless both sides have >= min_n groups: with 2 groups the pooled SD is too unstable
    (review: a 3-vs-2 group comparison gave g = 14)."""
    na, nb = len(a), len(b)
    if na < max(2, min_n) or nb < max(2, min_n):
        return float("nan")
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return float("nan")
    J = 1 - 3 / (4 * (na + nb) - 9)
    return float(J * (b.mean() - a.mean()) / sp)


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    o = np.argsort(pv)
    m = len(pv)
    adj = pv[o] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(adj, 1)
    q[ok] = out
    return q


def single_feature_tests(grp: pd.DataFrame, feats: list[str], s1: str, s2: str, max_exact: int = 100_000,
                         n_random: int = 20_000, seed: int = 0) -> pd.DataFrame:
    rows = []
    for f in feats:
        if f not in grp:
            continue
        a = grp.loc[grp.strain == s1, f].dropna().to_numpy(float)
        b = grp.loc[grp.strain == s2, f].dropna().to_numpy(float)
        if len(a) < 1 or len(b) < 1:
            continue
        r = {"feature": f, "strain_a": s1, "strain_b": s2, "n_groups_a": len(a), "n_groups_b": len(b),
             "mean_a": a.mean(), "mean_b": b.mean(), "hedges_g_b_minus_a": hedges_g(a, b)}
        if len(a) >= 2 and len(b) >= 2:
            r["p_perm"], r["p_min_attainable"] = perm_p(a, b, max_exact, n_random, seed)
        else:
            r["p_perm"], r["p_min_attainable"] = np.nan, np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    if len(out):
        out["q_bh"] = bh(out["p_perm"].to_numpy())
    return out


def logo_classification(df: pd.DataFrame, feats: list[str], s1: str, s2: str, n_perm: int, seed: int) -> dict[str, Any]:
    """Leave-one-group-out: multi-feature logistic regression vs best single feature (chosen in-fold). Predictions
    are scored per video and group (a video with two strains counts once per strain; when one of its groups is held
    out, the other strain's worms from the same video stay in training)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    d = df[df.strain.isin([s1, s2]) & df.strain_stats].copy()
    feats = [f for f in feats if f in d and d[f].notna().mean() > 0.5]
    ng = d.groupby("strain").group.nunique()
    if not feats or ng.get(s1, 0) < 2 or ng.get(s2, 0) < 2:
        # with one group of a strain, leaving it out leaves no training example of that strain: not estimable
        return {"status": "not estimable (< 2 groups for a strain)", "n_groups": int(d.group.nunique())}
    y = (d.strain == s2).to_numpy(int)
    X = d[feats].to_numpy(float)
    groups = d.group.to_numpy()
    vids = d.video_id.to_numpy()

    def cv(yv: np.ndarray) -> tuple[pd.DataFrame, float, float]:
        pm = np.full(len(yv), np.nan)
        ps = np.full(len(yv), np.nan)
        for g in np.unique(groups):
            te = groups == g
            tr = ~te
            if len(np.unique(yv[tr])) < 2:
                continue
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
            model.fit(X[tr], yv[tr])
            pm[te] = model.predict_proba(X[te])[:, 1]
            # best single feature in the training fold (AUC, sign-aware), then logistic on it
            best, best_auc = None, 0.5
            for j in range(X.shape[1]):
                xj = X[tr, j]
                ok = np.isfinite(xj)
                if ok.sum() < 5 or len(np.unique(yv[tr][ok])) < 2:
                    continue
                auc = roc_auc_score(yv[tr][ok], xj[ok])
                if max(auc, 1 - auc) > best_auc:
                    best, best_auc = j, max(auc, 1 - auc)
            if best is not None:
                m1 = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                   LogisticRegression(max_iter=2000, class_weight="balanced"))
                m1.fit(X[tr][:, [best]], yv[tr])
                ps[te] = m1.predict_proba(X[te][:, [best]])[:, 1]
        res = pd.DataFrame({"video_id": vids, "group": groups, "y": yv, "p_multi": pm, "p_single": ps})
        # one unit per video and group: a video with two strains in different wells is two units, never averaged
        pv = res.groupby(["video_id", "group"]).mean(numeric_only=True)
        return pv, bal_acc(pv.y > 0.5, pv.p_multi), bal_acc(pv.y > 0.5, pv.p_single)

    def bal_acc(truth: pd.Series, prob: pd.Series) -> float:
        """Balanced accuracy at the video level (mean of per-strain recalls; 0.5 = chance whatever the class mix)."""
        t, pr = truth.to_numpy(bool), (prob > 0.5).to_numpy(bool)
        return float(np.mean([np.mean(pr[t] == t[t]), np.mean(pr[~t] == t[~t])]))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pv, acc_m, acc_s = cv(y)
        rng = np.random.default_rng(seed)
        ug = np.unique(groups)
        glab = {g: int(y[groups == g][0]) for g in ug}
        null_m, null_s = [], []
        for _ in range(n_perm):
            perm = rng.permutation([glab[g] for g in ug])
            mp = dict(zip(ug, perm))
            yp = np.array([mp[g] for g in groups])
            _, am, as_ = cv(yp)
            null_m.append(am)
            null_s.append(as_)
    from sklearn.metrics import roc_auc_score as _auc
    yv_ = (pv.y > 0.5).to_numpy(int)
    auc_m = float(_auc(yv_, pv.p_multi)) if len(np.unique(yv_)) == 2 and pv.p_multi.notna().all() else float("nan")
    auc_s = float(_auc(yv_, pv.p_single)) if len(np.unique(yv_)) == 2 and pv.p_single.notna().all() else float("nan")
    return {"status": "ok", "strain_a": s1, "strain_b": s2, "n_worm_segments": int(len(d)), "n_videos": int(pv.shape[0]),
            "n_groups": int(len(ug)), "features": feats,
            "video_balanced_accuracy_multi": acc_m, "video_balanced_accuracy_single": acc_s,
            "video_auc_multi": auc_m, "video_auc_single": auc_s,
            "majority_baseline_accuracy": float(max(yv_.mean(), 1 - yv_.mean())),
            "p_perm_multi": float((1 + np.sum(np.array(null_m) >= acc_m)) / (1 + n_perm)),
            "p_perm_single": float((1 + np.sum(np.array(null_s) >= acc_s)) / (1 + n_perm)),
            "p_perm_resolution": 1 / (1 + n_perm),
            "n_perm": n_perm, "per_video": pv.reset_index().to_dict(orient="records")}


def confound_checks() -> dict[str, Any]:
    """Per-video key features by strain within fps strata and on same-day pairs (blocking), and the relation to
    worm length: rank correlation WITHIN each strain (length in mm for SWIM, where magnification differs between
    sessions; px for CRAWL, single magnification) and an OLS model feature ~ strain + length giving the strain
    difference adjusted for length. Moving worms, strain_stats videos only."""
    from scipy.stats import spearmanr

    metas = meta.load_all()
    out: dict[str, Any] = {}
    for assay, feat in (("SWIM", "thrash_rate_per_min"), ("SWIM", "bend_freq_fft_hz"), ("CRAWL", "speed_abs_median_bl_s")):
        f = meta.outputs_root() / "analysis" / f"per_video_{assay}_moving_only.csv"
        if not f.exists():
            continue
        pv = pd.read_csv(f)
        pv = pv[pv.video_id.map(lambda v: metas[v].strain_stats)].copy()
        pv["fps"] = pv.video_id.map(lambda v: float(metas[v].nominal_fps))
        pv["day"] = pv.group.str.split("_").str[-1]
        mm = pv.video_id.map(lambda v: metas[v].mm_per_px)
        if assay == "SWIM" and mm.notna().all():
            pv["size"], size_unit = pv.length_wmedian_px * mm, "mm"
        else:
            pv["size"], size_unit = pv.length_wmedian_px, "px"
        strata = {str(k): {s: [round(x, 3) for x in g.loc[g.strain == s, feat]] for s in sorted(g.strain.unique())}
                  for k, g in pv.groupby("fps")}
        days = {}
        for day, g in pv.groupby("day"):
            if g.strain.nunique() > 1:
                days[day] = {s: [round(x, 3) for x in g.loc[g.strain == s, feat]] for s in sorted(g.strain.unique())}
        within = {}
        for s_, g in pv.groupby("strain"):
            if len(g) >= 4:
                r = spearmanr(g["size"], g[feat], nan_policy="omit")
                within[s_] = {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(len(g)),
                              "median_size": float(g["size"].median())}
        ols = None
        strains = sorted(pv.strain.unique())
        if len(strains) == 2 and pv[feat].notna().all():
            X = np.c_[np.ones(len(pv)), (pv.strain == strains[1]).astype(float), pv["size"] - pv["size"].mean()]
            beta, *_ = np.linalg.lstsq(X, pv[feat].to_numpy(float), rcond=None)
            raw = float(pv.loc[pv.strain == strains[1], feat].mean() - pv.loc[pv.strain == strains[0], feat].mean())
            ols = {"strain_effect_adjusted": float(beta[1]), "strain_effect_raw": raw,
                   "size_slope_per_unit": float(beta[2]), "reference": strains[0], "n_videos": int(len(pv))}
        out[f"{assay}:{feat}"] = {"by_fps": strata, "same_day": days, "size_unit": size_unit,
                                  "within_strain_spearman_vs_size": within, "ols_strain_plus_size": ols}
    return out


def eigenworms(assay: str, max_frames: int, seed: int) -> dict[str, Any]:
    """PCA of mean-subtracted tangent angles (48) of head-oriented good skeletons (Stephens et al. 2008)."""
    import h5py

    from openwormlabs.features import tangent_angles

    rng = np.random.default_rng(seed)
    metas = meta.load_all()
    angs = []
    for vid, m in sorted(metas.items()):
        if m.assay != assay:
            continue
        f = meta.outputs_root() / "pipeline" / vid / "timeseries.h5"
        if not f.exists():
            continue
        C = dict(np.load(meta.outputs_root() / "pipeline" / vid / "classes.npz"))
        with h5py.File(f, "r") as h:
            for tid in h:
                if C["track_class"][int(tid)] != b"worm":
                    continue
                sk = h[tid]["skel"][:]
                ori = h[tid]["oriented"][:]
                ok = np.isfinite(sk[:, 0, 0]) & ori
                if ok.sum():
                    angs.append(tangent_angles(sk[ok].astype(float)))
    if not angs:
        return {"status": "no data"}
    A = np.concatenate(angs)
    if len(A) > max_frames:
        A = A[rng.choice(len(A), max_frames, replace=False)]
    C = np.cov(A.T)
    w, v = np.linalg.eigh(C)
    o = np.argsort(w)[::-1]
    w, v = w[o], v[:, o]
    for k in range(v.shape[1]):  # fixed sign convention
        if v[np.argmax(np.abs(v[:, k])), k] < 0:
            v[:, k] *= -1
    return {"status": "ok", "assay": assay, "n_frames": int(len(A)), "var_explained": (w / w.sum()).tolist(),
            "modes": v[:, :6].T.tolist()}


def strain_counts(d: pd.DataFrame, pvs: pd.DataFrame, grp: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Groups, videos, worm segments and worm minutes per strain that enter the strain statistics."""
    out = {}
    for s in strain_order(grp.strain):
        w = d[(d.strain == s) & d.strain_stats]
        out[s] = {"n_groups": int((grp.strain == s).sum()), "n_videos": int((pvs.strain == s).sum()),
                  "n_worm_segments": int(w.shape[0]), "worm_minutes": float(w["duration_s"].sum() / 60)}
    return out


def run_all() -> dict[str, Any]:
    """Every analysis output in outputs/analysis/ (old ones are removed first, so nothing stale survives)."""
    p = load_config("pipeline")["analysis"]
    out_dir = meta.outputs_root() / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    for pattern in OUTPUT_PATTERNS:
        for old in out_dir.glob(pattern):
            old.unlink()
    every = load_features(include_immobile=True, size="all")
    if every.empty:
        print("analysis: no tracked videos yet")
        return {}
    every.to_csv(out_dir / "per_worm_features.csv", index=False)
    report: dict[str, Any] = {"comparisons": {}, "strains": {}}
    test_opts = {"max_exact": p["perm_exact_max"], "n_random": p["perm_random"], "seed": p["seed"]}
    # primary: large worms (L4/adults), moving; sensitivity: + immobile worm-shaped objects; secondary: small worms
    for tag, include_imm, size in (("moving_only", False, "large"), ("with_immobile", True, "large"),
                                   ("small_moving_only", False, "small")):
        df = load_features(include_imm, size)
        for assay, feats in (("CRAWL", CRAWL_FEATURES), ("SWIM", SWIM_FEATURES)):
            d = df[df.assay == assay]
            if d.empty:
                continue
            pv = per_video(d, feats)
            pv.to_csv(out_dir / f"per_video_{assay}_{tag}.csv", index=False)
            pvs = pv[pv.video_id.map(lambda v: meta.load_all()[v].strain_stats)]
            grp = per_group(pvs, feats)
            grp.to_csv(out_dir / f"per_group_{assay}_{tag}.csv", index=False)
            counts = strain_counts(d, pvs, grp)
            report["strains"][f"{assay}_{tag}"] = counts
            pairs = report["comparisons"].setdefault(assay, comparisons(grp))  # chosen by the primary analysis
            for s1, s2 in pairs:
                key = comparison_key(assay, s1, s2, tag)
                tests = single_feature_tests(grp, feats, s1, s2, **test_opts)
                tests.to_csv(out_dir / f"tests_{key}.csv", index=False)
                cls = logo_classification(d[d.strain_stats], feats, s1, s2, p["n_permutations"], p["seed"]) \
                    if tag == "moving_only" else {"status": "skipped (primary analysis only)"}
                c1, c2 = counts.get(s1, {}), counts.get(s2, {})
                report[key] = {**{k: {s1: c1.get(k, 0), s2: c2.get(k, 0)}
                                  for k in ("n_groups", "n_videos", "n_worm_segments", "worm_minutes")},
                               "n_tests": int(len(tests)),
                               "min_q": float(tests.q_bh.min()) if len(tests) and tests.q_bh.notna().any() else None,
                               "p_min_attainable": float(tests.p_min_attainable.min()) if len(tests) and tests.p_min_attainable.notna().any() else None,
                               "top_by_effect": tests.assign(abs_g=tests.hedges_g_b_minus_a.abs()).sort_values("abs_g", ascending=False)
                               .head(5)[["feature", "hedges_g_b_minus_a", "p_perm", "q_bh"]].to_dict(orient="records") if len(tests) else [],
                               "classification": {k: v for k, v in cls.items() if k != "per_video"}}
                if cls.get("per_video"):
                    pd.DataFrame(cls["per_video"]).to_csv(out_dir / f"classification_{key}.csv", index=False)
    report["confounds"] = confound_checks()
    for assay in ("CRAWL", "SWIM"):
        ew = eigenworms(assay, p["eigen_max_frames"], p["seed"])
        (out_dir / f"eigenworms_{assay}.json").write_text(json.dumps(ew))
        report[f"eigenworms_{assay}"] = {k: (v[:6] if k == "var_explained" else v) for k, v in ew.items() if k != "modes"}
    (out_dir / "analysis_report.json").write_text(json.dumps(report, indent=1, default=float))
    return report


if __name__ == "__main__":
    print(json.dumps(run_all(), indent=1, default=float))
