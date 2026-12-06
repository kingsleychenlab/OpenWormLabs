"""Read-only views of pipeline outputs for the results page. Every value is passed through exactly as stored in
the CSV / JSON outputs (NaN -> null); nothing here computes a behaviour number or a statistic. Counts of
metadata rows (videos recorded) and list order are the only things decided here. A part with no outputs yet
(an assay without videos, benchmarks not run) is null or empty, and the page says so."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from openwormlabs import meta
from openwormlabs.analysis import REFERENCE_STRAIN, comparison_key, strain_order
from openwormlabs.app.paths import summary_dir

SWIM_FEATURES = ["thrash_rate_per_min", "frac_active"]
CRAWL_FEATURES = ["speed_abs_median_bl_s", "reversal_rate_per_min", "frac_forward", "frac_backward", "frac_turn", "frac_paused"]
REVERSAL_FILES = ("reversal_test_deployed_summary.json", "reversal_test_v1_deployed_summary.json")  # bench_reversal TEST
STATES = ["forward", "backward", "turn", "paused"]  # display order of the transition columns
TRANSITIONS = [f"p_{a}_to_{b}" for a in STATES for b in STATES if a != b]
TABLE_COLUMNS = ["video_id", "track", "strain", "assay", "group", "class", "size_class", "duration_s", "length_mm", "length_px",
                 "frac_frames_skeleton", "speed_abs_median_bl_s", "reversal_rate_per_min", "frac_forward", "frac_backward",
                 "frac_turn", "frac_paused", "thrash_rate_per_min", "frac_active", "bend_freq_fft_hz"]


def clean(x: Any) -> Any:
    """JSON-safe copy: NaN/inf -> None, numpy scalars -> Python."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return clean(df.to_dict(orient="records"))


def analysis_dir() -> Path:
    return meta.outputs_root() / "analysis"


def worms_csv() -> Path:
    """Every worm track of every video with all its features (written by `openwormlabs analysis`)."""
    return analysis_dir() / "per_worm_features.csv"


def has_results() -> bool:
    return (analysis_dir() / "analysis_report.json").exists() and (summary_dir() / "compare_worms.csv").exists()


@lru_cache(maxsize=2)
def _read_report(path: Path, mtime: float) -> dict[str, Any]:
    return json.loads(path.read_text())


def _report() -> dict[str, Any]:
    """analysis_report.json, re-read whenever the analysis is re-run."""
    path = analysis_dir() / "analysis_report.json"
    return _read_report(path, path.stat().st_mtime)


def _comparisons(assay: str) -> list[tuple[str, str]]:
    return [tuple(c) for c in _report().get("comparisons", {}).get(assay, [])]


def _compare_worms() -> pd.DataFrame:
    """The strain-comparison subset (large moving worms of strain_stats videos), as analysis.load_features gives it."""
    return pd.read_csv(summary_dir() / "compare_worms.csv")


# ------------------------------------------------------------------------------------------ sections
def strain_counts(assay: str) -> list[dict[str, Any]]:
    """Per-strain videos / groups / worm tracks / worm minutes of the moving-only analysis (analysis_report.json)."""
    key = f"{assay}_moving_only"
    return [{"assay": assay, "strain": s, **c, "source": key} for s, c in _report().get("strains", {}).get(key, {}).items()]


def dataset() -> dict[str, Any]:
    metas = meta.load_all()
    return {"rows": strain_counts("SWIM") + strain_counts("CRAWL"),
            "n_recorded": len(metas), "n_compared": sum(m.strain_stats for m in metas.values()),
            "strains": strain_order(s for m in metas.values() for s in (m.well_strains.values() or [m.strain]) if s),
            "assays": [a for a in ("SWIM", "CRAWL") if strain_counts(a)]}


def strain_section(assay: str, feats: list[str]) -> dict[str, Any]:
    pg_file = analysis_dir() / f"per_group_{assay}_moving_only.csv"
    if not pg_file.exists():  # no videos of this assay
        return {"assay": assay, "features": feats, "strains": [], "comparisons": [], "worms": [], "groups": []}
    cw = _compare_worms()
    w = cw[cw["assay"] == assay]
    pg = pd.read_csv(pg_file)
    comps = []
    for a, b in _comparisons(assay):
        key = comparison_key(assay, a, b, "moving_only")
        r = _report()[key]
        t = pd.read_csv(analysis_dir() / f"tests_{key}.csv")
        comps.append({"a": a, "b": b, "n_groups": r["n_groups"], "n_tests": r["n_tests"], "min_q": r["min_q"],
                      "p_min_attainable": r["p_min_attainable"], "tested_features": list(t["feature"]),
                      "tests": records(t[t["feature"].isin(feats)][["feature", "strain_a", "strain_b", "n_groups_a", "n_groups_b",
                                                                     "mean_a", "mean_b", "hedges_g_b_minus_a", "p_perm", "q_bh"]])})
    return {"assay": assay, "features": feats, "strains": strain_counts(assay), "comparisons": comps,
            "worms": records(w[["video_id", "track", "strain", "group"] + feats]),
            "groups": records(pg[["strain", "group", "n_videos", "n_worm_segments"] + feats])}


def transitions() -> dict[str, Any]:
    """Per-worm switch probabilities between motion states (crawling only; the pipeline computes none for swimming)
    for the crawling comparison worms that have any. No averaging across worms."""
    cw = _compare_worms().reindex(columns=["video_id", "track", "strain", "group", "assay"] + TRANSITIONS)
    c = cw[cw["assay"] == "CRAWL"]
    has = c[TRANSITIONS].notna().any(axis=1)
    rows = c[has].assign(_ref_first=c["strain"] != REFERENCE_STRAIN).sort_values(["_ref_first", "strain", "video_id", "track"])
    swim = cw[cw["assay"] == "SWIM"]
    tested = sorted({f for a in ("CRAWL", "SWIM") for x, y in _comparisons(a)
                     for f in pd.read_csv(analysis_dir() / f"tests_{comparison_key(a, x, y, 'moving_only')}.csv")["feature"]})
    return {"columns": TRANSITIONS, "states": STATES, "rows": records(rows[["video_id", "track", "strain", "group"] + TRANSITIONS]),
            "n_crawl_worms": int(len(c)), "swim_has_transitions": bool(swim[TRANSITIONS].notna().any().any()),
            "tested_in_strain_tests": [f for f in TRANSITIONS if f in tested]}


def posture() -> dict[str, Any]:
    """Eigenworms per assay; null for an assay without enough oriented frames."""
    out = {}
    for a in ("CRAWL", "SWIM"):
        f = analysis_dir() / f"eigenworms_{a}.json"
        e = json.loads(f.read_text()) if f.exists() else {}
        out[a] = {"n_frames": e["n_frames"], "var_explained": e["var_explained"], "modes": e["modes"]} if e.get("status") == "ok" else None
    return out


def accuracy() -> dict[str, Any] | None:
    """Synthetic TEST benchmarks (python -m openwormlabs.bench tracking-eval / headtail-eval, python -m
    openwormlabs.bench_reversal TEST) and the gates set before testing; null until they have been run."""
    from openwormlabs.config import load_config

    b = meta.outputs_root() / "bench"
    rv_file = next((b / f for f in REVERSAL_FILES if (b / f).exists()), None)
    if not (b / "tracking_summary_test.json").exists() or not (b / "headtail_test_summary.json").exists() or rv_file is None:
        return None
    trk = json.loads((b / "tracking_summary_test.json").read_text())
    ht = json.loads((b / "headtail_test_summary.json").read_text())
    rv = json.loads(rv_file.read_text())
    # head/tail with the break structure of this computer's tracked videos when it was measured, else natural breaks
    br = "real" if all(f"ALL-{a}-nonadv|breaks-real" in ht and f"{a}|real|deployed" in rv for a in ("CRAWL", "SWIM")) else "natural"
    out: dict[str, Any] = {"partition": trk["partition"], "gates": load_config("gates"), "breaks": br, "assays": {}}
    for a in ("CRAWL", "SWIM"):
        t = trk[a]
        h = ht[f"ALL-{a}-nonadv" + ("|breaks-real" if br == "real" else "")]
        out["assays"][a] = {
            "n_scenes": t["n_scenes"], "n_worms": [s["spec"]["n"] for s in trk["scenes"] if s["spec"]["assay"] == a],
            "worm_minutes": t["worm_minutes"],
            "recall_isolated_mean": t["recall_isolated_mean"], "precision_mean": t["precision_mean"],
            "identity_swaps_per_30_worm_min": t["identity_swaps_per_30_worm_min"],
            "skeleton_err_median_bl": t["skeleton_err_median_bl"],
            "headtail_acc_called": h["acc_combined_assigned"], "headtail_coverage": h["coverage"], "headtail_n_clips": h["n_clips"],
            "reversal_acc_rev": rv[f"{a}|{br}|deployed"]["acc_rev"],
            "reversal_n_clips": rv[f"{a}|{br}|deployed"]["n_clips"],
        }
    return out


def videos() -> list[dict[str, Any]]:
    """Tracking confidence per real video (video_summary.csv = analysis.per_video over each video's worm tracks)."""
    vs = pd.read_csv(summary_dir() / "video_summary.csv")
    m = meta.load_all()
    vs = vs[["video_id", "assay", "strain", "n_worm_segments", "worm_minutes", "frac_frames_skeleton"]]
    vs = vs.assign(title=vs["video_id"].map(lambda v: m[v].label if v in m else v),
                   strain_stats=vs["video_id"].map(lambda v: v in m and m[v].strain_stats))
    return records(vs)


def table() -> dict[str, Any]:
    pw = pd.read_csv(worms_csv())
    return {"columns": TABLE_COLUMNS, "rows": records(pw[TABLE_COLUMNS]), "n_rows": int(len(pw)), "n_columns": int(pw.shape[1])}


def page() -> dict[str, Any]:
    return clean({
        "dataset": dataset(),
        "swim": strain_section("SWIM", SWIM_FEATURES),
        "crawl": strain_section("CRAWL", CRAWL_FEATURES),
        "transitions": transitions(),
        "posture": posture(),
        "accuracy": accuracy(),
        "videos": videos(),
        "table": table(),
        "titles": {v: m.label for v, m in meta.load_all().items()},
    })
