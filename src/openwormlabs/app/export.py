"""Display tables for the results page, built from pipeline outputs with pipeline code.

The app never computes a behaviour number itself. Per-video summary values come from the pipeline's own
aggregation (`openwormlabs.analysis.per_video`, the function behind outputs/analysis/per_video_*.csv) applied to
each video's worm tracks; the strain-comparison worms are `openwormlabs.analysis.load_features` (the subset the
strain statistics use). Both are written to CSV and the API only reads those CSVs.

  python -m openwormlabs.app.export
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from openwormlabs import analysis, meta
from openwormlabs.app.paths import summary_dir

SUMMARY_EXTRA = ["frac_frames_skeleton", "frac_frames_oriented", "frac_frames_head_call", "speed_abs_median_bl_s",
                 "reversal_rate_per_min", "thrash_rate_per_min", "frac_active"]


def stage_dir(video_id: str) -> Path:
    return meta.outputs_root() / "pipeline" / video_id


def has_results(video_id: str) -> bool:
    f = stage_dir(video_id) / "features_tracks.csv"
    return f.exists() and f.stat().st_size > 1


def summarize_tracks(ft: pd.DataFrame) -> pd.DataFrame:
    """Per-video summary of worm-class tracks with the pipeline's analysis.per_video (pooled rates and
    fractions, duration-weighted medians)."""
    worms = ft[ft["class"] == "worm"]
    if worms.empty:
        return pd.DataFrame()
    assay = worms["assay"].iloc[0]
    feats = list(dict.fromkeys((analysis.CRAWL_FEATURES if assay == "CRAWL" else analysis.SWIM_FEATURES) + SUMMARY_EXTRA))
    return analysis.per_video(worms, feats)


def stage_info(d: Path) -> dict[str, Any]:
    """Tracking-quality values copied from the stage summaries (no computation)."""
    out: dict[str, Any] = {}
    sk = d / "skeleton.json"
    if sk.exists():
        s = json.loads(sk.read_text())
        out["skeleton_good_frac"] = s.get("good_frac")
        for k, v in s.get("flag_counts", {}).items():
            out[f"flagged_{k}"] = v
    ht = d / "headtail.json"
    if ht.exists():
        h = json.loads(ht.read_text())
        out["head_frac_p_ge_0.9"] = h.get("frac_frames_p_ge_0.9")
        out["head_frames_assigned"] = h.get("frames_assigned")
    return out


def summary_for_dir(d: Path) -> pd.DataFrame:
    ft = pd.read_csv(d / "features_tracks.csv")
    s = summarize_tracks(ft)
    if s.empty:
        return s
    for k, v in stage_info(d).items():
        s[k] = v
    return s


def export_saved_summaries() -> dict[str, Path]:
    """summary/video_summary.csv (every video, all worm tracks) and summary/compare_worms.csv (the
    strain-comparison subset chosen by analysis.load_features: set-up videos, large moving worms)."""
    rows = []
    for vid in sorted(meta.load_all()):
        if has_results(vid):
            s = summary_for_dir(stage_dir(vid))
            if not s.empty:
                rows.append(s)
    if not rows:
        return {}
    vs = pd.concat(rows, ignore_index=True)
    out = {"video_summary": summary_dir() / "video_summary.csv", "compare_worms": summary_dir() / "compare_worms.csv"}
    vs.to_csv(out["video_summary"], index=False)
    cw = analysis.load_features(include_immobile=False, size="large")
    cw = cw[cw["strain_stats"]]
    cw.to_csv(out["compare_worms"], index=False)
    return out


def main(argv: list[str]) -> None:
    out = export_saved_summaries()
    print(json.dumps({k: str(v) for k, v in out.items()}))


if __name__ == "__main__":
    main(sys.argv[1:])
