"""Shared fixtures."""

import json
import os
import shutil

import pandas as pd
import pytest


@pytest.fixture(scope="session")
def crawl_only_outputs(tmp_path_factory):
    """Outputs as another lab might have them: crawling videos only, benchmarks never run. Built from this
    computer's real outputs by dropping the swimming parts (pipeline/ is linked, not copied)."""
    from openwormlabs import meta
    from openwormlabs.app import data
    from openwormlabs.app.paths import summary_dir

    root, an = meta.outputs_root(), meta.outputs_root() / "analysis"
    if not (an / "analysis_report.json").exists() or not data.worms_csv().exists():
        pytest.skip("no pipeline results on this computer")
    out = tmp_path_factory.mktemp("crawl_only") / "outputs"
    (out / "analysis").mkdir(parents=True)
    (out / "app" / "summary").mkdir(parents=True)
    (out / "pipeline").symlink_to(root / "pipeline")
    for f in an.iterdir():
        if "SWIM" not in f.name and f.name not in ("analysis_report.json", "per_worm_features.csv"):
            shutil.copy(f, out / "analysis" / f.name)
    rep = json.loads((an / "analysis_report.json").read_text())
    rep = {k: v for k, v in rep.items() if not k.startswith("SWIM") and k != "eigenworms_SWIM"}
    rep["comparisons"] = {"CRAWL": rep["comparisons"]["CRAWL"]}
    rep["strains"] = {k: v for k, v in rep["strains"].items() if k.startswith("CRAWL")}
    (out / "analysis" / "analysis_report.json").write_text(json.dumps(rep))
    os.utime(out / "analysis" / "analysis_report.json", (0, 0))  # older than the tables: the app keeps them
    for name in ("video_summary.csv", "compare_worms.csv"):
        t = pd.read_csv(summary_dir() / name)
        t[t["assay"] == "CRAWL"].to_csv(out / "app" / "summary" / name, index=False)
    pw = pd.read_csv(data.worms_csv())
    pw[pw["assay"] == "CRAWL"].to_csv(out / "analysis" / "per_worm_features.csv", index=False)
    return out
