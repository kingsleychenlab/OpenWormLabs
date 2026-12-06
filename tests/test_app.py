"""The results page only displays pipeline outputs: every number /api/page returns must equal the CSV / JSON
output it comes from, exactly (no rounding, no recomputation). Runs on the real outputs; skipped if absent."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from openwormlabs import analysis, meta
from openwormlabs.app import data, export
from openwormlabs.app.paths import summary_dir

ROOT = meta.outputs_root()
AN = ROOT / "analysis"
pytestmark = pytest.mark.skipif(
    not (summary_dir() / "video_summary.csv").exists() or not (AN / "analysis_report.json").exists()
    or not data.worms_csv().exists(),
    reason="no pipeline results on this computer (set up videos and press Run)")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from openwormlabs.app.server import app
    return TestClient(app)


@pytest.fixture(scope="module")
def page(client):
    r = client.get("/api/page")
    assert r.status_code == 200
    return r.json()


def same(a, b) -> bool:
    """Exact equality; missing values (None / NaN) only equal each other."""
    na = a is None or (isinstance(a, float) and math.isnan(a))
    nb = b is None or (isinstance(b, float) and math.isnan(b))
    if na or nb:
        return na and nb
    if isinstance(b, np.integer):
        b = int(b)
    if isinstance(b, np.floating):
        b = float(b)
    if isinstance(b, np.bool_):
        b = bool(b)
    return a == b


def assert_rows(api_rows, df, cols):
    assert len(api_rows) == len(df)
    for r, (_, row) in zip(api_rows, df.iterrows()):
        for c in cols:
            assert same(r[c], row[c]), (c, r[c], row[c])


def report():
    return json.loads((AN / "analysis_report.json").read_text())


def test_dataset_equals_analysis_report(page):
    D = page["dataset"]
    rep = report()
    for r in D["rows"]:
        assert r["source"] == f"{r['assay']}_moving_only"
        src = rep["strains"][r["source"]][r["strain"]]
        for k in ("n_videos", "n_groups", "n_worm_segments", "worm_minutes"):
            assert same(r[k], src[k]), (r["strain"], k)
    # a strain's counts are the same in every comparison that includes it
    for key, src in rep.items():
        if "_vs_" in key and key.endswith("_moving_only") and not key.endswith("small_moving_only"):
            assay = key.split("_")[0]
            for r in D["rows"]:
                if r["assay"] == assay and r["strain"] in src["n_groups"]:
                    assert src["n_groups"][r["strain"]] == r["n_groups"] and src["n_worm_segments"][r["strain"]] == r["n_worm_segments"]
    metas = meta.load_all()
    assert D["n_recorded"] == len(metas) and D["n_compared"] == sum(m.strain_stats for m in metas.values())
    assert set(D["strains"]) == {s for m in metas.values() for s in (m.well_strains.values() or [m.strain]) if s}
    assert D["assays"] == [a for a in ("SWIM", "CRAWL") if f"{a}_moving_only" in rep["strains"]]


@pytest.mark.parametrize("assay", ["SWIM", "CRAWL"])
def test_strain_sections_equal_analysis_outputs(page, assay):
    S = page["swim" if assay == "SWIM" else "crawl"]
    feats = S["features"]
    cw = pd.read_csv(summary_dir() / "compare_worms.csv")
    assert_rows(S["worms"], cw[cw["assay"] == assay], ["video_id", "track", "strain", "group"] + feats)
    pg = pd.read_csv(AN / f"per_group_{assay}_moving_only.csv")
    assert_rows(S["groups"], pg, ["strain", "group", "n_videos", "n_worm_segments"] + feats)
    rep = report()
    assert [(c["a"], c["b"]) for c in S["comparisons"]] == [tuple(x) for x in rep["comparisons"][assay]]
    for c in S["comparisons"]:
        r = rep[f"{assay}_{c['a']}_vs_{c['b']}_moving_only"]
        assert c["n_groups"] == r["n_groups"] and c["n_tests"] == r["n_tests"]
        assert same(c["min_q"], r["min_q"]) and same(c["p_min_attainable"], r["p_min_attainable"])
        t = pd.read_csv(AN / f"tests_{assay}_{c['a']}_vs_{c['b']}_moving_only.csv")
        assert c["tested_features"] == list(t["feature"])
        assert_rows(c["tests"], t[t["feature"].isin(feats)], ["feature", "strain_a", "strain_b", "n_groups_a", "n_groups_b",
                                                              "mean_a", "mean_b", "hedges_g_b_minus_a", "p_perm", "q_bh"])
    assert [s["strain"] for s in S["strains"]] == sorted({w["strain"] for w in S["worms"]}, key=lambda s: (s != analysis.REFERENCE_STRAIN, s))


def test_strain_worms_are_the_analysis_subset():
    """The plotted worms are exactly the strain-statistics subset: same worm count per video as the analysis tables."""
    cw = pd.read_csv(summary_dir() / "compare_worms.csv")
    metas = meta.load_all()
    for assay in ("SWIM", "CRAWL"):
        w = cw[cw["assay"] == assay]
        pv = pd.read_csv(AN / f"per_video_{assay}_moving_only.csv")
        pv = pv[pv["video_id"].map(lambda v: metas[v].strain_stats)]  # e.g. 'Unc 18 MS cla-1' stays out of strain stats
        assert set(w["video_id"]) == set(pv["video_id"])
        counts = w.groupby("video_id").size()
        for _, row in pv.iterrows():
            assert counts.get(row["video_id"], 0) == row["n_worm_segments"], row["video_id"]


def test_transitions_are_the_stored_per_worm_values(page):
    T = page["transitions"]
    cw = pd.read_csv(summary_dir() / "compare_worms.csv")
    c = cw[cw["assay"] == "CRAWL"]
    has = c[T["columns"]].notna().any(axis=1)
    assert T["n_crawl_worms"] == len(c) and len(T["rows"]) == int(has.sum())
    ref = c[has].set_index(["video_id", "track"])
    for r in T["rows"]:
        row = ref.loc[(r["video_id"], r["track"])]
        assert r["strain"] == row["strain"]
        for k in T["columns"]:
            assert same(r[k], row[k]), k
    assert set(T["columns"]) == {x for x in cw.columns if x.startswith("p_") and "_to_" in x}
    s = cw[cw["assay"] == "SWIM"]
    assert T["swim_has_transitions"] == bool(s[T["columns"]].notna().any().any())
    tested = set()
    for f in AN.glob("tests_*_moving_only.csv"):
        if "small" not in f.name:
            tested |= set(pd.read_csv(f)["feature"])
    assert set(T["tested_in_strain_tests"]) == tested & set(T["columns"])


def test_posture_equals_eigenworms(page):
    for a in ("CRAWL", "SWIM"):
        e = json.loads((AN / f"eigenworms_{a}.json").read_text())
        E = page["posture"][a]
        assert E["n_frames"] == e["n_frames"] and E["var_explained"] == e["var_explained"] and E["modes"] == e["modes"]


def test_accuracy_equals_bench_outputs(page):
    from openwormlabs.config import load_config

    A = page["accuracy"]
    rv_file = next((ROOT / "bench" / f for f in data.REVERSAL_FILES if (ROOT / "bench" / f).exists()), None)
    if rv_file is None or not (ROOT / "bench" / "tracking_summary_test.json").exists():
        assert A is None  # benchmarks not run: the page says so
        return
    trk = json.loads((ROOT / "bench" / "tracking_summary_test.json").read_text())
    ht = json.loads((ROOT / "bench" / "headtail_test_summary.json").read_text())
    rv = json.loads(rv_file.read_text())
    assert A["partition"] == trk["partition"] == "TEST" and A["gates"] == load_config("gates")
    for a in ("CRAWL", "SWIM"):
        X = A["assays"][a]
        for k in ("n_scenes", "worm_minutes", "recall_isolated_mean", "precision_mean", "identity_swaps_per_30_worm_min", "skeleton_err_median_bl"):
            assert same(X[k], trk[a][k]), (a, k)
        assert X["n_worms"] == [s["spec"]["n"] for s in trk["scenes"] if s["spec"]["assay"] == a]
        real = all(f"ALL-{x}-nonadv|breaks-real" in ht and f"{x}|real|deployed" in rv for x in ("CRAWL", "SWIM"))
        assert A["breaks"] == ("real" if real else "natural")
        h = ht[f"ALL-{a}-nonadv" + ("|breaks-real" if real else "")]
        assert X["headtail_acc_called"] == h["acc_combined_assigned"] and X["headtail_coverage"] == h["coverage"]
        assert X["reversal_acc_rev"] == rv[f"{a}|{A['breaks']}|deployed"]["acc_rev"]


def test_videos_equal_summary_csv(page):
    vs = pd.read_csv(summary_dir() / "video_summary.csv")
    assert_rows(page["videos"], vs, ["video_id", "assay", "strain", "n_worm_segments", "worm_minutes", "frac_frames_skeleton"])
    metas = meta.load_all()
    assert all(v["strain_stats"] == metas[v["video_id"]].strain_stats for v in page["videos"])


def test_video_summary_is_the_pipeline_aggregation():
    """video_summary.csv holds openwormlabs.analysis.per_video of each video's worm tracks (not an app calculation)."""
    vs = pd.read_csv(summary_dir() / "video_summary.csv")
    for vid in vs["video_id"].unique():
        ft = pd.read_csv(ROOT / "pipeline" / vid / "features_tracks.csv")
        w = ft[ft["class"] == "worm"]
        feats = list(dict.fromkeys((analysis.CRAWL_FEATURES if w.assay.iloc[0] == "CRAWL" else analysis.SWIM_FEATURES) + export.SUMMARY_EXTRA))
        for _, ref in analysis.per_video(w, feats).iterrows():  # one row per strain in a mixed video
            row = vs[(vs.video_id == vid) & (vs.strain == ref["strain"])].iloc[0]
            for c in ref.index:
                assert same(row[c], ref[c]) or (isinstance(ref[c], float) and np.isclose(row[c], ref[c], rtol=1e-15, atol=0)), (vid, c)


def test_table_and_download_equal_per_worm_csv(page, client):
    pw = pd.read_csv(data.worms_csv())
    T = page["table"]
    assert T["n_rows"] == len(pw) and T["n_columns"] == pw.shape[1]
    assert_rows(T["rows"], pw, T["columns"])
    r = client.get("/download/worm_features.csv")
    assert r.status_code == 200 and r.content == data.worms_csv().read_bytes()


def test_old_flows_are_gone(client):
    for path in ("/api/compare", "/api/about", "/api/runs/x"):
        assert client.get(path).status_code == 404
    assert client.post("/api/upload").status_code in (404, 405)


def test_page_with_one_assay_and_no_benchmark(crawl_only_outputs, monkeypatch):
    monkeypatch.setenv("OPENWORMLABS_OUTPUTS_ROOT", str(crawl_only_outputs))
    P = data.page()
    assert P["swim"]["strains"] == [] and P["swim"]["comparisons"] == [] and P["posture"]["SWIM"] is None
    assert P["accuracy"] is None and P["dataset"]["assays"] == ["CRAWL"]
    assert P["crawl"]["comparisons"] and {w["assay"] for w in P["table"]["rows"]} == {"CRAWL"}
