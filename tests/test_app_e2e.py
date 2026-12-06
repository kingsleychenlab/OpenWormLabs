"""The app in a real browser (Playwright + the installed Google Chrome).

Opt-in (needs Chrome):  OPENWORMLABS_E2E=1 pytest tests/test_app_e2e.py
Results page: every section rendered, the numbers written in the text and tables are the stored outputs, the
takeaways follow the stored statistics, the explanations keep the style rules (no semicolons, colons or em dashes),
sorting works, and the CSV download is the pipeline file byte for byte.
Videos, Review and Setup: choosing the video folder on first start, the list and the Run bar, selecting a worm,
one-click labels saved and deleted, entering a setup, and setting up several videos at once. The server writes the folder choice, setups and labels
into a temporary folder, never into labels/.
"""

import contextlib
import json
import os
import socket
import subprocess
import sys
import time

import pandas as pd
import pytest

from openwormlabs import meta
from openwormlabs.app import data

pytestmark = pytest.mark.skipif(os.environ.get("OPENWORMLABS_E2E") != "1", reason="set OPENWORMLABS_E2E=1 to run the browser test")
AN = meta.outputs_root() / "analysis"
SECTIONS = ["dataset", "swimming", "crawling", "transitions", "posture", "accuracy", "data"]


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def labels_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("labels")


@contextlib.contextmanager
def mock_env(env):
    """Run with exactly this environment (restored afterwards)."""
    old = dict(os.environ)
    os.environ.clear()
    os.environ.update(env)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(old)


@contextlib.contextmanager
def serve(**env):
    """The app as a user starts it, with the given OPENWORMLABS_* folders; yields its URL."""
    import urllib.request

    port = _port()
    proc = subprocess.Popen([sys.executable, "-m", "openwormlabs.app", "--port", str(port), "--no-browser"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env={**os.environ, **{f"OPENWORMLABS_{k}": str(v) for k, v in env.items()}})
    url = f"http://127.0.0.1:{port}/"
    for _ in range(120):
        try:
            urllib.request.urlopen(url, timeout=1)
            break
        except Exception:
            time.sleep(0.5)
    try:
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=20)


@pytest.fixture(scope="module")
def base(labels_dir):
    root = {"VIDEO_ROOT": meta.video_root()} if meta.video_root() else {}  # the videos chosen on this computer
    with serve(LABELS_ROOT=labels_dir, **root) as url:
        yield url


@pytest.fixture(scope="module")
def browser(base):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        yield b
        b.close()


@pytest.fixture(scope="module")
def loaded(browser, base):
    if not data.has_results():
        pytest.skip("no pipeline results on this computer (test_results_before_anything_was_run covers that page)")
    page = browser.new_page(viewport={"width": 1440, "height": 900}, accept_downloads=True)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(base + "results")
    page.wait_for_selector("body.ready", timeout=30000)
    yield page, errors
    page.close()


def text(page, sel):
    return page.locator(sel).inner_text()


def test_sections_render_without_errors(loaded):
    page, errors = loaded
    assert text(page, ".prelim") == "Preliminary. Not yet validated against hand labels."
    assert [page.locator(f"main > section:nth-of-type({i + 1})").get_attribute("id") for i in range(len(SECTIONS))] == SECTIONS
    for sid in SECTIONS:
        assert page.locator(f"#{sid} h2").count() == 1
        assert page.locator(f"#{sid} .js-plotly-plot, #{sid} table").count() >= 1, sid
        takeaways = page.locator(f"#{sid} .takeaway").all_inner_texts()
        explains = page.locator(f"#{sid} .explain").all_inner_texts()
        assert len(takeaways) == len(explains) >= 1, sid
        for head, note in zip(takeaways, explains):  # each chart: a one-sentence takeaway above, a short note below
            assert head.strip() and note.strip(), sid
            for t in (head, note):
                assert not any(ch in t for ch in (";", ":", "—")), (sid, t)  # style rule: no semicolons, colons, em dashes
            assert head.count(". ") == 0, (sid, head)
            assert 1 + note.count(". ") + 1 <= 3, (sid, note)  # three sentences at most in all
    assert page.evaluate("document.documentElement.scrollWidth") <= 1440
    assert not errors, errors


def test_dataset_table_shows_report_counts(loaded):
    page, _ = loaded
    rep = json.loads((AN / "analysis_report.json").read_text())
    rows = page.locator("#dataset-table tbody tr").all()
    shown = [[c.strip() for c in r.locator("td").all_inner_texts()] for r in rows]
    D = data.dataset()
    assert len(shown) == len(D["rows"])
    for cells, r in zip(shown, D["rows"]):
        src = rep["strains"][r["source"]][r["strain"]]
        assert cells[1] == r["strain"]
        assert cells[2:5] == [str(src["n_videos"]), str(src["n_groups"]), str(src["n_worm_segments"])]
        assert cells[5] == f"{src['worm_minutes']:,.0f}"


def test_takeaways_follow_the_stored_statistics(loaded):
    page, _ = loaded
    rep = json.loads((AN / "analysis_report.json").read_text())
    assert len(rep["comparisons"]["SWIM"]) == 1  # this computer's data: one swimming pair, told in detail
    a, b = rep["comparisons"]["SWIM"][0]
    t = pd.read_csv(AN / f"tests_SWIM_{a}_vs_{b}_moving_only.csv").set_index("feature")
    th, ac = t.loc["thrash_rate_per_min"], t.loc["frac_active"]
    swim = text(page, "#swim-text")
    assert f"{b} groups averaged {th.mean_b:.0f} thrashes per minute and {a} groups {th.mean_a:.0f}" in swim
    assert f"{100 * ac.mean_b:.0f}% versus {100 * ac.mean_a:.0f}%" in swim
    pv = lambda q: f"{q:.3f}" if q < 0.01 else f"{q:.2f}"
    assert f"adjusted p = {pv(th.q_bh)}" in swim and f"adjusted p = {pv(ac.q_bh)}" in swim
    assert ("a gap that is unlikely to be chance" in swim) == (th.q_bh < 0.05)
    assert ("that gap could be chance" in swim) == (ac.q_bh >= 0.05)
    head = text(page, "#swim-takeaway")
    assert (head == f"{b} worms thrash less often than {a} worms.") == (th.q_bh < 0.05 and th.mean_b < th.mean_a)
    crawl = text(page, "#crawl-text")
    mq = [rep[f"CRAWL_{x}_vs_{y}_moving_only"]["min_q"] for x, y in rep["comparisons"]["CRAWL"]]
    differ = any(q is not None and q < 0.05 for q in mq)
    single = any(c["n_groups"] < 2 for c in rep["strains"]["CRAWL_moving_only"].values())
    few = not differ and (single or all(q is None for q in mq))
    assert ("too few groups" in text(page, "#crawl-takeaway")) == few
    if not differ:
        for q in mq:
            assert q is None or f"smallest adjusted p = {pv(q)}" in crawl
    # every strain-average label on the charts is a stored mean of group means
    labels = set(page.locator("#swim-panels .annotation-text").evaluate_all("els => els.map((e) => e.textContent)"))  # SVG text
    assert {f"{th.mean_a:.0f}", f"{th.mean_b:.0f}", f"{100 * ac.mean_a:.0f}%", f"{100 * ac.mean_b:.0f}%"} <= labels


def test_accuracy_text_matches_gates(loaded):
    page, _ = loaded
    A = data.accuracy()
    if A is None:
        assert "not been run" in text(page, "#bench-takeaway")
        return
    g = A["gates"]["detection_recall_isolated_min"]
    misses = [a for a in ("CRAWL", "SWIM") if A["assays"][a]["recall_isolated_mean"] < g]
    assert ("except finding every isolated worm" in text(page, "#bench-takeaway")) == bool(misses)
    assert page.locator("#bench-table td.miss").count() == len(misses)
    gated = [("recall_isolated_mean", "detection_recall_isolated_min", 1), ("precision_mean", "detection_precision_min", 1),
             ("identity_swaps_per_30_worm_min", "id_switches_per_30_worm_minutes_max", -1), ("skeleton_err_median_bl", "skeleton_median_error_bl_max", -1)]
    met = sum((A["assays"][a][k] - A["gates"][g]) * s >= 0 for k, g, s in gated for a in ("CRAWL", "SWIM"))
    assert page.locator("#bench-table .met").count() == met


def test_table_sort_and_download(loaded, tmp_path):
    page, _ = loaded
    pw = pd.read_csv(data.worms_csv())
    for assay, label in (("SWIM", "Swimming"), ("CRAWL", "Crawling")):
        page.click(f"#table-tools .seg button:has-text('{label}')")
        assert page.locator("#worm-table tbody tr").count() == int((pw["assay"] == assay).sum())
    page.click("#worm-table th[data-k='speed_abs_median_bl_s']")
    page.click("#worm-table th[data-k='speed_abs_median_bl_s']")  # descending
    top = page.locator("#worm-table tbody tr").first.locator("td").all_inner_texts()
    col = [c.get_attribute("data-k") for c in page.locator("#worm-table th").all()].index("speed_abs_median_bl_s")
    assert top[col] == f"{pw.loc[pw.assay == 'CRAWL', 'speed_abs_median_bl_s'].max():.3f}"
    with page.expect_download() as dl:
        page.click("#csv")
    f = tmp_path / "dl.csv"
    dl.value.save_as(f)
    assert f.read_bytes() == data.worms_csv().read_bytes()


# --------------------------------------------------------------------------- videos, review, setup
def _open(browser, url):
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(url)
    page.wait_for_selector("body.ready", timeout=30000)
    return page, errors


def test_videos_page_lists_every_video(browser, base):
    if not meta.video_root():
        pytest.skip("no video folder chosen on this computer")
    page, errors = _open(browser, base)
    assert page.locator("h1").inner_text() == "OpenWormLabs"
    assert page.locator(".byline").inner_text() == "Made by Kingsley Chen"
    vids = json.loads(page.evaluate("fetch('/api/videos').then(r => r.text())"))
    assert page.locator("#videos tbody tr").count() == len(vids)
    assert page.locator("#videos .chip.warn").count() == sum(len(v["flags"]) for v in vids)
    assert page.locator("#folder-now").inner_text() == str(meta.video_root())
    run = json.loads(page.evaluate("fetch('/api/run').then(r => r.text())"))
    assert page.locator("#run-btn").is_disabled() == (not (run["todo_track"] or run["todo_update"] or run["analysis_needed"]))
    assert not errors, errors
    page.close()


def _swim_video(base_page):
    """A video tracked as swimming, with more than one well (not set up in the test's empty labels folder)."""
    vids = json.loads(base_page.evaluate("fetch('/api/videos').then(r => r.text())"))
    for v in vids:
        if v["tracked"]:
            info = json.loads(base_page.evaluate(f"fetch('/api/video/{v['video_id']}').then(r => r.text())"))
            if info["roi_assay"] == "SWIM" and len(info["regions"]) > 1:
                return v["video_id"]
    pytest.skip("no tracked multi-well swimming video")


def _click_worm(page, vid, need_head=False):
    """Click the first worm (with an outline, and a head call if asked) of frame 0; returns it."""
    info = json.loads(page.evaluate(f"fetch('/api/video/{vid}').then(r => r.text())"))
    objs = json.loads(page.evaluate(f"fetch('/api/video/{vid}/overlay?start=0&stop=1').then(r => r.text())"))["frames"][0]
    o = next(o for o in objs if o["c"] == "w" and o["k"] and (o["h"] or not need_head))
    box = page.locator("#view").bounding_box()
    s = min(box["width"] / info["width"], box["height"] / info["height"])
    vx, vy = (info["width"] - box["width"] / s) / 2, (info["height"] - box["height"] / s) / 2
    page.mouse.click(box["x"] + (o["ax"] + 0.5 - vx) * s, box["y"] + (o["ay"] + 0.5 - vy) * s)
    page.wait_for_function(f"document.querySelector('#selection').innerText.includes('ID {o['t']}')")
    return o


def test_review_one_click_labels_are_saved_and_deleted(browser, base, labels_dir):
    home, _ = _open(browser, base)
    vid = _swim_video(home)
    home.close()
    page, errors = _open(browser, f"{base}video/{vid}")
    page.wait_for_timeout(1500)  # first tracking chunk
    o = _click_worm(page, vid, need_head=True)
    page.keyboard.press("h")  # head is right
    page.wait_for_function("document.querySelectorAll('#labels li button.x').length === 1")
    rows = json.loads(page.evaluate(f"fetch('/api/video/{vid}/labels').then(r => r.text())"))
    assert len(rows) == 1 and rows[0]["kind"] == "head" and rows[0]["frame"] == 0
    head = (o["k"][0], o["k"][1]) if o["h"] > 0 else (o["k"][-2], o["k"][-1])
    assert (rows[0]["x"], rows[0]["y"]) == pytest.approx(head, abs=0.01)
    assert (labels_dir / "review" / f"{vid}.csv").exists()
    page.wait_for_function("document.querySelector('#score').innerText.includes('1 of 1 head call')")
    page.click("#labels li button.x")
    page.wait_for_function("document.querySelectorAll('#labels li button.x').length === 0")
    assert json.loads(page.evaluate(f"fetch('/api/video/{vid}/labels').then(r => r.text())")) == []
    assert not errors, errors
    page.close()


def test_setup_is_confirmed_from_the_form(browser, base, labels_dir):
    home, _ = _open(browser, base)
    vid = _swim_video(home)
    home.close()
    page, errors = _open(browser, f"{base}video/{vid}")
    page.click(".tabs button[data-tab=setup]")
    assert page.locator("#setup-status").inner_text().startswith("Not set up")
    assert page.locator("#prep").input_value() == "" and page.locator("#assay button.on").count() == 0  # nothing guessed
    assert all(v == "" for v in page.locator("#wells input[data-strain]").evaluate_all("els => els.map(e => e.value)"))
    page.click("#assay button[data-v=SWIM]")
    page.fill("#prep", "2026-01-02")
    for el in page.locator("#wells input[data-strain]").all():
        el.fill("unc-13")
    first = page.locator("#wells input[data-inc]").first
    first.uncheck()
    page.fill("#note", "e2e test")
    page.click("#confirm")
    page.wait_for_selector("#setup-done .ok-text")
    saved = json.loads((labels_dir / "setup" / f"{vid}.json").read_text())
    assert saved["wells"][first.get_attribute("data-inc")]["include"] is False and saved["note"] == "e2e test"
    assert saved["assay"] == "SWIM" and saved["prep_date"] == "2026-01-02"
    assert {w["strain"] for w in saved["wells"].values() if w["include"]} == {"unc-13"}
    assert page.locator("#setup-status").inner_text().startswith("Confirmed")
    assert "press Run" in page.locator("#setup-done").inner_text()
    assert not errors, errors
    page.close()


def _open_results(browser, url):
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" and "404" not in m.text else None)
    page.goto(url + "results")
    return page, errors


def test_results_with_one_assay_and_no_benchmark(browser, crawl_only_outputs, labels_dir):
    """Another lab's data: crawling only, benchmarks not run. Missing parts are hidden or explained, no errors."""
    with serve(OUTPUTS_ROOT=crawl_only_outputs, LABELS_ROOT=labels_dir) as url:
        page, errors = _open_results(browser, url)
        page.wait_for_selector("body.ready", timeout=30000)
        assert errors == []
        assert page.locator("#swimming").is_hidden() and page.locator("#crawling").is_visible()
        assert "crawling." in text(page, "#lede") and "swimming" not in text(page, "#lede")
        assert "not been run" in text(page, "#bench-takeaway")
        visible = page.locator("main.page > section:not([hidden]) .eyebrow").all_inner_texts()
        assert visible == [f"{i + 1:02d}" for i in range(len(visible))]
        page.close()


def test_first_start_asks_for_the_video_folder(browser, tmp_path):
    """A fresh install: nothing set anywhere. The app asks for the folder, remembers it, and lists its videos."""
    from openwormlabs import synth
    import numpy as np

    (tmp_path / "outputs").mkdir()
    (tmp_path / "my videos" / "plate 1").mkdir(parents=True)
    synth.write_video([np.full((64, 80), 150, np.uint8)] * 12, tmp_path / "my videos" / "plate 1" / "day 1.avi", 10)
    env = {k: v for k, v in os.environ.items() if k != "OPENWORMLABS_VIDEO_ROOT"}
    with mock_env(env), serve(OUTPUTS_ROOT=tmp_path / "outputs", LABELS_ROOT=tmp_path / "labels") as url:
        page, errors = _open(browser, url)
        assert page.locator("#folder").is_visible() and page.locator("#list").is_hidden()
        page.fill("#folder-path", "not/a/full/path")
        page.click("#folder-form button[type=submit]")
        page.wait_for_function("document.getElementById('folder-err').textContent.startsWith('Not a folder')")
        assert len(errors) == 1 and "422" in errors[0]  # the refused path, shown to the user above
        errors.clear()
        page.fill("#folder-path", str(tmp_path / "my videos"))
        page.click("#folder-form button[type=submit]")
        page.wait_for_selector("#list:not([hidden]) #videos tbody tr")
        assert page.locator("#videos tbody tr td.name").first.inner_text().splitlines() == ["day 1", "plate 1"]
        assert "Needs setup" in page.locator("#videos tbody tr").inner_text()
        assert page.locator("#run-line").inner_text() == "Set up a video, then press Run." and page.locator("#run-btn").is_disabled()
        saved = json.loads((tmp_path / "labels" / "settings.json").read_text())
        assert saved == {"video_root": str((tmp_path / "my videos").resolve())}
        assert errors == []
        page.close()


def test_many_videos_are_set_up_together(browser, tmp_path):
    """Filter the list, select what is shown (shift-click selects a range), and set those videos up in one go."""
    from openwormlabs import synth
    import numpy as np

    for rel in ("plate A/v1", "plate A/v2", "plate A/v3", "plate B/v4"):
        (tmp_path / "videos" / rel).parent.mkdir(parents=True, exist_ok=True)
        synth.write_video([np.full((64, 80), 150, np.uint8)] * 12, tmp_path / "videos" / f"{rel}.avi", 10)
    with serve(VIDEO_ROOT=tmp_path / "videos", OUTPUTS_ROOT=tmp_path / "outputs", LABELS_ROOT=tmp_path / "labels") as url:
        page, errors = _open(browser, url)
        page.wait_for_selector("#videos tbody tr")
        assert page.locator("#bulk-open").is_disabled()
        assert page.locator("#run-btn").is_visible() and page.locator("#stop-btn").is_hidden()  # nothing running
        page.fill("#filter", "plate a")
        assert page.locator("#videos tbody tr").count() == 3
        page.click("#pick-all")
        assert page.locator("#picked-count").inner_text() == "3 selected"
        page.click("#videos tbody tr:nth-child(3) td.pick")  # unselect v3
        page.click("#bulk-open")
        assert page.locator("#bulk-title").inner_text() == "Set up 2 videos"
        page.click("#bulk button[type=submit]")
        assert page.locator("#bulk-err").inner_text() == "Fill in at least one field."
        page.select_option("#bulk-assay", "CRAWL")
        page.fill("#bulk-strain", "CB4856")
        page.click("#bulk button[type=submit]")  # no prep date: refused, nothing saved
        page.wait_for_function("document.getElementById('bulk-err').textContent.startsWith('Nothing was saved')")
        assert not (tmp_path / "labels" / "setup").exists()
        errors.clear()  # the refused save (422), shown to the user above
        page.fill("#bulk-prep", "2026-01-02")
        page.click("#bulk button[type=submit]")
        page.wait_for_selector("#bulk-done:not([hidden])")
        assert page.locator("#bulk-done").inner_text() == "Saved the setup of 2 videos. Press Run to use it."
        for v in ("plate_A_v1", "plate_A_v2"):
            s = json.loads((tmp_path / "labels" / "setup" / f"{v}.json").read_text())
            assert (s["assay"], s["prep_date"], s["strain"]) == ("CRAWL", "2026-01-02", "CB4856")
        assert sorted(p.name for p in (tmp_path / "labels" / "setup").iterdir()) == ["plate_A_v1.json", "plate_A_v2.json"]
        page.fill("#filter", "")
        rows = page.locator("#videos tbody tr")
        assert [r.locator("td.name a").inner_text() + ":" + r.locator("td:nth-child(6)").inner_text() for r in rows.all()] == [
            "v1:Set up", "v2:Set up", "v3:Needs setup", "v4:Needs setup"]
        page.click("#videos tbody tr:nth-child(2) td.pick")
        page.click("#videos tbody tr:nth-child(4) td.pick", modifiers=["Shift"])  # rows 2 to 4
        assert page.locator("#picked-count").inner_text() == "3 selected"
        page.wait_for_function("document.getElementById('run-line').textContent === '2 videos to track.'")
        assert errors == [], errors
        page.close()


def test_results_before_anything_was_run(browser, tmp_path):
    for name in ("videos", "outputs", "labels"):
        (tmp_path / name).mkdir()
    with serve(VIDEO_ROOT=tmp_path / "videos", OUTPUTS_ROOT=tmp_path / "outputs", LABELS_ROOT=tmp_path / "labels") as url:
        page, errors = _open_results(browser, url)
        page.wait_for_function("document.getElementById('lede').textContent.startsWith('No results yet')", timeout=30000)
        assert errors == [] and page.locator("#dataset").is_hidden()
        page.goto(url)
        page.wait_for_selector("text=Made by Kingsley Chen")
        assert errors == []
        page.close()
