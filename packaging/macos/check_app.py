"""Check a built OpenWormLabs.app end to end, started the way a double-click starts it.

  .venv/bin/python packaging/macos/check_app.py /Volumes/OpenWormLabs/OpenWormLabs.app [crawling_video ...]

The app runs with its data folders in a new temporary folder (nothing is written to ~/OpenWormLabs) and a stand-in
browser that only records what it was asked to open. Its video folder holds two computer-made crawling videos and
links to any videos given (only read). They are set up together, then Run is pressed. Checked: the browser opens on
start and again when the app is opened a second time, the folder dialog is offered, the run finishes with no failed
video using the app's own executable and worker processes, every video gets its quality report and the strain
comparison is written, and quitting the app stops it. Prints the temporary folder, kept for inspection.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from openwormlabs import synth

BUNDLE_ID = "org.openwormlabs.OpenWormLabs"


def crawl_video(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    fps, n = 7.5, 150
    worms = [synth.simulate_worm(synth.crawl_params(rng, 60.0), synth.random_schedule("CRAWL", n / fps, rng), fps, n,
                                 xy, float(rng.uniform(0, 2 * np.pi)), rng) for xy in ((120, 120), (240, 250), (120, 260))]
    path.parent.mkdir(parents=True, exist_ok=True)
    synth.write_video(list(synth.render_frames(worms, synth.SceneParams(height=360, width=360), rng)), path, fps)


def call(url: str, method: str = "GET", body: dict | None = None) -> dict | list:
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def wait(what: str, cond, timeout: float):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if v := cond():
            return v
        time.sleep(0.5)
    raise SystemExit(f"FAILED: {what} (waited {timeout:.0f} s)")


def running_apps():
    from AppKit import NSRunningApplication

    return list(NSRunningApplication.runningApplicationsWithBundleIdentifier_(BUNDLE_ID))


def main(app: Path, real: list[Path]) -> None:
    if running_apps():
        raise SystemExit("Quit the OpenWormLabs app that is running, then check again.")
    tmp = Path(tempfile.mkdtemp(prefix="owl-app-check-"))
    videos, opened = tmp / "videos", tmp / "opened.txt"
    crawl_video(videos / "plate 1" / "a.avi", 1)
    crawl_video(videos / "plate 2" / "b.avi", 2)
    for v in real:
        (videos / "given").mkdir(parents=True, exist_ok=True)
        (videos / "given" / v.name).symlink_to(v.resolve())
    browser = tmp / "browser.sh"
    browser.write_text(f'#!/bin/sh\necho "$1" >> "{opened}"\n')
    browser.chmod(0o755)
    env = {"OPENWORMLABS_OUTPUTS_ROOT": tmp / "outputs", "OPENWORMLABS_LABELS_ROOT": tmp / "labels", "BROWSER": browser}
    subprocess.run(["open", *[a for k, v in env.items() for a in ("--env", f"{k}={v}")], str(app)], check=True)
    log = tmp / "outputs" / "logs" / "app.log"
    url = wait("the app says where it serves", lambda: log.exists() and (m := re.search(r"Open (http://\S+)", log.read_text()))
               and m.group(1), 120)
    wait("the browser is opened", lambda: opened.exists() and opened.read_text().split() == [url], 60)
    print("started, browser opened:", url)

    assert call(url + "api/folder")["can_pick"] is True, "the folder dialog is not offered"
    call(url + "api/folder", "PUT", {"path": str(videos)})
    ids = [v["video_id"] for v in call(url + "api/videos")]
    assert len(ids) == 2 + len(real), ids
    setup = {"assay": "CRAWL", "prep_date": "2026-01-02", "use_in_comparisons": True}
    call(url + "api/setup", "PUT", {"video_ids": ids[:1] + ids[2:], "changes": {**setup, "strain": "N2"}})
    call(url + "api/setup", "PUT", {"video_ids": ids[1:2], "changes": {**setup, "strain": "CB4856"}})
    assert call(url + "api/run")["todo_track"] == len(ids)
    t0 = time.time()
    call(url + "api/run", "POST")
    st = wait("the run finishes", lambda: (s := call(url + "api/run")) and not s["running"] and s, 3600)
    last = st["last_run"]
    print(f"run: {last['steps_done']} of {last['steps_total']} steps in {time.time() - t0:.0f} s, failed: {last['failed']}")
    assert last["finished"] and not last["failed"] and last["steps_done"] == last["steps_total"] == 7 * len(ids), last["log_tail"]
    for v in ids:
        assert (tmp / "outputs" / "pipeline" / v / "quality.json").exists(), v
    assert (tmp / "outputs" / "analysis" / "analysis_report.json").exists(), "no strain comparison"
    assert [v["tracked"] for v in call(url + "api/videos")] == [True] * len(ids)

    subprocess.run(["open", str(app)], check=True)  # opened again while running: the browser opens again
    wait("the browser is opened again", lambda: opened.read_text().split() == [url, url], 30)
    print("opened again: browser opened again")
    (proc,) = running_apps()
    pid = proc.processIdentifier()
    proc.terminate()  # Quit, as from the Dock or the menu
    wait("the app quits", lambda: subprocess.run(["kill", "-0", str(pid)], capture_output=True).returncode != 0, 30)
    try:
        urllib.request.urlopen(url, timeout=2)
        raise SystemExit("FAILED: the app still serves after quitting")
    except OSError:
        pass
    print(f"quit: stopped\nOK. Everything the app wrote is in {tmp}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
