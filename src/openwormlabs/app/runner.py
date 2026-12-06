"""The Run button: runs `openwormlabs run` (track new videos, update changed setups, then the analysis) in its own
process, one run at a time. Its output goes to outputs/logs/run.log, which is also how progress is reported, so a
run keeps going (and is still shown) if the app is closed and opened again."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from openwormlabs import meta, videosetup
from openwormlabs.__main__ import STAGES, plan
from openwormlabs.config import FROZEN

_lock = threading.Lock()
_proc: dict[str, subprocess.Popen] = {}
STEP_RE = re.compile(rf"^({'|'.join(STAGES)}) \S+ ")


def log_path():
    return meta.outputs_root() / "logs" / "run.log"


def _pid_path():
    return meta.outputs_root() / "logs" / "run.pid"


def running() -> bool:
    p = _proc.get("run")
    if p is not None:
        return p.poll() is None
    try:  # started by an earlier session of the app: is that process still an OpenWormLabs run?
        cmd = subprocess.run(["ps", "-p", str(int(_pid_path().read_text())), "-o", "command="],
                             capture_output=True, text=True).stdout
    except (OSError, ValueError):
        return False
    return "openwormlabs run" in cmd.lower()  # python -m openwormlabs run, or the Mac app: .../OpenWormLabs run


def command() -> list[str]:
    """`openwormlabs run` with this Python, or with the Mac app's own executable (which takes the same commands)."""
    return [sys.executable, "run"] if FROZEN else [sys.executable, "-m", "openwormlabs", "run"]


def start() -> None:
    with _lock:
        if running():
            raise RuntimeError("A run is already in progress.")
        if meta.video_root() is None:
            raise RuntimeError("Choose your video folder first.")
        log_path().parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "OPENWORMLABS_VIDEO_ROOT": str(meta.video_root()),
               "OPENWORMLABS_OUTPUTS_ROOT": str(meta.outputs_root()),
               "OPENWORMLABS_LABELS_ROOT": str(videosetup.labels_root())}
        with log_path().open("w") as log:
            p = subprocess.Popen(command(), stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        _proc["run"] = p
        _pid_path().write_text(str(p.pid))


def stop() -> None:
    if running():
        pid = _proc["run"].pid if "run" in _proc else int(_pid_path().read_text())
        os.killpg(pid, signal.SIGTERM)  # the run and its worker processes


def analysis_needed() -> bool:
    """Some set-up video has features that are newer than the strain comparison (or there is none yet)."""
    report = meta.outputs_root() / "analysis" / "analysis_report.json"
    feats = [meta.outputs_root() / "pipeline" / v / "features_tracks.csv" for v, m in meta.load_all().items() if m.ready]
    newest = max((f.stat().st_mtime for f in feats if f.exists()), default=None)
    return newest is not None and (not report.exists() or report.stat().st_mtime < newest)


def status() -> dict[str, Any]:
    """What the Run bar shows: what a run would do now, and the progress or outcome of the last run."""
    text = log_path().read_text(errors="replace") if log_path().exists() else ""
    lines = text.splitlines()
    total = next((int(m.group(1)) for ln in lines if (m := re.search(r"\((\d+) steps\)", ln))), 0)
    todo = {} if meta.video_root() is None else plan()
    return {
        "running": running(),
        "todo_track": sum(i <= STAGES.index("headtail") for i in todo.values()),
        "todo_update": sum(i > STAGES.index("headtail") for i in todo.values()),
        "analysis_needed": analysis_needed(),
        "last_run": None if not text else {
            "steps_done": sum(bool(STEP_RE.match(ln)) for ln in lines), "steps_total": total,
            "failed": sorted({ln.split()[2] for ln in lines if ln.startswith("--- ") and ln.endswith("failed:")}),
            "finished": lines[-1:] == ["Finished."],
            "at": time.strftime("%Y-%m-%d %H:%M", time.localtime(log_path().stat().st_mtime)),
            "log_tail": "\n".join(lines[-40:]),
        },
    }
