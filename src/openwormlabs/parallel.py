"""Run a per-video stage over many videos in worker processes (one video per process)."""

from __future__ import annotations

import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Callable

from openwormlabs import meta


def resolve_ids(argv: list[str]) -> list[str]:
    allm = meta.load_all()
    waiting = sorted(v for v, m in allm.items() if not m.ready)
    if not argv or argv == ["all"]:
        if waiting:
            print(f"skipping {len(waiting)} video(s) without a setup (set them up in the app): {', '.join(waiting)}")
        return sorted(v for v, m in allm.items() if m.ready)
    if argv[0] in ("CRAWL", "SWIM"):
        return sorted(v for v, m in allm.items() if m.assay == argv[0])
    bad = [a for a in argv if a not in allm]
    if bad:
        raise SystemExit(f"unknown video ids: {bad}")
    not_ready = [a for a in argv if not allm[a].ready]
    if not_ready:
        raise SystemExit(f"set up these videos in the app first: {not_ready}")
    return argv


def _call(fn: Callable[[str], Any], vid: str) -> tuple[str, Any, str | None]:
    try:
        return vid, fn(vid), None
    except Exception:  # noqa: BLE001 - report and continue with other videos
        return vid, None, traceback.format_exc()


def run_many(fn: Callable[[str], Any], argv: list[str], stage: str, workers: int | None = None) -> dict[str, Any]:
    ids = resolve_ids([a for a in argv if not a.startswith("--")])
    workers = workers or int(os.environ.get("OPENWORMLABS_WORKERS", "4"))
    results, errors = {}, {}
    if workers <= 1 or len(ids) == 1:
        for v in ids:
            _, res, err = _call(fn, v)
            (errors if err else results)[v] = err or res
            print(stage, v, "ERROR" if err else json.dumps(res, default=str)[:300], flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_call, fn, v) for v in ids]
            for f in as_completed(futs):
                v, res, err = f.result()
                (errors if err else results)[v] = err or res
                print(stage, v, "ERROR" if err else json.dumps(res, default=str)[:300], flush=True)
    for v, e in errors.items():
        print(f"--- {stage} {v} failed:\n{e}", flush=True)
    return results
