"""OpenWormLabs command line.

  openwormlabs                                      open the app in your browser (same as `openwormlabs app`)
  openwormlabs run                                  what is needed: track new videos, update videos whose setup
                                                    changed, then the analysis (the app's Run button does this)
  openwormlabs run [all|CRAWL|SWIM|<video_id> ...]  every per-video stage in order, then the analysis
  openwormlabs <stage> [all|CRAWL|SWIM|<video_id> ...]  one stage (it reads the previous stage's outputs)
  openwormlabs analysis                             compare strains over every tracked video

Stages, in order: roi, detect, track, skeleton, headtail, features, quality.
Videos without a setup are skipped until they are set up in the app.
Synthetic benchmarks: python -m openwormlabs.bench headtail-eval | tracking-eval
Score the pipeline against your review labels: python -m openwormlabs.labelkit score
Workers: OPENWORMLABS_WORKERS (default 4). Outputs: outputs/pipeline/<video_id>/ and outputs/analysis/.
"""

from __future__ import annotations

import importlib
import json
import sys

STAGES = ["roi", "detect", "track", "skeleton", "headtail", "features", "quality"]


def analyse() -> None:
    """Strain statistics (outputs/analysis), then the Results page tables built from them."""
    from openwormlabs import analysis
    from openwormlabs.app import export

    if analysis.run_all():
        export.export_saved_summaries()


def first_stage_needed(video_id: str, assay: str) -> int | None:
    """Index of the first stage a set-up video still needs, None if it is up to date. Each stage writes
    <stage>.json last, so a stage counts as done when that file exists."""
    from openwormlabs import meta

    d = meta.outputs_root() / "pipeline" / video_id
    roi = d / "roi.json"
    if not roi.exists() or json.loads(roi.read_text()).get("assay") != assay:
        return 0  # never tracked, or tracked as the other assay before the setup changed
    missing = [i for i, st in enumerate(STAGES) if not (d / f"{st}.json").exists()]
    if meta.features_outdated(video_id):
        missing.append(STAGES.index("features"))
    return min(missing) if missing else None


def plan() -> dict[str, int]:
    """video_id -> first stage needed, for every set-up video that is not up to date."""
    from openwormlabs import meta

    out = {}
    for vid, m in meta.load_all().items():
        if m.ready and (i := first_stage_needed(vid, m.assay)) is not None:
            out[vid] = i
    return out


def run_needed() -> None:
    todo = plan()
    n_track = sum(i <= STAGES.index("headtail") for i in todo.values())
    steps = sum(len(STAGES) - i for i in todo.values())
    print(f"Plan: track {n_track} video(s), update {len(todo) - n_track} ({steps} steps), then the analysis", flush=True)
    for k, st in enumerate(STAGES):
        ids = sorted(v for v, i in todo.items() if i <= k)
        if ids:
            importlib.import_module(f"openwormlabs.{st}").main(ids)
    analyse()


def main(argv: list[str]) -> None:
    if not argv or argv[0] == "app" or argv[0] in ("--port", "--no-browser"):
        importlib.import_module("openwormlabs.app.__main__").main(argv[1:] if argv[:1] == ["app"] else argv)
        return
    if argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return
    cmd, rest = argv[0], argv[1:]
    if cmd == "run" and not rest:
        run_needed()
    elif cmd == "run":
        for st in STAGES:
            importlib.import_module(f"openwormlabs.{st}").main(rest)
        analyse()
    elif cmd in STAGES:
        importlib.import_module(f"openwormlabs.{cmd}").main(rest or ["all"])
    elif cmd == "analysis":
        analyse()
    else:
        raise SystemExit(f"unknown command {cmd!r}\n{__doc__}")
    print("Finished.", flush=True)


def cli() -> None:
    main(sys.argv[1:])


if __name__ == "__main__":
    cli()
