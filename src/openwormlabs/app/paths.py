"""Where the results page keeps its own files (all under outputs/app/, git-ignored). The app never writes into
outputs/pipeline, outputs/analysis or the read-only video folder."""

from __future__ import annotations

from pathlib import Path

from openwormlabs import meta


def app_root() -> Path:
    d = meta.outputs_root() / "app"
    d.mkdir(parents=True, exist_ok=True)
    return d


def summary_dir() -> Path:  # display tables written by openwormlabs.app.export
    d = app_root() / "summary"
    d.mkdir(parents=True, exist_ok=True)
    return d
