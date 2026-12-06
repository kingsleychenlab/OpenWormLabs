"""Start the OpenWormLabs app and open it in the browser.

  openwormlabs [--port 8765] [--no-browser]        (or: python -m openwormlabs.app)

Before serving, missing or outdated display tables for the Results page (outputs/app/summary) are rebuilt.
"""

from __future__ import annotations

import socket
import sys
import threading
import webbrowser

import uvicorn


def free_port(preferred: int) -> int:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]


def prepare() -> None:
    from openwormlabs import meta
    from openwormlabs.app import export
    from openwormlabs.app.paths import summary_dir

    report = meta.outputs_root() / "analysis" / "analysis_report.json"
    if not report.exists():
        return  # nothing analysed yet: the Results page says so
    tables = [summary_dir() / "video_summary.csv", summary_dir() / "compare_worms.csv"]
    if any(not t.exists() or t.stat().st_mtime < report.stat().st_mtime for t in tables):
        print("building display tables from pipeline outputs ...", flush=True)
        export.export_saved_summaries()


def make_server(port: int) -> uvicorn.Server:
    from openwormlabs.app.server import app

    return uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                                         timeout_graceful_shutdown=5))


def main(argv: list[str]) -> None:
    port = free_port(int(argv[argv.index("--port") + 1]) if "--port" in argv else 8765)
    prepare()
    url = f"http://127.0.0.1:{port}/"
    if "--no-browser" not in argv:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"OpenWormLabs, made by Kingsley Chen\nOpen {url} in your browser (Ctrl+C to stop)", flush=True)
    make_server(port).run()


if __name__ == "__main__":
    main(sys.argv[1:])
