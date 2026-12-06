"""Streaming video access.

Frames are decoded one at a time (PyAV), never a whole video. Time comes from container pts
(``pts * time_base``), not from frame index. ``index`` is the frame's position in presentation order,
taken from a packet scan (no decode), so it stays correct even if pts have gaps.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import av
import numpy as np

LUMA_FIRST_FORMATS = {"yuv420p", "yuvj420p", "yuv422p", "yuvj422p", "yuv444p", "yuvj444p", "gray", "nv12"}


def luma(frame: av.VideoFrame) -> np.ndarray:
    """Luma plane as a (height, width) uint8 view, honouring the row stride."""
    if frame.format.name not in LUMA_FIRST_FORMATS:
        return frame.to_ndarray(format="gray")
    plane = frame.planes[0]
    buf = np.frombuffer(plane, dtype=np.uint8)[: plane.height * plane.line_size]
    return buf.reshape(plane.height, plane.line_size)[:, : plane.width]


@dataclass(frozen=True)
class Frame:
    index: int  # position in presentation order (0-based)
    pts: int  # container pts, in time_base units
    t: float  # seconds = pts * time_base (relative to the first frame)
    image: np.ndarray  # luma, uint8, (H, W) or the requested ROI


def packet_pts(path: Path) -> np.ndarray:
    """Sorted pts of every video packet that carries a timestamp (demux only, no decode)."""
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        pts = [p.pts for p in c.demux(st) if p.pts is not None and p.size > 0]
    return np.array(sorted(pts), dtype=np.int64)


class VideoReader:
    """Read-only streaming reader. Use as a context manager or call close()."""

    def __init__(self, path: str | Path, threads: int = 0):
        self.path = Path(path)
        self._c = av.open(str(self.path))
        self._st = self._c.streams.video[0]
        if threads:
            self._st.thread_type = "AUTO"
            self._st.codec_context.thread_count = threads
        self.time_base: Fraction = self._st.time_base
        self.width = self._st.codec_context.width
        self.height = self._st.codec_context.height
        self.nominal_fps: Fraction | None = self._st.average_rate
        self._pts: np.ndarray | None = None

    # ------------------------------------------------------------------ index
    @property
    def pts_table(self) -> np.ndarray:
        if self._pts is None:
            self._pts = packet_pts(self.path)
        return self._pts

    @property
    def n_frames(self) -> int:
        return int(len(self.pts_table))

    def times(self) -> np.ndarray:
        """Seconds of every frame from container pts, relative to the first frame."""
        p = self.pts_table
        return (p - p[0]) * float(self.time_base)

    # ------------------------------------------------------------------ iterate
    def frames(self, start: int = 0, stop: int | None = None, step: int = 1,
               roi: tuple[int, int, int, int] | None = None) -> Iterator[Frame]:
        """Yield frames start, start+step, ... < stop (indices). roi = (y0, y1, x0, x1).

        Starting > 0 seeks to the keyframe at or before the target and decodes forward, checking pts.
        The yielded image is a copy (safe to keep)."""
        table = self.pts_table
        stop = len(table) if stop is None else min(stop, len(table))
        if not (0 <= start <= stop) or step < 1:
            raise ValueError(f"bad range start={start} stop={stop} step={step}")
        if start == stop:
            return
        p0 = int(table[0])
        wanted = set(range(start, stop, step))
        target_pts = int(table[start])
        if start > 0:
            self._c.seek(target_pts, stream=self._st, backward=True, any_frame=False)
        else:
            self._c.seek(p0, stream=self._st, backward=True, any_frame=False)
        last_pts = int(table[stop - 1])
        for fr in self._c.decode(self._st):
            if fr.pts is None:
                raise RuntimeError(f"{self.path.name}: decoded frame without pts")
            if fr.pts < target_pts:
                continue
            i = int(np.searchsorted(table, fr.pts))
            if i >= len(table) or table[i] != fr.pts:
                raise RuntimeError(f"{self.path.name}: decoded pts {fr.pts} not in packet table")
            if i in wanted:
                img = luma(fr)
                if roi is not None:
                    y0, y1, x0, x1 = roi
                    img = img[y0:y1, x0:x1]
                yield Frame(i, int(fr.pts), float((fr.pts - p0) * self.time_base), img.copy())
            if fr.pts >= last_pts:
                break

    def frame(self, index: int, roi: tuple[int, int, int, int] | None = None) -> Frame:
        for f in self.frames(index, index + 1, 1, roi):
            return f
        raise IndexError(index)

    def close(self) -> None:
        self._c.close()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
