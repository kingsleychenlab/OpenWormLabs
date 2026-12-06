"""Synthetic worms with exact ground truth (for tests and benchmarks; never used as real-data truth).

Body: tangent angle theta(s, t), s in [0, 1] from HEAD (s=0) to TAIL (s=1), arc length L:
    theta = A(s) sin(2 pi (k s - phi(t))) + kappa_b(t) L (s - 1/2)
phi' = f(t) > 0 sends the wave from head to tail (forward locomotion), f < 0 reverses it, f = 0 pauses.
A(s) = A0 (1 + head_swing * max(0, 1 - s / 0.2)) gives the head its larger lateral sweep; kappa_b is a
constant-curvature turn bias (deep C / omega-like bends during 'turn').

Locomotion: resistive force theory (Gray & Hancock 1955; applied to C. elegans by e.g. Fang-Yen et al. 2010,
PNAS 107:20323). Each sub-step the new body shape is placed by the rigid motion minimising the drag
dissipation sum(K (v.n)^2 + (v.t)^2), which is equivalent to zero net force and torque. K = normal/tangential
drag ratio: ~1.5 in water (thrashing, little net motion), large on agar (crawling, near follow-the-leader).

Width: half-width profile with INDEPENDENT head bluntness and tail taper so head/tail cues can be made to
agree, vanish, or conflict.

Rendering: union of quads between consecutive cross-sections on a supersampled grid, box-downsampled
(anti-aliasing), multiplicative darkening on a smooth background, Gaussian optical blur, Gaussian noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from skimage.draw import polygon as draw_polygon

N_POINTS = 49  # ground-truth skeleton points, head first


@dataclass
class WormParams:
    length_px: float = 60.0
    width_px: float = 5.0  # max full width
    head_len: float = 0.08  # fraction of length over which the head rounds off
    head_blunt: float = 1.0  # 1 = elliptic (blunt) nose, 0 = linear point
    tail_len: float = 0.30  # fraction of length over which the tail tapers
    tail_tip: float = 0.08  # tail tip width / max width
    neck_taper: float = 0.85  # width at the end of the head region / max width
    amp: float = 0.65  # A0, rad
    head_swing: float = 0.6  # extra relative amplitude at the head tip
    wavenumber: float = 1.5  # waves per body length (k)
    freq_hz: float = 0.4  # |f| during forward/reverse
    drag_ratio: float = 20.0  # K
    contrast: float = 0.55  # fractional darkening of a fully covered pixel
    turn_curv_L: float = 5.0  # kappa_b * L during turns (rad)
    head_light: float = 0.0  # darkness reduction at the head tip (pale pharynx), linear over the first 20% of L
    tail_light: float = 0.0  # darkness reduction at the tail tip (thin transparent tail), linear over the last 25%


@dataclass
class Segment:
    state: str  # 'forward' | 'reverse' | 'pause' | 'turn'
    duration_s: float


STATES = ("forward", "reverse", "pause", "turn")


def half_width(s: np.ndarray, p: WormParams) -> np.ndarray:
    g = np.ones_like(s)
    h = s < p.head_len
    u = (p.head_len - s[h]) / p.head_len  # 1 at the tip, 0 at the end of the head region
    nose = p.head_blunt * np.sqrt(np.clip(1 - u ** 2, 0, 1)) + (1 - p.head_blunt) * (1 - u)
    g[h] = nose * p.neck_taper
    neck = (s >= p.head_len) & (s < 0.25)
    g[neck] = p.neck_taper + (1 - p.neck_taper) * (s[neck] - p.head_len) / (0.25 - p.head_len)
    t = s > 1 - p.tail_len
    v = (s[t] - (1 - p.tail_len)) / p.tail_len
    g[t] = p.tail_tip + (1 - p.tail_tip) * (1 - v)
    return 0.5 * p.width_px * g


def darkness(s: np.ndarray, p: WormParams) -> np.ndarray:
    """Relative darkness along the body (1 = midbody intestine). Real bright-field worms are palest at the
    pharynx and the tail tip; with head_light = tail_light = 0 the worm is uniformly dark (benchmark v1)."""
    d = 1 - p.head_light * np.clip(1 - s / 0.2, 0, 1) - p.tail_light * np.clip((s - 0.75) / 0.25, 0, 1)
    return np.clip(d, 0.15, 1.0)


def centreline(theta: np.ndarray, L: float) -> np.ndarray:
    """Points (N,2) at equal arc length along a curve with tangent angles theta (N,), centroid at 0."""
    n = len(theta)
    ds = L / (n - 1)
    c, s = np.cos(theta), np.sin(theta)
    x = np.concatenate([[0.0], np.cumsum(0.5 * (c[1:] + c[:-1]) * ds)])
    y = np.concatenate([[0.0], np.cumsum(0.5 * (s[1:] + s[:-1]) * ds)])
    pts = np.c_[x, y]
    return pts - pts.mean(0)


def tangents(pts: np.ndarray) -> np.ndarray:
    t = np.gradient(pts, axis=0)
    return t / np.linalg.norm(t, axis=1, keepdims=True)


def _rot(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def rft_place(prev: np.ndarray, shape: np.ndarray, K: float, iters: int = 4) -> np.ndarray:
    """Rigidly place body-frame `shape` so that point velocities relative to `prev` minimise
    sum(K (d.n)^2 + (d.t)^2) (resistive force theory; zero net force/torque)."""
    # Kabsch initial guess (isotropic drag)
    ca, cb = prev.mean(0), shape.mean(0)
    H = (shape - cb).T @ (prev - ca)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    alpha = float(np.arctan2(R[1, 0], R[0, 0]))
    T = ca.copy()
    base = shape - cb
    for _ in range(iters):
        Z = base @ _rot(alpha).T + T
        tg = tangents(Z)
        nm = np.c_[-tg[:, 1], tg[:, 0]]
        d = Z - prev
        perp = np.c_[-(Z - T)[:, 1], (Z - T)[:, 0]]  # dZ/dalpha
        rows, res = [], []
        for vec, w in ((nm, np.sqrt(K)), (tg, 1.0)):
            res.append(w * np.sum(d * vec, 1))
            rows.append(w * np.c_[np.sum(perp * vec, 1), vec[:, 0], vec[:, 1]])
        J, r = np.vstack(rows), np.concatenate(res)
        step, *_ = np.linalg.lstsq(J, -r, rcond=None)
        alpha += step[0]
        T = T + step[1:]
        if np.abs(step).max() < 1e-9:
            break
    return base @ _rot(alpha).T + T


@dataclass
class WormTruth:
    skel: np.ndarray  # (T, 49, 2) world x,y, head first
    half_width: np.ndarray  # (49,)
    state: np.ndarray  # (T,) str
    freq_hz: np.ndarray  # (T,) signed wave frequency (+ = head-to-tail = forward)
    params: WormParams = field(default_factory=WormParams)

    @property
    def centroid(self) -> np.ndarray:
        return self.skel.mean(1)


def schedule_arrays(schedule: list[Segment], times: np.ndarray, p: WormParams, ramp_s: float = 0.4):
    """Per-time signed frequency, amplitude factor and turn curvature from a state schedule."""
    edges = np.cumsum([0.0] + [seg.duration_s for seg in schedule])
    idx = np.clip(np.searchsorted(edges, times, side="right") - 1, 0, len(schedule) - 1)
    states = np.array([schedule[i].state for i in idx])
    f = np.where(states == "forward", p.freq_hz, np.where(states == "reverse", -p.freq_hz,
                                                           np.where(states == "turn", 0.5 * p.freq_hz, 0.0)))
    turn = (states == "turn").astype(float)
    if ramp_s > 0 and len(times) > 1:
        dt = times[1] - times[0]
        k = max(1, int(round(ramp_s / dt)))
        kern = np.ones(k) / k
        turn = np.convolve(np.pad(turn, (k // 2, k - 1 - k // 2), mode="edge"), kern, mode="valid")
    return states, f, turn * p.turn_curv_L


def simulate_worm(p: WormParams, schedule: list[Segment], fps: float, n_frames: int, xy0: tuple[float, float],
                  heading: float, rng: np.random.Generator, substeps: int = 8) -> WormTruth:
    s = np.linspace(0, 1, N_POINTS)
    A = p.amp * (1 + p.head_swing * np.clip(1 - s / 0.2, 0, None))
    dt = 1.0 / (fps * substeps)
    times = np.arange(n_frames * substeps) * dt
    states, f, kb = schedule_arrays(schedule, times, p)
    phi = float(rng.uniform(0, 1))
    skel = np.empty((n_frames, N_POINTS, 2))
    world = None
    for i, t in enumerate(times):
        if i > 0:
            phi += f[i] * dt
        theta = A * np.sin(2 * np.pi * (p.wavenumber * s - phi)) + kb[i] * (s - 0.5)
        shape = centreline(theta, p.length_px)
        if world is None:
            # orient: mean head-ward direction (tail -> head) along `heading`
            v = shape[0] - shape[-1]
            a = heading - np.arctan2(v[1], v[0])
            world = shape @ _rot(a).T + np.asarray(xy0, float)
        else:
            world = rft_place(world, shape, p.drag_ratio)
        if i % substeps == 0:
            skel[i // substeps] = world
    return WormTruth(skel=skel, half_width=half_width(s, p), state=states[::substeps],
                     freq_hz=f[::substeps], params=p)


def time_reverse(w: WormTruth) -> WormTruth:
    """Play the clip backwards: forward <-> reverse, frequency negated."""
    swap = {"forward": "reverse", "reverse": "forward"}
    return WormTruth(skel=w.skel[::-1].copy(), half_width=w.half_width, state=np.array([swap.get(x, x) for x in w.state[::-1]]),
                     freq_hz=-w.freq_hz[::-1], params=w.params)


# ------------------------------------------------------------------------------------------- rendering


def _fine(skel: np.ndarray, hw: np.ndarray, n: int = 145, dark: np.ndarray | None = None):
    """Upsample a skeleton (and half widths, and optional darkness) to n points at equal arc length."""
    seg = np.linalg.norm(np.diff(skel, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n)
    pts = np.c_[np.interp(t, s, skel[:, 0]), np.interp(t, s, skel[:, 1])]
    if dark is None:
        return pts, np.interp(t, s, hw)
    return pts, np.interp(t, s, hw), np.interp(t, s, dark)


def coverage(skel: np.ndarray, hw: np.ndarray, shape: tuple[int, int], ss: int = 4,
             dark: np.ndarray | None = None) -> tuple[np.ndarray, tuple[int, int]]:
    """Anti-aliased coverage of one worm in a local box, optionally weighted by darkness along the body (49 values,
    head first). Returns (cov, (y0, x0)) in image pixels. Pixel (i, j) covers [i, i+1) x [j, j+1); worm coordinates
    are continuous (x right, y down)."""
    if dark is not None:
        pts, h, dk = _fine(skel, hw, dark=dark)
    else:
        pts, h = _fine(skel, hw)
        dk = None
    tg = tangents(pts)
    nm = np.c_[-tg[:, 1], tg[:, 0]]
    left, right = pts + nm * h[:, None], pts - nm * h[:, None]
    pad = 2
    x0 = int(np.floor(min(left[:, 0].min(), right[:, 0].min()))) - pad
    y0 = int(np.floor(min(left[:, 1].min(), right[:, 1].min()))) - pad
    x1 = int(np.ceil(max(left[:, 0].max(), right[:, 0].max()))) + pad
    y1 = int(np.ceil(max(left[:, 1].max(), right[:, 1].max()))) + pad
    hh, ww = (y1 - y0), (x1 - x0)
    m = np.zeros((hh * ss, ww * ss), np.float32)
    L = (left - [x0, y0]) * ss - 0.5  # supersample pixel centres at (k + 0.5) / ss
    R = (right - [x0, y0]) * ss - 0.5
    for i in range(len(pts) - 1):
        quad = np.array([L[i], L[i + 1], R[i + 1], R[i]])
        rr, cc = draw_polygon(quad[:, 1], quad[:, 0], shape=m.shape)
        v = 1.0 if dk is None else float(0.5 * (dk[i] + dk[i + 1]))
        m[rr, cc] = np.maximum(m[rr, cc], v)
    cov = m.reshape(hh, ss, ww, ss).mean((1, 3))
    return cov, (y0, x0)


def mask_area(skel: np.ndarray, hw: np.ndarray) -> float:
    """Exact-ish area of the body polygon (sum of trapezoids), for tests."""
    pts, h = _fine(skel, hw, 2001)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return float(np.sum(seg * (h[1:] + h[:-1])))


@dataclass
class SceneParams:
    height: int = 256
    width: int = 256
    bg_level: float = 180.0
    vignette: float = 0.15  # fractional darkening at the corners
    gradient: float = 0.05  # linear left-right gradient (fraction)
    blur_sigma: float = 0.7  # px, optics
    noise_sd: float = 2.0  # grey levels
    flicker_sd: float = 0.0  # per-frame global gain SD (fraction)


def background_image(sp: SceneParams) -> np.ndarray:
    yy, xx = np.mgrid[: sp.height, : sp.width].astype(float)
    r2 = ((yy - sp.height / 2) / (sp.height / 2)) ** 2 + ((xx - sp.width / 2) / (sp.width / 2)) ** 2
    return sp.bg_level * (1 - sp.vignette * r2 / 2) * (1 + sp.gradient * (xx / sp.width - 0.5))


def render_frames(worms: list[WormTruth], sp: SceneParams, rng: np.random.Generator,
                  static_objects: list[tuple[np.ndarray, np.ndarray]] | None = None):
    """Yield uint8 frames. static_objects: list of (skel, half_width) drawn identically every frame."""
    bg = background_image(sp)
    T = worms[0].skel.shape[0] if worms else 0
    static = np.zeros_like(bg)
    for sk, hw in static_objects or []:
        cov, (y0, x0) = coverage(sk, hw, bg.shape)
        _paste_max(static, cov * 0.5, y0, x0)
    for t in range(T):
        dark = static.copy()
        for w in worms:
            dk = darkness(np.linspace(0, 1, N_POINTS), w.params)
            cov, (y0, x0) = coverage(w.skel[t], w.half_width, bg.shape, dark=None if np.all(dk == 1) else dk)
            _paste_max(dark, cov * w.params.contrast, y0, x0)
        img = bg * (1 - dark)
        if sp.flicker_sd:
            img *= 1 + sp.flicker_sd * rng.standard_normal()
        img = ndi.gaussian_filter(img, sp.blur_sigma) if sp.blur_sigma > 0 else img
        img = img + sp.noise_sd * rng.standard_normal(img.shape)
        yield np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _paste_max(dst: np.ndarray, src: np.ndarray, y0: int, x0: int) -> None:
    H, W = dst.shape
    ys, xs = max(0, y0), max(0, x0)
    ye, xe = min(H, y0 + src.shape[0]), min(W, x0 + src.shape[1])
    if ye <= ys or xe <= xs:
        return
    sub = src[ys - y0: ye - y0, xs - x0: xe - x0]
    np.maximum(dst[ys:ye, xs:xe], sub, out=dst[ys:ye, xs:xe])


def write_video(frames, path, fps, bit_rate: int | None = None, codec: str = "mpeg4") -> None:
    """Encode frames (iterable of uint8 HxW) with PyAV; pts = frame index in 1/fps units."""
    import av
    from fractions import Fraction

    fr_fps = Fraction(fps).limit_denominator(1000)
    with av.open(str(path), "w") as c:
        st = None
        for i, g in enumerate(frames):
            if st is None:
                st = c.add_stream(codec, rate=fr_fps)
                st.height, st.width = g.shape
                st.pix_fmt = "yuv420p"
                st.codec_context.gop_size = 50
                if bit_rate:
                    st.bit_rate = bit_rate
            Hh, Ww = g.shape
            uv = np.full((Hh // 2, Ww // 2), 128, np.uint8)
            fr = av.VideoFrame(Ww, Hh, "yuv420p")
            fr.planes[0].update(_pad_plane(g, fr.planes[0].line_size))
            fr.planes[1].update(_pad_plane(uv, fr.planes[1].line_size))
            fr.planes[2].update(_pad_plane(uv, fr.planes[2].line_size))
            fr.pts, fr.time_base = i, 1 / fr_fps
            for pkt in st.encode(fr):
                c.mux(pkt)
        if st is not None:
            for pkt in st.encode(None):
                c.mux(pkt)


def _pad_plane(a: np.ndarray, line: int) -> bytes:
    if a.shape[1] == line:
        return a.tobytes()
    out = np.zeros((a.shape[0], line), np.uint8)
    out[:, : a.shape[1]] = a
    return out.tobytes()


def random_schedule(assay: str, duration_s: float, rng: np.random.Generator) -> list[Segment]:
    """Behaviour schedule. CRAWL: mostly forward with reversals (1-4 s), pauses and turns;
    SWIM: continuous forward thrashing with occasional reverse bouts and pauses."""
    segs, t = [], 0.0
    while t < duration_s:
        if assay == "CRAWL":
            st = rng.choice(STATES, p=[0.6, 0.15, 0.15, 0.10])
            d = {"forward": rng.uniform(3, 12), "reverse": rng.uniform(1, 4), "pause": rng.uniform(1, 5),
                 "turn": rng.uniform(1.0, 2.0)}[st]
        else:
            st = rng.choice(["forward", "reverse", "pause"], p=[0.8, 0.12, 0.08])
            d = {"forward": rng.uniform(3, 10), "reverse": rng.uniform(0.5, 2), "pause": rng.uniform(0.5, 2)}[st]
        segs.append(Segment(str(st), float(d)))
        t += d
    return segs


def long_reversal_schedule(assay: str, duration_s: float, rng: np.random.Generator) -> list[Segment]:
    """Stress schedule for the head/tail-vs-reversal test: forward and LONG reverse bouts alternate,
    so ~35-45% of moving time is backward. CRAWL: forward 4-12 s, reverse 4-12 s, short pauses/turns between;
    SWIM: forward 2-6 s, reverse 2-6 s. Real reversals are usually shorter; this is a worst case for any method
    that lets the direction of motion decide head/tail."""
    segs, t = [], 0.0
    nxt = "forward" if rng.random() < 0.5 else "reverse"
    while t < duration_s:
        if assay == "CRAWL":
            d = rng.uniform(4, 12)
        else:
            d = rng.uniform(2, 6)
        segs.append(Segment(nxt, float(d)))
        t += d
        if assay == "CRAWL" and rng.random() < 0.4:
            st = "pause" if rng.random() < 0.6 else "turn"
            dd = rng.uniform(1, 2.5)
            segs.append(Segment(st, float(dd)))
            t += dd
        nxt = "reverse" if nxt == "forward" else "forward"
    return segs


def crawl_params(rng: np.random.Generator, length_px: float, **kw) -> WormParams:
    p = WormParams(length_px=length_px, width_px=max(2.5, length_px / 12), amp=rng.uniform(0.55, 0.75),
                   wavenumber=rng.uniform(1.3, 1.7), freq_hz=rng.uniform(0.3, 0.5), drag_ratio=30.0,
                   head_swing=rng.uniform(0.3, 0.8), contrast=rng.uniform(0.45, 0.6))
    for k, v in kw.items():
        setattr(p, k, v)
    return p


def swim_params(rng: np.random.Generator, length_px: float, **kw) -> WormParams:
    p = WormParams(length_px=length_px, width_px=max(2.5, length_px / 14), amp=rng.uniform(0.9, 1.2),
                   wavenumber=rng.uniform(0.55, 0.75), freq_hz=rng.uniform(1.4, 2.0), drag_ratio=1.5,
                   head_swing=rng.uniform(0.1, 0.4), contrast=rng.uniform(0.35, 0.5), turn_curv_L=3.0)
    for k, v in kw.items():
        setattr(p, k, v)
    return p
