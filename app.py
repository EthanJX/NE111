"""NE111 Plot Digitizer.

A single-page Streamlit app for pulling x-y data out of an image of a graph.

Workflow
    1. Upload an image (PNG, JPG, GIF, TIFF, BMP or WebP; colour or greyscale).
    2. Calibrate: click known points on the axes and type their values.
       Linear and log axes are supported, and because calibration uses the
       real axis directions, slightly rotated scans are handled automatically.
    3. Digitize: click data points. Each dataset gets its own colour.
    4. Export: download a CSV (dataset names / axis names / x-y columns).

The clickable plot is a small custom component (st.components.v2) written in
plain JavaScript and embedded below, so zooming, panning and the magnifier run
in the browser without waiting for Python.
"""

from __future__ import annotations

import base64
import colorsys
import copy
import csv
import hashlib
import html
import io
import math
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

st.set_page_config(
    page_title="Plot Digitizer · NE111",
    page_icon=":material/scatter_plot:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

# Dataset colours. Each maps to a Streamlit markdown colour name whose value is
# set to the same hex in .streamlit/config.toml, so the swatch next to a
# dataset name in the controls matches its marker colour on the plot.
PALETTE = [
    ("#DC2626", "red"),
    ("#2563EB", "blue"),
    ("#16A34A", "green"),
    ("#EA580C", "orange"),
    ("#7C3AED", "violet"),
    ("#475569", "gray"),
]
CAL_COLOR = "#0891B2"  # calibration markers (teal, not used by any dataset)

UPLOAD_TYPES = ["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp", "webp"]
MAX_DISPLAY_DIM = 4000  # larger scans are downscaled for display
CANVAS_KEY = "canvas"

# Calibration roles for each method, in the order the user clicks them.
CAL_ROLES = {"3": ["O", "X", "Y"], "4": ["X1", "X2", "Y1", "Y2"]}
CAL_INFO = {
    "O": ("O", "Origin", "the point where the axes cross (or any point whose x and y you know)"),
    "X": ("X", "X-axis point", "a labelled tick on the x-axis, far from the origin"),
    "Y": ("Y", "Y-axis point", "a labelled tick on the y-axis, far from the origin"),
    "X1": ("X₁", "First x tick", "a labelled tick on the x-axis"),
    "X2": ("X₂", "Second x tick", "another labelled x tick, far from X₁"),
    "Y1": ("Y₁", "First y tick", "a labelled tick on the y-axis"),
    "Y2": ("Y₂", "Second y tick", "another labelled y tick, far from Y₁"),
}
# Session-state keys of the value inputs needed by each role.
CAL_VALUE_KEYS = {
    "O": [("val_O_x", "x value"), ("val_O_y", "y value")],
    "X": [("val_X", "x value")],
    "Y": [("val_Y", "y value")],
    "X1": [("val_X1", "x value")],
    "X2": [("val_X2", "x value")],
    "Y1": [("val_Y1", "y value")],
    "Y2": [("val_Y2", "y value")],
}

ss = st.session_state


def ds_color(idx: int) -> str:
    """Colour for palette slot ``idx``; extra slots get generated hues."""
    if idx < len(PALETTE):
        return PALETTE[idx][0]
    hue = (idx * 0.618034) % 1.0
    r, g, b = colorsys.hls_to_rgb(hue, 0.45, 0.75)
    return f"#{int(r * 255):02X}{int(g * 255):02X}{int(b * 255):02X}"


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|~<>$])")


def md_escape(text: str) -> str:
    """Escape markdown so dataset names display literally in widget labels."""
    return _MD_SPECIAL.sub(r"\\\1", text)


def ds_swatch(idx: int) -> str:
    """Coloured dot (markdown) matching the dataset's marker colour."""
    return f":{PALETTE[idx][1]}[●]" if idx < len(PALETTE) else "●"


# --------------------------------------------------------------------------
# Image loading
# --------------------------------------------------------------------------


def _to_display_rgb(frame: Image.Image) -> tuple[Image.Image, bool]:
    """Convert any PIL frame to an RGB/L image for the browser.

    Returns the image and whether the source was greyscale. Handles bilevel
    scans, palettes, transparency, CMYK and 16/32-bit greyscale TIFFs.
    """
    mode = frame.mode
    if mode in ("I", "F") or mode.startswith("I;"):
        # 16/32-bit greyscale: stretch to 8 bits so it doesn't render white.
        arr = np.asarray(frame, dtype=np.float64)
        lo, hi = np.nanpercentile(arr, [0.5, 99.5]) if arr.size else (0, 1)
        if hi <= lo:
            lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr)) or 1.0
        arr = np.clip((arr - lo) / max(hi - lo, 1e-12) * 255.0, 0, 255)
        return Image.fromarray(arr.astype(np.uint8), "L"), True
    if mode in ("1", "L"):
        return frame.convert("L"), True
    if mode == "LA" or mode == "PA" or "transparency" in frame.info or mode in ("RGBA", "P", "La"):
        rgba = frame.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        out = bg.convert("RGB")
    else:
        out = frame.convert("RGB")
    # A colour container can still hold a grey picture (common for scans).
    small = np.asarray(out.resize((min(out.width, 256), min(out.height, 256))), dtype=np.int16)
    grey = bool(np.abs(small - small.mean(axis=2, keepdims=True)).max() <= 6)
    return (out.convert("L") if grey else out), grey


@st.cache_data(show_spinner=False, max_entries=8)
def load_image(data: bytes, frame_index: int = 0) -> dict:
    """Decode uploaded bytes into a browser-friendly image plus metadata."""
    src = Image.open(io.BytesIO(data))
    fmt = src.format or "image"
    n_frames = int(getattr(src, "n_frames", 1) or 1)
    frame_index = max(0, min(frame_index, n_frames - 1))
    if n_frames > 1:
        src.seek(frame_index)
    frame = src.copy() if n_frames > 1 else src
    frame.load()
    if fmt in ("JPEG", "MPO", "TIFF", "WEBP"):
        frame = ImageOps.exif_transpose(frame)  # respect camera orientation
    orig_size = frame.size
    disp, grey = _to_display_rgb(frame)
    scale = 1.0
    if max(disp.size) > MAX_DISPLAY_DIM:
        scale = MAX_DISPLAY_DIM / max(disp.size)
        disp = disp.resize(
            (round(disp.width * scale), round(disp.height * scale)), Image.LANCZOS
        )
    buf = io.BytesIO()
    disp.save(buf, format="PNG", optimize=False, compress_level=6)
    mime = "image/png"
    if buf.tell() > 6_000_000:  # huge photo-like scans: JPEG is far smaller
        buf = io.BytesIO()
        disp.convert("RGB").save(buf, format="JPEG", quality=92)
        mime = "image/jpeg"
    return {
        "bytes": buf.getvalue(),
        "mime": mime,
        "w": disp.width,
        "h": disp.height,
        "orig_w": orig_size[0],
        "orig_h": orig_size[1],
        "scale": scale,
        "format": fmt,
        "mode": src.mode,
        "grey": grey,
        "n_frames": n_frames,
        "frame": frame_index,
    }


def image_url(img: dict, digest: str) -> str:
    """Serve the display image through Streamlit's media manager.

    This keeps the image out of the component payload, so each click only
    sends the marker data. Falls back to a data URI if the internals change.
    """
    try:
        from streamlit.runtime import Runtime

        return Runtime.instance().media_file_mgr.add(
            img["bytes"], img["mime"], coordinates=f"plot-digitizer-{digest}"
        )
    except Exception:
        b64 = base64.b64encode(img["bytes"]).decode("ascii")
        return f"data:{img['mime']};base64,{b64}"


# --------------------------------------------------------------------------
# Built-in sample plots (handy for trying the app without a file)
# --------------------------------------------------------------------------


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


@st.cache_data(show_spinner=False)
def make_sample(kind: str) -> bytes:
    """Draw a sample chart. ``kind`` is 'linear' or 'semilog'."""
    W, H = 960, 680
    L, R, T, B = 120, 50, 60, 100
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    f_tick, f_lab, f_title = _font(18), _font(22), _font(24)
    pw, ph = W - L - R, H - T - B
    log_y = kind == "semilog"
    x0, x1 = (0.0, 10.0) if not log_y else (0.0, 100.0)
    y0, y1 = (0.0, 50.0) if not log_y else (-1.0, 3.0)  # log10 range for semilog

    def px(x, y):
        yy = math.log10(y) if log_y else y
        return L + (x - x0) / (x1 - x0) * pw, T + ph - (yy - y0) / (y1 - y0) * ph

    # grid + ticks
    xt = np.arange(0, 10.01, 2) if not log_y else np.arange(0, 100.1, 20)
    for xv in xt:
        X, _ = px(xv, 1 if log_y else 0)
        d.line([(X, T), (X, T + ph)], fill=(225, 225, 225), width=1)
        d.line([(X, T + ph), (X, T + ph + 8)], fill="black", width=2)
        d.text((X, T + ph + 14), f"{xv:g}", fill="black", font=f_tick, anchor="mt")
    if log_y:
        for e in range(-1, 4):
            for m in range(1, 10):
                v = m * 10.0**e
                if v > 10**3:
                    break
                _, Y = px(0, v)
                major = m == 1
                d.line([(L, Y), (L + pw, Y)], fill=(215, 215, 215) if major else (240, 240, 240))
                d.line([(L - (8 if major else 4), Y), (L, Y)], fill="black", width=2 if major else 1)
                if major:
                    d.text((L - 14, Y), f"{v:g}", fill="black", font=f_tick, anchor="rm")
    else:
        for yv in np.arange(0, 50.01, 10):
            _, Y = px(0, yv)
            d.line([(L, Y), (L + pw, Y)], fill=(225, 225, 225))
            d.line([(L - 8, Y), (L, Y)], fill="black", width=2)
            d.text((L - 14, Y), f"{yv:g}", fill="black", font=f_tick, anchor="rm")
    d.rectangle([L, T, L + pw, T + ph], outline="black", width=2)

    # series
    if log_y:
        xs = np.linspace(0, 100, 11)
        series = [
            (xs, 500 * np.exp(-xs / 15) + 0.2, (200, 30, 30), "o"),
            (xs, 0.2 * 10 ** (xs / 30), (30, 70, 200), "s"),
        ]
        xlabel, ylabel, title = "Time (min)", "Concentration (mg/L)", "Semi-log sample (rotated scan)"
    else:
        xs = np.linspace(0, 10, 11)
        series = [
            (xs, 4 * xs + 5, (200, 30, 30), "o"),
            (xs, 0.4 * xs**2 + 2, (30, 70, 200), "s"),
        ]
        xlabel, ylabel, title = "Voltage (V)", "Current (mA)", "Linear sample"
    for sx, sy, col, mk in series:
        pts = [px(a, b) for a, b in zip(sx, sy)]
        d.line(pts, fill=col, width=3)
        for X, Y in pts:
            r = 7
            if mk == "o":
                d.ellipse([X - r, Y - r, X + r, Y + r], fill=col)
            else:
                d.rectangle([X - r, Y - r, X + r, Y + r], fill=col)

    d.text((L + pw / 2, H - 30), xlabel, fill="black", font=f_lab, anchor="mm")
    d.text((L + pw / 2, 28), title, fill="black", font=f_title, anchor="mm")
    lab = Image.new("RGB", (ph, 40), "white")
    ImageDraw.Draw(lab).text((ph / 2, 20), ylabel, fill="black", font=f_lab, anchor="mm")
    im.paste(lab.rotate(90, expand=True), (12, T))

    if log_y:  # make it look like a slightly crooked greyscale scan
        im = im.convert("L").rotate(3.0, resample=Image.BICUBIC, expand=True, fillcolor=250)
        rng = np.random.default_rng(7)
        arr = np.asarray(im, dtype=np.int16) + rng.normal(0, 6, (im.height, im.width))
        im = Image.fromarray(np.clip(arr * 0.92 + 12, 0, 255).astype(np.uint8), "L")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------
# Calibration maths
# --------------------------------------------------------------------------


_POW10 = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+))?(?:\*|x|×)?10\^([+-]?\d+(?:\.\d+)?)$", re.I)


def parse_number(text) -> float | None:
    """Parse '12', '-3.5', '1e-4', '2.5×10^3' or '10^-2'. None if invalid."""
    if text is None:
        return None
    s = str(text).strip().replace(" ", "").replace("−", "-")
    if not s:
        return None
    try:
        val = float(s)
    except ValueError:
        m = _POW10.match(s)
        if not m:
            return None
        try:
            val = float(m.group(1) or 1) * 10.0 ** float(m.group(2))
        except OverflowError:
            return None
    return val if math.isfinite(val) else None


class Calibration:
    """Affine pixel ↔ data mapping in (log-)transformed axis space.

    Gridlines of constant x run parallel to the y-axis and lines of constant
    y run parallel to the x-axis. Using the clicked axis directions (instead
    of assuming they are horizontal/vertical) is what makes rotated or
    slightly skewed scans work.
    """

    def __init__(self, x_axis, y_axis, x_log: bool, y_log: bool):
        # x_axis = ((px, py), x_value), ((px, py), x_value); same for y_axis.
        (p1, xv1), (p2, xv2) = x_axis
        (q1, yv1), (q2, yv2) = y_axis
        self.x_log, self.y_log = x_log, y_log
        u1, u2 = self._fwd(xv1, x_log), self._fwd(xv2, x_log)
        v1, v2 = self._fwd(yv1, y_log), self._fwd(yv2, y_log)
        p1, p2, q1, q2 = map(lambda p: np.asarray(p, float), (p1, p2, q1, q2))
        a, b = p2 - p1, q2 - q1
        M = np.column_stack([a, b])
        if abs(np.linalg.det(M)) < 1e-6 * max(np.dot(a, a), np.dot(b, b), 1.0):
            raise ValueError("The x-axis and y-axis points are in a straight line. Place them on different axes.")
        Minv = np.linalg.inv(M)
        # u = u1 + (u2-u1) * Minv[0]·(P - p1);  v = v1 + (v2-v1) * Minv[1]·(P - q1)
        ru, rv = (u2 - u1) * Minv[0], (v2 - v1) * Minv[1]
        self.A = np.array([ru, rv])  # 2x2: pixel -> transformed data
        self.c = np.array([u1 - ru @ p1, v1 - rv @ q1])
        self.Ainv = np.linalg.inv(self.A)
        ang = lambda v: math.degrees(math.atan2(-v[1], v[0]))
        self.x_tilt = ang(a) if a[0] >= 0 else ang(-a)
        between = abs(math.degrees(math.acos(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))
        self.skew = abs(90.0 - between)

    @staticmethod
    def _fwd(v: float, log: bool) -> float:
        return math.log10(v) if log else v

    def to_data(self, px: float, py: float) -> tuple[float, float]:
        u, v = self.A @ np.array([px, py]) + self.c
        x = 10.0**u if self.x_log else u
        y = 10.0**v if self.y_log else v
        return float(x), float(y)

    def to_pixel(self, x: float, y: float) -> tuple[float, float]:
        u = math.log10(x) if self.x_log else x
        v = math.log10(y) if self.y_log else y
        p = self.Ainv @ (np.array([u, v]) - self.c)
        return float(p[0]), float(p[1])

    def js(self) -> dict:
        return {"A": self.A.tolist(), "c": self.c.tolist(), "xlog": self.x_log, "ylog": self.y_log}


def _nice_ticks(lo: float, hi: float, log: bool, n: int = 6) -> list[float]:
    if hi < lo:
        lo, hi = hi, lo
    if log:
        lo_e, hi_e = math.floor(lo), math.ceil(hi)
        if hi_e - lo_e > 12:
            step = math.ceil((hi_e - lo_e) / 12)
            return [10.0**e for e in range(lo_e, hi_e + 1, step)]
        return [10.0**e for e in range(lo_e, hi_e + 1)]
    span = hi - lo
    if span <= 0:
        return []
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=mag * 10)
    start = math.ceil(lo / step) * step
    return [round(start + i * step, 12) for i in range(int((hi - start) / step) + 1)]


def grid_lines(cal: Calibration, w: int, h: int) -> list[dict]:
    """Calibrated gridlines (in pixels) so the user can check the fit by eye."""
    corners = [cal.A @ np.array(p) + cal.c for p in ((0, 0), (w, 0), (0, h), (w, h))]
    us, vs = [c[0] for c in corners], [c[1] for c in corners]
    lines = []
    for xv in _nice_ticks(min(us), max(us), cal.x_log):
        u = math.log10(xv) if cal.x_log else xv
        a = cal.Ainv @ (np.array([u, min(vs)]) - cal.c)
        b = cal.Ainv @ (np.array([u, max(vs)]) - cal.c)
        lines.append({"x1": a[0], "y1": a[1], "x2": b[0], "y2": b[1], "label": f"{xv:g}", "axis": "x"})
    for yv in _nice_ticks(min(vs), max(vs), cal.y_log):
        v = math.log10(yv) if cal.y_log else yv
        a = cal.Ainv @ (np.array([min(us), v]) - cal.c)
        b = cal.Ainv @ (np.array([max(us), v]) - cal.c)
        lines.append({"x1": a[0], "y1": a[1], "x2": b[0], "y2": b[1], "label": f"{yv:g}", "axis": "y"})
    return [{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in l.items()} for l in lines]


# --------------------------------------------------------------------------
# Interactive canvas component (runs in the browser)
# --------------------------------------------------------------------------

CANVAS_HTML = """
<div class="pd-root">
  <div class="pd-stage" tabindex="0" aria-label="Plot image. Click to place points.">
    <img class="pd-img" alt="Uploaded plot" draggable="false" />
    <svg class="pd-svg" xmlns="http://www.w3.org/2000/svg"></svg>
    <canvas class="pd-loupe" width="168" height="168"></canvas>
    <div class="pd-topleft">
      <div class="pd-badge"><span class="pd-dot"></span><span class="pd-badge-text"></span></div>
      <div class="pd-legend"></div>
    </div>
    <div class="pd-toolbar">
      <button data-act="out" title="Zoom out (−)">−</button>
      <span class="pd-zoom">100%</span>
      <button data-act="in" title="Zoom in (+)">+</button>
      <button data-act="fit" title="Fit image (0)">Fit</button>
      <button data-act="one" title="Actual pixels">1:1</button>
      <button data-act="loupe" class="on" title="Magnifier (M)">Loupe</button>
    </div>
    <div class="pd-hud"></div>
    <div class="pd-empty">
      <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M4 4v16h16"/><path d="M7 15l4-4 3 3 5-6"/></svg>
      <div class="pd-empty-title">No image yet</div>
      <div class="pd-empty-sub">Upload a plot or load a sample to get started</div>
    </div>
  </div>
  <div class="pd-hints">
    <span><b>Click</b> place point</span>
    <span><b>Drag</b> pan</span>
    <span><b>Scroll / pinch</b> zoom</span>
    <span><b>Drag marker</b> move it</span>
    <span><b>Right-click marker</b> delete</span>
    <span><b>Keys</b> + − 0 M</span>
  </div>
</div>
"""

CANVAS_CSS = """
:host { display: block; }
.pd-root { font-family: var(--st-font, "Source Sans", sans-serif); width: 100%; }
.pd-stage {
  position: relative; width: 100%; height: 480px; overflow: hidden;
  border-radius: 10px; outline: none; cursor: crosshair; touch-action: none;
  user-select: none; -webkit-user-select: none;
  background-color: #EEF1F5;
  background-image: radial-gradient(#D5DBE3 1px, transparent 1px);
  background-size: 18px 18px;
  border: 1px solid #E2E8F0;
}
.pd-stage:focus-visible { box-shadow: 0 0 0 3px rgba(37,99,235,.35); }
.pd-stage.grab { cursor: grab; }
.pd-stage.grabbing, .pd-stage.panning { cursor: grabbing; }
.pd-img {
  position: absolute; left: 0; top: 0; transform-origin: 0 0; max-width: none;
  box-shadow: 0 1px 3px rgba(15,23,42,.12), 0 6px 18px rgba(15,23,42,.08); background: #fff; pointer-events: none;
}
.pd-img.pixelated { image-rendering: pixelated; }
.pd-svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; }
.pd-svg .pt { stroke: #fff; stroke-width: 1.6; }
.pd-svg .pt.dim { opacity: .5; }
.pd-svg .pt.hover { stroke: #0F172A; stroke-width: 2.2; }
.pd-svg .pt.pending { animation: pd-pop .3s ease-out; }
.pd-svg .halo { fill: none; stroke: #0F172A; stroke-width: 1.2; opacity: .5; }
.pd-svg .cal-ring { fill: rgba(8,145,178,.10); stroke: #0891B2; stroke-width: 2; }
.pd-svg .cal-ring.hover { stroke: #0F172A; stroke-width: 2.6; }
.pd-svg .cal-cross { stroke: #0891B2; stroke-width: 1.3; }
.pd-svg .cal-tag { fill: #0891B2; }
.pd-svg .cal-txt { fill: #fff; font-size: 12px; font-weight: 600; font-family: var(--st-font, sans-serif); }
.pd-svg .axis { stroke: #0891B2; stroke-width: 1.4; stroke-dasharray: 6 5; opacity: .85; }
.pd-svg .grid { stroke: rgba(8,145,178,.5); stroke-width: 1; }
.pd-svg .grid-txt { fill: #0E7490; font-size: 11px; font-weight: 600; paint-order: stroke;
  stroke: rgba(255,255,255,.95); stroke-width: 3px; font-family: var(--st-font, sans-serif); }
@keyframes pd-pop { from { r: 10; opacity: .3; } }
.pd-topleft { position: absolute; left: 12px; top: 12px; display: flex; flex-direction: column;
  gap: 8px; align-items: flex-start; max-width: 62%; pointer-events: none; }
.pd-badge, .pd-toolbar, .pd-hud, .pd-legend {
  background: rgba(255,255,255,.96); color: #1E293B; border: 1px solid #E2E8F0;
  border-radius: 8px; font-size: 13px; box-shadow: 0 1px 2px rgba(15,23,42,.06), 0 4px 12px rgba(15,23,42,.06);
}
.pd-badge { display: flex; align-items: center; gap: 8px; padding: 6px 12px 6px 10px; font-weight: 500; }
.pd-dot { width: 10px; height: 10px; border-radius: 50%; background: #0891B2; flex: none; }
.pd-legend { padding: 6px 10px; display: flex; flex-direction: column; gap: 3px; }
.pd-legend:empty { display: none; }
.pd-legend .row { display: flex; align-items: center; gap: 7px; color: #64748B; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; max-width: 280px; }
.pd-legend .row.active { color: #0F172A; font-weight: 600; }
.pd-legend .sw { width: 9px; height: 9px; border-radius: 50%; flex: none; }
.pd-legend .n { color: #94A3B8; font-weight: 400; }
.pd-toolbar { position: absolute; right: 12px; top: 12px; display: flex; align-items: center; gap: 2px; padding: 3px; }
.pd-toolbar button { all: unset; cursor: pointer; padding: 5px 10px; border-radius: 6px;
  font-size: 13px; font-weight: 500; color: #334155; line-height: 1.1; }
.pd-toolbar button:hover { background: #F1F5F9; }
.pd-toolbar button.on { background: #2563EB; color: #fff; }
.pd-zoom { min-width: 46px; text-align: center; font-variant-numeric: tabular-nums; color: #64748B; font-size: 12px; }
.pd-hud { position: absolute; left: 50%; bottom: 12px; transform: translateX(-50%); padding: 5px 12px;
  font-family: var(--st-code-font, monospace); font-size: 12px; white-space: nowrap; pointer-events: none; }
.pd-hud:empty { display: none; }
.pd-loupe { position: absolute; bottom: 12px; right: 12px; width: 168px; height: 168px; border-radius: 50%;
  border: 2px solid #fff; box-shadow: 0 0 0 1px #CBD5E1, 0 8px 20px rgba(15,23,42,.18); display: none;
  pointer-events: none; background: #fff; }
.pd-loupe.left { right: auto; left: 12px; }
.pd-empty { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center;
  justify-content: center; color: #64748B; gap: 6px; pointer-events: none; }
.pd-empty-title { font-size: 17px; font-weight: 600; color: #0F172A; }
.pd-empty-sub { font-size: 14px; }
.pd-hints { display: flex; flex-wrap: wrap; gap: 6px 16px; margin-top: 8px; font-size: 12.5px; color: #64748B; }
.pd-hints b { font-weight: 600; color: #334155; }
"""
CANVAS_JS = r"""
const instances = new WeakMap();
const savedViews = new Map();   // image key -> {s, tx, ty}; survives remounts
let lastId = 0;
const nextId = () => (lastId = Math.max(Date.now(), lastId + 1));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const SAFE_COLOR = /^#[0-9a-fA-F]{3,8}$/;
const col = (c) => (SAFE_COLOR.test(c || "") ? c : "#ffffff");

// Streamlit returns media URLs like "/media/abc.png". When the app is served
// under a sub-path (Streamlit Community Cloud uses one), that path must be
// prefixed, the same way st.image does it. Try prefixed first, then as-is.
function mediaCandidates(url) {
  if (!url || !url.startsWith("/") || url.startsWith("//")) return [url];
  const base = window.location.pathname.replace(/\/+$/, "");
  return base ? [base + url, url] : [url];
}

function fmt(v) {
  if (!isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e5 || a < 1e-3)) return v.toExponential(3);
  return String(Number(v.toPrecision(5)));
}

class Digitizer {
  constructor(root) {
    this.root = root;
    const q = (s) => root.querySelector(s);
    this.stage = q(".pd-stage"); this.img = q(".pd-img"); this.svg = q(".pd-svg");
    this.loupe = q(".pd-loupe"); this.hud = q(".pd-hud"); this.legend = q(".pd-legend");
    this.badgeText = q(".pd-badge-text"); this.dot = q(".pd-dot"); this.empty = q(".pd-empty");
    this.zoomLabel = q(".pd-zoom"); this.loupeBtn = q('[data-act="loupe"]');
    this.data = {}; this.pending = []; this.view = { s: 1, tx: 0, ty: 0 }; this.fitS = 1;
    this.userView = false; this.pointer = null; this.drag = null; this.pinch = null;
    this.pointers = new Map(); this.hover = null; this.loupeOn = true; this.raf = 0;
    this.ac = new AbortController();
    const on = (el, t, f, o = {}) => el.addEventListener(t, f, { ...o, signal: this.ac.signal });
    on(this.stage, "pointerdown", (e) => this.onDown(e));
    on(this.stage, "pointermove", (e) => this.onMove(e));
    on(this.stage, "pointerup", (e) => this.onUp(e));
    on(this.stage, "pointercancel", (e) => { this.pointers.delete(e.pointerId); this.drag = null; this.pinch = null; this.paint(); });
    on(this.stage, "pointerleave", (e) => { if (e.pointerType !== "touch") { this.pointer = null; this.hover = null; this.paint(); } });
    on(this.stage, "wheel", (e) => this.onWheel(e), { passive: false });
    on(this.stage, "contextmenu", (e) => this.onContext(e));
    on(this.stage, "keydown", (e) => this.onKey(e));
    on(this.img, "load", () => { this.paint(); });
    on(this.img, "error", () => this.onImgError());
    root.querySelectorAll(".pd-toolbar button").forEach((b) =>
      on(b, "click", (e) => { e.stopPropagation(); this.toolbar(b.dataset.act); }));
    this.ro = new ResizeObserver(() => this.layout());
    this.ro.observe(this.stage);
  }

  destroy() { this.ac.abort(); this.ro.disconnect(); cancelAnimationFrame(this.raf); }

  onImgError() {
    const d = this.data;
    if (!d.url || (d.inline && this.img.src === d.inline)) return;
    this.tryIdx = (this.tryIdx || 0) + 1;
    if (this.candidates && this.tryIdx < this.candidates.length) {
      this.img.src = this.candidates[this.tryIdx];
    } else if (d.inline) {
      this.img.src = d.inline;
    } else if (this.failedKey !== d.view_key) {
      // Ask Python to embed the image in the component data instead.
      this.failedKey = d.view_key;
      if (this.setStateValue) this.setStateValue("inline_for", d.view_key);
    }
  }

  update(d) {
    const prev = this.data;
    this.data = d;
    this.pending = this.pending.filter((e) => e.id > (d.ack || 0));
    if (d.url !== prev.url) {
      this.failedKey = null;
      if (d.url) {
        this.candidates = mediaCandidates(d.url);
        this.tryIdx = 0;
        this.img.src = this.candidates[0];
        this.img.style.width = d.w + "px";
        this.img.style.height = d.h + "px";
        this.img.style.display = "block";
      } else {
        this.img.removeAttribute("src");
        this.img.style.display = "none";
      }
    } else if (d.inline && d.inline !== prev.inline && this.failedKey === d.view_key) {
      this.img.src = d.inline;
    }
    if (d.view_key !== prev.view_key) {
      const v = savedViews.get(d.view_key);
      this.userView = !!v;
      if (v) this.view = { ...v };
    }
    this.empty.style.display = d.url ? "none" : "flex";
    this.chrome();
    this.layout();
  }

  // ---- geometry -------------------------------------------------------
  layout() {
    const d = this.data, W = this.stage.clientWidth || 600;
    const maxH = Math.max(320, window.innerHeight * (d.max_h || 0.76));
    const H = d.url ? clamp(W * d.h / d.w, 300, maxH) : 380;
    if (Math.abs(this.stage.clientHeight - H) > 1) this.stage.style.height = H + "px";
    if (d.url) {
      this.fitS = Math.min(W / d.w, H / d.h) * 0.97;
      if (!this.userView) this.fit(false);
    }
    this.apply();
  }
  fit(user = true) {
    const d = this.data, W = this.stage.clientWidth, H = this.stage.clientHeight;
    const s = this.fitS;
    this.view = { s, tx: (W - d.w * s) / 2, ty: (H - d.h * s) / 2 };
    this.userView = false;
    savedViews.delete(d.view_key);
    if (user) this.apply();
  }
  zoomAt(f, sx, sy) {
    const v = this.view, s2 = clamp(v.s * f, this.fitS * 0.5, 40), k = s2 / v.s;
    this.view = { s: s2, tx: sx - (sx - v.tx) * k, ty: sy - (sy - v.ty) * k };
    this.saveView();
    this.apply();
  }
  saveView() { this.userView = true; savedViews.set(this.data.view_key, { ...this.view }); }
  apply() {
    const { s, tx, ty } = this.view;
    this.img.style.transform = `translate(${tx}px, ${ty}px) scale(${s})`;
    this.img.classList.toggle("pixelated", s >= 3);
    this.zoomLabel.textContent = Math.round(s * 100) + "%";
    this.paint();
  }
  local(e) { const r = this.stage.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
  toImg(sx, sy) { const v = this.view; return [(sx - v.tx) / v.s, (sy - v.ty) / v.s]; }
  toScr(ix, iy) { const v = this.view; return [ix * v.s + v.tx, iy * v.s + v.ty]; }
  inImage(ix, iy) { const d = this.data; return ix >= -0.5 && iy >= -0.5 && ix <= d.w + 0.5 && iy <= d.h + 0.5; }
"""

CANVAS_JS += r"""
  // ---- static chrome (badge + legend) ---------------------------------
  chrome() {
    const d = this.data, b = d.badge || {};
    this.badgeText.textContent = b.text || "";
    this.dot.style.background = col(b.color || "#0891B2");
    this.legend.replaceChildren();
    for (const l of d.legend || []) {
      const row = document.createElement("div");
      row.className = "row" + (l.active ? " active" : "");
      const sw = document.createElement("span");
      sw.className = "sw"; sw.style.background = col(l.c);
      const name = document.createElement("span"); name.textContent = l.name;
      const n = document.createElement("span"); n.className = "n"; n.textContent = `· ${l.n}`;
      row.append(sw, name, n);
      this.legend.append(row);
    }
  }

  // ---- markers: server data + not-yet-acknowledged local edits ----------
  items() {
    const d = this.data;
    let pts = (d.points || []).map((p) => ({ ...p }));
    let cal = (d.cal || []).map((p) => ({ ...p }));
    const nx = d.next || null;
    for (const e of this.pending) {
      if (e.type === "add") {
        if (d.mode === "calibrate" && nx && nx.kind === "cal") {
          cal = cal.filter((c) => c.id !== nx.id);
          cal.push({ id: "pending" + e.id, x: e.x, y: e.y, label: nx.label, pending: true });
        } else if (d.mode === "digitize") {
          pts.push({ id: "pending" + e.id, x: e.x, y: e.y, c: (nx && nx.c) || "#fff", active: true, pending: true });
        }
      } else if (e.type === "move") {
        for (const p of pts.concat(cal)) if (p.id === e.pid) { p.x = e.x; p.y = e.y; }
      } else if (e.type === "delete") {
        pts = pts.filter((p) => p.id !== e.pid);
        cal = cal.filter((p) => p.id !== e.pid);
      }
    }
    const dr = this.drag;
    if (dr && dr.target && dr.moved) {
      for (const p of pts.concat(cal)) if (p.id === dr.target.id) { p.x = dr.ix; p.y = dr.iy; }
    }
    return { pts, cal };
  }

  hit(sx, sy) {
    const { pts, cal } = this.items();
    const pool = this.data.mode === "calibrate" ? cal : pts;
    let best = null, bd = 10;
    for (const p of pool) {
      if (p.pending) continue;
      const [X, Y] = this.toScr(p.x, p.y), dd = Math.hypot(X - sx, Y - sy);
      if (dd < bd) { bd = dd; best = p; }
    }
    return best;
  }

  // ---- drawing --------------------------------------------------------
  paint() {
    if (this.raf) return;
    this.raf = requestAnimationFrame(() => { this.raf = 0; this.draw(); });
  }
  draw() {
    const d = this.data;
    if (!d.url) { this.svg.innerHTML = ""; this.hud.textContent = ""; this.loupe.style.display = "none"; return; }
    const { pts, cal } = this.items();
    const S = (x, y) => this.toScr(x, y).map((v) => v.toFixed(1));
    let s = "";
    for (const g of d.grid || []) {
      const [x1, y1] = S(g.x1, g.y1), [x2, y2] = S(g.x2, g.y2);
      s += `<line class="grid" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/>`;
      const [lx, ly] = g.axis === "x" ? S(g.x1 + (g.x2 - g.x1) * 0.985, g.y1 + (g.y2 - g.y1) * 0.985) : S(g.x1 + (g.x2 - g.x1) * 0.015, g.y1 + (g.y2 - g.y1) * 0.015);
      s += `<text class="grid-txt" x="${lx}" y="${ly}" dx="4" dy="-4">${esc(g.label)}</text>`;
    }
    for (const a of d.axes || []) {
      const [x1, y1] = S(a.x1, a.y1), [x2, y2] = S(a.x2, a.y2);
      s += `<line class="axis" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/>`;
    }
    const hv = this.drag && this.drag.target ? this.drag.target.id : this.hover && this.hover.id;
    const ordered = pts.filter((p) => !p.active).concat(pts.filter((p) => p.active));
    for (const p of ordered) {
      const [X, Y] = S(p.x, p.y);
      const r = p.active ? 5.5 : 4.5;
      const cls = "pt" + (p.active ? "" : " dim") + (p.id === hv ? " hover" : "") + (p.pending ? " pending" : "");
      if (p.id === hv) s += `<circle class="halo" cx="${X}" cy="${Y}" r="${r + 5}"/>`;
      s += `<circle class="${cls}" cx="${X}" cy="${Y}" r="${r}" fill="${col(p.c)}"/>`;
    }
    for (const c of cal) {
      const [X, Y] = this.toScr(c.x, c.y);
      const h = c.id === hv ? " hover" : "";
      const lab = esc(c.label || "");
      const tw = 10 + 7.5 * String(c.label || "").length;
      s += `<line class="cal-cross" x1="${X - 16}" y1="${Y}" x2="${X - 4}" y2="${Y}"/><line class="cal-cross" x1="${X + 4}" y1="${Y}" x2="${X + 16}" y2="${Y}"/>`;
      s += `<line class="cal-cross" x1="${X}" y1="${Y - 16}" x2="${X}" y2="${Y - 4}"/><line class="cal-cross" x1="${X}" y1="${Y + 4}" x2="${X}" y2="${Y + 16}"/>`;
      s += `<circle class="cal-ring${h}" cx="${X}" cy="${Y}" r="9"/>`;
      s += `<rect class="cal-tag" x="${X + 11}" y="${Y - 26}" rx="5" width="${tw}" height="17"/>`;
      s += `<text class="cal-txt" x="${X + 16}" y="${Y - 13}">${lab}</text>`;
    }
    this.svg.innerHTML = s;
    this.drawHud();
    this.drawLoupe(pts, cal);
  }

  drawHud() {
    const p = this.pointer, d = this.data;
    if (!p) { this.hud.textContent = d.ready ? "" : ""; return; }
    const [ix, iy] = this.toImg(p.sx, p.sy);
    if (!this.inImage(ix, iy)) { this.hud.textContent = ""; return; }
    const t = d.transform;
    if (t) {
      let u = t.A[0][0] * ix + t.A[0][1] * iy + t.c[0];
      let v = t.A[1][0] * ix + t.A[1][1] * iy + t.c[1];
      if (t.xlog) u = Math.pow(10, u);
      if (t.ylog) v = Math.pow(10, v);
      this.hud.textContent = `${d.xname || "x"} = ${fmt(u)}   ${d.yname || "y"} = ${fmt(v)}`;
    } else {
      this.hud.textContent = `pixel  ${ix.toFixed(1)}, ${iy.toFixed(1)}`;
    }
  }

  drawLoupe(pts, cal) {
    const p = this.pointer, L = this.loupe;
    const show = this.loupeOn && p && this.img.complete && this.img.naturalWidth > 0 && !this.pinch &&
      !(this.drag && this.drag.moved && !this.drag.target);
    if (!show) { L.style.display = "none"; return; }
    const [ix, iy] = this.toImg(p.sx, p.sy);
    if (!this.inImage(ix, iy)) { L.style.display = "none"; return; }
    const W = this.stage.clientWidth;
    L.classList.toggle("left", p.sx > W - 230);
    L.style.display = "block";
    const size = 168, dpr = window.devicePixelRatio || 1;
    if (L.width !== size * dpr) { L.width = size * dpr; L.height = size * dpr; }
    const ctx = L.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, size, size);
    const m = clamp(this.view.s * 4, 3, 80), half = size / 2 / m;
    ctx.imageSmoothingEnabled = m < 6;
    const d = this.data, k = this.img.naturalWidth / d.w;
    ctx.drawImage(this.img, (ix - half) * k, (iy - half) * k, 2 * half * k, 2 * half * k, 0, 0, size, size);
    const M = (x, y) => [(x - ix) * m + size / 2, (y - iy) * m + size / 2];
    for (const q of pts) {
      const [X, Y] = M(q.x, q.y);
      if (X < -10 || Y < -10 || X > size + 10 || Y > size + 10) continue;
      ctx.beginPath(); ctx.arc(X, Y, 4.5, 0, 7); ctx.fillStyle = col(q.c); ctx.fill();
      ctx.lineWidth = 1.5; ctx.strokeStyle = "#fff"; ctx.stroke();
    }
    for (const q of cal) {
      const [X, Y] = M(q.x, q.y);
      ctx.beginPath(); ctx.arc(X, Y, 7, 0, 7); ctx.lineWidth = 2; ctx.strokeStyle = "#0891B2"; ctx.stroke();
    }
    const c = size / 2;
    ctx.lineWidth = 3; ctx.strokeStyle = "rgba(15,23,42,.75)";
    const cross = () => { ctx.beginPath(); ctx.moveTo(c - 26, c); ctx.lineTo(c - 5, c); ctx.moveTo(c + 5, c); ctx.lineTo(c + 26, c);
      ctx.moveTo(c, c - 26); ctx.lineTo(c, c - 5); ctx.moveTo(c, c + 5); ctx.lineTo(c, c + 26); ctx.stroke(); };
    cross(); ctx.lineWidth = 1.2; ctx.strokeStyle = "#ffffff"; cross();
    ctx.beginPath(); ctx.arc(c, c, 1.3, 0, 7); ctx.fillStyle = "#DC2626"; ctx.fill();
  }
"""

CANVAS_JS += r"""
  // ---- interaction ----------------------------------------------------
  emit(ev) {
    ev.id = nextId();
    this.pending.push(ev);
    if (this.setStateValue) this.setStateValue("events", this.pending.map((e) => ({ ...e })));
    this.paint();
  }
  cursor() {
    const st = this.stage.classList, dr = this.drag;
    st.toggle("grabbing", !!(dr && dr.target && dr.moved));
    st.toggle("panning", !!(dr && !dr.target && dr.moved));
    st.toggle("grab", !dr && !!this.hover);
  }
  onDown(e) {
    if (!this.data.url || e.target.closest(".pd-toolbar")) return;
    try { this.stage.setPointerCapture(e.pointerId); } catch (_) {}
    this.stage.focus({ preventScroll: true });
    const [sx, sy] = this.local(e);
    this.pointers.set(e.pointerId, { sx, sy });
    this.pointer = { sx, sy };
    if (this.pointers.size === 2) {
      const [a, b] = [...this.pointers.values()];
      this.pinch = { d: Math.hypot(a.sx - b.sx, a.sy - b.sy) || 1, s: this.view.s };
      this.drag = null;
      return;
    }
    if (e.button !== 0 && e.button !== 1) return;
    const target = e.button === 0 ? this.hit(sx, sy) : null;
    this.drag = { sx0: sx, sy0: sy, tx0: this.view.tx, ty0: this.view.ty, target, moved: false,
      button: e.button, touch: e.pointerType === "touch" };
    if (e.button === 1) e.preventDefault();
  }
  onMove(e) {
    const [sx, sy] = this.local(e);
    this.pointer = { sx, sy };
    if (this.pointers.has(e.pointerId)) this.pointers.set(e.pointerId, { sx, sy });
    if (this.pinch && this.pointers.size === 2) {
      const [a, b] = [...this.pointers.values()];
      const dist = Math.hypot(a.sx - b.sx, a.sy - b.sy);
      const f = (this.pinch.s * dist / this.pinch.d) / this.view.s;
      this.zoomAt(f, (a.sx + b.sx) / 2, (a.sy + b.sy) / 2);
      return;
    }
    const dr = this.drag;
    if (dr) {
      const dx = sx - dr.sx0, dy = sy - dr.sy0;
      if (!dr.moved && Math.hypot(dx, dy) > (dr.touch ? 9 : 4)) dr.moved = true;
      if (dr.moved) {
        if (dr.target) {
          const [ix, iy] = this.toImg(sx, sy);
          dr.ix = clamp(ix, 0, this.data.w); dr.iy = clamp(iy, 0, this.data.h);
        } else {
          this.view.tx = dr.tx0 + dx; this.view.ty = dr.ty0 + dy;
          this.apply();
        }
      }
    } else {
      this.hover = this.hit(sx, sy);
    }
    this.cursor();
    this.paint();
  }
  onUp(e) {
    this.pointers.delete(e.pointerId);
    if (this.pinch) {
      if (this.pointers.size < 2) this.pinch = null;
      this.drag = null;
      return;
    }
    const dr = this.drag;
    this.drag = null;
    if (!dr) return;
    const [sx, sy] = this.local(e);
    if (dr.moved) {
      if (dr.target) this.emit({ type: "move", pid: dr.target.id, x: dr.ix, y: dr.iy });
      else this.saveView();
    } else if (dr.button === 0) {
      const [ix, iy] = this.toImg(sx, sy);
      if (this.inImage(ix, iy)) this.emit({ type: "add", x: clamp(ix, 0, this.data.w), y: clamp(iy, 0, this.data.h) });
    }
    if (e.pointerType === "touch") this.pointer = null;
    this.hover = this.hit(sx, sy);
    this.cursor();
    this.paint();
  }
  onContext(e) {
    const [sx, sy] = this.local(e);
    const h = this.hit(sx, sy);
    e.preventDefault();
    if (h) { this.emit({ type: "delete", pid: h.id }); this.hover = null; this.cursor(); }
  }
  onWheel(e) {
    if (!this.data.url) return;
    e.preventDefault();
    const [sx, sy] = this.local(e);
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1;
    this.zoomAt(Math.exp(-e.deltaY * unit * (e.ctrlKey ? 0.01 : 0.0018)), sx, sy);
  }
  onKey(e) {
    if (!this.data.url || e.ctrlKey || e.metaKey || e.altKey) return;
    const W = this.stage.clientWidth, H = this.stage.clientHeight;
    const k = e.key, pan = 60;
    if (k === "+" || k === "=") this.zoomAt(1.25, W / 2, H / 2);
    else if (k === "-" || k === "_") this.zoomAt(0.8, W / 2, H / 2);
    else if (k === "0") this.fit();
    else if (k === "m" || k === "M") this.toolbar("loupe");
    else if (k.startsWith("Arrow")) {
      this.view.tx += k === "ArrowLeft" ? pan : k === "ArrowRight" ? -pan : 0;
      this.view.ty += k === "ArrowUp" ? pan : k === "ArrowDown" ? -pan : 0;
      this.saveView(); this.apply();
    } else return;
    e.preventDefault();
  }
  toolbar(act) {
    const W = this.stage.clientWidth, H = this.stage.clientHeight;
    if (!this.data.url && act !== "loupe") return;
    if (act === "in") this.zoomAt(1.4, W / 2, H / 2);
    else if (act === "out") this.zoomAt(1 / 1.4, W / 2, H / 2);
    else if (act === "fit") this.fit();
    else if (act === "one") this.zoomAt(1 / this.view.s, W / 2, H / 2);
    else if (act === "loupe") { this.loupeOn = !this.loupeOn; this.loupeBtn.classList.toggle("on", this.loupeOn); this.paint(); }
  }
}

export default function (component) {
  const { parentElement, data, setStateValue } = component;
  let inst = instances.get(parentElement);
  if (!inst) {
    inst = new Digitizer(parentElement);
    instances.set(parentElement, inst);
  }
  inst.setStateValue = setStateValue;
  inst.update(data || {});
  return () => {
    if (instances.get(parentElement) === inst) instances.delete(parentElement);
    inst.destroy();
  };
}
"""

plot_canvas = st.components.v2.component(
    "ne111_plot_digitizer_canvas", html=CANVAS_HTML, css=CANVAS_CSS, js=CANVAS_JS
)


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------


def _new_dataset(name: str | None = None) -> dict:
    used = {d["color"] for d in ss.datasets}
    color = next((i for i in range(len(PALETTE)) if i not in used), len(ss.datasets))
    ss.ds_counter += 1
    ds = {"id": ss.ds_counter, "name": name or f"Dataset {ss.ds_counter}", "color": color, "points": []}
    ss.datasets.append(ds)
    ss.active_ds = ds["id"]
    ss[f"dsname_{ds['id']}"] = ds["name"]
    return ds


def reset_work(keep_settings: bool = True) -> None:
    """Clear calibration, datasets and history (used when a new image loads)."""
    ss.cal_pts = {r: None for roles in CAL_ROLES.values() for r in roles}
    ss.cal_target = "O" if ss.get("cal_method", "3") == "3" else "X1"
    ss.datasets, ss.ds_counter, ss.pt_counter = [], 0, 0
    ss.undo, ss.redo = [], []
    ss.editor_ver = ss.get("editor_ver", 0) + 1
    _new_dataset()
    ss.mode = "calibrate"


def init_state() -> None:
    if "datasets" in ss:
        return
    ss.img_bytes, ss.img_name, ss.img_digest = None, None, None
    ss.frame = 0
    ss.last_event = 0
    ss.flash = []
    ss.cal_method = "3"
    ss.x_scale, ss.y_scale = "Linear", "Linear"
    ss.x_name, ss.y_name = "x", "y"
    ss.val_O_x, ss.val_O_y = "0", "0"
    for k in ("val_X", "val_Y", "val_X1", "val_X2", "val_Y1", "val_Y2"):
        ss[k] = ""
    ss.show_grid = True
    ss.sig_figs = 6
    ss.sort_x = False
    ss.csv_name = "digitized_data"
    reset_work()


def flash(msg: str, icon: str = ":material/info:") -> None:
    ss.flash.append((msg, icon))


def active_ds() -> dict:
    for d in ss.datasets:
        if d["id"] == ss.active_ds:
            return d
    if not ss.datasets:
        return _new_dataset()
    ss.active_ds = ss.datasets[0]["id"]
    return ss.datasets[0]


def snapshot(label: str) -> None:
    """Save state for undo before a change."""
    ss.undo.append({
        "label": label,
        "datasets": copy.deepcopy(ss.datasets),
        "cal_pts": dict(ss.cal_pts),
        "active": ss.active_ds,
        "target": ss.cal_target,
    })
    del ss.undo[:-200]
    ss.redo.clear()


def _restore(stack_from: list, stack_to: list) -> str | None:
    if not stack_from:
        return None
    snap = stack_from.pop()
    stack_to.append({
        "label": snap["label"],
        "datasets": copy.deepcopy(ss.datasets),
        "cal_pts": dict(ss.cal_pts),
        "active": ss.active_ds,
        "target": ss.cal_target,
    })
    ss.datasets, ss.cal_pts = snap["datasets"], snap["cal_pts"]
    ss.active_ds, ss.cal_target = snap["active"], snap["target"]
    for d in ss.datasets:  # names may have changed: resync the inputs
        ss[f"dsname_{d['id']}"] = d["name"]
    ss.editor_ver += 1
    return snap["label"]


def do_undo() -> None:
    label = _restore(ss.undo, ss.redo)
    if label:
        flash(f"Undid: {label}", ":material/undo:")


def do_redo() -> None:
    label = _restore(ss.redo, ss.undo)
    if label:
        flash(f"Redid: {label}", ":material/redo:")


def cal_roles() -> list[str]:
    return CAL_ROLES[ss.cal_method]


def next_cal_target(after: str | None = None) -> str | None:
    roles = cal_roles()
    start = roles.index(after) + 1 if after in roles else 0
    for r in roles[start:] + roles[:start]:
        if ss.cal_pts.get(r) is None:
            return r
    return None


def find_point(pid):
    for d in ss.datasets:
        for i, p in enumerate(d["points"]):
            if p["id"] == pid:
                return d, i
    return None, None


def add_point(ds: dict, x: float, y: float) -> None:
    ss.pt_counter += 1
    ds["points"].append({"id": ss.pt_counter, "x": float(x), "y": float(y)})


def on_canvas_events() -> None:
    """Apply clicks/drags/deletes sent from the canvas (runs before the script)."""
    events = canvas_state("events")
    for ev in sorted(events or [], key=lambda e: e.get("id", 0)):
        eid = ev.get("id", 0)
        if eid <= ss.last_event:
            continue
        ss.last_event = eid
        kind, x, y = ev.get("type"), ev.get("x"), ev.get("y")
        pid = ev.get("pid")
        if kind == "add" and x is not None and y is not None:
            if ss.mode == "calibrate":
                role = ss.cal_target if ss.cal_target in cal_roles() else next_cal_target()
                if role is None:
                    flash("All calibration points are placed. Drag one to adjust it, or switch to Digitize.", ":material/my_location:")
                    continue
                snapshot(f"place {CAL_INFO[role][0]}")
                ss.cal_pts[role] = (float(x), float(y))
                ss.cal_target = next_cal_target(role)
            else:
                ds = active_ds()
                snapshot(f"add point to {ds['name']}")
                add_point(ds, x, y)
        elif kind == "move" and pid is not None and x is not None:
            if isinstance(pid, str) and pid.startswith("cal:"):
                role = pid[4:]
                if role in ss.cal_pts:
                    snapshot(f"move {CAL_INFO[role][0]}")
                    ss.cal_pts[role] = (float(x), float(y))
            else:
                ds, i = find_point(pid)
                if ds is not None:
                    snapshot(f"move point in {ds['name']}")
                    ds["points"][i].update(x=float(x), y=float(y))
        elif kind == "delete" and pid is not None:
            if isinstance(pid, str) and pid.startswith("cal:"):
                role = pid[4:]
                if role in ss.cal_pts and ss.cal_pts[role] is not None:
                    snapshot(f"remove {CAL_INFO[role][0]}")
                    ss.cal_pts[role] = None
                    ss.cal_target = role
            else:
                ds, i = find_point(pid)
                if ds is not None:
                    snapshot(f"delete point from {ds['name']}")
                    ds["points"].pop(i)
        ss.editor_ver += 1


# --------------------------------------------------------------------------
# Derived values
# --------------------------------------------------------------------------


def role_values(role: str) -> list[float | None]:
    return [parse_number(ss.get(k)) for k, _ in CAL_VALUE_KEYS[role]]


def build_calibration() -> tuple[Calibration | None, list[str]]:
    """Return (calibration or None, list of problems to show the user)."""
    roles, pts = cal_roles(), ss.cal_pts
    x_log, y_log = ss.x_scale == "Log", ss.y_scale == "Log"
    problems = []
    missing = [CAL_INFO[r][0] for r in roles if pts.get(r) is None]
    if missing:
        problems.append("Click on the image to place " + ", ".join(missing) + ".")
    vals = {r: role_values(r) for r in roles}
    for r in roles:
        for (key, what), v in zip(CAL_VALUE_KEYS[r], vals[r]):
            raw = str(ss.get(key) or "").strip()
            if v is None:
                problems.append(f"Enter the {what} of {CAL_INFO[r][0]}" + (f" (“{raw}” isn't a number)." if raw else "."))
            elif (("x" in what and x_log) or ("y" in what and y_log)) and v <= 0:
                problems.append(f"{CAL_INFO[r][0]}: log axes need values above 0.")
    if problems:
        return None, problems
    if ss.cal_method == "3":
        (ox, oy), xv, yv = vals["O"], vals["X"][0], vals["Y"][0]
        x_axis = ((pts["O"], ox), (pts["X"], xv))
        y_axis = ((pts["O"], oy), (pts["Y"], yv))
        if xv == ox:
            problems.append("The X point needs a different x value from the origin.")
        if yv == oy:
            problems.append("The Y point needs a different y value from the origin.")
    else:
        x_axis = ((pts["X1"], vals["X1"][0]), (pts["X2"], vals["X2"][0]))
        y_axis = ((pts["Y1"], vals["Y1"][0]), (pts["Y2"], vals["Y2"][0]))
        if vals["X1"][0] == vals["X2"][0]:
            problems.append("X₁ and X₂ need different values.")
        if vals["Y1"][0] == vals["Y2"][0]:
            problems.append("Y₁ and Y₂ need different values.")
    for (pa, _), (pb, _), name in ((*x_axis, "x-axis"), (*y_axis, "y-axis")):
        if math.dist(pa, pb) < 5:
            problems.append(f"The two {name} points are too close together. Spread them out.")
    if problems:
        return None, problems
    try:
        return Calibration(x_axis, y_axis, x_log, y_log), []
    except (ValueError, np.linalg.LinAlgError) as exc:
        return None, [str(exc)]


def dataset_values(ds: dict, cal: Calibration | None) -> list[tuple[float, float]]:
    if cal is None:
        return []
    return [cal.to_data(p["x"], p["y"]) for p in ds["points"]]


def sig(v: float, n: int) -> str:
    """Format with n significant figures (scientific only for very big/small)."""
    return f"{v:.{n}g}" if math.isfinite(v) else ""


def export_rows(cal: Calibration, n_sig: int, sort_x: bool) -> tuple[list[list[str]], list[dict]]:
    """CSV rows in the handout layout: names row, axis-label row, x/y pairs."""
    sets = [d for d in ss.datasets if d["points"]]
    cols = []
    for d in sets:
        vals = dataset_values(d, cal)
        if sort_x:
            vals = sorted(vals, key=lambda t: t[0])
        cols.append(vals)
    rows = [[], []]
    for d in sets:
        rows[0] += [d["name"], ""]
        rows[1] += [ss.x_name.strip() or "x", ss.y_name.strip() or "y"]
    for i in range(max((len(c) for c in cols), default=0)):
        row = []
        for c in cols:
            row += [sig(c[i][0], n_sig), sig(c[i][1], n_sig)] if i < len(c) else ["", ""]
        rows.append(row)
    return rows, sets


def to_csv(rows: list[list[str]]) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue()


# --------------------------------------------------------------------------
# Page styling
# --------------------------------------------------------------------------

PAGE_CSS = """
<style>
.block-container { max-width: 1480px; }
.pd-header {
  display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 16px;
  padding: 18px 24px; margin-bottom: 4px; border-radius: 12px;
  background: #FFFFFF; border: 1px solid #E2E8F0; box-shadow: 0 1px 2px rgba(15,23,42,.04);
}
.pd-header .pd-brand { display: flex; align-items: center; gap: 14px; border-left: 3px solid #2563EB; padding-left: 14px; }
.pd-header h1 { margin: 0; padding: 0; font-size: 1.45rem; font-weight: 700; color: #0F172A; letter-spacing: -.01em; }
.pd-header p { margin: 2px 0 0; color: #64748B; font-size: .92rem; }
.pd-steps { display: flex; align-items: center; gap: 0; }
.pd-step { display: inline-flex; align-items: center; gap: 8px; font-size: .88rem; font-weight: 600; color: #94A3B8; }
.pd-step .n { width: 24px; height: 24px; border-radius: 50%; display: inline-flex; align-items: center;
  justify-content: center; border: 1.5px solid #CBD5E1; font-size: .78rem; background: #fff; color: #94A3B8; }
.pd-step.done { color: #334155; }
.pd-step.done .n { background: #2563EB; border-color: #2563EB; color: #fff; }
.pd-step.done .n::after { content: ""; width: 4px; height: 8px; border: solid #fff; border-width: 0 2px 2px 0;
  transform: rotate(45deg); margin-top: -2px; }
.pd-step.now { color: #0F172A; }
.pd-step.now .n { border-color: #2563EB; color: #2563EB; box-shadow: 0 0 0 3px rgba(37,99,235,.12); }
.pd-sep { width: 28px; height: 1.5px; background: #E2E8F0; margin: 0 10px; }
.pd-sep.done { background: #2563EB; }
.pd-card-title { font-weight: 600; font-size: .95rem; color: #0F172A; margin: 0 0 2px; }
.pd-role { display: flex; align-items: center; gap: 8px; font-weight: 600; color: #0F172A; }
.pd-chip { display: inline-flex; align-items: center; justify-content: center; min-width: 26px; height: 22px;
  padding: 0 6px; border-radius: 5px; background: #0891B2; color: #fff; font-size: .78rem; font-weight: 700; }
.pd-state { font-size: .74rem; font-weight: 600; padding: 2px 8px; border-radius: 999px; margin-left: auto;
  border: 1px solid transparent; white-space: nowrap; }
.pd-state.ok { background: #F0FDF4; color: #15803D; border-color: #BBF7D0; }
.pd-state.next { background: #EFF6FF; color: #1D4ED8; border-color: #BFDBFE; }
.pd-state.todo { background: #F8FAFC; color: #64748B; border-color: #E2E8F0; }
.pd-csv { width: 100%; border-collapse: separate; border-spacing: 0; font-size: .86rem;
  font-variant-numeric: tabular-nums; color: #1E293B; }
.pd-csv th, .pd-csv td { padding: 6px 12px; text-align: right; border-bottom: 1px solid #F1F5F9; }
.pd-csv thead tr:first-child th { text-align: left; font-size: .9rem; font-weight: 600; border-bottom: 2px solid; }
.pd-csv thead tr:nth-child(2) th { font-weight: 500; color: #64748B; font-size: .8rem; border-bottom: 1px solid #E2E8F0; }
.pd-csv td.gap, .pd-csv th.gap { border-left: 1px solid #E2E8F0; }
.pd-csv .sw { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; }
.pd-csv-wrap { max-height: 380px; overflow: auto; border-radius: 10px; border: 1px solid #E2E8F0; background: #fff; }
.pd-csv-wrap thead th { position: sticky; background: #F8FAFC; }
.pd-csv-wrap thead tr:first-child th { top: 0; }
.pd-csv-wrap thead tr:nth-child(2) th { top: 33px; }
.pd-feature { border-radius: 10px; padding: 16px 18px; background: #fff; border: 1px solid #E2E8F0; height: 100%; }
.pd-feature b { display: block; margin: 0 0 4px; color: #0F172A; font-weight: 600; }
.pd-feature span { font-size: .87rem; color: #64748B; line-height: 1.5; }
.pd-feature .k { font-size: .72rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
  color: #2563EB; margin-bottom: 6px; display: block; }
</style>
"""

def hero(step: int) -> None:
    names = ["Upload", "Calibrate", "Digitize", "Export"]
    parts = []
    for i, n in enumerate(names):
        cls = "done" if i < step else "now" if i == step else ""
        if i:
            parts.append(f'<span class="pd-sep {"done" if i <= step else ""}"></span>')
        mark = "" if i < step else str(i + 1)
        parts.append(f'<span class="pd-step {cls}"><span class="n">{mark}</span>{n}</span>')
    st.html(
        '<div class="pd-header"><div class="pd-brand"><div>'
        "<h1>Plot Digitizer</h1><p>Extract x-y data from an image of a graph.</p></div></div>"
        f'<div class="pd-steps">{"".join(parts)}</div></div>'
    )


# --------------------------------------------------------------------------
# Image upload callbacks
# --------------------------------------------------------------------------


def set_image(data: bytes, name: str) -> None:
    ss.img_bytes, ss.img_name, ss.frame = data, name, 0
    ss.img_digest = hashlib.sha1(data).hexdigest()[:16]
    ss.frame_pick = 1
    reset_work()
    flash(f"Loaded {name}. Now calibrate the axes.", ":material/image:")


def on_upload(key: str) -> None:
    f = ss.get(key)
    if f is None:
        return
    data = f.getvalue()
    try:
        load_image(data, 0)
    except Exception as exc:  # unreadable/corrupt/unsupported
        ss.upload_error = f"Couldn't open **{f.name}** as an image ({type(exc).__name__}: {exc})."
        return
    ss.upload_error = None
    set_image(data, f.name)


def load_sample(kind: str) -> None:
    set_image(make_sample(kind), f"sample_{kind}.png")
    if kind == "semilog":
        ss.y_scale = "Log"
        ss.x_name, ss.y_name = "Time (min)", "Concentration (mg/L)"
    else:
        ss.y_scale = "Linear"
        ss.x_name, ss.y_name = "Voltage (V)", "Current (mA)"
    ss.x_scale = "Linear"


def remove_image() -> None:
    ss.img_bytes = ss.img_name = ss.img_digest = None
    ss.up_ver = ss.get("up_ver", 0) + 1
    reset_work()


def on_frame_change() -> None:
    ss.frame = int(ss.frame_pick) - 1
    reset_work()
    flash(f"Showing page {ss.frame + 1}. Calibration was reset for the new page.", ":material/description:")


def uploader(where, key: str, label: str) -> None:
    where.file_uploader(
        label,
        type=UPLOAD_TYPES,
        key=key,
        on_change=on_upload,
        args=(key,),
        help="PNG, JPG, GIF, TIFF (also BMP/WebP). Colour or greyscale.",
    )


# --------------------------------------------------------------------------
# Control panels
# --------------------------------------------------------------------------


def set_mode(mode: str) -> None:
    ss.mode = mode
    if mode == "calibrate" and ss.cal_target is None:
        ss.cal_target = next_cal_target()


def on_mode_pick() -> None:
    if ss.mode_pick:
        set_mode(ss.mode_pick)


def on_method_change() -> None:
    ss.cal_target = next_cal_target()


def repick(role: str) -> None:
    ss.cal_target = role
    ss.mode = "calibrate"


def history_buttons(container) -> None:
    c1, c2 = container.columns(2)
    undo_help = f"Undo: {ss.undo[-1]['label']}" if ss.undo else "Nothing to undo"
    redo_help = f"Redo: {ss.redo[-1]['label']}" if ss.redo else "Nothing to redo"
    c1.button("Undo", icon=":material/undo:", on_click=do_undo, disabled=not ss.undo,
              help=undo_help, width="stretch", key="btn_undo")
    c2.button("Redo", icon=":material/redo:", on_click=do_redo, disabled=not ss.redo,
              help=redo_help, width="stretch", key="btn_redo")


def calibrate_panel(cal: Calibration | None, problems: list[str]) -> None:
    st.markdown('<p class="pd-card-title">Name your axes</p>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.text_input("X-axis label", key="x_name", persist_state="session", placeholder="e.g. Time (s)")
    c2.text_input("Y-axis label", key="y_name", persist_state="session", placeholder="e.g. Voltage (V)")
    c1.segmented_control("X scale", ["Linear", "Log"], key="x_scale", required=True,
                         persist_state="session", width="stretch")
    c2.segmented_control("Y scale", ["Linear", "Log"], key="y_scale", required=True,
                         persist_state="session", width="stretch",
                         help="Pick Log on one axis for a semi-log plot, on both for log-log.")

    st.markdown('<p class="pd-card-title">Reference points</p>', unsafe_allow_html=True)
    st.radio(
        "Calibration method",
        ["3", "4"],
        key="cal_method",
        persist_state="session",
        horizontal=True,
        label_visibility="collapsed",
        format_func=lambda m: "3 points · origin + one per axis" if m == "3" else "4 points · two per axis",
        on_change=on_method_change,
        help="Use 4 points when the axes don't meet at a labelled origin, or for log axes.",
    )
    for role in cal_roles():
        short, title, desc = CAL_INFO[role]
        placed = ss.cal_pts.get(role) is not None
        is_next = ss.cal_target == role and ss.mode == "calibrate"
        state = ("next", "Click on plot") if is_next else (("ok", "Placed") if placed else ("todo", "Not placed"))
        with st.container(border=True):
            head, btn = st.columns([2.3, 1], vertical_alignment="center")
            head.html(
                f'<div class="pd-role"><span class="pd-chip">{html.escape(short)}</span>{html.escape(title)}'
                f'<span class="pd-state {state[0]}">{state[1]}</span></div>'
            )
            btn.button("Re-pick" if placed else "Pick", key=f"pick_{role}", on_click=repick, args=(role,),
                       width="stretch", type="primary" if is_next else "secondary",
                       help=f"Then click {desc}.")
            keys = CAL_VALUE_KEYS[role]
            cols = st.columns(len(keys))
            for col, (key, what) in zip(cols, keys):
                col.text_input(f"{short} {what}", key=key, persist_state="session",
                               placeholder="e.g. 10, 1e-3, 10^4")

    if cal is not None:
        bits = [f"rotation {cal.x_tilt:+.1f}°"]
        if cal.skew > 0.3:
            bits.append(f"axes {cal.skew:.1f}° off square")
        st.success("Calibrated · " + " · ".join(bits), icon=":material/check_circle:")
        if cal.skew > 4:
            st.warning("The axes look skewed. Double-check that each point is on the right axis.", icon=":material/warning:")
        st.toggle("Show calibrated grid on the plot", key="show_grid", persist_state="session",
                  help="Gridlines at round values. If they line up with the plot's own grid, calibration is right.")
        st.button("Start digitizing", icon=":material/arrow_forward:", type="primary", width="stretch",
                  on_click=set_mode, args=("digitize",), key="btn_go_digitize")
    else:
        st.info("\n".join(f"- {p}" for p in problems[:4]))


def on_ds_pick() -> None:
    if ss.ds_pick is not None:
        ss.active_ds = ss.ds_pick
        ss.editor_ver += 1


def on_new_dataset() -> None:
    snapshot("new dataset")
    ds = _new_dataset()
    ss.mode = "digitize"
    flash(f"Created {ds['name']}. Click on the plot to add its points.", ":material/add:")


def on_rename(ds_id: int) -> None:
    key = f"dsname_{ds_id}"
    for d in ss.datasets:
        if d["id"] == ds_id:
            new = (ss.get(key) or "").strip()
            if not new:
                ss[key] = d["name"]  # don't allow blank names
                return
            if new != d["name"]:
                snapshot(f"rename {d['name']}")
                d["name"] = new


def on_delete_dataset(ds_id: int) -> None:
    d = next((d for d in ss.datasets if d["id"] == ds_id), None)
    if d is None:
        return
    snapshot(f"delete {d['name']}")
    ss.datasets.remove(d)
    if not ss.datasets:
        _new_dataset()
    if ss.active_ds == ds_id:
        ss.active_ds = ss.datasets[-1]["id"]
    ss.editor_ver += 1
    flash(f"Deleted {d['name']}. Use Undo to bring it back.", ":material/delete:")


def on_clear_points(ds_id: int) -> None:
    d = next((d for d in ss.datasets if d["id"] == ds_id), None)
    if d and d["points"]:
        snapshot(f"clear {d['name']}")
        d["points"].clear()
        ss.editor_ver += 1


def on_undo_last_point(ds_id: int) -> None:
    d = next((d for d in ss.datasets if d["id"] == ds_id), None)
    if d and d["points"]:
        snapshot(f"remove last point of {d['name']}")
        d["points"].pop()
        ss.editor_ver += 1


def on_sort_points(ds_id: int) -> None:
    cal, _ = build_calibration()
    d = next((d for d in ss.datasets if d["id"] == ds_id), None)
    if d and cal and len(d["points"]) > 1:
        snapshot(f"sort {d['name']}")
        d["points"].sort(key=lambda p: cal.to_data(p["x"], p["y"])[0])
        ss.editor_ver += 1


def on_editor_change(key: str, ds_id: int) -> None:
    """Apply edits made in the table back to the clicked points."""
    cal, _ = build_calibration()
    d = next((d for d in ss.datasets if d["id"] == ds_id), None)
    change = ss.get(key) or {}
    if cal is None or d is None:
        return
    edited = change.get("edited_rows", {}) or {}
    deleted = sorted({int(i) for i in change.get("deleted_rows", []) or []}, reverse=True)
    if not edited and not deleted:
        return
    snapshot(f"edit table of {d['name']}")
    bad = 0
    for idx, cols in edited.items():
        i = int(idx)
        if i >= len(d["points"]):
            continue
        p = d["points"][i]
        x, y = cal.to_data(p["x"], p["y"])
        x = cols.get("x", x) if cols.get("x", x) is not None else x
        y = cols.get("y", y) if cols.get("y", y) is not None else y
        try:
            if (cal.x_log and x <= 0) or (cal.y_log and y <= 0):
                raise ValueError
            p["x"], p["y"] = cal.to_pixel(float(x), float(y))
        except (ValueError, TypeError, OverflowError):
            bad += 1
    for i in deleted:
        if i < len(d["points"]):
            d["points"].pop(i)
    if bad:
        flash("Some edits were skipped: log axes need values above 0.", ":material/warning:")
    ss.editor_ver += 1


def digitize_panel(cal: Calibration | None) -> None:
    ds = active_ds()
    ids = [d["id"] for d in ss.datasets]
    by_id = {d["id"]: d for d in ss.datasets}
    ss.ds_pick = ds["id"]
    st.markdown('<p class="pd-card-title">Datasets</p>', unsafe_allow_html=True)
    st.radio(
        "Active dataset",
        ids,
        key="ds_pick",
        on_change=on_ds_pick,
        format_func=lambda i: f"{ds_swatch(by_id[i]['color'])} {md_escape(by_id[i]['name'])} · {len(by_id[i]['points'])} pts",
        label_visibility="collapsed",
        help="New clicks on the plot go to the selected dataset.",
    )
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    c1.text_input("Name of selected dataset", key=f"dsname_{ds['id']}", persist_state="session",
                  on_change=on_rename, args=(ds["id"],))
    c2.button("New dataset", icon=":material/add:", on_click=on_new_dataset, width="stretch",
              type="primary", key="btn_new_ds")
    b1, b2, b3 = st.columns([1.45, 1, 1.1])
    b1.button("Last point", icon=":material/backspace:", on_click=on_undo_last_point, args=(ds["id"],),
              disabled=not ds["points"], width="stretch", key="btn_pop",
              help="Remove the most recent point of this dataset")
    b2.button("Clear", icon=":material/layers_clear:", on_click=on_clear_points, args=(ds["id"],),
              disabled=not ds["points"], width="stretch", key="btn_clear", help="Remove all points of this dataset")
    b3.button("Delete", icon=":material/delete:", on_click=on_delete_dataset, args=(ds["id"],),
              width="stretch", key="btn_del", help="Delete this dataset (you can undo)")

    st.markdown('<p class="pd-card-title">Points in this dataset</p>', unsafe_allow_html=True)
    if cal is None:
        st.warning("Finish calibration to see the x and y values of your points.")
        st.button("Back to calibration", on_click=set_mode, args=("calibrate",), key="btn_back_cal")
        return
    vals = dataset_values(ds, cal)
    df = pd.DataFrame(vals, columns=["x", "y"], dtype=float)
    df.index = pd.RangeIndex(1, len(df) + 1, name="#")
    key = f"editor_{ds['id']}_{ss.editor_ver}"
    st.data_editor(
        df,
        key=key,
        num_rows="delete",
        width="stretch",
        height=min(38 + 35 * max(len(df), 3), 330),
        column_config={
            "x": st.column_config.NumberColumn(ss.x_name.strip() or "x", format="%.6g", required=True),
            "y": st.column_config.NumberColumn(ss.y_name.strip() or "y", format="%.6g", required=True),
        },
        on_change=on_editor_change,
        args=(key, ds["id"]),
        placeholder="—",
    )
    t1, t2 = st.columns([1, 1])
    t1.caption("Edit a value to move its marker; select rows and press Delete to remove them.")
    t2.button("Sort by x", icon=":material/sort:", on_click=on_sort_points, args=(ds["id"],),
              disabled=len(ds["points"]) < 2, width="stretch", key="btn_sort")


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def csv_preview_html(rows: list[list[str]], sets: list[dict], limit: int = 200) -> str:
    head1 = "".join(
        f'<th colspan="2" class="gap" style="border-bottom-color:{ds_color(d["color"])}">'
        f'<span class="sw" style="background:{ds_color(d["color"])}"></span>{html.escape(d["name"])}</th>'
        for d in sets
    )
    head2 = "".join(
        f'<th class="{"gap" if i % 2 == 0 else ""}">{html.escape(v)}</th>' for i, v in enumerate(rows[1])
    )
    body = "".join(
        "<tr>" + "".join(f'<td class="{"gap" if i % 2 == 0 else ""}">{html.escape(v)}</td>' for i, v in enumerate(r)) + "</tr>"
        for r in rows[2 : 2 + limit]
    )
    more = len(rows) - 2 - limit
    tail = f'<tr><td colspan="{len(rows[1])}" style="text-align:center;opacity:.6">… {more} more rows</td></tr>' if more > 0 else ""
    return (f'<div class="pd-csv-wrap"><table class="pd-csv"><thead><tr>{head1}</tr><tr>{head2}</tr></thead>'
            f"<tbody>{body}{tail}</tbody></table></div>")


def results_chart(cal: Calibration, sets: list[dict]):
    recs, names, colors = [], [], []
    for d in sets:
        label = d["name"]
        while label in names:
            label += " "
        names.append(label)
        colors.append(ds_color(d["color"]))
        for j, (x, y) in enumerate(dataset_values(d, cal)):
            recs.append({"x": x, "y": y, "Dataset": label, "order": j})
    df = pd.DataFrame(recs)
    xs = alt.Scale(type="log") if cal.x_log else alt.Scale(zero=False)
    ys = alt.Scale(type="log") if cal.y_log else alt.Scale(zero=False)
    xn, yn = ss.x_name.strip() or "x", ss.y_name.strip() or "y"
    color = alt.Color("Dataset:N", scale=alt.Scale(domain=names, range=colors),
                      legend=alt.Legend(orient="bottom", title=None))
    base = alt.Chart(df).encode(
        x=alt.X("x:Q", scale=xs, title=xn), y=alt.Y("y:Q", scale=ys, title=yn), color=color,
        tooltip=[alt.Tooltip("Dataset:N"), alt.Tooltip("x:Q", title=xn, format=".5g"),
                 alt.Tooltip("y:Q", title=yn, format=".5g")],
    )
    return (base.mark_line(opacity=0.45, strokeWidth=2).encode(order="order:Q")
            + base.mark_point(filled=True, size=60, opacity=1)).properties(height=330)


def export_section(cal: Calibration | None) -> None:
    st.subheader("Export", anchor="export")
    if cal is None:
        st.info("Calibrate the axes first. Your CSV will appear here.")
        return
    if not any(d["points"] for d in ss.datasets):
        st.info("Click some data points on the plot. A live preview of the CSV will appear here.")
        return
    o1, o2, o3, o4 = st.columns([2.2, 1.3, 1.3, 1.6], vertical_alignment="bottom")
    o1.text_input("File name", key="csv_name", persist_state="session")
    o2.number_input("Significant figures", 2, 12, key="sig_figs", persist_state="session")
    o3.toggle("Sort by x", key="sort_x", persist_state="session",
              help="Sort each dataset by x in the file. Otherwise points stay in click order.")
    rows, sets = export_rows(cal, int(ss.sig_figs), bool(ss.sort_x))
    name = (ss.csv_name or "digitized_data").strip().removesuffix(".csv") or "digitized_data"
    csv_text = to_csv(rows)
    o4.download_button("Download CSV", lambda: csv_text, file_name=f"{name}.csv", mime="text/csv",
                       icon=":material/download:", type="primary", width="stretch", key="dl_main", on_click="ignore")
    empty = [d["name"] for d in ss.datasets if not d["points"]]
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.caption("CSV preview · row 1 = dataset names, row 2 = axis labels, then x-y values")
        st.html(csv_preview_html(rows, sets))
        if empty:
            st.caption("Not exported (no points): " + ", ".join(empty))
    with right:
        st.caption("Re-plotted from your digitized values. It should look like the original.")
        st.altair_chart(results_chart(cal, sets), width="stretch")


# --------------------------------------------------------------------------
# Canvas payload
# --------------------------------------------------------------------------


def canvas_state(name: str):
    state = ss.get(CANVAS_KEY)
    try:
        return state.get(name) if state is not None else None
    except AttributeError:
        return None


def inline_uri(img: dict, view_key: str) -> str:
    """Data-URI copy of the image, used only if the browser can't load the media URL."""
    cached = ss.get("inline_cache")
    if not cached or cached[0] != view_key:
        b64 = base64.b64encode(img["bytes"]).decode("ascii")
        ss.inline_cache = (view_key, f"data:{img['mime']};base64,{b64}")
    return ss.inline_cache[1]


def canvas_payload(cal: Calibration | None, img: dict | None, url: str | None) -> dict:
    if img is None:
        return {"url": None, "ack": ss.last_event}
    ds = active_ds()
    view_key = f"{ss.img_digest}-{ss.frame}"
    pts = [
        {"id": p["id"], "x": round(p["x"], 3), "y": round(p["y"], 3), "c": ds_color(d["color"]),
         "active": d["id"] == ds["id"]}
        for d in ss.datasets for p in d["points"]
    ]
    roles, cp = cal_roles(), ss.cal_pts
    cal_m = [{"id": f"cal:{r}", "x": cp[r][0], "y": cp[r][1], "label": CAL_INFO[r][0]} for r in roles if cp.get(r)]
    pairs = [("O", "X"), ("O", "Y")] if ss.cal_method == "3" else [("X1", "X2"), ("Y1", "Y2")]
    axes = [{"x1": cp[a][0], "y1": cp[a][1], "x2": cp[b][0], "y2": cp[b][1]} for a, b in pairs if cp.get(a) and cp.get(b)]
    if ss.mode == "calibrate":
        t = ss.cal_target if ss.cal_target in roles else None
        if t:
            badge = {"text": f"Calibrate · click {CAL_INFO[t][0]}: {CAL_INFO[t][2]}", "color": CAL_COLOR}
            nxt = {"kind": "cal", "id": f"cal:{t}", "label": CAL_INFO[t][0]}
        else:
            badge = {"text": "Calibrate · all points placed. Drag a marker to fine-tune it.", "color": CAL_COLOR}
            nxt = None
    else:
        badge = {"text": f"Digitize · clicks go to {ds['name']}", "color": ds_color(ds["color"])}
        nxt = {"kind": "pt", "c": ds_color(ds["color"])}
    legend = [
        {"name": d["name"], "c": ds_color(d["color"]), "n": len(d["points"]), "active": d["id"] == ds["id"]}
        for d in ss.datasets
    ] if (ss.mode == "digitize" or pts) else []
    return {
        "url": url, "w": img["w"], "h": img["h"], "view_key": view_key,
        "mode": ss.mode, "badge": badge, "next": nxt, "points": pts, "cal": cal_m, "axes": axes,
        "grid": grid_lines(cal, img["w"], img["h"]) if (cal and ss.show_grid and ss.mode == "calibrate") else [],
        "transform": cal.js() if cal else None, "legend": legend, "ack": ss.last_event,
        "xname": ss.x_name.strip() or "x", "yname": ss.y_name.strip() or "y", "max_h": 0.74,
        "inline": inline_uri(img, view_key) if canvas_state("inline_for") == view_key else None,
    }


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------


def welcome() -> None:
    st.markdown("##### Start with an image of a graph")
    uploader(st, f"uploader_main_{ss.get('up_ver', 0)}", "Upload a plot image")
    if ss.get("upload_error"):
        st.error(ss.upload_error)
    st.caption("No image handy? Try a built-in sample:")
    s1, s2, _ = st.columns([1, 1, 2])
    s1.button("Linear sample", icon=":material/show_chart:", on_click=load_sample, args=("linear",),
              width="stretch", key="sample_lin_main")
    s2.button("Semi-log rotated scan", icon=":material/rotate_right:", on_click=load_sample,
              args=("semilog",), width="stretch", key="sample_log_main")
    st.write("")
    feats = [
        ("Formats", "Any image", "PNG, JPG, GIF and TIFF, colour or greyscale, including multi-page TIFFs."),
        ("Axes", "Linear or log", "Linear, semi-log and log-log axes. Tilted scans are corrected by the calibration."),
        ("Datasets", "Multiple series", "Each series gets its own name and colour. Move, delete or edit any point."),
        ("Precision", "Zoom and loupe", "Scroll to zoom, drag to pan, and use the magnifier for exact clicks."),
    ]
    for col, (k, t, s) in zip(st.columns(4), feats):
        col.html(f'<div class="pd-feature"><span class="k">{k}</span><b>{t}</b><span>{s}</span></div>')


def sidebar(img: dict | None) -> None:
    with st.sidebar:
        st.markdown("#### Image")
        if img is not None:
            kind = "Greyscale" if img["grey"] else "Colour"
            st.markdown(f"**{html.escape(ss.img_name or 'image')}**")
            st.caption(f"{img['format']} · {img['orig_w']}×{img['orig_h']} px · {kind}"
                       + (f" · shown at {img['w']}×{img['h']}" if img["scale"] < 1 else ""))
            if img["n_frames"] > 1:
                st.number_input(f"Page / frame (1–{img['n_frames']})", 1, img["n_frames"], key="frame_pick",
                                on_change=on_frame_change)
            uploader(st, f"uploader_side_{ss.get('up_ver', 0)}", "Replace image")
            if ss.get("upload_error"):
                st.error(ss.upload_error)
            st.button("Remove image", icon=":material/close:", on_click=remove_image, width="stretch",
                      key="btn_remove")
        else:
            st.caption("Upload an image in the main panel, or load a sample.")
        st.divider()
        st.markdown("#### How it works")
        st.markdown(
            "1. **Upload** a picture of a graph.\n"
            "2. **Calibrate**: click the reference points on the axes and type their values. "
            "Choose Log for logarithmic axes.\n"
            "3. **Digitize**: click each data point. Use **New dataset** for each line or curve.\n"
            "4. **Export** the CSV at the bottom of the page."
        )
        with st.expander("Tips for accurate results"):
            st.markdown(
                "- Pick reference ticks **far apart**: the further apart, the smaller the error.\n"
                "- Zoom in (scroll, or the **+** button) and watch the **loupe** before clicking.\n"
                "- Turn on **Show calibrated grid**. If it lines up with the plot's grid, calibration is right.\n"
                "- Scans that are a bit crooked are fine: the axis directions come from your clicks.\n"
                "- Drag a marker to nudge it, or right-click it to delete it.\n"
                "- Typed values accept `1e-3`, `10^4` or `2.5×10^3`."
            )
        with st.expander("Keyboard shortcuts"):
            st.markdown(
                "| Key | Action |\n|---|---|\n"
                "| `+` / `−` | Zoom in / out (plot focused) |\n| `0` | Fit image |\n"
                "| `M` | Toggle magnifier |\n| Arrows | Pan |\n"
                "| Right-click marker | Delete point |"
            )
        st.divider()
        st.caption("NE111 Plot Digitizer · built with Streamlit")


def main() -> None:
    init_state()
    st.html(PAGE_CSS)
    for msg, icon in ss.flash:
        st.toast(msg, icon=icon)
    ss.flash = []

    img = None
    if ss.img_bytes is not None:
        try:
            img = load_image(ss.img_bytes, ss.frame)
        except Exception as exc:
            st.error(f"Couldn't display this image: {exc}")
            remove_image()
    cal, problems = build_calibration() if img is not None else (None, [])

    has_pts = any(d["points"] for d in ss.datasets)
    step = 0 if img is None else 1 if cal is None else 2 if not has_pts else 3
    hero(step)
    sidebar(img)

    if img is None:
        welcome()
        return

    url = image_url(img, f"{ss.img_digest}-{ss.frame}")
    left, right = st.columns([1.7, 1], gap="medium")
    with left:
        plot_canvas(
            key=CANVAS_KEY,
            data=canvas_payload(cal, img, url),
            default={"events": [], "inline_for": None},
            on_events_change=on_canvas_events,
            on_inline_for_change=lambda: None,
        )
    with right:
        with st.container(border=True):
            ss.mode_pick = ss.mode
            st.segmented_control(
                "Mode",
                ["calibrate", "digitize"],
                key="mode_pick",
                required=True,
                on_change=on_mode_pick,
                label_visibility="collapsed",
                width="stretch",
                format_func=lambda m: "Calibrate axes" if m == "calibrate" else "Digitize data",
            )
            history_buttons(st)
            if ss.mode == "calibrate":
                calibrate_panel(cal, problems)
            else:
                if cal is None:
                    st.warning("Axes aren't calibrated yet, so points have no values.")
                digitize_panel(cal)
            if cal is not None and has_pts:
                rows, _ = export_rows(cal, int(ss.sig_figs), bool(ss.sort_x))
                name = (ss.csv_name or "digitized_data").strip().removesuffix(".csv") or "digitized_data"
                csv_text = to_csv(rows)
                st.download_button("Download CSV", lambda: csv_text, file_name=f"{name}.csv", mime="text/csv",
                                   icon=":material/download:", width="stretch", key="dl_side", on_click="ignore",
                                   help="Full preview and options in the Export section below.")
    st.divider()
    export_section(cal)


main()
