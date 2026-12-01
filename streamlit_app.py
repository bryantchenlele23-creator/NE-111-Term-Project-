"""NE111 Plot Digitizer - a Streamlit app for extracting x-y data from an image of a graph.

How it works
------------
1. Upload a graph image (PNG, JPG, GIF or TIFF; colour or greyscale), or load the sample.
2. Calibrate: click two points with known values on the x-axis (X1, X2) and two on the
   y-axis (Y1, Y2), then type their values. Each axis can be linear or logarithmic
   (so linear, semi-log and log-log plots all work). Because the calibration follows
   the real direction of each axis in the picture, slightly rotated scans are corrected.
3. Digitize: click on the data points. Each dataset has its own name and colour.
4. Export: download a CSV (row 1 = dataset names, row 2 = axis labels, then x, y values).

Bonus: zoom and pan, and a live data table. Editing the table moves the markers on the image.

Clicked points are stored as image pixel positions, so if the calibration changes later,
every value is recalculated automatically.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import math
import re
from dataclasses import dataclass

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates

# ----------------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------------
COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
          "#0fa3b1", "#f032e6", "#9a6324", "#000075", "#808000"]
CAL_KEYS = ["X1", "X2", "Y1", "Y2"]
CAL_NAMES = {"X1": "X₁", "X2": "X₂", "Y1": "Y₁", "Y2": "Y₂"}
CAL_HINT = {
    "X1": "a point on the x-axis whose value you know (e.g. a labelled tick near the left)",
    "X2": "a second known point on the x-axis, far from X₁ (e.g. a tick near the right)",
    "Y1": "a point on the y-axis whose value you know (e.g. a labelled tick near the bottom)",
    "Y2": "a second known point on the y-axis, far from Y₁ (e.g. a tick near the top)",
}
CAL_COLOR = {"X1": "#0057ff", "X2": "#0057ff", "Y1": "#ff7a00", "Y2": "#ff7a00"}
MODES = ["Calibrate axes", "Digitize points", "Remove a point"]
VIEW_WIDTH = 1000          # width (px) of the picture sent to the browser
MAX_HISTORY = 200


# ----------------------------------------------------------------------------------------
# Pure helper functions (no Streamlit inside, so they can be unit-tested)
# ----------------------------------------------------------------------------------------
def load_image(data: bytes) -> Image.Image:
    """Open any supported image (first frame of a GIF/multi-page TIFF) as an RGB image."""
    im = Image.open(io.BytesIO(data))
    im.seek(0)
    try:
        im = ImageOps.exif_transpose(im)
    except Exception:
        pass
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):       # 16/32-bit greyscale scans
        a = np.asarray(im, dtype=np.float64)
        lo, hi = float(a.min()), float(a.max())
        a = (a - lo) / ((hi - lo) or 1.0) * 255.0
        im = Image.fromarray(a.astype(np.uint8))
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        background = Image.new("RGBA", im.size, "white")
        background.alpha_composite(im)
        im = background
    return im.convert("RGB")


_POWER = re.compile(r"^(?:([+-]?\d*\.?\d+)[x*])?10\^([+-]?\d*\.?\d+)$")


def parse_value(text: str) -> float | None:
    """Read a number typed by the user. Accepts 5, -2.5, 1e-3, 10^4, 2x10^5, 2×10^5."""
    if text is None:
        return None
    s = str(text).strip().replace("×", "x").replace("X", "x").replace(" ", "")
    if not s:
        return None
    m = _POWER.match(s)
    try:
        if m:
            mantissa = float(m.group(1)) if m.group(1) else 1.0
            return mantissa * 10 ** float(m.group(2))
        value = float(s)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


@dataclass
class Calibration:
    pts: dict          # "X1" -> (px, py) image pixel position
    vals: dict         # "X1" -> float or None
    xlog: bool = False
    ylog: bool = False

    def problems(self) -> list[str]:
        """Everything still stopping the calibration from working (empty list = ready)."""
        msgs = []
        missing = [CAL_NAMES[k] for k in CAL_KEYS if k not in self.pts]
        if missing:
            msgs.append("Click " + ", ".join(missing) + " on the image.")
        no_val = [CAL_NAMES[k] for k in CAL_KEYS if self.vals.get(k) is None]
        if no_val:
            msgs.append("Type a value for " + ", ".join(no_val) + ".")
        if msgs:
            return msgs
        v = self.vals
        if v["X1"] == v["X2"]:
            msgs.append("X₁ and X₂ must have different values.")
        if v["Y1"] == v["Y2"]:
            msgs.append("Y₁ and Y₂ must have different values.")
        if self.xlog and (v["X1"] <= 0 or v["X2"] <= 0):
            msgs.append("A logarithmic x-axis needs X₁ and X₂ greater than 0.")
        if self.ylog and (v["Y1"] <= 0 or v["Y2"] <= 0):
            msgs.append("A logarithmic y-axis needs Y₁ and Y₂ greater than 0.")
        dx, dy = self._dirs()
        if np.hypot(*dx) < 1:
            msgs.append("X₁ and X₂ are on the same spot. Pick points further apart.")
        if np.hypot(*dy) < 1:
            msgs.append("Y₁ and Y₂ are on the same spot. Pick points further apart.")
        if not msgs and abs(np.linalg.det(np.column_stack([dx, dy]))) < 1e-6 * (
                np.hypot(*dx) * np.hypot(*dy)):
            msgs.append("The x-axis and y-axis picks point the same way. Check X₁, X₂, Y₁ and Y₂.")
        return msgs

    @property
    def ready(self) -> bool:
        return not self.problems()

    def _dirs(self):
        p = {k: np.asarray(self.pts[k], dtype=float) for k in CAL_KEYS}
        return p["X2"] - p["X1"], p["Y2"] - p["Y1"]

    def _t(self, value: float, log: bool) -> float:
        return math.log10(value) if log else value

    def to_data(self, px: float, py: float) -> tuple[float, float]:
        """Image pixel -> (x value, y value)."""
        p = {k: np.asarray(self.pts[k], dtype=float) for k in CAL_KEYS}
        dx, dy = p["X2"] - p["X1"], p["Y2"] - p["Y1"]
        m = np.column_stack([dx, dy])
        point = np.array([px, py], dtype=float)
        s = np.linalg.solve(m, point - p["X1"])[0]     # fraction of the way from X1 to X2
        v = np.linalg.solve(m, point - p["Y1"])[1]     # fraction of the way from Y1 to Y2
        tx1, tx2 = self._t(self.vals["X1"], self.xlog), self._t(self.vals["X2"], self.xlog)
        ty1, ty2 = self._t(self.vals["Y1"], self.ylog), self._t(self.vals["Y2"], self.ylog)
        tx, ty = tx1 + s * (tx2 - tx1), ty1 + v * (ty2 - ty1)
        return (10 ** tx if self.xlog else tx), (10 ** ty if self.ylog else ty)

    def to_pixel(self, x: float, y: float) -> tuple[float, float]:
        """(x value, y value) -> image pixel. Used when the user edits the table."""
        p = {k: np.asarray(self.pts[k], dtype=float) for k in CAL_KEYS}
        dx, dy = p["X2"] - p["X1"], p["Y2"] - p["Y1"]
        m = np.column_stack([dx, dy])
        tx1, tx2 = self._t(self.vals["X1"], self.xlog), self._t(self.vals["X2"], self.xlog)
        ty1, ty2 = self._t(self.vals["Y1"], self.ylog), self._t(self.vals["Y2"], self.ylog)
        s = (self._t(x, self.xlog) - tx1) / (tx2 - tx1)
        v = (self._t(y, self.ylog) - ty1) / (ty2 - ty1)
        # P = X1 + s*dx + t*dy = Y1 + u*dx + v*dy  ->  (s-u)*dx + (t-v)*dy = Y1 - X1
        _, b = np.linalg.solve(m, p["Y1"] - p["X1"])
        point = p["X1"] + s * dx + (b + v) * dy
        return float(point[0]), float(point[1])


def fmt(value: float) -> str:
    """Number formatting used in the CSV (6 significant figures, no trailing zeros)."""
    return f"{value:.6g}"


def build_csv_rows(datasets: list[dict], xlabel: str, ylabel: str, cal: Calibration) -> list[list[str]]:
    """Rows in the handout's format: names, then axis labels, then x/y pairs side by side."""
    rows = [[], []]
    values = []
    for ds in datasets:
        rows[0] += [ds["name"], ""]
        rows[1] += [xlabel, ylabel]
        values.append([cal.to_data(*pt) for pt in ds["pts"]])
    longest = max((len(v) for v in values), default=0)
    for i in range(longest):
        row = []
        for v in values:
            row += [fmt(v[i][0]), fmt(v[i][1])] if i < len(v) else ["", ""]
        rows.append(row)
    return rows


def rows_to_csv(rows: list[list[str]]) -> str:
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(rows)
    return buffer.getvalue()


def zoom_view(width: int, height: int, zoom: float, cx: float, cy: float) -> tuple[float, float, float, float]:
    """Part of the image to show: (left, top, view width, view height) in image pixels.
    cx, cy are the view centre as fractions (0-1) of the image size."""
    vw, vh = width / zoom, height / zoom
    x0 = min(max(cx * width - vw / 2, 0.0), width - vw)
    y0 = min(max(cy * height - vh / 2, 0.0), height - vh)
    return x0, y0, vw, vh


def get_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                       # older Pillow
        return ImageFont.load_default()


def render_view(img: Image.Image, view, cal_pts: dict, datasets: list[dict], active_id: int) -> Image.Image:
    """Crop/zoom the image and draw calibration marks and data points on top."""
    x0, y0, vw, vh = view
    out_h = max(1, round(VIEW_WIDTH * vh / vw))
    scale = VIEW_WIDTH / vw
    canvas = img.resize((VIEW_WIDTH, out_h), Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BICUBIC,
                        box=(x0, y0, x0 + vw, y0 + vh)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = get_font(18)

    def to_view(pt):
        return (pt[0] - x0) * scale, (pt[1] - y0) * scale

    for k, pt in cal_pts.items():                 # calibration crosses
        u, v = to_view(pt)
        c = CAL_COLOR[k]
        draw.line([(u - 14, v), (u + 14, v)], fill=c, width=3)
        draw.line([(u, v - 14), (u, v + 14)], fill=c, width=3)
        draw.text((u + 8, v - 26), k, fill=c, font=font, stroke_width=3, stroke_fill="white")

    for ds in datasets:                            # data points (active dataset drawn last, larger)
        if ds["id"] == active_id:
            continue
        for pt in ds["pts"]:
            u, v = to_view(pt)
            draw.ellipse([u - 5, v - 5, u + 5, v + 5], fill=ds["color"], outline="white", width=1)
    for ds in datasets:
        if ds["id"] != active_id:
            continue
        for pt in ds["pts"]:
            u, v = to_view(pt)
            draw.ellipse([u - 7, v - 7, u + 7, v + 7], fill=ds["color"], outline="black", width=2)
    return canvas


def make_sample() -> Image.Image:
    """A built-in test graph (linear axes, 2 curves) rotated by 2 degrees, like a crooked scan."""
    im = Image.new("RGB", (900, 600), "white")
    d = ImageDraw.Draw(im)
    font = get_font(16)

    def px(x, y):
        return 100 + x * 75, 520 - y * 4.6

    d.line([px(0, 0), px(10, 0)], fill="black", width=2)
    d.line([px(0, 0), px(0, 100)], fill="black", width=2)
    for x in range(0, 11, 2):
        u, v = px(x, 0)
        d.line([(u, v), (u, v + 8)], fill="black", width=2)
        d.text((u - 5, v + 12), str(x), fill="black", font=font)
    for y in range(0, 101, 20):
        u, v = px(0, y)
        d.line([(u - 8, v), (u, v)], fill="black", width=2)
        d.text((u - 42, v - 9), str(y), fill="black", font=font)
    d.text((440, 560), "Time (s)", fill="black", font=font)
    d.text((20, 30), "Signal", fill="black", font=font)
    curves = [([(x, x * x) for x in range(0, 11)], "#d62728"),
              ([(x, 50 + 4 * x) for x in range(0, 11)], "#1f77b4")]
    for pts, color in curves:
        d.line([px(*p) for p in pts], fill=color, width=2)
        for p in pts:
            u, v = px(*p)
            d.ellipse([u - 4, v - 4, u + 4, v + 4], fill=color)
    return im.rotate(2, resample=Image.Resampling.BICUBIC, fillcolor="white")


# ----------------------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------------------
ss = st.session_state


def new_dataset(n: int) -> dict:
    used = {d["color"] for d in ss.get("datasets", [])}
    color = next((c for c in COLORS if c not in used), COLORS[n % len(COLORS)])
    ss.next_id = ss.get("next_id", 0) + 1
    return {"id": ss.next_id, "name": f"Dataset {n}", "color": color, "pts": []}


def reset_for_image(key: str):
    for k in list(ss.keys()):
        if k not in ("xlabel", "ylabel", "xscale", "yscale"):
            del ss[k]
    ss.img_key = key
    ss.cal_pts = {}
    ss.datasets = []
    ss.datasets = [new_dataset(1)]
    ss.active_id = ss.datasets[0]["id"]
    ss.history = []
    ss.last_click = None
    ss.rev = 0                       # bumped whenever widgets must reload from the data
    ss.pending = {"mode": MODES[0], "cal_target": "X1"}


def snapshot():
    """Save the current state so it can be restored with Undo."""
    ss.history.append(copy.deepcopy({"cal_pts": ss.cal_pts, "datasets": ss.datasets, "active_id": ss.active_id}))
    del ss.history[:-MAX_HISTORY]


def undo():
    if ss.history:
        last = ss.history.pop()
        ss.cal_pts, ss.datasets, ss.active_id = last["cal_pts"], last["datasets"], last["active_id"]
        ss.rev += 1


def active_dataset() -> dict:
    return next(d for d in ss.datasets if d["id"] == ss.active_id)


def apply_pending():
    """Widget values can only be changed before the widget is drawn, so changes wait here."""
    for k, v in ss.get("pending", {}).items():
        ss[k] = v
    ss.pending = {}


# ----------------------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------------------
st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")
st.title("📈 Plot Digitizer")
st.caption("Get x-y data out of a picture of a graph: upload it, calibrate the axes, click the points, download a CSV.")

top_l, top_r = st.columns([3, 1])
with top_l:
    upload = st.file_uploader("Upload a graph image", type=["png", "jpg", "jpeg", "gif", "tif", "tiff"],
                              help="PNG, JPG, GIF or TIFF, in colour or greyscale.")
with top_r:
    st.write("")
    if st.button("Use the sample graph", use_container_width=True,
                 help="A built-in test graph, rotated 2° like a crooked scan."):
        ss.use_sample = True
    if upload is not None:
        ss.use_sample = False

if upload is not None:
    raw = upload.getvalue()
    key = hashlib.md5(raw).hexdigest()
    if ss.get("img_key") != key:
        try:
            img = load_image(raw)
        except Exception as err:
            st.error(f"Sorry, that file couldn't be opened as an image ({err}).")
            st.stop()
        reset_for_image(key)
        ss.image = img
elif ss.get("use_sample"):
    if ss.get("img_key") != "sample":
        reset_for_image("sample")
        ss.use_sample = True
        ss.image = make_sample()
else:
    st.info("**Start by uploading an image of a graph**, or click **Use the sample graph** to try it out.\n\n"
            "1. **Calibrate** - click two known points on each axis and type their values.\n"
            "2. **Digitize** - click on the data points. Add a new dataset for each line.\n"
            "3. **Export** - check the table and the re-plot, then download the CSV.")
    st.stop()

img: Image.Image = ss.image
W, H = img.size
apply_pending()

left, right = st.columns([3, 2], gap="large")

# ---------------- Right column: controls ----------------
with right:
    st.subheader("1 · Axes")
    c1, c2 = st.columns(2)
    xlabel = c1.text_input("x-axis label", value="x", key="xlabel")
    ylabel = c2.text_input("y-axis label", value="y", key="ylabel")
    xscale = c1.radio("x-axis scale", ["Linear", "Logarithmic"], horizontal=True, key="xscale")
    yscale = c2.radio("y-axis scale", ["Linear", "Logarithmic"], horizontal=True, key="yscale")
    st.caption("Type the known value at each calibration point. Formats like 2.5, 1e-3, 10^4 and 2x10^5 all work.")
    vals = {}
    for col, keys in ((c1, ("X1", "X2")), (c2, ("Y1", "Y2"))):
        for k in keys:
            placed = "✅" if k in ss.cal_pts else "⬜ not clicked yet"
            text = col.text_input(f"{CAL_NAMES[k]} value  {placed}", key=f"val_{k}")
            vals[k] = parse_value(text)
            if text.strip() and vals[k] is None:
                col.error(f"'{text}' isn't a number.")
    cal = Calibration(ss.cal_pts, vals, xscale == "Logarithmic", yscale == "Logarithmic")
    problems = cal.problems()
    if problems:
        st.warning("Calibration not finished: " + " ".join(problems))
    else:
        st.success("Calibration ready ✓")

    st.subheader("2 · Click mode")
    mode = st.radio("What should a click on the image do?", MODES, key="mode", horizontal=True)
    if mode == "Calibrate axes":
        target = st.radio("Place this calibration point:", CAL_KEYS, key="cal_target", horizontal=True,
                          format_func=lambda k: CAL_NAMES[k])

    st.subheader("3 · Datasets")
    ids = [d["id"] for d in ss.datasets]
    ss.active_sel = ss.active_id            # keep the dropdown in step after undo/new/delete

    def _pick_dataset():
        ss.active_id = ss.active_sel

    def _label(i):
        d = next(d for d in ss.datasets if d["id"] == i)
        return f"{d['name']}  ({len(d['pts'])} pts)"

    st.selectbox("Dataset you're clicking", ids, key="active_sel", format_func=_label, on_change=_pick_dataset)
    ds = active_dataset()
    n1, n2 = st.columns([3, 1])
    new_name = n1.text_input("Dataset name", value=ds["name"], key=f"name_{ds['id']}_{ss.rev}")
    new_color = n2.color_picker("Colour", value=ds["color"], key=f"color_{ds['id']}_{ss.rev}")
    if new_name.strip() and new_name != ds["name"]:
        ds["name"] = new_name.strip()
        st.rerun()
    if new_color != ds["color"]:
        ds["color"] = new_color
        st.rerun()
    b1, b2, b3 = st.columns(3)
    if b1.button("＋ New dataset", use_container_width=True):
        snapshot()
        nd = new_dataset(len(ss.datasets) + 1)
        ss.datasets.append(nd)
        ss.active_id = nd["id"]
        ss.rev += 1
        ss.pending["mode"] = MODES[1] if cal.ready else MODES[0]
        st.rerun()
    if b2.button("🗑 Delete dataset", use_container_width=True,
                 help="Deletes the selected dataset and its points. Undo brings it back."):
        snapshot()
        ss.datasets = [d for d in ss.datasets if d["id"] != ds["id"]]
        if not ss.datasets:
            ss.datasets = [new_dataset(1)]
        ss.active_id = ss.datasets[-1]["id"]
        ss.rev += 1
        st.rerun()
    if b3.button("↶ Undo", use_container_width=True, disabled=not ss.history,
                 help="Undo the last click, removal, table edit, new dataset or deletion."):
        undo()
        st.rerun()

    st.subheader("Zoom")
    z1, z2, z3 = st.columns([1.2, 1, 1])
    zoom = z1.select_slider("Zoom", [1, 1.5, 2, 3, 4, 6, 8], key="zoom", format_func=lambda z: f"{z}×")
    cx = z2.slider("Pan ← →", 0.0, 1.0, 0.5, 0.01, key="cx", disabled=zoom == 1)
    cy = z3.slider("Pan ↑ ↓", 0.0, 1.0, 0.5, 0.01, key="cy", disabled=zoom == 1)

# ---------------- Left column: the image ----------------
view = zoom_view(W, H, zoom, cx, cy)
with left:
    if mode == "Calibrate axes":
        st.info(f"**Click {CAL_NAMES[target]}:** {CAL_HINT[target]}. "
                "X₁ and X₂ must be at the same height (on the x-axis); Y₁ and Y₂ on the y-axis.")
    elif mode == "Digitize points":
        if cal.ready:
            st.info(f"**Click on the data points** for **{ds['name']}**. "
                    "Zoom in for more accuracy. Use **＋ New dataset** for the next line.")
        else:
            st.warning("Finish the calibration first (see the panel on the right).")
    else:
        st.info(f"**Click on a point of {ds['name']}** to remove it.")

    picture = render_view(img, view, ss.cal_pts, ss.datasets, ss.active_id)
    click = streamlit_image_coordinates(picture, key="canvas", width="stretch", cursor="crosshair")
    st.caption(f"Image size {W} × {H} px · showing {zoom}× zoom. Coloured dots = your points; "
               "blue/orange crosses = calibration points.")

if click and click.get("unix_time") != ss.last_click:
    ss.last_click = click.get("unix_time")
    x0, y0, vw, vh = view
    px = x0 + (click["x"] + 0.5) * vw / click["width"]
    py = y0 + (click["y"] + 0.5) * vh / click["height"]
    if mode == "Calibrate axes":
        snapshot()
        ss.cal_pts[target] = (px, py)
        remaining = [k for k in CAL_KEYS if k not in ss.cal_pts]
        if remaining:
            ss.pending["cal_target"] = remaining[0]
        else:
            after = Calibration(ss.cal_pts, vals, cal.xlog, cal.ylog)
            if after.ready:
                ss.pending["mode"] = MODES[1]
            else:
                ss.pending["cal_target"] = CAL_KEYS[(CAL_KEYS.index(target) + 1) % 4]
        ss.rev += 1
        st.rerun()
    elif mode == "Digitize points" and cal.ready:
        snapshot()
        ds["pts"].append((px, py))
        ss.rev += 1
        st.rerun()
    elif mode == "Remove a point" and ds["pts"]:
        scale = VIEW_WIDTH / vw
        dist = [math.hypot((p[0] - px) * scale, (p[1] - py) * scale) for p in ds["pts"]]
        i = int(np.argmin(dist))
        if dist[i] <= 20:
            snapshot()
            ds["pts"].pop(i)
            ss.rev += 1
            st.rerun()
        else:
            st.toast("No point of the selected dataset near that click.")

# ---------------- Bottom: live table, export, re-plot ----------------
st.divider()
t_left, t_right = st.columns([2, 3], gap="large")
with t_left:
    st.subheader(f"Data table · {ds['name']}")
    if not cal.ready:
        st.caption("The table appears once the calibration is finished.")
    else:
        xcol, ycol = (xlabel or "x"), (ylabel or "y")
        if xcol == ycol:
            ycol = ycol + " "
        table = pd.DataFrame([cal.to_data(*p) for p in ds["pts"]], columns=[xcol, ycol], dtype=float)
        st.caption("Edit a value and its marker moves. Add or delete rows here too.")
        edited = st.data_editor(
            table, key=f"editor_{ds['id']}_{ss.rev}", num_rows="dynamic", hide_index=True,
            use_container_width=True,
            column_config={c: st.column_config.NumberColumn(c, format="%.6g") for c in (xcol, ycol)})
        if not edited.reset_index(drop=True).equals(table):
            complete = edited.dropna(how="any")
            if len(complete) < len(edited):
                st.caption("Fill in both x and y for the new row.")
            elif (cal.xlog and (complete[xcol] <= 0).any()) or (cal.ylog and (complete[ycol] <= 0).any()):
                st.error("Values on a logarithmic axis must be greater than 0.")
            else:
                snapshot()
                ds["pts"] = [cal.to_pixel(float(r[xcol]), float(r[ycol])) for _, r in complete.iterrows()]
                ss.rev += 1
                st.rerun()

with t_right:
    st.subheader("Export")
    if not cal.ready:
        st.caption("The export appears once the calibration is finished.")
    else:
        rows = build_csv_rows(ss.datasets, xlabel, ylabel, cal)
        total = sum(len(d["pts"]) for d in ss.datasets)
        width = max(len(r) for r in rows)
        preview = pd.DataFrame([r + [""] * (width - len(r)) for r in rows],
                               columns=[f"col {i + 1}" for i in range(width)])
        st.dataframe(preview, hide_index=True, use_container_width=True, height=min(400, 38 + 35 * len(rows)))
        st.download_button("⬇ Download CSV", rows_to_csv(rows), file_name="digitized_data.csv",
                           mime="text/csv", type="primary", disabled=total == 0, use_container_width=True)
        if total:
            plot_rows = []
            for d in ss.datasets:
                for i, p in enumerate(d["pts"]):
                    x, y = cal.to_data(*p)
                    plot_rows.append({"x": x, "y": y, "dataset": d["name"], "order": i})
            names = [d["name"] for d in ss.datasets if d["pts"]]
            colors = [d["color"] for d in ss.datasets if d["pts"]]
            chart = alt.Chart(pd.DataFrame(plot_rows)).mark_line(point=True).encode(
                x=alt.X("x:Q", title=xlabel, scale=alt.Scale(type="log" if cal.xlog else "linear", zero=False)),
                y=alt.Y("y:Q", title=ylabel, scale=alt.Scale(type="log" if cal.ylog else "linear", zero=False)),
                color=alt.Color("dataset:N", scale=alt.Scale(domain=names, range=colors), title="Dataset"),
                order="order:Q",
            ).properties(height=320, title="Re-plot of your data (compare with the original)")
            st.altair_chart(chart, use_container_width=True)
