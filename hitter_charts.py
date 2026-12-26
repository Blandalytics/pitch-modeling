"""Contour plots of where a hitter adds value around the strike zone, one per response value.

    python hitter_charts.py response_2026.parquet --hitter "Isaac Paredes" --out charts/
    python hitter_charts.py response_2026.parquet --hitter 670623 --single --out charts/

The colours, Tanaka contours (lit from the upper left) and type are the Batted Ball Charts page's
(blandalytics.github.io, batted-balls/chart.js). The layout is the PLV Hitter Heatmaps' (PLV_viz,
hitter_app/pages/heatmaps.py): the pitcher's view, 40 by 54 inches from the ground up, with the
strike zone in thirds, the plate, and the side the hitter stands on. The header is the Swing
Profiles page's (swing-profiles/plot.js). The default is one sheet of all
four values, and --single draws each on its own.

Each map is a hitter's values spread with a Gaussian kernel and summed, over the pitches they saw,
so it shows where the value came from: colour needs both a difference and the pitches to make it
on, and the map adds up to the hitter's total, given under its title per 100 pitches. Values are
already against what the models expect of the league, whose own map is flat, so 0 is MLB average.

Every hitter shares one colour scale per value (SCALE), so charts compare.
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon, Rectangle
from matplotlib.textpath import TextPath
from scipy import ndimage

ASSETS = Path(__file__).resolve().parent / "assets"
FONT = {w: font_manager.FontProperties(fname=ASSETS / f"DMSans-{w}.ttf") for w in (400, 500, 700)}

# ---- the page's scheme (chart.js) -----------------------------------------------------------
BACKGROUND, WHITE, HEADER, SUBHEADER = "#292C42", "#FEFEFE", "#00D4FF", "#8D96B3"
LEVELS = [-9, -7, -5, -3, -1, 1, 3, 5, 7, 9]
BANDS = ["#2369bd", "#4678bc", "#7896c1", "#a7b6ce", "#d4d8e2", "#faf5f4",
         "#eacfcd", "#d8a3a0", "#c67875", "#b34d4e", "#a9373b"]  # fmt: skip
STEPS = ["#2369bd", "#5b84bd", "#87a0c4", "#afbcd1", "#d9dce5", "#faf5f5",
         "#ecd3d2", "#dcacaa", "#cc8582", "#bc605e", "#a9373b"]  # fmt: skip
LABEL_BLUE, LABEL_RED = "#3b73bc", "#af4647"
LIGHT = np.array([-np.sqrt(0.5), -np.sqrt(0.5)])  # screen x, y (down): from the upper left
LIT, SHADE, LINE, LINE_BASE = 0.7, 0.45, 1.4, 0.3

# ---- the values -----------------------------------------------------------------------------
# kernel width in feet: the leave-one-out choice for each value (hitter_response.py --tune)
WIDTH = {"aggression": 0.35, "decisions": 0.35, "contact": 0.35, "power": 0.5}
# what a map is multiplied by to sit on LEVELS: the outer band starts where the median qualified
# hitter's map peaks, so half of them reach it somewhere (--scale)
SCALE = {"aggression": 5.9, "decisions": 73.5, "contact": 54.0, "power": 40.5}
TITLE = {"aggression": "Aggression", "decisions": "Decisions", "contact": "Contact",
         "power": "Power"}  # fmt: skip
SHEET = [["aggression", "decisions"], ["contact", "power"]]

# ---- the heatmaps' frame, in inches ---------------------------------------------------------
HALF, TALL = 20, 54  # each way from the middle of the plate, and up from the ground
ZONE = 8.5  # the zone's half-width: the plate's, as on the pitcher cards
INSET = 1.5  # how far inside the hitter's zone its top and bottom are drawn
PLATE = [(-8.5, 1), (-8.25, 2), (0, 3), (8.25, 2), (8.5, 1)]  # its point away from the pitcher
STANDS = 17.1  # where "Stands Here" sits, towards the hitter
NX, NZ = 135, 181  # grid points


def fmt(component: str, v: float) -> str:
    """Swings per 100 pitches to a tenth, runs per 100 pitches to a hundredth."""
    v = round(v, 1 if component == "aggression" else 2) + 0.0  # no -0.00
    return f"{v:+.1f}" if component == "aggression" else f"{v:+.2f}"


def unit(component: str) -> str:
    return "Swings" if component == "aggression" else "Runs"


def value_map(g: pd.DataFrame, component: str, width: float | None = None):
    """(x, z, map): the hitter's values per 100 pitches seen, per square foot, on the grid."""
    width = width or WIDTH[component]
    x, z = np.linspace(-HALF, HALF, NX) / 12, np.linspace(0, TALL, NZ) / 12
    d = g[g[component].notna()]
    kx, kz = (np.exp(-0.5 * ((axis[:, None] - d[c].to_numpy(float)) / width) ** 2)
              for axis, c in ((x, "zone_x"), (z, "zone_z")))  # fmt: skip
    total = (kz * d[component].to_numpy(float)) @ kx.T
    return x, z, 100 * total / (2 * np.pi * width**2) / len(g)


def total(g: pd.DataFrame, component: str) -> str:
    """The hitter's total, as the line under a map's title."""
    return f"{fmt(component, 100 * g[component].sum() / len(g))} {unit(component)} per 100 Pitches"


# ---- drawing, in the page's layout pixels ---------------------------------------------------
PT = 0.72  # points per layout pixel: figures are laid out at 100 px to the inch


class Canvas:
    """A figure addressed in layout pixels from the top left, as the page's canvas is."""

    def __init__(self, width: float, height: float):
        self.fig = plt.figure(figsize=(width / 100, height / 100), facecolor=BACKGROUND)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, width), ylim=(height, 0))
        self.ax.axis("off")

    def text(self, s, x, y, size, weight=400, colour=WHITE, ha="center", va="center", **kw):
        """``size`` in the page's points (200 dpi), the lines set as the page sets them: a line box
        spans "lp", and baselines are 1.2 ascents and a descent apart."""
        font = {"fontproperties": FONT[weight], "fontsize": 2 * size, "color": colour}
        if "bbox" in kw:
            return self.ax.text(x, y, s, ha=ha, va="center", **font, **kw)
        box = TextPath((0, 0), "lp", size=size * 200 / 72, prop=FONT[weight]).get_extents()
        asc, desc, lines = box.y1, -box.y0, s.split("\n")
        step = 1.2 * asc + desc
        block = (len(lines) - 1) * step + asc + desc
        y -= {"top": 0, "baseline": asc, "bottom": block, "center": block / 2}[va]
        for i, line in enumerate(lines):
            self.ax.text(x, y + asc + i * step, line, ha=ha, va="baseline", **font, **kw)

    def wordmark(self, right: float, top: float, width: float):
        im = plt.imread(ASSETS / "PitcherList_Stats_wordmark.png")
        h = width * im.shape[0] / im.shape[1]
        box = [right - width, right, top + h, top]
        self.ax.imshow(im, extent=box, aspect="auto", interpolation="lanczos", zorder=5)

    def save(self, path: Path, scale: float):
        self.fig.savefig(path, dpi=100 * scale, facecolor=BACKGROUND)
        plt.close(self.fig)


def tanaka(ax, lines, field, to_index, clip, weight=1.0):
    """The illuminated edges: each contour segment is stroked white where its downhill side faces
    the light and black where it faces away, thinning as it turns parallel to it. ``lines`` are in
    layout pixels, and ``to_index`` takes those to (row, column) of ``field``."""
    seg = np.concatenate([np.stack([p[:-1], p[1:]], axis=1) for p in lines if len(p) > 1])
    step = seg[:, 1] - seg[:, 0]
    length = np.hypot(*step.T)
    seg, step, length = seg[length > 1e-9], step[length > 1e-9], length[length > 1e-9]
    normal = np.column_stack([-step[:, 1], step[:, 0]]) / length[:, None]
    middle, reach = seg.mean(axis=1), 4.0  # px either side of the edge

    def height(at):
        return ndimage.map_coordinates(field, to_index(at), order=1, mode="nearest")

    uphill = height(middle + reach * normal) > height(middle - reach * normal)
    facing = np.where(uphill, -1, 1) * (normal @ LIGHT)
    a, keep = np.abs(facing), np.abs(facing) >= 0.05
    colours = np.zeros((len(seg), 4))
    colours[:, :3] = (facing > 0)[:, None]
    colours[:, 3] = np.where(facing > 0, LIT, SHADE) * a
    edges = LineCollection(seg[keep], colors=colours[keep], capstyle="butt",
                           linewidths=(LINE_BASE + LINE * a[keep]) * PT * weight, zorder=2)  # fmt: skip
    ax.add_collection(edges, autolim=False)
    edges.set_clip_path(clip)


def panel(cv: Canvas, g: pd.DataFrame, component: str, left, top, per, weight=1.0):
    """One contour map under the strike zone, ``per`` layout pixels to the inch."""
    x, z, m = value_map(g, component)
    field, ax = m * SCALE[component], cv.ax

    def at(inches_x, inches_z):  # the pitcher's view: the catcher's right is on the left
        return left + (HALF - inches_x) * per, top + (TALL - inches_z) * per

    px, py = at(12 * x, 12 * z)
    clip = Rectangle((left, top), 2 * HALF * per, TALL * per, fc=BANDS[0], ec="none", zorder=1)
    ax.add_patch(clip)
    lines = []
    for level, colour in zip(LEVELS, BANDS[1:], strict=True):  # each band over the last, no seams
        if field.max() > level:
            ax.contourf(px, py, field, levels=[level, max(field.max(), level) + 1], colors=[colour],
                        zorder=1)  # fmt: skip
        if field.min() < level < field.max():
            c = ax.contour(px, py, field, levels=[level], alpha=0)
            lines += [p for p in c.allsegs[0] if len(p) > 1]
            c.remove()
    if lines:
        def to_index(p):
            return np.array([(p[:, 1] - py[0]) / (py[1] - py[0]), (p[:, 0] - px[0]) / (px[1] - px[0])])

        tanaka(ax, lines, field, to_index, clip, weight)

    bold, thin = ({"color": "black", "lw": w * per * PT, "zorder": 3} for w in (0.43, 0.22))
    bot, high = 12 * g["zone_bot"].iloc[0] + INSET, 12 * g["zone_top"].iloc[0] - INSET
    for i in (1, 2):
        across, up = -ZONE + i * 2 * ZONE / 3, bot + i * (high - bot) / 3
        ax.plot(*at(np.array([across, across]), np.array([bot, high])), **thin)
        ax.plot(*at(np.array([-ZONE, ZONE]), np.array([up, up])), **thin)
    corners = np.array([(-ZONE, bot), (-ZONE, high), (ZONE, high), (ZONE, bot)])
    ax.add_patch(Polygon(np.column_stack(at(*corners.T)), fill=False, joinstyle="miter", **bold))
    ax.add_patch(Polygon(np.column_stack(at(*np.array(PLATE).T)), fill=False, **thin))

    lefty = g["stand"].iloc[0] == "L"
    box = {"boxstyle": "round,pad=0.2", "color": "white", "alpha": 0.5}
    cv.text("Stands Here", *at(STANDS if lefty else -STANDS, (bot + high) / 2), 1.08 * per,
            colour="black", rotation=270 if lefty else 90, bbox=box, zorder=4)  # fmt: skip


def header(cv: Canvas, name: str, line: str, left, right, width):
    """The Swing Profiles header: the hitter over a grey second line, and the wordmark at the top
    right. That page is 8 inches wide, and this is scaled to ``width``."""
    inch = width / 8
    for s, down, size, weight, colour in ((name, 0.25, 22, 700, HEADER), (line, 0.625, 14, 400, SUBHEADER)):
        # a canvas "top" is the em box's, whose ascent is this share of the size in DM Sans
        baseline = (down + 0.762 * size / 72) * inch
        cv.text(s, left, baseline, size * inch / 200, weight, colour, ha="left", va="baseline")
    cv.wordmark(right, 0.3 * inch, 0.25 * width)


def footer(cv: Canvas, left, right, middle):
    """The page's discrete bar laid flat with its ends named, over the source."""
    height, start, end = 80, left + 120, right - 120
    w = (end - start) / len(STEPS)
    for i, c in enumerate(STEPS):
        seam = 0.5 if i < len(STEPS) - 1 else 0
        cv.ax.add_patch(Rectangle((start + i * w, middle - height / 2), w + seam, height, fc=c, ec="none"))
    cv.text("Less/\nFewer", (left + start) / 2, middle, 11, 700, LABEL_BLUE)
    cv.text("MLB\nAvg", (start + end) / 2, middle, 8.5, 700, "black")
    cv.text("More", (end + right) / 2, middle, 11, 700, LABEL_RED)
    cv.text("Data: MLB Statcast", right, middle + 66, 7, colour=SUBHEADER, ha="right")


def draw(g: pd.DataFrame, rows: list[list[str]], path: Path, per: float, scale=2.0) -> None:
    """The values in ``rows`` on one image, ``per`` layout pixels to the inch."""
    wide, tall, gap_x, gap_y, side, top = 2 * HALF * per, TALL * per, 44, 118, 44, 252
    width = 2 * side + len(rows[0]) * wide + (len(rows[0]) - 1) * gap_x
    height = top + len(rows) * tall + (len(rows) - 1) * gap_y + 176
    cv = Canvas(width, height)
    line = f"{int(g['season'].iloc[0])} Hitter Process Map, as {g['stand'].iloc[0]}HB"
    header(cv, g["batter_name"].iloc[-1], line, side, width - side, width)
    for r, row in enumerate(rows):
        for c, component in enumerate(row):
            x, y = side + c * (wide + gap_x), top + r * (tall + gap_y)
            panel(cv, g, component, x, y, per, 1.5 if per < 15 else 1.0)
            cv.text(TITLE[component], x + wide / 2, y - 46, 14, 500, va="bottom")
            cv.text(total(g, component), x + wide / 2, y - 12, 9, colour=SUBHEADER, va="bottom")
    footer(cv, side, width - side, height - 102)
    cv.save(path, scale)


# ---- choosing hitters -----------------------------------------------------------------------
def _fold(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s))
    return re.sub(r"[^a-z0-9]+", "-", "".join(ch for ch in s if not unicodedata.combining(ch)).lower())


def find(df: pd.DataFrame, who: str) -> pd.DataFrame:
    """One hitter's pitches, by MLBAM id or name (accents and case ignored)."""
    if who.isdigit():
        hits = df[df["batter"] == int(who)]
    else:
        names = df[["batter", "batter_name"]].astype({"batter_name": str}).drop_duplicates()
        ids = names.loc[names["batter_name"].map(_fold) == _fold(who), "batter"].unique()
        if len(ids) > 1:
            raise SystemExit(f"{who!r} is more than one hitter, pass an id: {ids.tolist()}")
        hits = df[df["batter"].isin(ids)]
    if hits.empty:
        raise SystemExit(f"no pitches to {who!r}")
    return hits


def side_of(g: pd.DataFrame, side: str | None) -> tuple[pd.DataFrame, bool]:
    """The pitches from one side of the plate, and whether the hitter switches: the page's rule,
    the lesser side at least 3 and 5% of them. Without ``side``, the side they bat from most."""
    n = g["stand"].astype(str).value_counts()
    switch = len(n) > 1 and n.min() >= max(3, 0.05 * n.sum())
    g = g[g["stand"] == (side or n.idxmax())]
    if g.empty:
        raise SystemExit(f"no pitches from the {side} side")
    return g, switch


def fit_scale(df: pd.DataFrame, min_pitches: int = 1000) -> dict[str, float]:
    """SCALE from the hitter-sides with ``min_pitches``."""
    who = ["batter", "season", "stand"]
    d = df[df.groupby(who)["swing"].transform("size") >= min_pitches]
    peaks = pd.DataFrame([{c: np.abs(value_map(g, c)[2]).max() for c in SCALE}
                          for _, g in d.groupby(who)])  # fmt: skip
    return (LEVELS[-1] / peaks.median()).to_dict()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path, help="hitter_response.py's per-pitch values (.parquet)")
    ap.add_argument("--hitter", nargs="+", default=[], help="names or MLBAM ids")
    ap.add_argument("--season", type=int, help="default: the latest in the file")
    ap.add_argument("--side", choices=["L", "R"], help="a switch hitter's side (default: the usual one)")
    ap.add_argument("--single", action="store_true", help="one image per value")
    ap.add_argument("--out", type=Path, default=Path("charts"))
    ap.add_argument("--scale", action="store_true", help="print SCALE fit to this file and stop")
    a = ap.parse_args()
    df = pd.read_parquet(a.data)
    if a.scale:
        print({k: round(v, 3) for k, v in fit_scale(df).items()})
        return
    season = a.season or int(df["season"].max())
    df = df[df["season"] == season]
    a.out.mkdir(parents=True, exist_ok=True)
    for who in a.hitter:
        g, switch = side_of(find(df, who), a.side)
        stem = f"{_fold(g['batter_name'].iloc[-1])}_{season}" + (f"_{g['stand'].iloc[0]}HH" if switch else "")
        paths = []
        if a.single:
            for component in TITLE:
                paths.append(a.out / f"{stem}_{component}.png")
                draw(g, [[component]], paths[-1], 24)
        else:
            paths.append(a.out / f"{stem}.png")
            draw(g, SHEET, paths[-1], 12.5)
        print("\n".join(map(str, paths)))


if __name__ == "__main__":
    main()
