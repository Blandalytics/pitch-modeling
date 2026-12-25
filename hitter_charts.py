"""Contour plots of where a hitter adds value around the strike zone, one per response value.

    python hitter_charts.py response_2026.parquet --hitter "Isaac Paredes" --out charts/
    python hitter_charts.py response_2026.parquet --hitter 670623 --single --out charts/

The look is the Batted Ball Charts page's (blandalytics.github.io, batted-balls/chart.js): the same
vlag bands at 11 levels centred on no difference, lit as Tanaka contours from the upper left, the
same boxed zone values, type and layout. --single draws each value on the page's own 1390 x 1215
layout; the default is one sheet of all six.

Each map is a hitter's values spread with a Gaussian kernel and summed, over the pitches they saw,
so it shows where the value came from: colour needs both a difference and the pitches to make it
on, and the map adds up to the hitter's total. The boxes are each zone's part of that total per
100 pitches: inside, over the plate and outside, by above, in and below the zone. Values are
already against what the models expect of the league, whose own map is flat, so 0 is MLB average.

Every hitter shares one colour scale per value (SCALE), and an aware value has its plain one's, so
charts compare. The view is the catcher's.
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
from matplotlib.patches import Rectangle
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
WIDTH = {"aggression": 0.35, "decisions": 0.35, "contact": 0.35, "power": 0.5,
         "aware_contact": 0.35, "aware_decisions": 0.35}  # fmt: skip
# what a map is multiplied by to sit on LEVELS: the outer band starts where the median qualified
# hitter's map peaks, so half of them reach it somewhere (--scale)
SCALE = {"aggression": 5.9, "decisions": 73.5, "contact": 54.0, "power": 40.5}
TITLE = {"aggression": "Aggression", "decisions": "Decisions", "contact": "Contact",
         "power": "Power", "aware_contact": "Aware Contact",
         "aware_decisions": "Aware Decisions"}  # fmt: skip
SHEET = [["aggression", "decisions", "contact"], ["power", "aware_decisions", "aware_contact"]]
COLUMNS, ROWS = ("Inside", "Over Plate", "Outside"), ("Above\nZone", "In Zone", "Below\nZone")
PLATE = 17 / 24  # ft: the plate's half-width
SPAN = 2.0  # ft each way from the middle of the zone
N = 161  # grid points a side


def scale_of(component: str) -> float:
    return SCALE[component.removeprefix("aware_")]


def fmt(component: str, v: float) -> str:
    """Swings per 100 pitches to a tenth, runs per 100 pitches to a hundredth."""
    v = round(v, 1 if component == "aggression" else 2) + 0.0  # no -0.00
    return f"{v:+.1f}" if component == "aggression" else f"{v:+.2f}"


def unit(component: str) -> str:
    return "Swings" if component == "aggression" else "Runs"


def value_map(g: pd.DataFrame, component: str, width: float | None = None):
    """(x, z, map): the hitter's values per 100 pitches seen, per square foot, on the grid."""
    width = width or WIDTH[component]
    mid = (g["zone_top"].iloc[0] + g["zone_bot"].iloc[0]) / 2
    x, z = np.linspace(-SPAN, SPAN, N), np.linspace(mid - SPAN, mid + SPAN, N)
    d = g[g[component].notna()]
    kx, kz = (np.exp(-0.5 * ((axis[:, None] - d[c].to_numpy(float)) / width) ** 2)
              for axis, c in ((x, "zone_x"), (z, "zone_z")))  # fmt: skip
    total = (kz * d[component].to_numpy(float)) @ kx.T
    return x, z, 100 * total / (2 * np.pi * width**2) / len(g)


def zone_values(g: pd.DataFrame, component: str) -> np.ndarray:
    """Each zone's part of the total per 100 pitches: rows above / in / below, columns inside /
    over the plate / outside. The nine add up to the hitter's total."""
    inside = g["zone_x"] * np.where(g["stand"] == "R", -1, 1)
    col = np.select([inside > PLATE, inside >= -PLATE], [0, 1], 2)
    row = np.select([g["zone_z"] > g["zone_top"], g["zone_z"] >= g["zone_bot"]], [0, 1], 2)
    out = np.zeros((3, 3))
    np.add.at(out, (row, col), g[component].fillna(0).to_numpy(float))
    return 100 * out / len(g)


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
        y -= {"top": 0, "bottom": block, "center": block / 2}[va]
        for i, line in enumerate(lines):
            self.ax.text(x, y + asc + i * step, line, ha=ha, va="baseline", **font, **kw)

    def wordmark(self, right: float, middle: float, width: float):
        im = plt.imread(ASSETS / "PitcherList_Stats_wordmark.png")
        h = width * im.shape[0] / im.shape[1]
        box = [right - width, right, middle + h / 2, middle - h / 2]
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


def panel(cv: Canvas, g: pd.DataFrame, component: str, left, top, size, box_size=12.0, weight=1.0):
    """One contour map with its zone lines and boxed zone values. Returns the zone values and the
    middles of their columns and rows."""
    x, z, m = value_map(g, component)
    field, ax, per = m * scale_of(component), cv.ax, size / (2 * SPAN)
    px, py = left + (x + SPAN) * per, top + (z[-1] - z) * per
    clip = Rectangle((left, top), size, size, fc=BANDS[0], ec="none", zorder=1)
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
        def to_index(at):
            return np.array([(z[-1] - (at[:, 1] - top) / per - z[0]) / (z[1] - z[0]),
                             ((at[:, 0] - left) / per) / (x[1] - x[0])])  # fmt: skip

        tanaka(ax, lines, field, to_index, clip, weight)

    # the zone's edges run on across the map as the page's bucket lines do; the zone itself is solid
    zone_top, zone_bot = (top + (z[-1] - g[c].iloc[0]) * per for c in ("zone_top", "zone_bot"))
    edge_l, edge_r = (left + (s * PLATE + SPAN) * per for s in (-1, 1))
    faint = {"color": "black", "alpha": 0.25, "lw": 2.78 * PT, "solid_capstyle": "butt", "zorder": 3}
    for y in (zone_top, zone_bot):
        ax.plot([left, edge_l], [y, y], **faint)
        ax.plot([edge_r, left + size], [y, y], **faint)
    for e in (edge_l, edge_r):
        ax.plot([e, e], [top, zone_top], **faint)
        ax.plot([e, e], [zone_bot, top + size], **faint)
    ax.add_patch(Rectangle((edge_l, zone_top), edge_r - edge_l, zone_bot - zone_top, fc="none",
                           ec="black", alpha=0.8, lw=2.78 * PT, zorder=3))  # fmt: skip

    values, right_handed = zone_values(g, component), g["stand"].iloc[0] == "R"
    col_x = [(left + edge_l) / 2, (edge_l + edge_r) / 2, (edge_r + left + size) / 2]
    row_y = [(top + zone_top) / 2, (zone_top + zone_bot) / 2, (zone_bot + top + size) / 2]
    col_x = col_x if right_handed else col_x[::-1]  # inside is the catcher's left to a righty
    for i, y in enumerate(row_y):
        for j, cx in enumerate(col_x):
            box = {"boxstyle": "round,pad=0.3", "fc": (1, 1, 1, 0.625), "ec": "#808080", "lw": 2.0}
            cv.text(fmt(component, values[i, j]), cx, y, box_size, colour="black", bbox=box, zorder=4)
    return values, col_x, row_y


def colourbar(cv: Canvas, left, top, width, height, component: str | None, size=15.0):
    """The page's discrete bar with its ends named above and below."""
    h = height / len(STEPS)
    for i, c in enumerate(STEPS):
        cv.ax.add_patch(Rectangle((left, top + height - (i + 1) * h), width, h + 0.5, fc=c, ec="none"))
    less, more = {"aggression": ("Less\nOften", "More\nOften"), None: ("Less /\nWorse", "More /\nBetter"),
                  }.get(component, ("Worse", "Better"))  # fmt: skip
    x, gap = left + width / 2, 14
    cv.text(more, x, top - gap, size, 500, LABEL_RED, va="bottom")
    cv.text("Same", x, top + height / 2, size, 500, "black")
    cv.text(less, x, top + height + gap, size, 500, LABEL_BLUE, va="top")


def header(cv: Canvas, title, subtitle, left, right, mark):
    cv.text(title, left, 28, 22, 700, HEADER, ha="left", va="top")
    cv.text(subtitle, left, 98, 13, colour=SUBHEADER, ha="left", va="top")
    cv.wordmark(right, 76, mark)


def describe(g: pd.DataFrame, switch: bool) -> tuple[str, str]:
    """The hitter's name and '2026' (with the side for a switch hitter, charted a side at a time)."""
    side = f" ({g['stand'].iloc[0]}HH)" if switch else ""
    return str(g["batter_name"].iloc[-1]), f"{int(g['season'].iloc[0])}{side}"


def draw_single(g: pd.DataFrame, component: str, path: Path, switch=False, scale=2.0) -> None:
    """One value on the page's 1390 x 1215 layout."""
    name, when = describe(g, switch)
    cv = Canvas(1390, 1215)
    left, top, size, label_x = 286, 188.5, 900, 160
    values, col_x, row_y = panel(cv, g, component, left, top, size)
    for j, s in enumerate(COLUMNS):
        cv.text(s, col_x[j], top + size + 18, 15, va="top")
        cv.text(f"({fmt(component, values[:, j].sum())})", col_x[j], top + size + 68, 10, va="top")
    for i, s in enumerate(ROWS):
        cv.text(s, label_x, row_y[i] - 12, 15)
        cv.text(f"({fmt(component, values[i].sum())})", label_x, row_y[i] + (48 if "\n" in s else 28), 10)
    colourbar(cv, 1208, 313, 163, 652, component)
    total = f"{fmt(component, values.sum())} {unit(component)} per 100 Pitches"
    header(cv, name, f"{when} {TITLE[component]}\n{total}, Catcher's View", 60, 1371, 347)
    cv.text("Data: MLB Statcast", label_x, 1165, 10, colour=SUBHEADER)
    cv.save(path, scale)


def draw_sheet(g: pd.DataFrame, path: Path, switch=False, scale=2.0) -> None:
    """All six values on one sheet, the aware ones under the values they build on."""
    name, when = describe(g, switch)
    size, gap_x, gap_y, left, top = 600, 36, 92, 190, 262
    width = left + 3 * size + 2 * gap_x + 238
    height = top + 2 * size + gap_y + 124
    cv = Canvas(width, height)
    for r, row in enumerate(SHEET):
        for c, component in enumerate(row):
            x, y = left + c * (size + gap_x), top + r * (size + gap_y)
            values, col_x, row_y = panel(cv, g, component, x, y, size, 9.5, 1.5)
            cv.text(TITLE[component], x, y - 10, 15, 500, ha="left", va="bottom")
            total = f"{fmt(component, values.sum())} {unit(component)}"
            cv.text(total, x + size, y - 10, 12, colour=SUBHEADER, ha="right", va="bottom")
            if c == 0:
                for i, s in enumerate(ROWS):
                    cv.text(s, left - 88, row_y[i], 12.5)
            if r == 1:
                for j, s in enumerate(COLUMNS):
                    cv.text(s, col_x[j], y + size + 14, 12.5, va="top")
    bar = left + 3 * size + 2 * gap_x + 48
    colourbar(cv, bar, top + 250, 150, 2 * size + gap_y - 500, None, 14)
    header(cv, name, f"{when} Hitter Response, per 100 Pitches\n{len(g):,} Pitches, Catcher's View",
           left, bar + 150, 420)  # fmt: skip
    cv.text("Data: MLB Statcast", bar + 150, height - 34, 10, colour=SUBHEADER, ha="right")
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
    ap.add_argument("--single", action="store_true", help="one image per value, on the page's layout")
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
                draw_single(g, component, paths[-1], switch)
        else:
            paths.append(a.out / f"{stem}.png")
            draw_sheet(g, paths[-1], switch)
        print("\n".join(map(str, paths)))


if __name__ == "__main__":
    main()
