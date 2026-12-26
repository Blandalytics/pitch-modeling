"""A pitcher's mix against their own earlier mix, pitch by pitch, with the alert that it changed.

    python pitch_mix_charts.py statfast_2025.parquet statfast_2026.parquet --pitcher "Joey Cantillo" --out charts/

The line and the alert are pitch_mix.py's, so a chart and the alert list always agree. The dashed line
is the alert's. The table is the usage before and since the change the alert found, or last season
against this one if the change was there from the start or there was none. Under it is the usage of
the types that moved by more than MOVED points, over the last pm.WINDOW pitches. The type is the
hitter charts'.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import pitch_mix as pm
from hitter_charts import ASSETS, BACKGROUND, FONT, HEADER, SUBHEADER, WHITE, _fold, plt

GRID, SOFT, CHANGED = "#3a3e58", "#c3c8d9", "#f0605f"
WIDE, HIGH, LEFT, RIGHT = 14, 8, 0.032, 0.968
COLUMNS = [0.705, 0.842, 0.902, RIGHT]  # the table's: names from the left, numbers to the right
# the Pitcher List Design System's pitch-* tokens; types it has none for take the nearest one's
PLDS = {"FF": "#ff839b", "SI": "#ffc277", "FC": "#c59c9c", "SL": "#ce66ff", "ST": "#ffaaf7", "CU": "#2a98ff",
        "KC": "#2a98ff", "CS": "#2a98ff", "SV": "#2a98ff", "CH": "#6de95d", "FS": "#83d6ff", "FO": "#78e0ae",
        "SC": "#90c890", "KN": "#a0a0a0", "": "#a0a0a0"}  # fmt: skip
MOVED = 10  # points a type's usage must move by, past this, to be charted
SHOWN = 100  # pitches before the usage lines start
LISTED = 3  # the least usage (%) that makes the table


def font(weight: int, size: float) -> dict:
    return {"fontproperties": FONT[weight], "fontsize": size}


def day(date: pd.Timestamp) -> str:
    return f"{date:%B} {date.day}"


def find(df: pd.DataFrame, who: str) -> pd.DataFrame:
    """One pitcher's pitches, by MLBAM id or name (accents and case ignored)."""
    if who.isdigit():
        ids = [int(who)]
    else:
        names = df[["pitcher", "pitcher_name"]].drop_duplicates()
        ids = names.loc[names["pitcher_name"].map(_fold) == _fold(who), "pitcher"].unique().tolist()
    if len(ids) > 1:
        raise SystemExit(f"{who!r} is more than one pitcher, pass an id: {ids}")
    hits = df[df["pitcher"].isin(ids)]
    if hits.empty:
        raise SystemExit(f"no pitches from {who!r}")
    return hits


def draw(now: pm.Season, last: pm.Season | None, out: Path) -> None:
    mix, hit, start = pm.track(now, last)
    if np.isnan(mix).all():
        raise SystemExit(f"{now.name} has thrown {now.n} pitches in {now.year}, too few to have an earlier mix")
    x, y = np.arange(1, now.n + 1), 100 * mix

    fig = plt.figure(figsize=(WIDE, HIGH), facecolor=BACKGROUND)

    def text(left: float, up: float, s: str, weight: int, size: float, color: str, **kw) -> None:
        fig.text(left, up, s, color=color, va="center", **font(weight, size), **kw)

    text(LEFT, 0.945, now.name, 700, 31, WHITE)
    text(LEFT, 0.89, f"Pitch Mix Change, {now.year}", 500, 18, SUBHEADER)
    text(LEFT, 0.795, "% Difference from Earlier Mix", 700, 16, WHITE)

    # ---- the line
    ax = fig.add_axes([LEFT + 0.032, 0.155, 0.55, 0.58], facecolor=BACKGROUND)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    end, top = x[-1] * 1.015, max(40, np.ceil((np.nanmax(y) + 14) / 5) * 5)
    ax.set(xlim=(0, end), ylim=(0, top))
    ticks = range(0, int(top) + 1, 10)
    ax.set_yticks(ticks, [f"{t}%" for t in ticks], color=SOFT, va="center", **font(400, 14))
    for t in ticks:
        ax.axhline(t, color=GRID, lw=1, zorder=0)
    marks = np.arange(0, now.n + 1, 250 if now.n < 1250 else 500)
    ax.set_xticks(marks, [f"{m:,}" for m in marks], color=SOFT, **font(400, 14))
    ax.set_xlabel("Pitches Thrown", color=SOFT, labelpad=8, **font(400, 14))
    ax.axhline(100 * pm.LINE, color=SOFT, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.plot(x, y, color=HEADER, lw=3, solid_capstyle="round", solid_joinstyle="round", zorder=4)
    behind = {"fc": BACKGROUND, "ec": "none", "pad": 1}
    if hit is not None:
        ax.plot([hit] * 2, [0, top], color=CHANGED, lw=3, alpha=0.8, zorder=2)
        ax.scatter(hit, y[hit - 1], s=150, marker="D", color=CHANGED, edgecolor=BACKGROUND, lw=2, zorder=7)
        when = day(now.dates[now.outing(hit)])
        # the label goes left of the flag when it would run off the right
        side, gap = ("right", -9) if hit > 0.75 * end else ("left", 9)
        for s, down, weight, size, color, z in (("Changed", 0, 700, 17, WHITE, 9),
                                                (when, 0.062 * top, 400, 14, SOFT, 8)):  # fmt: skip
            ax.annotate(s, (hit, top - down), xytext=(gap, -1), textcoords="offset points", color=color,
                        ha=side, va="top", zorder=z, bbox=behind, **font(weight, size))  # fmt: skip
    ax.annotate(f"{y[-1]:.0f}%", (x[-1], y[-1]), xytext=(16, 0), textcoords="offset points", color=WHITE, zorder=8,
                va="center", annotation_clip=False, bbox=behind, **font(700, 19))  # fmt: skip

    # ---- the table
    if hit is not None and pm.earlier(now, last, start) is None:
        then, since = now.part(0, start), now.part(start)
        head = f"Usage Before and Since {day(now.dates[now.outing(start + 1)])}"
        names = ("Before", "Since", "Change")
    else:
        then, since = last.part() if last else None, now.part()
        head, names = "Usage by Season", (str(now.year - 1), str(now.year), "Change")
    since = 100 * since[0] / since[0].sum()
    then = 100 * then[0] / then[0].sum() if then else since
    if not last and hit is None:  # nothing to compare with
        head, names = f"Usage in {now.year}", ("", "", "Usage")
    text(COLUMNS[0], 0.795, head, 700, 16, WHITE)
    for s, at in zip(names, COLUMNS[1:]):
        text(at, 0.742, s, 500, 14, SUBHEADER, ha="right")
    listed = np.flatnonzero(np.maximum(then, since) >= LISTED)
    change = np.round(since) - np.round(then)
    for i, k in enumerate(sorted(listed, key=lambda k: (then[k] - since[k], -since[k]))):
        up = 0.695 - 0.046 * i
        text(COLUMNS[0], up, pm.NAMES[pm.TYPES[k]], 700, 15, PLDS[pm.TYPES[k]])
        if names[0]:
            text(COLUMNS[1], up, f"{then[k]:.0f}%", 400, 15, SOFT, ha="right")
            text(COLUMNS[2], up, f"{since[k]:.0f}%", 400, 15, SOFT, ha="right")
        last_column = (f"{change[k]:+.0f}" if change[k] else "0") if names[0] else f"{since[k]:.0f}%"
        text(COLUMNS[3], up, last_column, 700, 15, WHITE, ha="right")

    # ---- rolling usage of the types that moved, by the table's own rounded change
    moved = [k for k in listed if abs(change[k]) > MOVED]
    if moved:
        low, high = 0.155, 0.695 - 0.046 * len(listed) - 0.055
        text(COLUMNS[0], high + 0.035, "Significant Type Changes", 700, 14, WHITE)
        left = COLUMNS[0] + 0.032
        ax = fig.add_axes([left, low, RIGHT - left, high - low], facecolor=BACKGROUND)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        count = now.running()[0]
        e = x[SHOWN - 1 :]
        a = np.maximum(e - pm.WINDOW, 0)
        use = 100 * (count[e] - count[a]) / (e - a)[:, None]
        peak = use[:, moved].max()
        step = 20 if peak > 30 else 10
        roof = step * np.ceil((peak + 1) / step)
        ticks = np.arange(0, roof + 1, step)
        ax.set(xlim=(0, end), ylim=(0, roof))
        ax.set_yticks(ticks, [f"{t:.0f}%" for t in ticks], color=SOFT, va="center", **font(400, 12))
        for t in ticks:
            ax.axhline(t, color=GRID, lw=1, zorder=0)
        ax.set_xticks(marks, [f"{m:,}" for m in marks], color=SOFT, **font(400, 12))
        ax.set_xlabel("Pitches Thrown", color=SOFT, labelpad=8, **font(400, 14))
        for k in moved:
            ax.plot(e, use[:, k], color=PLDS[pm.TYPES[k]], lw=2, solid_joinstyle="round", zorder=4)
        if hit is not None:
            ax.axvline(hit, color=CHANGED, lw=3, alpha=0.8, zorder=5)

    text(RIGHT, 0.035, "Data: MLB Statcast", 400, 11.5, SUBHEADER, ha="right")
    mark = plt.imread(ASSETS / "PitcherList_Stats_wordmark.png")
    wide = 0.20
    high = wide * WIDE / HIGH * mark.shape[0] / mark.shape[1]
    logo = fig.add_axes([RIGHT - wide, 0.918 - high / 2, wide, high])
    logo.imshow(mark, interpolation="lanczos")
    logo.axis("off")
    fig.savefig(out, dpi=200, facecolor=BACKGROUND)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path, nargs="+", help="statfast-format pitches: a season and the one before")
    ap.add_argument("--pitcher", nargs="+", required=True, help="names or MLBAM ids")
    ap.add_argument("--season", type=int, help="default: the latest in the files")
    ap.add_argument("--out", type=Path, default=Path("charts"))
    a = ap.parse_args()
    df = pm.load(a.data)
    year = a.season or int(df["season"].max())
    if year - 1 not in set(df["season"]):
        ap.error(f"{year} needs {year - 1}'s pitches too")
    a.out.mkdir(parents=True, exist_ok=True)
    for who in a.pitcher:
        book = pm.seasons(find(df, who))
        now = next((s for (_, y), s in book.items() if y == year), None)
        if now is None:
            raise SystemExit(f"no pitches from {who!r} in {year}")
        path = a.out / f"{_fold(now.name)}_{year}_mix.png"
        draw(now, pm.before(book, now), path)
        print(path)


if __name__ == "__main__":
    main()
