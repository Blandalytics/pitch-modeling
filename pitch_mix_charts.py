"""A pitcher's mix moved since last season, outing by outing, with the alert that it changed.

    python pitch_mix_charts.py statfast_2025.parquet statfast_2026.parquet --pitcher "Joey Cantillo" --out charts/

The line and the alert are pitch_mix.py's, so a chart and the alert list always agree. The table is
the usage before and since the outing that splits the season into its two most different mixes. If
the change was there from the start, if there was none, or if it is too soon to split the season,
the table is last season against this one. The colors and type are the hitter charts'.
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
SHOWN = 100  # pitches before the line starts
SIDE = 500  # pitches on each side of the table's split, or a third of the season if that is fewer
LISTED = 0.03  # the least usage that makes the table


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


def split(now: pm.Season, start: int) -> int | None:
    """Outings before the season's biggest change of mix, if the alert's stretch began midseason."""
    thrown = now.thrown
    side = min(SIDE, thrown[-1] / 3)
    if thrown[start] < side:
        return None
    ok = np.flatnonzero((thrown >= side) & (thrown[-1] - thrown >= side))
    return max(ok, key=lambda t: pm.moved(now.part(t), now.part(0, t)), default=None)


def draw(now: pm.Season, last: pm.Season, out: Path) -> None:
    mix, starts = pm.track(now, last)
    thrown = now.thrown[1:]
    if thrown[-1] < SHOWN:
        raise SystemExit(f"{now.name} has thrown {thrown[-1]:.0f} pitches in {now.year}, fewer than {SHOWN}")
    hit = pm.alert(mix, thrown)
    cut = None if hit is None else split(now, starts[hit])
    x = (now.dates - now.dates[0]).days.to_numpy()
    y = 100 * np.where(thrown >= SHOWN, mix, np.nan)

    fig = plt.figure(figsize=(WIDE, HIGH), facecolor=BACKGROUND)

    def text(left: float, up: float, s: str, weight: int, size: float, color: str, **kw) -> None:
        fig.text(left, up, s, color=color, va="center", **font(weight, size), **kw)

    title = f"Pitch Mix Change, {now.year} vs. {last.year}" if cut is None else f"Midseason Pitch Mix Change, {now.year}"
    text(LEFT, 0.945, now.name, 700, 31, WHITE)
    text(LEFT, 0.89, title, 500, 18, SUBHEADER)
    text(LEFT, 0.795, f"Mix Moved Since {last.year} (% of Pitches, Since Last Change)", 700, 16, WHITE)

    # ---- the line
    ax = fig.add_axes([LEFT + 0.032, 0.135, 0.505, 0.60], facecolor=BACKGROUND)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    end, top = x[-1] + 3, max(40, np.ceil((np.nanmax(y) + 14) / 5) * 5)
    ax.set(xlim=(-3, end), ylim=(0, top))
    ticks = range(0, int(top) + 1, 10)
    ax.set_yticks(ticks, [f"{t}%" for t in ticks], color=SOFT, va="center", **font(400, 14))
    for t in ticks:
        ax.axhline(t, color=GRID, lw=1, zorder=0)
    months = pd.date_range(now.dates[0].replace(day=1), now.dates[-1], freq="MS")
    months = months[(months - now.dates[0]).days >= -3]
    ax.set_xticks((months - now.dates[0]).days, [f"{m:%b}" for m in months], color=SOFT, **font(400, 14))
    line = 100 * pm.LINE
    ax.axhline(line, color=SOFT, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.annotate(f"Changed: {line:g}%", (end, line), xytext=(9, 0), textcoords="offset points", color=SOFT,
                va="center", annotation_clip=False, **font(500, 14))  # fmt: skip
    ax.plot(x, y, color=HEADER, lw=3, solid_capstyle="round", solid_joinstyle="round", zorder=4)
    ax.scatter(x, y, s=26, color=HEADER, edgecolor=BACKGROUND, lw=1, zorder=5)
    behind = {"fc": BACKGROUND, "ec": "none", "pad": 1}
    if hit is not None:
        ax.plot([x[hit]] * 2, [0, top], color=CHANGED, lw=1.5, alpha=0.8, zorder=2)
        ax.scatter(x[hit], y[hit], s=150, marker="D", color=CHANGED, edgecolor=BACKGROUND, lw=2, zorder=7)
        when = f"{day(now.dates[hit])}, {'Start' if now.starter else 'Outing'} {hit + 1}"
        # the label goes left of the flag when it would run off the right
        side, gap = ("right", -9) if x[hit] > 0.75 * end else ("left", 9)
        for s, down, weight, size, color, z in (("Changed", 0, 700, 17, WHITE, 9),
                                                (when, 0.055 * top, 400, 14, SOFT, 8)):  # fmt: skip
            ax.annotate(s, (x[hit], top - down), xytext=(gap, -1), textcoords="offset points", color=color,
                        ha=side, va="top", zorder=z, bbox=behind, **font(weight, size))  # fmt: skip
    # the last value sits beside its point, or off the line's own label when they are close
    close = abs(y[-1] - line) < 2.5
    where = {"xytext": (0, 14), "ha": "center", "va": "bottom"} if close else {"xytext": (16, 0), "va": "center"}
    ax.annotate(f"{y[-1]:.0f}%", (x[-1], y[-1]), textcoords="offset points", color=WHITE, zorder=8,
                annotation_clip=False, bbox=behind, **where, **font(700, 19))  # fmt: skip

    # ---- the table
    if cut is None:
        then, since = last.part()[0], now.part()[0]
        head, names = "Usage by Season", (str(last.year), str(now.year), "Change")
    else:
        then, since = now.part(0, cut)[0], now.part(cut)[0]
        head, names = f"Usage Before and Since {day(now.dates[cut])}", ("Before", "Since", "Change")
    text(COLUMNS[0], 0.795, head, 700, 16, WHITE)
    for s, at in zip(names, COLUMNS[1:]):
        text(at, 0.735, s, 500, 14, SUBHEADER, ha="right")
    listed = np.flatnonzero(np.maximum(then, since) >= LISTED)
    for i, k in enumerate(sorted(listed, key=lambda k: then[k] - since[k])):
        up, a, b = 0.68 - 0.058 * i, round(100 * then[k]), round(100 * since[k])
        text(COLUMNS[0], up, pm.NAMES[pm.TYPES[k]], 500, 15, WHITE)
        text(COLUMNS[1], up, f"{a}%", 400, 15, SOFT, ha="right")
        text(COLUMNS[2], up, f"{b}%", 400, 15, SOFT, ha="right")
        text(COLUMNS[3], up, f"{b - a:+d}" if a != b else "0", 700, 15, WHITE, ha="right")

    text(LEFT, 0.035, "Mix Moved: share of pitches that went to a different pitch type, averaged since their last "
         f"detected change. Changed: {line:g}% for {pm.HOLD} straight outings.  Data: MLB Stats API",
         400, 11.5, SUBHEADER)  # fmt: skip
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
    a.out.mkdir(parents=True, exist_ok=True)
    for who in a.pitcher:
        book = pm.seasons(find(df, who))
        have = {y: s for (_, y), s in book.items()}
        if missing := [y for y in (year - 1, year) if y not in have]:
            raise SystemExit(f"no pitches from {who!r} in {' or '.join(map(str, missing))}")
        path = a.out / f"{_fold(have[year].name)}_{year}_mix.png"
        draw(have[year], have[year - 1], path)
        print(path)
        if (n := have[year - 1].thrown[-1]) < pm.LAST:
            print(f"  only {n:.0f} pitches in {year - 1}: the alert list needs {pm.LAST}")


if __name__ == "__main__":
    main()
