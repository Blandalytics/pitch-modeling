"""A pitcher's mix against their own earlier mix, pitch by pitch, with each alert that it changed.

    python pitch_mix_charts.py statfast_2025.parquet statfast_2026.parquet --pitcher "Joey Cantillo" --out charts/

The line and the alerts are pitch_mix.py's, so a chart and the alert list always agree. The dashed line
is the alert's. After an alert the new mix is the earlier one, so the line starts over once there is
enough of it. The table is the usage before and since the change, or since each one if there are more,
with the moves of more than MOVED points in bold. Without a change, or if the only one was there from
the start, it is last season against this one. Under it is the usage of the types that moved that much,
and of the next biggest movers if they are fewer than two, over the last pm.WINDOW pitches, which last
season's mix fills until there are that many. The type is the hitter charts'.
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
SHOWN = 100  # pitches before the usage lines start, without a last season
FEWEST = 2  # types charted
LISTED = 3  # the least usage (%) that makes the table
ORDER = {1: "1st", 2: "2nd", 3: "3rd"}  # the changes, as the table names them: its mixes start before the alerts' dates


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
    mix, found = pm.track(now, last)
    if np.isnan(mix).all():
        raise SystemExit(f"{now.name} has thrown {now.n} pitches in {now.year}, too few to have an earlier mix")
    x, y = np.arange(1, now.n + 1), 100 * mix

    fig = plt.figure(figsize=(WIDE, HIGH), facecolor=BACKGROUND)

    def text(left: float, up: float, s: str, weight: int, size: float, color: str, **kw) -> None:
        fig.text(left, up, s, color=color, va="center", **font(weight, size), **kw)

    text(LEFT, 0.945, now.name, 700, 31, WHITE)
    text(LEFT, 0.89, f"Pitch Mix Change{'s' if len(found) > 1 else ''}, {now.year}", 500, 18, SUBHEADER)
    # a later change is measured from an earlier one, so only a lone change is from last season's mix throughout
    since = now.year - 1 if len(found) == 1 and pm.earlier(now, last, found[0][1]) else "Earlier"
    text(LEFT, 0.795, f"% Difference from {since} Mix", 700, 16, WHITE)

    # ---- the line
    ax = fig.add_axes([LEFT + 0.032, 0.155, 0.595, 0.58], facecolor=BACKGROUND)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    # the labels take the top 11%, and the line stays under them
    end, top = x[-1] * 1.015, max(30, np.ceil(np.nanmax(y) / 0.85 / 5) * 5)
    ax.set(xlim=(0, end), ylim=(0, top))
    ticks = range(0, int(top) + 1, 10)
    ax.set_yticks(ticks, [f"{t}%" for t in ticks], color=SOFT, va="center", **font(400, 14))
    for t in ticks:
        ax.axhline(t, color=GRID, lw=1, zorder=0)
    marks = np.arange(0, now.n + 1, 250 if now.n < 1250 else 500)
    ax.set_xticks(marks, [f"{m:,}" for m in marks], color=SOFT, **font(400, 14))
    ax.set_xlabel("Pitches Thrown", color=SOFT, labelpad=8, **font(400, 14))
    ax.axhline(100 * pm.LINE, color=SOFT, lw=1.5, ls=(0, (6, 4)), zorder=1)
    for part in np.split(np.arange(now.n), [hit for hit, _ in found]):  # it starts over at each alert
        ax.plot(x[part], y[part], color=HEADER, lw=3, solid_capstyle="round", solid_joinstyle="round", zorder=4)
    behind = {"fc": BACKGROUND, "ec": "none", "pad": 1}
    for i, (hit, _) in enumerate(found):
        ax.plot([hit] * 2, [0, top], color=CHANGED, lw=3, alpha=0.8, zorder=2)
        ax.scatter(hit, y[hit - 1], s=150, marker="D", color=CHANGED, edgecolor=BACKGROUND, lw=2, zorder=7)
        when = day(now.dates[now.outing(hit)])
        # the label goes left of the flag when it would run off the right, or into the next one's
        crowded = i + 1 < len(found) and found[i + 1][0] - hit < 0.34 * end
        side, gap = ("right", -9) if hit > 0.75 * end or crowded else ("left", 9)
        for s, down, weight, size, color, z in (("Changed", 0, 700, 17, WHITE, 9),
                                                (when, 0.062 * top, 400, 14, SOFT, 8)):  # fmt: skip
            ax.annotate(s, (hit, top - down), xytext=(gap, -1), textcoords="offset points", color=color,
                        ha=side, va="top", zorder=z, bbox=behind, **font(weight, size))  # fmt: skip

    # ---- the table
    old = last if not found else pm.earlier(now, last, found[0][1])
    if len(found) > 1:
        mixes, head = pm.phases(now, last, found), "Usage Since Each Change"
        names = [str(now.year - 1) if old else "Before", *(ORDER.get(i, f"{i}th") for i in range(1, len(found) + 1))]
    elif found and not old:
        mixes, head = pm.phases(now, last, found), "Usage Before and Since Change"
        names = ["Before", "Since"]
    elif old:
        mixes, head, names = [old.part(), now.part()], "Usage by Season", [str(now.year - 1), str(now.year)]
    else:  # nothing to compare with
        mixes, head, names = [now.part()], f"Usage in {now.year}", ["Usage"]
    use = np.array([100 * count / count.sum() for count, _ in mixes])
    step = np.diff(np.round(use), axis=0)
    single = len(use) == 2
    columns = COLUMNS[1:] if single else np.linspace(COLUMNS[1], RIGHT, len(use)) if len(use) > 1 else [RIGHT]
    text(COLUMNS[0], 0.795, head, 700, 16, WHITE)
    for s, at in zip([*names, "Change"], columns):
        text(at, 0.742, s, 500, 14, SUBHEADER, ha="right")
    listed = np.flatnonzero(use.max(0) >= LISTED)
    listed = sorted(listed, key=lambda k: (use[0][k] - use[-1][k], -use[-1][k]))
    for i, k in enumerate(listed):
        up = 0.695 - 0.046 * i
        text(COLUMNS[0], up, pm.NAMES[pm.TYPES[k]], 700, 15, PLDS[pm.TYPES[k]])
        for j, at in enumerate(columns[: len(use)]):
            big = len(use) == 1 or (not single and j > 0 and abs(step[j - 1][k]) > MOVED)
            text(at, up, f"{use[j][k]:.0f}%", 700 if big else 400, 15, WHITE if big else SOFT, ha="right")
        if single:
            text(RIGHT, up, f"{step[0][k]:+.0f}" if step[0][k] else "0", 700, 15, WHITE, ha="right")

    # ---- rolling usage of the types that moved, by the table's own rounded changes
    charted = []
    if len(use) > 1:
        most = np.abs(np.diff(use, axis=0)).max(0)
        charted = [k for k in listed if np.abs(step[:, k]).max() > MOVED]
        rest = sorted((k for k in listed if k not in charted), key=lambda k: -most[k])
        charted += rest[: max(0, FEWEST - len(charted))]
    if charted:
        low, high = 0.155, 0.695 - 0.046 * len(listed) - 0.055
        text(COLUMNS[0], high + 0.035, "Significant Type Changes", 700, 14, WHITE)
        left = COLUMNS[0] + 0.032
        ax = fig.add_axes([left, low, RIGHT - left, high - low], facecolor=BACKGROUND)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        count = now.running()[0]
        e = np.arange(0 if last else SHOWN, now.n + 1)
        a = np.maximum(e - pm.WINDOW, 0)
        window = count[e] - count[a]
        if last:
            window += (pm.WINDOW - (e - a))[:, None] * last.part()[0] / last.n
        rolling = 100 * window / window.sum(1, keepdims=True)
        peak = rolling[:, charted].max()
        step = 20 if peak > 30 else 10
        roof = step * np.ceil((peak + 1) / step)
        ticks = np.arange(0, roof + 1, step)
        ax.set(xlim=(0, end), ylim=(0, roof))
        ax.set_yticks(ticks, [f"{t:.0f}%" for t in ticks], color=SOFT, va="center", **font(400, 12))
        for t in ticks:
            ax.axhline(t, color=GRID, lw=1, zorder=0)
        ax.set_xticks(marks, [f"{m:,}" for m in marks], color=SOFT, **font(400, 12))
        ax.set_xlabel("Pitches Thrown", color=SOFT, labelpad=8, **font(400, 14))
        for k in charted:
            ax.plot(e, rolling[:, k], color=PLDS[pm.TYPES[k]], lw=2, solid_joinstyle="round", zorder=4)
        for hit, _ in found:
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
