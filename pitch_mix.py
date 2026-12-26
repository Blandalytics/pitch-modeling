"""Pitchers whose pitch mix has changed from last season, outing by outing, and the alert list.

    python pitch_mix.py statfast_2025.parquet statfast_2026.parquet --out mix_alerts_2026.csv
    python pitch_mix.py statfast_2023.parquet ... statfast_2026.parquet --validate

Mix moved is the share of a pitcher's pitches that went to a different pitch type since last season:
half the summed usage differences, less what only changed its label. Usage lost by one type and
gained by another of the same shape is the same pitch: in full up to NEAR apart, not at all from
FAR, and in part between, so a pitch near the line doesn't flip from one outing to the next. The
90th percentile of how far a type drifts from one season to the next, 1.34, is about midway.

After each outing the mix is averaged back to the last change, using only the outings so far. The
average starts over where the mix before and after differ by more than BREAK times their noise, or
where the last WINDOW pitches reach RESET before the average does. The noise is pure chance times
how much more than that the pitcher's own mix varied between last season's outings.

The alert is the HOLD-th straight outing at LINE or more, from WINDOW pitches on. It says the mix is
different now, not that the change will last or that the pitcher is better for it.

--validate scores that rule and its neighbors on every pair of back-to-back seasons, by the mix
after the alert (README, Pitch Mix Changes).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = {"FF": "Four-Seamer", "SI": "Sinker", "FC": "Cutter", "SL": "Slider", "ST": "Sweeper",
         "CU": "Curveball", "KC": "Knuckle Curve", "CH": "Changeup", "FS": "Splitter", "SV": "Slurve",
         "FO": "Forkball", "CS": "Slow Curve", "SC": "Screwball", "KN": "Knuckleball",
         "": "Other"}  # fmt: skip
TYPES = list(NAMES)
SKIP = ["PO", "EP", "FA", "UN", "IN", "AB"]  # pitchouts, eephuses, position players, unknowns
SHAPE = ["release_speed", "hb", "ivb"]
APART = np.array([2.0, 3.0, 3.0])  # mph and inches that count as one apart
NEAR, FAR = 1.0, 1.7
BREAK, WINDOW, RESET = 2.3, 200, 0.25
LEAST = 100  # pitches on each side of a break
LAST = 500  # fewest pitches last season to judge a change by
LINE, HOLD = 0.275, 2
LEAGUE_NOISE, SHRINK = 1.6, 10  # times pure chance, and the outings it counts for
STARTER = 50  # pitches an outing


def load(paths: list[Path]) -> pd.DataFrame:
    """The pitches with a type and a shape, in the order of the pitchers' outings."""
    need = ["pitcher", "game_pk", "game_date", "pitch_type", *SHAPE]
    keep, parts = [*need, "pitcher_name", "season", "game_type"], []
    for path in paths:
        d = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        if missing := [c for c in need if c not in d]:
            raise SystemExit(f"{path} has no {', '.join(missing)}")
        parts.append(d[[c for c in keep if c in d]])
    d = pd.concat(parts, ignore_index=True)
    if "game_type" in d:  # the site's season files carry the postseason too
        d = d[d["game_type"].isna() | (d["game_type"] == "R")]
    kind = d["pitch_type"].astype("object")
    d = d[kind.notna() & ~kind.isin(SKIP) & d[SHAPE].notna().all(axis=1)].copy()
    d["game_date"] = pd.to_datetime(d["game_date"])
    if "season" not in d:
        d["season"] = d["game_date"].dt.year
    if "pitcher_name" not in d:
        d["pitcher_name"] = d["pitcher"].astype(str)
    kind = d["pitch_type"].astype("object")
    d["k"] = kind.map({t: i for i, t in enumerate(TYPES)}).fillna(len(TYPES) - 1).astype(int)
    return d.sort_values(["season", "pitcher", "game_date", "game_pk"], kind="stable")


@dataclass
class Season:
    """A pitcher-season's pitches by type, summed up to each outing (row 0 is before the first)."""

    pitcher: int
    name: str
    year: int
    dates: pd.DatetimeIndex
    count: np.ndarray  # outings + 1 x types
    shape: np.ndarray  # ... x velocity, horizontal and vertical break, summed over the pitches

    @property
    def thrown(self) -> np.ndarray:
        return self.count.sum(1)

    @property
    def starter(self) -> bool:
        return self.thrown[-1] / len(self.dates) >= STARTER

    def part(self, a: int = 0, b: int = -1) -> tuple[np.ndarray, np.ndarray]:
        """Usage and mean shape over the outings after the a-th, through the b-th."""
        n = self.count[b] - self.count[a]
        return n / n.sum(), (self.shape[b] - self.shape[a]) / np.where(n > 0, n, np.nan)[:, None]


def seasons(df: pd.DataFrame) -> dict[tuple[int, int], Season]:
    """Every pitcher-season, by pitcher and year."""
    out, kinds = {}, len(TYPES)
    for (year, pitcher), g in df.groupby(["season", "pitcher"], sort=False):
        outing = g["game_pk"].ne(g["game_pk"].shift()).cumsum().to_numpy()
        cell, size = outing * kinds + g["k"].to_numpy(), (outing[-1] + 1) * kinds
        total = [np.bincount(cell, weights=w, minlength=size).reshape(-1, kinds).cumsum(0)
                 for w in (np.ones(len(g)), *g[SHAPE].to_numpy(float).T)]  # fmt: skip
        dates = pd.DatetimeIndex(g["game_date"].groupby(outing).first())
        out[int(pitcher), int(year)] = Season(int(pitcher), str(g["pitcher_name"].iloc[-1]), int(year),
                                              dates, total[0], np.stack(total[1:], -1))  # fmt: skip
    return out


# ---- mix moved ------------------------------------------------------------------------------
def moved(now: tuple[np.ndarray, np.ndarray], then: tuple[np.ndarray, np.ndarray]) -> float:
    """Share of pitches that went to a different pitch type, from two (usage, shape) pairs."""
    up, down = (now[0] - then[0]).clip(0), (then[0] - now[0]).clip(0)
    total, same = up.sum(), 0.0
    pairs = [(np.sqrt((((now[1][a] - then[1][b]) / APART) ** 2).sum()), a, b)
             for a in np.flatnonzero(up > 0.01) for b in np.flatnonzero(down > 0.01)]  # fmt: skip
    for apart, a, b in sorted(pairs):
        if apart >= FAR:
            break
        m = min((FAR - apart) / (FAR - NEAR), 1) * min(up[a], down[b])
        up[a], down[b], same = up[a] - m, down[b] - m, same + m
    return total - same


def noise(last: Season) -> float:
    """How many times pure chance the mix varied between a season's outings, shrunk to the league."""
    n, use = np.diff(last.count, axis=0), last.part()[0]
    n, use = n[:, use > 0.02], use[use > 0.02]
    expected = np.diff(last.thrown)[:, None] * use
    chi = ((n - expected) ** 2 / expected).sum() / max((len(n) - 1) * (len(use) - 1), 1)
    return (chi * len(n) + LEAGUE_NOISE * SHRINK) / (len(n) + SHRINK)


def track(now: Season, last: Season) -> tuple[np.ndarray, np.ndarray]:
    """After each outing: mix moved, and how many outings came before the stretch it averages."""
    then, spread, thrown, count = last.part(), noise(last), now.thrown, now.count
    out, starts, start = [], [], 0
    for e in range(1, len(thrown)):
        t = np.arange(start + 1, e)
        before, after = thrown[t] - thrown[start], thrown[e] - thrown[t]
        ok = (before >= LEAST) & (after >= LEAST)
        t, before, after = t[ok], before[ok], after[ok]
        gap = np.abs((count[t] - count[start]) / before[:, None] - (count[e] - count[t]) / after[:, None])
        z = gap.sum(1) / 2 / np.sqrt(spread * (1 / before + 1 / after))
        if len(z) and z.max() > BREAK:
            start = int(t[z.argmax()])
        elif thrown[e] >= WINDOW:
            lately = int(np.searchsorted(thrown, thrown[e] - WINDOW, side="right")) - 1
            if (lately > start and moved(now.part(lately, e), then) >= RESET
                    and moved(now.part(start, e), then) < RESET):  # fmt: skip
                start = lately
        out.append(moved(now.part(start, e), then))
        starts.append(start)
    return np.array(out), np.array(starts)


def alert(mix: np.ndarray, thrown: np.ndarray, line: float = LINE, hold: int = HOLD) -> int | None:
    """The outing (from 0) that sets off the alert. ``thrown`` is the pitches through each outing."""
    run = 0
    for i, over in enumerate((mix >= line) & (thrown >= WINDOW)):
        run = run + 1 if over else 0
        if run == hold:
            return i
    return None


# ---- the list -------------------------------------------------------------------------------
def changes(now: np.ndarray, then: np.ndarray, top: int = 3) -> str:
    """The biggest usage changes, in words."""
    order = np.argsort(-np.abs(now - then), kind="stable")[:top]
    return "; ".join(f"{NAMES[TYPES[k]]} {100 * then[k]:.0f}% to {100 * now[k]:.0f}%" for k in order)


def alerts(book: dict[tuple[int, int], Season], year: int, least_last: int, least: int) -> pd.DataFrame:
    """One row per pitcher whose mix set off the alert in ``year``, by date."""
    rows = []
    for (pitcher, y), now in book.items():
        last = book.get((pitcher, year - 1))
        if y != year or last is None or last.thrown[-1] < least_last or now.thrown[-1] < least:
            continue
        mix, starts = track(now, last)
        i = alert(mix, now.thrown[1:])
        if i is None:
            continue
        rows.append({
            "Pitcher": now.name, "MLBAM ID": pitcher, "Role": "Starter" if now.starter else "Reliever",
            "Alert Date": now.dates[i].date(), "Outing": i + 1, "Pitches Thrown": int(now.thrown[i + 1]),
            "Mix Moved at Alert (%)": round(100 * mix[i], 1), "Mix Moved Now (%)": round(100 * mix[-1], 1),
            f"Biggest Changes, {year - 1} to Alert": changes(now.part(starts[i], i + 1)[0], last.part()[0]),
        })  # fmt: skip
    return pd.DataFrame(rows).sort_values(["Alert Date", "Pitcher"]) if rows else pd.DataFrame()


def validate(book: dict[tuple[int, int], Season], least: int) -> pd.DataFrame:
    """The alert's rule and its neighbors, by what the mix did after it.

    lasted: 20% or more moved over the rest of the season, where that is WINDOW pitches or more
    caught: of the real changes, 25% or more over the season or from some point through its end
            (400 or more pitches), so a 25% line catches nearly all of them by construction
    """
    runs = []
    for (pitcher, year), now in book.items():
        last = book.get((pitcher, year - 1))
        if last is None or min(now.thrown[-1], last.thrown[-1]) < least:
            continue
        left = now.thrown[-1] - now.thrown
        rest = np.array([moved(now.part(e), last.part()) if n >= WINDOW else np.nan
                         for e, n in enumerate(left)])  # fmt: skip
        real = rest[0] >= 0.25 or bool((rest[left >= 400] >= 0.25).any())
        runs.append((track(now, last)[0], now.thrown[1:], rest[1:], real))
    rows = []
    for line in (0.25, 0.275, 0.30):
        for hold in (1, 2, 3):
            at = [alert(mix, thrown, line, hold) for mix, thrown, _, _ in runs]
            after = np.array([r[2][i] for r, i in zip(runs, at) if i is not None])
            rows.append({"line": line, "outings": hold, "pitchers": len(runs), "alerts": len(after),
                         "lasted": np.mean(after[~np.isnan(after)] >= 0.20),
                         "caught": np.mean([i is not None for r, i in zip(runs, at) if r[3]])})  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path, nargs="+", help="statfast-format pitches: a season and the one before")
    ap.add_argument("--out", type=Path, help="the alert list (.csv)")
    ap.add_argument("--season", type=int, help="default: the latest in the files")
    ap.add_argument("--min-last", type=int, default=LAST, help=f"fewest pitches last season (default {LAST})")
    ap.add_argument("--min", type=int, default=WINDOW, help=f"fewest pitches this season (default {WINDOW})")
    ap.add_argument("--validate", action="store_true", help="test the rule on back-to-back seasons")
    a = ap.parse_args()
    if not (a.out or a.validate):
        ap.error("nothing to do: pass --out or --validate")
    df = load(a.data)
    year = a.season or int(df["season"].max())
    if year - 1 not in set(df["season"]):
        ap.error(f"{year} needs {year - 1}'s pitches too")
    book = seasons(df)
    if a.out:
        out = alerts(book, year, a.min_last, a.min)
        out.to_csv(a.out, index=False, encoding="utf-8-sig")
        print(f"{len(out):,} alerts in {year} -> {a.out}")
    if a.validate:
        print(validate(book, a.min_last).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
