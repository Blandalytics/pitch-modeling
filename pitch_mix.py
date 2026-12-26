"""Pitchers whose pitch mix has changed from their own earlier mix, pitch by pitch, and the alert list.

    python pitch_mix.py statfast_2025.parquet statfast_2026.parquet --out mix_alerts_2026.csv
    python pitch_mix.py statfast_2023.parquet ... statfast_2026.parquet --validate

The difference between two mixes is the share of pitches that went to a different pitch type: half
the summed usage differences, less what only changed its label. Usage lost by one type and gained by
another of the same shape is the same pitch: in full up to NEAR apart, not at all from FAR, and in
part between, so a pitch near the line doesn't flip back and forth. The 90th percentile of how far a
type drifts from one season to the next, 1.34, is about midway.

The earlier mix is everything the pitcher threw before in the season, with last season's mix counted
as the first PRIOR pitches of it, so it matters early and fades. A pitcher without LEAST pitches last
season has only their own, and no line until there are WINDOW of them.

After each pitch, the line is the last WINDOW pitches against everything before them, unless a change
may have begun at the start of an outing in the last RECENT pitches: one the mix since differs from
the mix before by RESET or more, and by BREAK times its noise or over WINDOW pitches. Then it is
everything since that outing against everything before it. The noise is pure chance times how much
more than that the pitcher's mix varied between last season's outings.

The alert is the HOLD-th straight pitch at LINE or more, from WINDOW pitches on. The earlier mix is
fixed there, and the line from then on is the mix since the change, averaged back to the last time it
moved again. It only ever uses the pitches so far. An alert says the mix is different now, not that
the change will last or that the pitcher is better for it.

--validate scores that rule and its neighbors by the mix after the alert (README, Pitch Mix Changes).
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
RECENT = 600  # pitches before a change that never reached the alert is let go
PRIOR = 200  # pitches last season's mix counts for
LEAST = 100  # pitches to judge a mix by
LINE, HOLD = 0.275, 75
LEAGUE_NOISE, SHRINK = 1.6, 10  # times pure chance, and the outings it counts for
STARTER = 50  # pitches an outing


def load(paths: list[Path]) -> pd.DataFrame:
    """The pitches with a type and a shape, in the order they were thrown."""
    need = ["pitcher", "game_pk", "game_date", "at_bat_index", "pitch_number", "pitch_type", *SHAPE]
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
    order = ["season", "pitcher", "game_date", "game_pk", "at_bat_index", "pitch_number"]
    return d.sort_values(order, kind="stable")


Mix = tuple[np.ndarray, np.ndarray]  # pitches by type, and their shape summed: a row, or one a mix


@dataclass
class Season:
    """A pitcher-season's pitches, in order."""

    pitcher: int
    name: str
    year: int
    dates: pd.DatetimeIndex  # of each outing
    ends: np.ndarray  # pitches thrown before each outing, and in all
    k: np.ndarray  # each pitch's type
    x: np.ndarray  # ... and its velocity, horizontal and vertical break

    @property
    def n(self) -> int:
        return len(self.k)

    @property
    def starter(self) -> bool:
        return self.n / len(self.dates) >= STARTER

    def outing(self, pitch: int) -> int:
        """The outing (from 0) of the pitch-th pitch of the season (from 1)."""
        return int(np.searchsorted(self.ends, pitch)) - 1

    def part(self, a: int = 0, b: int | None = None) -> Mix:
        """The mix of the pitches after the a-th, through the b-th."""
        k, x = self.k[a:b], self.x[a:b]
        return (np.bincount(k, minlength=len(TYPES)).astype(float),
                np.stack([np.bincount(k, weights=w, minlength=len(TYPES)) for w in x.T], -1))  # fmt: skip

    def running(self) -> Mix:
        """The mix through each pitch (row 0 is before the first)."""
        count, shape = np.zeros((self.n + 1, len(TYPES))), np.zeros((self.n + 1, len(TYPES), len(SHAPE)))
        at = np.arange(1, self.n + 1)
        count[at, self.k], shape[at, self.k] = 1, self.x
        return count.cumsum(0), shape.cumsum(0)


def seasons(df: pd.DataFrame) -> dict[tuple[int, int], Season]:
    """Every pitcher-season, by pitcher and year."""
    out = {}
    for (year, pitcher), g in df.groupby(["season", "pitcher"], sort=False):
        first = np.flatnonzero(g["game_pk"].ne(g["game_pk"].shift()))
        out[int(pitcher), int(year)] = Season(
            int(pitcher), str(g["pitcher_name"].iloc[-1]), int(year), pd.DatetimeIndex(g["game_date"].iloc[first]),
            np.append(first, len(g)), g["k"].to_numpy(), g[SHAPE].to_numpy(float))  # fmt: skip
    return out


def before(book: dict[tuple[int, int], Season], now: Season) -> Season | None:
    """The pitcher's last season, if there was enough of it to go by."""
    last = book.get((now.pitcher, now.year - 1))
    return last if last is not None and last.n >= LEAST else None


# ---- the difference between mixes -----------------------------------------------------------
def moved(now: Mix, then: Mix) -> np.ndarray:
    """Share of pitches that went to a different pitch type, row by row (or every row from one)."""
    (n, s), (m, r) = ((np.atleast_2d(c), z.reshape(-1, *z.shape[-2:])) for c, z in (now, then))
    use, was = n / n.sum(1, keepdims=True), m / m.sum(1, keepdims=True)
    up, down = (use - was).clip(0), (was - use).clip(0)
    total, rows = up.sum(1), np.arange(len(up))
    gain, loss = np.flatnonzero((up > 0.01).any(0)), np.flatnonzero((down > 0.01).any(0))
    if not len(gain) or not len(loss):
        return total
    up, down = up[:, gain], down[:, loss]
    s, r = (z / np.where(c > 0, c, np.nan)[..., None] for c, z in ((n, s), (m, r)))
    apart = np.zeros((len(up), len(gain), len(loss)))
    for i, unit in enumerate(APART):
        apart += ((s[..., i][:, gain, None] - r[..., i][:, None, loss]) / unit) ** 2
    apart = np.sqrt(apart)
    pairs = (up[:, :, None] > 0.01) & (down[:, None] > 0.01) & (apart < FAR)
    apart = np.where(pairs, apart, np.inf).reshape(len(up), -1)
    order = apart.argsort(1)
    for j in range(int(pairs.sum((1, 2)).max())):  # the closest pair first
        a, b = np.divmod(order[:, j], len(loss))
        credit = ((FAR - apart[rows, order[:, j]]) / (FAR - NEAR)).clip(0, 1)
        same = credit * np.minimum(up[rows, a], down[rows, b])
        up[rows, a] -= same
        down[rows, b] -= same
        total = total - same
    return total


def noise(last: Season | None) -> float:
    """How many times pure chance the mix varied between a season's outings, shrunk to the league."""
    if last is None:
        return LEAGUE_NOISE
    n = np.add.reduceat(np.eye(len(TYPES))[last.k], last.ends[:-1])
    use = n.sum(0) / last.n
    n, use, thrown = n[:, use > 0.02], use[use > 0.02], np.diff(last.ends)
    expected = thrown[:, None] * use
    chi = ((n - expected) ** 2 / expected).sum() / max((len(n) - 1) * (len(use) - 1), 1)
    return (chi * len(n) + LEAGUE_NOISE * SHRINK) / (len(n) + SHRINK)


def splits(count: np.ndarray, looks: np.ndarray, t: np.ndarray, was: np.ndarray, spread: float) -> Mix:
    """Usage since each outing start ``t``, at each look, against the mix before it, ``was``.

    Returns the difference, before any credit for shape, and how many times its noise that is. Both
    are looks x starts, and 0 with fewer than LEAST pitches since.
    """
    since, size = looks[:, None] - t, was.sum(1)
    ok = since >= LEAST
    since = np.where(ok, since, 1)
    gap = np.zeros(ok.shape)
    for k in np.flatnonzero((count[-1] > 0) | (was > 0).any(0)):
        gap += np.abs((count[looks, k][:, None] - count[t, k]) / since - was[:, k] / size)
    gap = np.where(ok, gap / 2, 0)
    return gap, gap / np.sqrt(spread * (1 / size + 1 / since))


# ---- the line -------------------------------------------------------------------------------
def search(now: Season, last: Season | None) -> tuple[np.ndarray, np.ndarray]:
    """After each pitch, before any alert: the difference, and the pitches before the change it is
    measured from (-1 if it is only the last WINDOW pitches)."""
    count, shape = now.running()
    looks = np.arange(1, now.n + 1)
    out, starts = np.full(now.n, np.nan), np.full(now.n, -1)
    prior, held = 0, (np.zeros(count.shape[1]), np.zeros(shape.shape[1:]))
    if last is not None:
        prior = min(PRIOR, last.n)
        held = tuple(prior * z / last.n for z in last.part())

    t = now.ends[:-1]
    t = t[t + prior >= WINDOW]
    if len(t):
        gap, z = splits(count, looks, t, count[t] + held[0], noise(last))
        since = looks[:, None] - t
        i, j = np.nonzero((gap >= RESET) & (since <= RECENT) & ((z > BREAK) | (since >= WINDOW)))
        if len(i):
            e, a, z = looks[i], t[j], z[i, j]
            mix = moved((count[e] - count[a], shape[e] - shape[a]), (count[a] + held[0], shape[a] + held[1]))
            i, a, z, mix = (v[mix >= RESET] for v in (i, a, z, mix))
            for rows in np.split(np.arange(len(i)), np.flatnonzero(np.diff(i)) + 1):
                if len(rows):  # stay with the last pitch's start while it still holds
                    look = i[rows[0]]
                    same = rows[a[rows] == starts[look - 1]] if look else rows[:0]
                    best = same[0] if len(same) else rows[z[rows].argmax()]
                    out[look], starts[look] = mix[best], a[best]

    a = np.maximum(looks - WINDOW, 0)
    rest = (starts < 0) & (a + prior >= WINDOW) & (looks >= LEAST)
    if rest.any():
        e, a = looks[rest], a[rest]
        out[rest] = moved((count[e] - count[a], shape[e] - shape[a]), (count[a] + held[0], shape[a] + held[1]))
    return out, starts


def alert(mix: np.ndarray, line: float = LINE, hold: int = HOLD) -> int | None:
    """The pitch (from 1) that sets off the alert."""
    over = (np.nan_to_num(mix) >= line) & (np.arange(1, len(mix) + 1) >= WINDOW)
    edge = np.diff(np.concatenate([[0], over.astype(int), [0]]))
    first, end = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)
    held = first[end - first >= hold]
    return int(held[0]) + hold if len(held) else None


def began(now: Season, starts: np.ndarray, hit: int) -> int:
    """Pitches thrown before the change that set off the alert at pitch ``hit``."""
    if starts[hit - 1] >= 0:
        return int(starts[hit - 1])
    return int(now.ends[np.searchsorted(now.ends, hit - WINDOW, side="right") - 1])


def settle(now: Season, start: int, hit: int, then: Mix, spread: float) -> np.ndarray:
    """From the alert on: the mix since the change against ``then``, averaged back to its last break."""
    count, shape = now.running()
    count, shape = count[start:] - count[start], shape[start:] - shape[start]
    outings = now.ends[(now.ends >= start) & (now.ends < now.n)] - start
    looks = np.arange(hit - start, now.n - start + 1)
    lately = outings[np.searchsorted(outings, np.maximum(looks - WINDOW, 0), side="right") - 1]
    recent = moved((count[looks] - count[lately], shape[looks] - shape[lately]), then)
    out, i, a = np.empty(len(looks)), 0, 0
    while i < len(looks):
        e = looks[i:]
        mix = moved((count[e] - count[a], shape[e] - shape[a]), then)
        t = outings[outings >= a + LEAST]
        z = splits(count, e, t, count[t] - count[a], spread)[1]
        broke = z.max(1, initial=0) > BREAK
        drift = (lately[i:] > a) & (recent[i:] >= RESET) & (mix < RESET)
        stop = np.flatnonzero(broke | drift)
        if not len(stop):
            out[i:] = mix
            break
        j = stop[0]
        out[i : i + j] = mix[:j]
        a = t[z[j].argmax()] if broke[j] else lately[i + j]
        out[i + j] = moved((count[e[j]] - count[a], shape[e[j]] - shape[a]), then)[0]
        i += j + 1
    return out


def track(now: Season, last: Season | None) -> tuple[np.ndarray, int | None, int | None]:
    """The line after each pitch, the alert's pitch, and the pitches before the change it found."""
    mix, starts = search(now, last)
    hit = alert(mix)
    if hit is None:
        return mix, None, None
    start, prior = began(now, starts, hit), min(PRIOR, last.n) if last else 0
    then = now.part(0, start)
    if last:
        then = tuple(z + prior * y / last.n for z, y in zip(then, last.part()))
    mix[hit - 1 :] = settle(now, start, hit, then, noise(last))
    return mix, hit, start


def earlier(now: Season, last: Season | None, start: int) -> Season | None:
    """Last season if the change was there from the start of this one, None if it began during it."""
    return last if start < WINDOW else None


# ---- the list -------------------------------------------------------------------------------
def changes(now: Mix, then: Mix, top: int = 3) -> str:
    """The biggest usage changes, in words."""
    use, was = (100 * m[0] / m[0].sum() for m in (now, then))
    order = np.argsort(-np.abs(use - was), kind="stable")[:top]
    return "; ".join(f"{NAMES[TYPES[k]]} {was[k]:.0f}% to {use[k]:.0f}%" for k in order)


def alerts(book: dict[tuple[int, int], Season], year: int, least: int) -> pd.DataFrame:
    """One row per pitcher whose mix set off the alert in ``year``, by date."""
    rows = []
    for (pitcher, y), now in book.items():
        if y != year or now.n < least:
            continue
        last = before(book, now)
        mix, hit, start = track(now, last)
        if hit is None:
            continue
        i, old = now.outing(hit), earlier(now, last, start)
        rows.append({
            "Pitcher": now.name, "MLBAM ID": pitcher, "Role": "Starter" if now.starter else "Reliever",
            "Alert Date": now.dates[i].date(), "Outing": i + 1, "Pitches Thrown": hit,
            "Changed From": f"{year - 1}" if old else f"Earlier in {year}",
            "Change Began": now.dates[now.outing(start + 1)].date(),
            "Difference at Alert (%)": round(100 * mix[hit - 1], 1), "Difference Now (%)": round(100 * mix[-1], 1),
            "Biggest Changes, Before to Alert": changes(now.part(start, hit), old.part() if old else now.part(0, start)),
        })  # fmt: skip
    return pd.DataFrame(rows).sort_values(["Alert Date", "Pitcher"]) if rows else pd.DataFrame()


def validate(book: dict[tuple[int, int], Season], least: int) -> pd.DataFrame:
    """The alert's rule and its neighbors, by what the mix did after it.

    lasted: 20% or more from the mix before the change over the rest of the season, where that is
            WINDOW pitches or more
    caught: of the real changes, 25% or more from last season's mix over the season (500 or more
            pitches last season), or from the mix before some outing through the end (400 or more
            pitches on each side)
    midseason: the same, of the second kind only
    """
    runs, first = [], min(y for _, y in book)
    for (_, year), now in book.items():
        if year == first or now.n < least:
            continue
        last = before(book, now)
        opened = last is not None and last.n >= 500 and moved(now.part(), last.part())[0] >= 0.25
        sides = [t for t in now.ends if t >= 400 and now.n - t >= 400]
        during = any(moved(now.part(t), now.part(0, t))[0] >= 0.25 for t in sides)
        runs.append((now, last, *search(now, last), opened or during, during))
    rows = []
    for line in (0.25, 0.275, 0.30):
        for hold in (50, 75, 100):
            hits, after = [], []
            for now, last, mix, starts, _, _ in runs:
                hits.append(hit := alert(mix, line, hold))
                if hit is not None and now.n - hit >= WINDOW:
                    start = began(now, starts, hit)
                    then = earlier(now, last, start)
                    after.append(moved(now.part(hit), then.part() if then else now.part(0, start))[0])
            got = np.array([hit is not None for hit in hits])
            real, during = (np.array([r[i] for r in runs]) for i in (4, 5))
            rows.append({"line": line, "pitches": hold, "pitchers": len(runs), "alerts": got.sum(),
                         "lasted": np.mean(np.array(after) >= 0.20), "caught": got[real].mean(),
                         "midseason": got[during].mean()})  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path, nargs="+", help="statfast-format pitches: a season and the one before")
    ap.add_argument("--out", type=Path, help="the alert list (.csv)")
    ap.add_argument("--season", type=int, help="default: the latest in the files")
    ap.add_argument("--min", type=int, default=WINDOW, help=f"fewest pitches this season (default {WINDOW})")
    ap.add_argument("--validate", action="store_true", help="test the rule on every season but the first")
    a = ap.parse_args()
    if not (a.out or a.validate):
        ap.error("nothing to do: pass --out or --validate")
    df = load(a.data)
    year = a.season or int(df["season"].max())
    if year - 1 not in set(df["season"]):
        ap.error(f"{year} needs {year - 1}'s pitches too")
    book = seasons(df)
    if a.out:
        out = alerts(book, year, a.min)
        out.to_csv(a.out, index=False, encoding="utf-8-sig")
        print(f"{len(out):,} alerts in {year} -> {a.out}")
    if a.validate:
        print(validate(book, max(a.min, 500)).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
