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

After each outing, the season so far is split wherever the mix changed, by PELT's penalized likelihood:
a change has to make the pitches more likely by more than PENALTY, once divided by the noise. The noise
is how many times pure chance the pitcher's mix varied between last season's outings; taking pitches
as independent finds changes in most seasons. Last season is the first stretch, so a season can be
different from its first pitch.

The line is everything since the latest change against everything before it, or without one the last
WINDOW pitches. It is regressed for the pitches it is of, as if REGRESS more had shown no difference:
a difference of 29% over 400 pitches, or 36% over 200, is 22.5%.

The alert is the first outing with a change that ends at LINE or more, from WINDOW pitches on. The mix
since that change is then the earlier mix, last season no longer counts, and the search starts over, so
a season can have more than one. It only ever uses the pitches so far. An alert says the mix is
different now, not that the change will last or that the pitcher is better for it.

The line as drawn leaves out what the search only touched on: a possible change that came and went
within BLIP pitches, unless it set off the alert, and a line since the last alert of under DRAWN.

--validate scores that rule and its neighbors by the mix after the alert, then the alerts after a
pitcher's first (README, Pitch Mix Changes).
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
WINDOW = 200
PRIOR = 200  # pitches last season's mix counts for
LEAST = 100  # pitches to judge a mix by
PENALTY = 50  # what a change must add to the log-likelihood, doubled and over the noise, to be one
LINE, REGRESS = 0.225, 120  # the alert's difference, and the pitches of no difference it is regressed by
BLIP, DRAWN = 50, 100
LEAGUE_NOISE, SHRINK = 1.6, 10  # times pure chance, and the outings it counts for
STARTER = 50  # pitches an outing


def load(paths: list[Path]) -> pd.DataFrame:
    """The pitches with a type and a shape, in the order they were thrown."""
    need = ["pitcher", "game_pk", "game_date", "at_bat_index", "pitch_number", "pitch_type", *SHAPE]
    keep, parts = [*need, "pitcher_name", "season", "game_type", "p_throws", "release_spin_rate"], []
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

    def since(self, pitch: int, order: np.ndarray | None = None) -> Season:
        """The season from an outing's start on, with its outings in another ``order`` if there is one."""
        first = int(np.searchsorted(self.ends, pitch))
        ends, k, x = self.ends[first:] - pitch, self.k[pitch:], self.x[pitch:]
        if order is not None:
            at = np.concatenate([np.arange(ends[i], ends[i + 1]) for i in order])
            ends, k, x = np.append(0, np.diff(ends)[order].cumsum()), k[at], x[at]
        return Season(self.pitcher, self.name, self.year, self.dates[first:], ends, k, x)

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


def splits(now: Season, last: Season | None, spread: float, penalty: float = PENALTY) -> np.ndarray:
    """After each outing, the pitches before the latest change in the best split of the season so far.

    -1 is no change, and 0 a change from last season. The split is PELT's: the one whose stretches,
    LEAST pitches or more, are the likeliest once each change has cost ``penalty``. Seasons are short
    enough to try every split, so nothing is pruned.
    """
    count = now.running()[0][now.ends] / spread
    size, first = now.ends.astype(float), 0
    if last is not None:  # one stretch before the season
        count, size, first = np.vstack([0 * count[0], count + last.part()[0] / spread]), np.append(-np.inf, size), 1
    cost, back = np.full(len(count), np.inf), np.zeros(len(count), int)
    cost[0], out = 0, np.full(len(count), -1)
    for j in range(1, len(count)):
        i = np.flatnonzero(size[j] - size[:j] >= LEAST)
        if not len(i):
            continue
        n = count[j] - count[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            fit = np.where(n > 0, n * np.log(n / n.sum(1, keepdims=True)), 0).sum(1)
        total = cost[i] + penalty * (i > 0) - 2 * fit
        cost[j], back[j] = total.min(), i[total.argmin()]
        if back[j] > 0:
            out[j] = now.ends[back[j] - first]
    return out[first:]


# ---- the line -------------------------------------------------------------------------------
def search(
    now: Season, last: Season | None, spread: float, penalty: float = PENALTY
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """After each pitch, before any alert: the difference, the pitches before the change it is measured
    from (-1 if it is only the last WINDOW pitches), and what it is for the last WINDOW either way."""
    count, shape = now.running()
    looks = np.arange(1, now.n + 1)
    prior, held = 0, (np.zeros(count.shape[1]), np.zeros(shape.shape[1:]))
    if last is not None:
        prior = min(PRIOR, last.n)
        held = tuple(prior * z / last.n for z in last.part())

    def gap(e: np.ndarray, a: np.ndarray) -> np.ndarray:
        since = (count[e] - count[a], shape[e] - shape[a])
        return moved(since, (count[a] + held[0], shape[a] + held[1])) * (e - a) / (e - a + REGRESS)

    # an outing goes by the split before it, until it is over
    found = splits(now, last, spread, penalty)
    starts = np.repeat(found[:-1], np.diff(now.ends))
    starts[now.ends[1:] - 1] = found[1:]
    starts[starts + prior < LEAST] = -1

    a = np.maximum(looks - WINDOW, 0)
    ok, lately = (a + prior >= WINDOW) & (looks >= LEAST), np.full(now.n, np.nan)
    if ok.any():
        lately[ok] = gap(looks[ok], a[ok])
    out, split = lately.copy(), starts >= 0
    if split.any():
        out[split] = gap(looks[split], starts[split])
    return out, starts, lately


def alert(now: Season, mix: np.ndarray, starts: np.ndarray, line: float = LINE, after: int = 0) -> int | None:
    """The pitch (from 1) that sets off the alert: the last of the first outing, past ``after``, to do so."""
    ends = now.ends[1:]
    hits = ends[(ends >= WINDOW) & (ends > after) & (starts[ends - 1] >= 0) & (mix[ends - 1] >= line)]
    return int(hits[0]) if len(hits) else None


def steady(mix: np.ndarray, starts: np.ndarray, lately: np.ndarray, hit: int | None) -> np.ndarray:
    """The line without the possible changes that came and went, except one that set off the alert."""
    mix = mix.copy()
    edge = np.diff(np.concatenate([[0], (starts >= 0).astype(int), [0]]))
    for a, b in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)):
        if b - a < BLIP and not (hit and a < hit <= b):
            mix[a:b] = lately[a:b]
    return mix


def track(now: Season, last: Season | None) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """The line after each pitch, and each change: the alert's pitch, and the pitches before it began."""
    line, found, spread = np.full(now.n, np.nan), [], noise(last)
    season, start, done = now, 0, 0
    while True:
        mix, starts, lately = search(season, None if found else last, spread)
        hit = alert(season, mix, starts, after=done - start)
        drawn = steady(mix, starts, lately, hit)[done - start : hit]
        if hit or not found or (~np.isnan(drawn)).sum() >= DRAWN:
            line[done : done + len(drawn)] = drawn
        if hit is None:
            return line, found
        start, done = start + int(starts[hit - 1]), start + hit
        found.append((done, start))
        season = now.since(start)


def earlier(now: Season, last: Season | None, start: int) -> Season | None:
    """Last season if the change was there from the start of this one, None if it began during it."""
    return last if start < WINDOW else None


def phases(now: Season, last: Season | None, found: list[tuple[int, int]]) -> list[Mix]:
    """The mix before the first change, and since each one until the next."""
    starts = [start for _, start in found]
    old = earlier(now, last, starts[0])
    first = old.part() if old else now.part(0, starts[0])
    return [first, *(now.part(a, b) for a, b in zip(starts, [*starts[1:], None]))]


# ---- the list -------------------------------------------------------------------------------
def changes(now: Mix, then: Mix, top: int = 3) -> str:
    """The biggest usage changes, in words."""
    use, was = (100 * m[0] / m[0].sum() for m in (now, then))
    order = np.argsort(-np.abs(use - was), kind="stable")[:top]
    return "; ".join(f"{NAMES[TYPES[k]]} {was[k]:.0f}% to {use[k]:.0f}%" for k in order)


def alerts(book: dict[tuple[int, int], Season], year: int, least: int) -> pd.DataFrame:
    """One row per change that set off the alert in ``year``, by date."""
    rows = []
    for (pitcher, y), now in book.items():
        if y != year or now.n < least:
            continue
        last = before(book, now)
        _, found = track(now, last)
        mixes = phases(now, last, found) if found else []
        for i, (hit, start) in enumerate(found):
            at = now.outing(hit)
            rows.append({
                "Pitcher": now.name, "MLBAM ID": pitcher, "Role": "Starter" if now.starter else "Reliever",
                "Change": i + 1, "Alert Date": now.dates[at].date(), "Outing": at + 1, "Pitches Thrown": hit,
                "Changed From": f"{year - 1}" if not i and earlier(now, last, start) else f"Earlier in {year}",
                "Change Began": now.dates[now.outing(start + 1)].date(),
                "Difference at Alert (%)": round(100 * moved(now.part(start, hit), mixes[i])[0], 1),
                "Difference Since (%)": round(100 * moved(mixes[i + 1], mixes[i])[0], 1),
                "Biggest Changes, Before to Alert": changes(now.part(start, hit), mixes[i]),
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
    shuffled: pitchers with an alert when their outings are in random order, without a last season
    """
    rng, runs, first = np.random.default_rng(0), [], min(y for _, y in book)
    for (_, year), now in book.items():
        if year == first or now.n < least:
            continue
        last = before(book, now)
        opened = last is not None and last.n >= 500 and moved(now.part(), last.part())[0] >= 0.25
        sides = [t for t in now.ends if t >= 400 and now.n - t >= 400]
        during = any(moved(now.part(t), now.part(0, t))[0] >= 0.25 for t in sides)
        runs.append((now, last, now.since(0, rng.permutation(len(now.dates))), opened or during, during))
    real, during = (np.array([r[i] for r in runs]) for i in (3, 4))
    rows = []
    for penalty in (30, 50, 80):
        lines = [search(now, last, noise(last), penalty)[:2] for now, last, *_ in runs]
        mixed = [search(r[2], None, LEAGUE_NOISE, penalty)[:2] for r in runs]
        for line in (0.20, 0.225, 0.25):
            hits, after = [], []
            for (now, last, *_), (mix, starts) in zip(runs, lines):
                hits.append(hit := alert(now, mix, starts, line))
                if hit is not None and now.n - hit >= WINDOW:
                    start = int(starts[hit - 1])
                    then = earlier(now, last, start)
                    after.append(moved(now.part(hit), then.part() if then else now.part(0, start))[0])
            got = np.array([hit is not None for hit in hits])
            rows.append({"penalty": penalty, "line": line, "pitchers": len(runs), "alerts": got.sum(),
                         "lasted": np.mean(np.array(after) >= 0.20), "caught": got[real].mean(),
                         "midseason": got[during].mean(),
                         "shuffled": np.mean([alert(r[2], *m, line) is not None for r, m in zip(runs, mixed)])})  # fmt: skip
    return pd.DataFrame(rows)


def validate_later(book: dict[tuple[int, int], Season], least: int, shuffles: int = 20) -> pd.DataFrame:
    """The alerts after a pitcher's first, where 500 or more pitches came after that change began.

    lasted and caught are validate's, from the mix since the first change, with 300 or more pitches on
    each side of a real one. shuffled is how often there is an alert with those outings in random
    order, when there is no change to find but the pitcher's usual variation is all there.
    """
    rng, first, runs = np.random.default_rng(0), min(y for _, y in book), []
    for (_, year), now in book.items():
        if year == first or now.n < least:
            continue
        last = before(book, now)
        _, found = track(now, last)
        if not found or now.n - found[0][1] < 500:
            continue
        done, start = found[0]
        rest, spread, after = now.since(start), noise(last), np.nan
        if len(found) > 1 and now.n - found[1][0] >= WINDOW:
            after = moved(now.part(found[1][0]), now.part(start, found[1][1]))[0]
        sides = [t for t in rest.ends if t >= 300 and rest.n - t >= 300]
        real = any(moved(rest.part(t), rest.part(0, t))[0] >= 0.25 for t in sides)
        mixed = []
        for _ in range(shuffles):
            order = now.since(start, rng.permutation(len(rest.dates)))
            mixed.append(alert(order, *search(order, None, spread)[:2], after=done - start))
        runs.append((len(found) > 1, after, real, np.mean([hit is not None for hit in mixed])))
    again, after, real, shuffled = (np.array(v) for v in zip(*runs))
    return pd.DataFrame([{"pitchers": len(runs), "alerted again": again.sum(), "rate": again.mean(),
                          "shuffled": shuffled.mean(), "lasted": (after[~np.isnan(after)] >= 0.20).mean(),
                          "of": (~np.isnan(after)).sum(), "caught": again[real].mean(), "real": real.sum()}])  # fmt: skip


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
        who = out["MLBAM ID"].nunique() if len(out) else 0
        print(f"{len(out):,} alerts for {who:,} pitchers in {year} -> {a.out}")
    if a.validate:
        print(validate(book, max(a.min, 500)).round(3).to_string(index=False))
        print(validate_later(book, max(a.min, 500)).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
