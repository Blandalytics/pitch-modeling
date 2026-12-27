"""Which pitches changed: a pitch type's velocity, movement or spin against its own earlier version.

    python pitch_shape.py statfast_2025.parquet statfast_2026.parquet --out pitch_alerts_2026.csv
    python pitch_shape.py statfast_2023.parquet ... statfast_2026.parquet --validate

pitch_mix.py finds a pitcher throwing different pitches. This finds the same pitch, by its label, thrown
differently. After each outing, and for each of METRICS on its own, every stretch of outings up to it is
compared with all of that pitch before the stretch, last season's included. The alert is the first time
one is CHANCE likely to be a real change of the cutoff or more, with OUTINGS outings and THROWN pitches
in it.

"Likely" allows for how much a pitch varies from pitch to pitch and from outing to outing, and for big
changes being rare, all from 2023-25. Outing to outing is most of it, so 60 pitches over six outings say
more than 60 in one. An alert on velocity also says whether the pitcher's other
pitches moved at least half as much the same way. After an alert the search starts over from the change, against the new version of
the pitch, so a pitch can have more than one. It only ever uses the outings so far.

Horizontal break is by the pitcher's hand: + is toward the arm side for both.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

import pitch_mix as pm


@dataclass(frozen=True)
class Metric:
    name: str
    unit: str
    cutoff: float  # a change this big is worth an alert
    pitch: float  # SD from pitch to pitch within an outing
    outing: float  # ... of an outing's average around the season's, beyond that
    year: float  # ... of the change from one season to the next
    places: int = 1


METRICS = {
    "release_speed": Metric("Velocity", "mph", 1.5, 1.02, 0.74, 1.03),
    "hb": Metric("Horizontal Break", "in", 2.5, 1.96, 1.20, 1.33),
    "ivb": Metric("Vertical Break", "in", 2.5, 1.96, 1.14, 1.44),
    "release_spin_rate": Metric("Spin", "rpm", 150, 86, 61, 79, 0),
}
CHANCE = 0.90
OUTINGS, THROWN = 4, 30  # the least a change is judged by
BEFORE = 50  # pitches of the type this season to compare with, without a last season
LAST = 100  # pitches of the type last season for it to count
SETTLED = 0.7  # of the cutoff: still there afterward


@dataclass
class Pitch:
    """One pitcher's season of one pitch type, by outing."""

    dates: np.ndarray
    n: np.ndarray  # thrown in each outing
    x: np.ndarray  # each outing's average, outings x METRICS


Book = dict[tuple[int, int, str], Pitch]  # by season, pitcher and type
Last = tuple[float, float]  # last season's weight and average


def load(paths: list[Path]) -> tuple[Book, pd.Series]:
    """Every pitch type's outings, and the pitchers' names."""
    d = pm.load(paths)
    if missing := [c for c in ("p_throws", "release_spin_rate") if c not in d]:
        raise SystemExit(f"the pitches have no {', '.join(missing)}")
    d["hb"] = d["hb"] * np.where(d["p_throws"].astype(str) == "L", -1, 1)
    d["type"] = d["k"].map(dict(enumerate(pm.TYPES)))
    each = d.groupby(["season", "pitcher", "type", "game_date", "game_pk"])[list(METRICS)]
    outings = each.mean()
    n, x, dates = each.size().to_numpy(), outings.to_numpy(), outings.index.get_level_values("game_date").to_numpy()
    book = {key: Pitch(dates[i], n[i], x[i])
            for key, i in outings.groupby(level=["season", "pitcher", "type"]).indices.items() if key[2]}  # fmt: skip
    return book, d.groupby("pitcher")["pitcher_name"].last()


# ---- one metric of one pitch ----------------------------------------------------------------
def weights(n: np.ndarray, m: Metric) -> np.ndarray:
    """How much each outing's average says: 1 / its variance."""
    return 1 / (m.outing**2 + m.pitch**2 / n)


def summary(n: np.ndarray, x: np.ndarray, m: Metric) -> Last | None:
    """A season's weight and average, if there was enough of the pitch to go by."""
    if n.sum() < LAST:
        return None
    w = weights(n, m)
    return w.sum(), (w * x).sum() / w.sum()


def search(n: np.ndarray, x: np.ndarray, m: Metric, last: Last | None, after: int = 0) -> tuple[int, int, float] | None:
    """The first alert past outing ``after``: its outing, the outings before the change, and what the
    metric was before it."""
    w = weights(n, m)
    size, total, thrown = (np.concatenate([[0], np.cumsum(v)]) for v in (w, w * x, n))
    held, was = last or (0.0, 0.0)
    start, look = np.triu_indices(len(n) + 1, 1)
    ok = (look > after) & (look - start >= OUTINGS) & (thrown[look] - thrown[start] >= THROWN)
    ok &= (thrown[start] >= BEFORE) | (last is not None)
    start, look = start[ok], look[ok]
    since, before = size[look] - size[start], size[start] + held
    then = (total[start] + held * was) / before
    change, error = (total[look] - total[start]) / since - then, 1 / since + 1 / before
    keep = m.year**2 / (m.year**2 + error)  # shrunk to no change
    true, sd = change * keep, np.sqrt(error * keep)
    sure = np.flatnonzero(ndtr((true - m.cutoff) / sd) + ndtr((-true - m.cutoff) / sd) >= CHANCE)
    if not len(sure):
        return None
    first = look[sure].min()
    sure = sure[look[sure] == first]
    best = sure[(np.abs(change[sure]) / np.sqrt(error[sure])).argmax()]
    return int(first), int(start[best]), float(then[best])


def track(n: np.ndarray, x: np.ndarray, m: Metric, last: Last | None) -> list[tuple[int, int, float]]:
    """Every alert: each one's search starts from the change before it, without last season."""
    found, start, done = [], 0, 0
    while hit := search(n[start:], x[start:], m, None if found else last, done - start):
        start, done = start + hit[1], start + hit[0]
        found.append((done, start, hit[2]))
    return found


def baseline(n: np.ndarray, x: np.ndarray, m: Metric, last: Last | None) -> float:
    """What search compares with: the outings before a change, and last season if there is one."""
    w, (held, was) = weights(n, m), last or (0.0, 0.0)
    return float(((w * x).sum() + held * was) / (w.sum() + held)) if len(n) or last else np.nan


def average(n: np.ndarray, x: np.ndarray) -> float:
    return float((n * x).sum() / n.sum()) if n.sum() else np.nan


def usable(pitch: Pitch, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The outings with the i-th metric measured, and where they are among them all."""
    at = np.flatnonzero(~np.isnan(pitch.x[:, i]))
    return at, pitch.n[at], pitch.x[at, i]


# ---- the list -------------------------------------------------------------------------------
def words(m: Metric, change: float) -> str:
    side = "" if m.name != "Horizontal Break" else " Arm-Side" if change > 0 else " Glove-Side"
    return f"{m.name} {abs(change) if side else change:{'' if side else '+'}.{m.places}f} {m.unit}{side}"


def others(book: Book, key: tuple[int, int, str], start: np.datetime64, end: np.datetime64, old: bool) -> float:
    """How the pitcher's other pitches' velocity changed over the same stretch, by how often they were
    thrown in it."""
    year, pitcher, kind = key
    total = size = 0.0
    for other in pm.TYPES:
        now, last = book.get((year, pitcher, other)), book.get((year - 1, pitcher, other))
        if other == kind or now is None:
            continue
        since, prior = (now.dates >= start) & (now.dates <= end), now.dates < start
        n, x = (last.n, last.x[:, 0]) if old and last else (now.n[prior], now.x[prior, 0])
        if now.n[since].sum() >= 15 and n.sum() >= 15:
            thrown = now.n[since].sum()
            total, size = total + thrown * (average(now.n[since], now.x[since, 0]) - average(n, x)), size + thrown
    return total / size if size else np.nan


def alerts(book: Book, names: pd.Series, year: int) -> pd.DataFrame:
    """One row per pitch and alert in ``year``, by date, with every metric that set it off together."""
    outings = {}
    for (y, pitcher, _), pitch in book.items():
        if y == year:
            outings.setdefault(pitcher, []).append(pd.Series(pitch.n, pitch.dates))
    thrown = {pitcher: pd.concat(v).groupby(level=0).sum() for pitcher, v in outings.items()}
    rows = []
    for key, now in book.items():
        if key[0] != year:
            continue
        last, together = book.get((year - 1, *key[1:])), {}
        for i, m in enumerate(METRICS.values()):
            at, n, x = usable(now, i)
            old = summary(*usable(last, i)[1:], m) if last else None
            found = track(n, x, m, old)
            for j, (hit, start, was) in enumerate(found):
                end = found[j + 1][1] if j + 1 < len(found) else len(n)  # until the next change
                carried = j == 0 and old is not None and n[:start].sum() < BEFORE
                origin = at[found[j - 1][1]] if j else -1  # -1: last season counts
                together.setdefault((at[hit - 1], at[start], carried), []).append(
                    (
                        m,
                        average(n[start:hit], x[start:hit]) - was,
                        average(n[start:end], x[start:end]) - was,
                        was,
                        origin,
                    )
                )
        for (hit, start, carried), changed in together.items():
            since = slice(start, hit + 1)
            row = {
                "Pitcher": names[key[1]], "MLBAM ID": key[1], "Pitch": pm.NAMES[key[2]],
                "Alert Date": pd.Timestamp(now.dates[hit]).date(),
                "Change at Alert": "; ".join(words(m, a) for m, a, *_ in changed),
                "Change Since": "; ".join(words(m, b) for m, _, b, *_ in changed),
                "Changed From": f"{year - 1}" if carried else f"Earlier in {year}",
                "Change Began": pd.Timestamp(now.dates[start]).date(),
                "Outings to Alert": hit + 1 - start, "Thrown to Alert": now.n[since].sum(),
                "Usage to Alert (%)": round(100 * now.n[since].sum()
                                            / thrown[key[1]][now.dates[start] : now.dates[hit]].sum(), 1),
            }  # fmt: skip
            origin, known = changed[0][4], {m.name: was for m, _, _, was, _ in changed}
            for i, m in enumerate(METRICS.values()):
                at, n, x = usable(now, i)
                prior, during = (at >= max(origin, 0)) & (at < start), (at >= start) & (at <= hit)
                old = summary(*usable(last, i)[1:], m) if last and origin < 0 else None
                was = known.get(m.name, baseline(n[prior], x[prior], m, old))
                row[f"{m.name} Before ({m.unit})"] = round(was, m.places)
                row[f"{m.name} at Alert ({m.unit})"] = round(average(n[during], x[during]), m.places)
            rest = others(book, key, now.dates[start], now.dates[hit], carried)
            row["Other Pitches' Velocity Change (mph)"] = round(rest, 1)
            own = next((a for m, a, *_ in changed if m.name == "Velocity"), 0)
            row["Whole Arsenal's Velocity"] = "Yes" if own and rest * np.sign(own) >= abs(own) / 2 else ""
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["Alert Date", "Pitcher", "Pitch"]) if rows else pd.DataFrame()


def validate(book: Book) -> pd.DataFrame:
    """Each metric's alerts, by what the pitch did after them, for pitches thrown LAST times or more.

    lasted: 70% of the cutoff or more from what it was, the same way, over the outings from the alert to
            the end of the season, where those have 60 pitches or more
    caught: of the real changes, the cutoff or more from last season's average over the season, or
            between the pitches before and after some outing, with 150 or more on each side
    later: alerts after a pitch's first
    shuffled: how often there is one with the outings in random order and no last season
    """
    rng, first, rows = np.random.default_rng(0), min(key[0] for key in book), []
    for i, m in enumerate(METRICS.values()):
        runs = []
        for (year, *who), now in book.items():
            _, n, x = usable(now, i)
            if year == first or n.sum() < LAST:
                continue
            last = book.get((year - 1, *who))
            _, before, old = usable(last, i) if last else (None, np.zeros(0), None)
            held = summary(before, old, m) if last else None
            found, sums = track(n, x, m, held), n.cumsum()
            after = [(average(n[hit:], x[hit:]) - was) * np.sign(average(n[start:hit], x[start:hit]) - was)
                     if n[hit:].sum() >= 60 else np.nan for hit, start, was in found]  # fmt: skip
            sides = np.flatnonzero((sums >= 150) & (sums[-1] - sums >= 150)) + 1
            real = held is not None and abs(average(n, x) - average(before, old)) >= m.cutoff
            real |= any(abs(average(n[t:], x[t:]) - average(n[:t], x[:t])) >= m.cutoff for t in sides)
            order = rng.permutation(len(n))
            none = search(n[order], x[order], m, None) is not None if len(n) >= 8 and sums[-1] >= 150 else np.nan
            thrown = n[found[0][1] : found[0][0]].sum() if found else np.nan
            runs.append((year, len(found), real, none, after[:1], after[1:], thrown))
        for years in ("before", "latest"):
            latest = max(r[0] for r in runs)
            part = [r for r in runs if (r[0] == latest) == (years == "latest")]
            if not part:
                continue
            one, more = (np.array([v for r in part for v in r[j] if not np.isnan(v)]) for j in (4, 5))
            hit, real = (np.array([r[j] for r in part]) > 0 for j in (1, 2))
            rows.append({
                "metric": m.name, "cutoff": m.cutoff, "seasons": f"to {latest - 1}" if years == "before" else latest,
                "pitches": len(part), "alerts": hit.sum(), "lasted": (one >= SETTLED * m.cutoff).mean(),
                "caught": hit[real].mean(), "real": real.sum(), "shuffled": np.nanmean([r[3] for r in part]),
                "thrown": np.nanmedian([r[6] for r in part]), "later": sum(max(r[1] - 1, 0) for r in part),
                "later lasted": (more >= SETTLED * m.cutoff).mean() if len(more) else np.nan,
            })  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path, nargs="+", help="statfast-format pitches: a season and the one before")
    ap.add_argument("--out", type=Path, help="the alert list (.csv)")
    ap.add_argument("--season", type=int, help="default: the latest in the files")
    ap.add_argument("--validate", action="store_true", help="test the rule on every season but the first")
    a = ap.parse_args()
    if not (a.out or a.validate):
        ap.error("nothing to do: pass --out or --validate")
    book, names = load(a.data)
    years = {key[0] for key in book}
    year = a.season or max(years)
    if year - 1 not in years:
        ap.error(f"{year} needs {year - 1}'s pitches too")
    if a.out:
        out = alerts(book, names, year)
        out.to_csv(a.out, index=False, encoding="utf-8-sig")
        who = out["MLBAM ID"].nunique() if len(out) else 0
        print(f"{len(out):,} alerts for {who:,} pitchers in {year} -> {a.out}")
    if a.validate:
        print(validate(book).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
