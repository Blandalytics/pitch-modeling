"""Batted-ball rates from bat path for a backtest: each target season's model knows only the seasons before it.

    python swing_plus_bat_backtest.py TARGET swings_2023.parquet ... swings_2026.parquet --out folder

The swings are swing_plus.py --swings files. The fit is swing_plus_bat_fit.py's, with nothing from the target season or later: not the
curves, the league's averages, the effects by count, or the loss that matches hitters to their other seasons.
Every hitter, in every season, is scored by a fit without them (ten folds of hitters). The effects by count are
fitted to the other nine folds' scores, each from a fit without that fold and without the hitter's own.

season_TARGET.parquet has one row per earlier season, hitter and side of the plate; asof_TARGET.parquet the
target season's swings up to each of DATES. A rate is per ball in play: the chances of the hitter's swings, less
the league's on the same pitches. In rows of a few swings a league rate can be exactly 0, so don't divide by it.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import swing_plus_bat as bat
import swing_plus_bat_fit as fit

BALLS = list(bat.MODELS["batted_ball"])
DATES = ("05-01", "06-01", "07-01", "08-01")
PASSES = 6  # until a held-out fit no longer remembers the fit to everyone it starts from
UNIT, FOLDS = bat.UNIT, fit.FOLDS
COLS = [*UNIT, "game_date", "batter_name", "outcome", "in_play", "observed", *bat.FIELDS, *bat.CONTEXT]
fold_of = lambda batter: batter.to_numpy() * 7919 % 104729 % FOLDS


def read(files: list[Path], want) -> pd.DataFrame:
    """The swings of the seasons `want` accepts; no other row goes any further."""
    d = pd.concat([pd.read_parquet(f, columns=list(dict.fromkeys(COLS))) for f in files], ignore_index=True)
    d = d[want(d["season"])]
    d = d[bat.tracked(d) & d["observed"].notna().to_numpy(bool)]
    return d.assign(fold=fold_of(d["batter"])).sort_values(["fold", *UNIT], kind="stable").reset_index(drop=True)


def outcomes(s: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    k = s["outcome"].map({o: k for k, o in enumerate(bat.OUTCOMES)}).to_numpy(int)
    return k, (k[:, None] == 2 + np.arange(5)).astype(float)


def train(s: pd.DataFrame, target: int) -> dict:
    seasons = sorted(int(y) for y in s["season"].unique())
    if max(seasons) >= target:
        raise ValueError("a season that is not over before the target")
    fold, count, (outcome, hit) = s["fold"].to_numpy(int), bat.count_of(s), outcomes(s)
    knots = {f: np.linspace(*np.nanpercentile(s[f], [0.5, 99.5]), fit.KNOTS[f]) for f in bat.FIELDS}
    X = np.concatenate([bat.design(s.iloc[r], knots) for r in bat.chunks(len(s))])
    league = fit.League(np.concatenate([bat.context(s.iloc[r], seasons) for r in bat.chunks(len(s))]))
    W = league.W

    g = s.groupby(UNIT, sort=True)
    who, H = g.ngroup().to_numpy(), g.size().rename("n").reset_index()
    o = H.reset_index()
    o = o.merge(o.assign(season=o["season"] - 1), on=UNIT, suffixes=("", "_next"))
    this, after, share = o["index"].to_numpy(), o["index_next"].to_numpy(), fit.HITTER
    link = np.r_[this, after], np.r_[after, this], np.tile(fold_of(o["batter"]), 2)
    if not len(o):  # one season has no neighbors: the second loss is off, but it still needs something to divide by
        most = H.assign(fold=fold_of(H["batter"])).sort_values("n").groupby("fold").tail(1)
        share, link = 0.0, (most.index.to_numpy(), most.index.to_numpy(), most["fold"].to_numpy())
    groups, two = np.arange(FOLDS), list(combinations(range(FOLDS), 2))
    keeps = [groups >= 0, *(groups != k for k in range(FOLDS)), *((groups != i) & (groups != j) for i, j in two)]
    without = {(k, k): 1 + k for k in range(FOLDS)}  # where the fit without these two folds is
    for n, (i, j) in enumerate(two):
        without[i, j] = without[j, i] = 1 + FOLDS + n
    f = fit.Fit(X, W, fold, who, link, keeps, len(seasons))

    m = {"knots": knots, "seasons": seasons, "coef": [], "base": [], "inside": [], "lift": [], "effect": []}
    for k, (model, name) in enumerate(bat.STAGES):
        on, yes = outcome >= k, outcome == k
        coef, base, gather, moved = f.stage(on, yes, fit.LAM[model], share, PASSES)
        inside = np.stack([g @ coef[:, j] for j, g in enumerate(gather)], 1)  # the league's index, by context
        index, level = np.empty((len(s), FOLDS), np.float32), np.empty((len(s), FOLDS), np.float32)
        for i in range(FOLDS):  # fold i's swings, by the fits without it and each other fold
            q, c = np.flatnonzero(fold == i), [without[i, j] for j in range(FOLDS)]
            index[q], level[q] = X[q] @ coef[:, c] - W[q] @ inside[:, c], W[q] @ base[:, c]
        by = []
        for j in range(FOLDS):
            q = on & (fold != j)
            by.append(fit.by_count(level[q, j], index[q, j], count[q], yes[q]))
        for key, v in zip(("coef", "base", "inside"), (coef, base, inside)):
            m[key].append(v[:, 1 : 1 + FOLDS])
        m["lift"].append(np.stack([x[0] for x in by], 1)), m["effect"].append(np.stack([x[1] for x in by], 1))
        print(f"{target}: {name:7s}{on.sum():>10,} swings, last step {moved:.4f}", flush=True)
    for key in ("coef", "base", "inside", "lift", "effect"):
        m[key] = np.stack(m[key], -1)  # (coefficients, contexts or counts; folds; stages)

    # the league on the same pitches: what the model says and what happened, by context, for a ball in play
    in_play, batted = predict(s, m, X, W)
    ball = outcome >= 2
    m["said"], m["real"] = league.fit(batted, in_play), league.fit(hit, ball)
    return m


def predict(s, m, X=None, W=None) -> tuple[np.ndarray, np.ndarray]:
    """(chance of a ball in play, the five chances for one), each hitter by the fit without them."""
    fold, count, odds = s["fold"].to_numpy(int), bat.count_of(s), np.empty((len(s), len(bat.STAGES)))
    for r in bat.chunks(len(s)):
        x = bat.design(s.iloc[r], m["knots"]) if X is None else X[r]
        w = bat.context(s.iloc[r], m["seasons"]) if W is None else W[r]
        for j in np.unique(fold[r]):
            q, at = np.flatnonzero(fold[r] == j), np.arange(len(s))[r]
            index = x[q] @ m["coef"][:, j] - w[q] @ m["inside"][:, j]
            c = count[at[q]]
            odds[at[q]] = w[q] @ m["base"][:, j] + m["lift"][c, j] + m["effect"][c, j] * index
    contact, batted = bat.chances(odds)
    return contact[:, 2], batted


def rows(s: pd.DataFrame, m: dict, target: int, asof: str = "") -> pd.DataFrame:
    """One row per hitter and side. A swing counts by its chance of a ball in play. The league is that of these
    same swings' season, so give only the swings known by `asof`."""
    in_play, batted = predict(s, m)
    said, real = (np.concatenate([bat.context(s.iloc[r], m["seasons"]) @ m[k] for r in bat.chunks(len(s))])
                  for k in ("said", "real"))  # fmt: skip
    ball, hit, season = s["in_play"].to_numpy(bool), outcomes(s)[1], s["season"].to_numpy(int)
    for y in np.unique(season):  # the season's own level, from its swings so far
        q = season == y
        said[q] += np.average(batted[q] - said[q], axis=0, weights=in_play[q])
        real[q] += (hit - real)[q & ball].mean(axis=0)
    d = pd.DataFrame(np.hstack([batted - said, real]) * in_play[:, None],
                     columns=[*(f"{b}_vs_league" for b in BALLS), *(f"{b}_league" for b in BALLS)])  # fmt: skip
    d = pd.concat([s[UNIT + ["batter_name"]], d.assign(w=in_play, balls_in_play=ball.astype(int), swings=1)], axis=1)
    rates = [c for c in d if c.endswith("league")]
    out = d.groupby(UNIT, sort=True).agg(name=("batter_name", "last"), swings=("swings", "sum"),
                                         balls_in_play=("balls_in_play", "sum"), w=("w", "sum"),
                                         **{c: (c, "sum") for c in rates}).reset_index()  # fmt: skip
    out[rates] = whole(out[rates].div(out.pop("w"), axis=0).to_numpy())
    out = out.rename(columns={"batter": "mlbam", "stand": "side"})
    out.insert(0, "target", target)
    out.insert(2, "as_of", asof)
    return out


def whole(rates: np.ndarray) -> np.ndarray:
    """Rates over the league that add to 0, and league rates that are not below 0 and add to 1. The league's are
    straight-line fits, so a few swings in odd places can put one just under 0."""
    over, league = np.split(rates, 2, axis=1)
    league = league.clip(0)
    return np.hstack([over - over.mean(axis=1, keepdims=True), league / league.sum(axis=1, keepdims=True)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("target", type=int, help="the season to be projected")
    ap.add_argument("swings", type=Path, nargs="+", help="swing_plus.py --swings files")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    before = read(a.swings, lambda y: y < a.target)
    m = train(before, a.target)
    save = {k: v.astype(np.float32) for k, v in m.items() if isinstance(v, np.ndarray)}
    save |= {f"knots_{k}": v for k, v in m["knots"].items()}
    np.savez_compressed(a.out / f"model_{a.target}.npz", seasons=m["seasons"], **save)
    rows(before, m, a.target).drop(columns="as_of").to_parquet(a.out / f"season_{a.target}.parquet", index=False)
    now = read(a.swings, lambda y: y == a.target)
    if len(now):
        days = [f"{a.target}-{d}" for d in DATES]
        out = [rows(now[now["game_date"] < d].reset_index(drop=True), m, a.target, d) for d in days]
        pd.concat(out).to_parquet(a.out / f"asof_{a.target}.parquet", index=False)
    print(json.dumps({"target": a.target, "fitted on": m["seasons"], "swings": len(before)}))


if __name__ == "__main__":
    main()
