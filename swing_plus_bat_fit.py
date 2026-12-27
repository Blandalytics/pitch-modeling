"""Fits the per-swing Swing+ from bat tracking (swing_plus_bat.py) and measures it.

    python swing_plus_bat_fit.py swings_2023.parquet swings_2024.parquet ...

The files are swing_plus.py --swings files, and the seasons in them should follow one another.

The target is the OBSERVED run value of a swing (Savant's change in run expectancy, per 100 swings).
The control is Stuff+'s: a context model on the pitch's batter-relative location, its height in the
zone, the count and both hands explains what it can of the runs AND of the bat's path, and only what
is left of one is fitted to what is left of the other. A swing earns nothing for its pitch, and the
runs that bat paths seem to earn because of where they happen are not theirs.

    1. runs - context(runs)                what the swing did beyond an average one there
    2. bat path - context(bat path)        how the bat moved beyond an average one there
    3. fit 1 on 2

The loss is nine parts the first to one part the second:

    the swing     its grade against its own runs over context
    the hitter    the average grade of a hitter's season against their runs over context per swing
                  in the season after it, and in the season before it

Everything reported is for hitters the fit did not see (10 folds of hitters), and the last table is
for a season it did not see either. The league's context is fitted once, on everyone. Seasons are
weighted by the harmonic mean of their swings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import swing_plus_bat as bat
from swing_plus_fit import FOLDS, corr, pairs, three

KNOTS = {"bat_speed": 7, "attack_angle": 7, "attack_direction": 13, "tilt": 7}
HITTER = 0.1  # the hitter's share of the loss
LAM = 0.3  # smoothing, against the average squared basis value
DRAWS = 10  # random samples behind each small-sample number
SIZES = (25, 50, 100, 200, 400)


class Context:
    """Least squares on the league's context and the season: fit() and predict() any columns."""

    def __init__(self, s: pd.DataFrame, season: np.ndarray, seasons: int):
        self.s, self.year, self.xx = s, np.eye(seasons, dtype=np.float32)[season], 0
        for r in bat.chunks(len(s)):
            W = self.rows(r)
            self.xx = self.xx + W.T @ W

    def rows(self, r: slice) -> np.ndarray:
        return np.hstack([bat.context(self.s.iloc[r]), self.year[r]])

    def fit(self, V: np.ndarray, only: np.ndarray | None = None) -> np.ndarray:
        xx, xy = (self.xx if only is None else 0), 0
        for r in bat.chunks(len(V)):
            W, v = self.rows(r), V[r].astype(np.float32)
            if only is not None:
                W, v = W[only[r]], v[only[r]]
                xx = xx + W.T @ W
            xy = xy + W.T @ v
        return np.linalg.solve(np.asarray(xx, float) + 0.5 * np.eye(len(xx)), np.asarray(xy, float))

    def predict(self, coef: np.ndarray) -> np.ndarray:
        return np.concatenate([self.rows(r) @ coef for r in bat.chunks(len(self.s))])

    def take_out(self, V: np.ndarray) -> None:
        """V (large) loses what the context explains, in place."""
        coef = self.fit(V).astype(np.float32)
        for r in bat.chunks(len(V)):
            V[r] -= self.rows(r) @ coef


def over_context(ctx: Context, runs: np.ndarray, ball: np.ndarray) -> np.ndarray:
    """Observed runs over context as Contact and Power. A ball in play is worth its context's average
    ball in play to Contact, and the rest of what it did is Power."""
    average = ctx.predict(ctx.fit(runs[:, None], ball))[:, 0]
    contact = np.where(ball, average, runs)
    return np.column_stack([contact - ctx.predict(ctx.fit(contact[:, None]))[:, 0], runs - contact])


def penalty() -> np.ndarray:
    """Second differences of neighboring coefficients, both ways on the surfaces."""
    def rough(m):
        D = np.diff(np.eye(m), 2, axis=0)
        return D.T @ D

    blocks = []
    for part, where in bat.PARTS.items():
        a = KNOTS[part] + 2
        curve = rough(a) + 1e-3 * np.eye(a)
        b = len(bat.LOCATION[where]) + 2 if where else 0
        blocks += [np.kron(rough(a), np.eye(b)) + np.kron(np.eye(a), rough(b)) + 1e-2 * np.eye(a * b)
                   if where else curve, curve]  # fmt: skip
    at = np.cumsum([0, *map(len, blocks)])
    P = np.zeros((at[-1], at[-1]))
    for block, i, j in zip(blocks, at, at[1:]):
        P[i:j, i:j] = block
    return P


class Sums:
    """Least-squares sums per group of rows, so that any set of groups can be fitted at once."""

    def __init__(self, X, Y, w, group, groups):
        rows = [np.flatnonzero(group == k) for k in range(groups)]
        weighted = lambda r: X[r].T if w is None else X[r].T * w[r]  # noqa: E731
        self.xx = np.stack([(weighted(r) @ X[r]).astype(float) for r in rows])
        self.xy = np.stack([weighted(r) @ Y[r] for r in rows])
        self.yy = np.array([((Y[r] ** 2).sum(1) * (1 if w is None else w[r])).sum() for r in rows])

    def scaled(self, keep):
        """The sums over the kept groups, for a loss of 1 when nothing is explained."""
        total = self.yy[keep].sum()
        return self.xx[keep].sum(0) / total, self.xy[keep].sum(0) / total


def solve(swing: Sums, hitter: Sums, keep, share=HITTER) -> np.ndarray:
    """Contact and Power share one scale, so that their sum is itself the best fit to the total."""
    (a, b), (c, d) = swing.scaled(keep), hitter.scaled(keep)
    A = (1 - share) * a + share * c
    return np.linalg.solve(A + LAM * np.trace(A) / len(A) * penalty(), (1 - share) * b + share * d)


def slope(x, y) -> float:
    """Runs of result per run of grade: 1 is an honest scale."""
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (x * x).sum())


def tenths(grade: np.ndarray, s: pd.DataFrame, runs: np.ndarray) -> list[dict]:
    """What happened on the worst tenth of swings by grade, and so on up to the best."""
    t = pd.DataFrame({"tenth": pd.qcut(grade, 10, labels=False), "grade": grade, "runs": runs,
                      "whiffs": s["outcome"].eq("swinging_strike").to_numpy(float),
                      "exit velocity": s["launch_speed"].where(s["in_play"]).to_numpy(float)})  # fmt: skip
    return t.groupby("tenth").mean().round(4).to_dict("records")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("swings", type=Path, nargs="+", help="swing_plus.py --swings files")
    ap.add_argument("--out", type=Path, default=bat.MODEL)
    ap.add_argument("--report", type=Path, help="also write the measurements (.json)")
    a = ap.parse_args()
    s = pd.concat([pd.read_parquet(f) for f in a.swings], ignore_index=True)
    s = s[bat.tracked(s) & s["observed"].notna().to_numpy(bool)].reset_index(drop=True)
    season = s["season"].to_numpy(int)
    seasons = sorted(int(y) for y in np.unique(season))
    at, last = np.searchsorted(seasons, season), seasons[-1]

    # runs and bat path, each over its context
    ctx = Context(s, at, len(seasons))
    observed = s["observed"].to_numpy(float)
    runs = over_context(ctx, observed, s["in_play"].to_numpy(bool))
    knots = {f: np.linspace(*np.nanpercentile(s[f], [0.5, 99.5]), KNOTS[f]) for f in bat.FIELDS}
    X = np.concatenate([bat.design(s.iloc[r], knots) for r in bat.chunks(len(s))])
    ctx.take_out(X)
    R = np.column_stack([runs, s["contact"], s["power"].fillna(0), observed, s["bat_speed"]]).astype(float)
    R[:, 2:] -= np.stack([R[season == y, 2:].mean(0) for y in seasons])[at]
    cols = {"runs over context": slice(0, 2), "process runs": slice(2, 4), "observed runs": slice(4, 5),
            "bat speed": slice(5, 6)}  # fmt: skip

    def means(V, code, m, rows=slice(None)):
        c = code[rows]
        count = np.maximum(np.bincount(c, minlength=m), 1)
        return np.stack([np.bincount(c, v[rows], m) for v in V.T], 1) / count[:, None]

    # hitter-seasons, each beside the next, and the fit
    g = s.groupby(["season", "batter"], sort=True)
    who, H = g.ngroup().to_numpy(), g.size().rename("n").reset_index()
    XH, RH = means(X, who, len(H)), means(R, who, len(H))
    o = H.reset_index()
    o = o.merge(o.assign(season=o["season"] - 1), on=["season", "batter"], suffixes=("", "_next"))
    this, after = o["index"].to_numpy(), o["index_next"].to_numpy()
    both = (2 / (1 / o["n"] + 1 / o["n_next"])).to_numpy()
    print(f"{len(s):,} swings, {len(H):,} hitter-seasons, {len(o):,} of them with a next one")

    # groups: the hitter's fold, and whether the last season is in it
    fold_of = lambda batter: (batter.to_numpy() * 7919 % 104729) % FOLDS  # noqa: E731
    fold, fold_h = fold_of(s["batter"]), fold_of(H["batter"])
    i, j, w = np.r_[this, after], np.r_[after, this], np.r_[both, both]
    late = np.tile(o["season"].to_numpy() + 1 == last, 2)
    swing = Sums(X, runs, None, fold + FOLDS * (season == last), 2 * FOLDS)
    hitter = Sums(XH[i], RH[j, :2], w, fold_h[i] + FOLDS * late, 2 * FOLDS)
    every, early = np.ones(2 * FOLDS, bool), np.arange(2 * FOLDS) < FOLDS
    coef = solve(swing, hitter, every)

    # the finished model: each part's value, less the league's in the same context
    sizes = [(KNOTS[p] + 2) * (len(bat.LOCATION[c]) + 3 if c else 2) for p, c in bat.PARTS.items()]
    edge = np.cumsum([0, *sizes])
    own = np.concatenate([np.hstack([D[:, a:b] @ coef[a:b] for a, b in zip(edge, edge[1:])])
                          for D in (bat.design(s.iloc[r], knots) for r in bat.chunks(len(s)))])  # fmt: skip
    league = ctx.fit(own).reshape(-1, len(bat.PARTS), 2)
    arrays = {f"knots_{f}": k for f, k in knots.items()} | {
        "coef": coef, "at": edge, "context": league[:-len(seasons)], "level": np.zeros((len(seasons), len(bat.PARTS), 2))}
    meta = {"seasons": seasons, "fields": bat.FIELDS, "swings": len(s),
            "plus": {k: {"mean": 0.0, "sd": 1.0} for k in bat.PLUS}}  # fmt: skip
    pack = lambda: arrays | {"meta": np.frombuffer(json.dumps(meta).encode(), np.uint8)}  # noqa: E731
    parts = bat.Model(pack()).parts(s)
    arrays["level"] = np.stack([parts[season == y].mean(0) for y in seasons])
    d = bat.hitters(bat.Model(pack()).grade(s))
    v = (d["swings"] * 0.9 ** (last - d["season"])).to_numpy(float)
    for k in bat.PLUS:
        x = d[f"{k}_runs"].to_numpy()
        mean = np.average(x, weights=v)
        meta["plus"][k] = {"mean": float(mean), "sd": float(np.sqrt(np.average((x - mean) ** 2, weights=v)))}
    np.savez_compressed(a.out, **pack())
    print(f"-> {a.out} ({a.out.stat().st_size / 1e3:.0f} KB)", json.dumps(meta["plus"]))

    # ---- measurements: every hitter graded by a fit to other hitters
    def crossfit(keep=every, share=HITTER):
        others = lambda k: np.arange(2 * FOLDS) % FOLDS != k  # noqa: E731
        return np.stack([solve(swing, hitter, keep & others(k), share) for k in range(FOLDS)])

    def grade(C, Z, folds):
        out = np.empty((len(Z), 2))
        for k in range(FOLDS):
            out[folds == k] = Z[folds == k] @ C[k]
        return out

    rep, frame = {"pairs": len(o)}, lambda t: pd.DataFrame(t).T.round(3).to_string()  # noqa: E731
    total = lambda Z: Z.sum(1)  # noqa: E731
    C, year = crossfit(), o["season"].to_numpy()
    each = grade(C, X, fold)
    names = {"grade": grade(C, XH, fold_h)} | {k: RH[:, c] for k, c in cols.items()}

    def next_season(Z, target, rows=slice(None)):
        return corr(total(Z)[this[rows]], total(RH[:, cols[target]])[after[rows]], both[rows])

    rep["next_season"] = {target: {k: {"all": next_season(Z, target)} | {
        f"into {y + 1}": next_season(Z, target, year == y) for y in seasons[:-1]} for k, Z in names.items()}
        for target in ("runs over context", "observed runs")}  # fmt: skip
    rep["itself_next_season"] = {k: {"swing": corr(total(Z)[this], total(Z)[after], both)} | (
        {} if Z.shape[1] == 1 else {seg: corr(Z[this, q], Z[after, q], both) for q, seg in enumerate(bat.SEGMENTS)})
        for k, Z in names.items()}  # fmt: skip
    rep["segments_next_season"] = {k: {seg: corr(Z[this, q], RH[after, q], both) for q, seg in enumerate(
        bat.SEGMENTS)} for k, Z in list(names.items())[:3]}  # fmt: skip
    for target, t in rep["next_season"].items():
        print(f"\nNext season's {target}, per swing\n" + frame(t))
    print("\nNext season's Contact and Power over context\n" + frame(rep["segments_next_season"]))
    print("\nWith itself next season\n" + frame(rep["itself_next_season"]))

    # one swing at a time
    seg = {"contact": (each[:, 0], runs[:, 0]), "power": (each[:, 1], runs[:, 1]), "swing": (total(each), total(runs))}
    one = np.ones(len(s))
    rep["swing"] = {"correlation with its own result": {k: corr(*x, one) for k, x in seg.items()},
                    "runs per run of grade": {k: slope(*x) for k, x in seg.items()}}  # fmt: skip
    print("\nOne swing at a time\n" + frame(rep["swing"]))
    inside = lambda x: x - np.bincount(who, x)[who] / np.bincount(who)[who]  # noqa: E731
    rep["tenths"] = {"all swings": tenths(total(each), s, total(runs)),
                     "within a hitter": tenths(inside(total(each)), s, inside(total(runs)))}  # fmt: skip
    for k, t in rep["tenths"].items():
        print(f"\nTenths of the grade, {k}\n" + pd.DataFrame(t).T.round(2).to_string())

    # half-seasons by odd and even game day: the other half of the same season
    day = s[["season", "batter", "game_date"]].drop_duplicates().sort_values(["season", "batter", "game_date"])
    day["half"] = day.groupby(["season", "batter"]).cumcount() % 2
    half = s[["season", "batter", "game_date"]].merge(day, how="left")["half"]
    g = s[["season", "batter", "stand"]].assign(half=half).groupby(["season", "batter", "stand", "half"], sort=True)
    code, U = g.ngroup().to_numpy(), g.size().rename("n").reset_index()
    n, m = U["n"].to_numpy(float), len(U)
    V = np.column_stack([R, each])
    halves = cols | {"grade": slice(6, 8)}
    F, (i, j, w) = means(V, code, m), pairs(U, 0)
    truth = total(F[:, :2])
    rep["other_half"] = {k: corr(total(F[:, c])[i], truth[j], w) for k, c in halves.items()}
    rep["half_against_half"] = three(F[:, 6:8], F[:, 6:8], i, j, w)
    print("\nRuns over context in the other half", {k: round(x, 3) for k, x in rep["other_half"].items()})
    print("The grade against itself", {k: round(x, 3) for k, x in rep["half_against_half"].items()})

    # plain averages of k random swings of a half, over several draws
    draws = []
    for seed in range(DRAWS):
        order = pd.Series(np.random.default_rng(seed).random(len(s))).groupby(code).rank(method="first").to_numpy()
        for k in SIZES:
            Z = means(V, code, m, order <= k)
            r, b = (n[i] >= k) & (n[j] >= 100), (n[i] >= k) & (n[j] >= k)
            draws += [(k, name, corr(total(Z[:, c])[i[r]], truth[j[r]], n[j][r])) for name, c in halves.items()]
            draws += [(k, f"{name}, itself", corr(total(Z[:, c])[i[b]], total(Z[:, c])[j[b]], np.ones(b.sum())))
                      for name, c in halves.items()]  # fmt: skip
    mean = pd.DataFrame(draws, columns=["swings", "name", "r"]).groupby(["name", "swings"], sort=False)["r"].mean()
    rep["by_swings"] = {k: [float(mean[k, z]) for z in SIZES] for k in dict.fromkeys(mean.index.get_level_values(0))}
    print("\nRuns over context in the other half by number of swings\n" + pd.DataFrame(
        rep["by_swings"], index=SIZES).T.round(3).to_string())  # fmt: skip

    # the hitter's share of the loss, and the last season held out
    into = year + 1 == last
    at_share = lambda keep, x: grade(crossfit(keep, x), XH, fold_h)  # noqa: E731
    rep["shares"] = {f"{x:.0%} hitter": {"next season": next_season(at_share(every, x), "runs over context"),
                     f"into {last}, unseen": next_season(at_share(early, x), "runs over context", into)}
                     for x in (0, 0.1, 0.2, 0.5, 1)}  # fmt: skip
    print("\nThe hitter's share of the loss\n" + frame(rep["shares"]))
    held = {"grade": at_share(early, HITTER)} | dict(list(names.items())[1:])
    rep["held_out"] = {t: {k: next_season(Z, t, into) for k, Z in held.items()} for t in rep["next_season"]}
    print(f"\nFitted without {last}, predicting it\n" + frame(rep["held_out"]))
    if a.report:
        a.report.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
