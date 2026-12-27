"""Fits the per-swing Swing+ from bat tracking (swing_plus_bat.py) and measures it.

    python swing_plus_bat_fit.py swings_2023.parquet swings_2024.parquet ...

The files are swing_plus.py --swings files, and the seasons in them should follow one another.

The aim is a grade whose average predicts a hitter's OBSERVED runs on swings next season (Savant's
change in run expectancy). One season of those is mostly noise and there are few hitters, so the fit
leans on the swings as well. The loss is nine parts the first to one part the second:

    the swing     its grade against that swing's own Process Contact and Power
    the hitter    the average grade of a hitter's season against their observed runs per swing in
                  the season after it, and in the season before it

More weight on the hitter predicts new hitters no better and drifts from what single swings return.
Observed runs as the first target predict next season's observed runs worse than Process does: one
swing's result is mostly luck, which Process has already taken out.

Everything reported is for hitters the fit did not see (10 folds of hitters), and the last table is
for a season it did not see either. Seasons are weighted by the harmonic mean of their swings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import swing_plus_bat as bat
from swing_plus import spline
from swing_plus_fit import FOLDS, corr, pairs, three

KNOTS = {"bat_speed": 7, "attack_angle": 7, "attack_direction": 13, "tilt": 7, "intercept_x": 7}
HITTER = 0.1  # the hitter's share of the loss
LAM = 0.01  # smoothing, against the average squared basis value
DRAWS = 10  # random samples behind each small-sample number
SIZES = (25, 50, 100, 200, 400)


def penalty() -> np.ndarray:
    """Second differences of neighboring coefficients, both ways on the surfaces."""
    def rough(m):
        D = np.diff(np.eye(m), 2, axis=0)
        return D.T @ D

    blocks = []
    for fields in bat.PARTS.values():
        a, *b = (KNOTS[f] + 2 for f in fields)
        blocks.append(np.kron(rough(a), np.eye(b[0])) + np.kron(np.eye(a), rough(b[0])) + 1e-2 * np.eye(a * b[0])
                      if b else rough(a) + 1e-3 * np.eye(a))  # fmt: skip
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


def split(coef: np.ndarray, tilt: np.ndarray) -> dict[str, np.ndarray]:
    """The solution by part. Both surfaces hold the direction, so what the tilt surface says of a
    direction over all tilts moves to the direction's: the bases sum to 1, so the grade is the same."""
    out, at = {}, 0
    for part, fields in bat.PARTS.items():
        shape = [KNOTS[f] + 2 for f in fields]
        out[part] = coef[at:at + np.prod(shape)].reshape(*shape, 2)  # fmt: skip
        at += np.prod(shape)
    direction = np.einsum("abq,b->aq", out["tilt"], tilt)[:, None]
    out["attack_direction"] = out["attack_direction"] + direction
    out["tilt"] = out["tilt"] - direction
    return out


def observed_parts(s: pd.DataFrame) -> np.ndarray:
    """Observed runs split as Process splits them: a ball in play is worth its count's average ball
    in play to Contact, and the rest of what it did is Power."""
    runs, ball = s["observed"].to_numpy(float), s["in_play"].to_numpy(bool)
    average = pd.Series(np.where(ball, runs, np.nan)).groupby([s["season"], s["balls"], s["strikes"]]).transform("mean")
    contact = np.where(ball, average, runs)
    return np.column_stack([contact, runs - contact])


def slope(x, y) -> float:
    """Runs of result per run of grade: 1 is an honest scale."""
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (x * x).sum())


def tenths(grade: np.ndarray, s: pd.DataFrame, runs: np.ndarray, observed: np.ndarray) -> list[dict]:
    """What happened on the worst tenth of swings by grade, and so on up to the best."""
    t = pd.DataFrame({"tenth": pd.qcut(grade, 10, labels=False), "grade": grade, "runs": runs, "observed": observed,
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
    at = np.searchsorted(seasons, season)

    # each swing's basis and results, over its season's average swing
    knots = {f: np.linspace(*np.nanpercentile(s[f], [0.5, 99.5]), KNOTS[f]) for f in bat.FIELDS}
    basis = {f: spline(s[f].to_numpy(float), knots[f]) for f in bat.FIELDS}
    X = np.hstack([basis[f[0]] if len(f) == 1 else np.einsum("ia,ib->iab", basis[f[0]], basis[f[1]]).reshape(len(s), -1)
                   for f in bat.PARTS.values()])  # fmt: skip
    R = np.column_stack([s["contact"], s["power"].fillna(0), observed_parts(s)]).astype(float)
    for y in seasons:
        r = np.flatnonzero(season == y)
        X[r] -= X[r].mean(0, dtype=float).astype(np.float32)
        R[r] -= R[r].mean(0)
    PROCESS, OBSERVED = slice(0, 2), slice(2, 4)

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
    fold, last = fold_of(s["batter"]), seasons[-1]
    i, j, w = np.r_[this, after], np.r_[after, this], np.r_[both, both]
    late = np.tile(o["season"].to_numpy() + 1 == last, 2)
    swing = Sums(X, R[:, PROCESS], None, fold + FOLDS * (season == last), 2 * FOLDS)
    hitter = Sums(XH[i], RH[j][:, OBSERVED], w, fold_of(H["batter"])[i] + FOLDS * late, 2 * FOLDS)
    every, early = np.ones(2 * FOLDS, bool), np.arange(2 * FOLDS) < FOLDS
    parts = split(solve(swing, hitter, every), basis["tilt"].mean(0, dtype=float))

    arrays = {f"knots_{f}": k for f, k in knots.items()} | {f"coef_{k}": c for k, c in parts.items()}
    meta = {"seasons": seasons, "fields": bat.FIELDS, "parts": list(bat.PARTS), "swings": len(s),
            "plus": {k: {"mean": 0.0, "sd": 1.0} for k in bat.PLUS}}  # fmt: skip
    pack = lambda: arrays | {"meta": np.frombuffer(json.dumps(meta).encode(), np.uint8)}  # noqa: E731
    raw = bat.Model(pack()).raw(s)
    arrays["center"] = np.stack([raw[season == y].mean(0) for y in seasons])
    graded = bat.Model(pack()).grade(s)
    d = bat.hitters(graded)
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

    rep, frame = {}, lambda t: pd.DataFrame(t).T.round(3).to_string()  # noqa: E731
    C = crossfit()
    each, speed = grade(C, X, fold), s["bat_speed"].to_numpy(float)
    G, SH = grade(C, XH, fold_of(H["batter"])), means(speed[:, None], who, len(H))
    total = lambda Z: Z.sum(1)  # noqa: E731

    def next_season(Z, rows=slice(None)):
        """Any columns that sum to a hitter's grade, against next season's observed runs."""
        return corr(total(Z)[this[rows]], total(RH[:, OBSERVED])[after[rows]], both[rows])

    names = {"grade": G, "observed runs": RH[:, OBSERVED], "process runs": RH[:, PROCESS], "bat speed": SH}
    year = o["season"].to_numpy()
    rep["next_season"] = {k: {"all": next_season(Z)} | {f"into {y + 1}": next_season(Z, year == y)
                          for y in seasons[:-1]} for k, Z in names.items()}  # fmt: skip
    rep["itself_next_season"] = {k: {"swing": corr(total(Z)[this], total(Z)[after], both)} | (
        {} if Z.shape[1] == 1 else {seg: corr(Z[this, q], Z[after, q], both) for q, seg in enumerate(bat.SEGMENTS)})
        for k, Z in names.items()}  # fmt: skip
    rep["segments_next_season"] = {k: {seg: corr(Z[this, q], RH[after, 2 + q], both) for q, seg in enumerate(
        bat.SEGMENTS)} for k, Z in list(names.items())[:3]}  # fmt: skip
    rep["process_next_season"] = {k: corr(total(Z)[this], total(RH[:, PROCESS])[after], both) for k, Z in names.items()}
    rep["pairs"] = len(o)
    print("\nNext season's observed runs on swings\n" + frame(rep["next_season"]))
    print("\nNext season's observed Contact and Power\n" + frame(rep["segments_next_season"]))
    print("\nWith itself next season\n" + frame(rep["itself_next_season"]))

    # one swing at a time
    process, observed = R[:, PROCESS], total(R[:, OBSERVED])
    seg = {"contact": (each[:, 0], process[:, 0]), "power": (each[:, 1], process[:, 1]),
           "swing": (total(each), total(process)), "observed": (total(each), observed)}  # fmt: skip
    one = np.ones(len(s))
    rep["swing"] = {"correlation with its own result": {k: corr(*x, one) for k, x in seg.items()},
                    "runs per run of grade": {k: slope(*x) for k, x in seg.items()}}  # fmt: skip
    print("\nOne swing at a time\n" + frame(rep["swing"]))
    inside = lambda x: x - np.bincount(who, x)[who] / np.bincount(who)[who]  # noqa: E731
    rep["tenths"] = {"all swings": tenths(total(each), s, total(process), observed),
                     "within a hitter": tenths(inside(total(each)), s, inside(total(process)), inside(observed))}
    for k, t in rep["tenths"].items():
        print(f"\nTenths of the grade, {k}\n" + pd.DataFrame(t).T.round(2).to_string())

    # half-seasons by odd and even game day: the other half of the same season
    day = s[["season", "batter", "game_date"]].drop_duplicates().sort_values(["season", "batter", "game_date"])
    day["half"] = day.groupby(["season", "batter"]).cumcount() % 2
    half = s[["season", "batter", "game_date"]].merge(day, how="left")["half"]
    g = s[["season", "batter", "stand"]].assign(half=half).groupby(["season", "batter", "stand", "half"], sort=True)
    code, U = g.ngroup().to_numpy(), g.size().rename("n").reset_index()
    n, m = U["n"].to_numpy(float), len(U)
    V = np.column_stack([each, R, speed])  # grade, process, observed, bat speed
    F, (i, j, w) = means(V, code, m), pairs(U, 0)
    cols = {"grade": slice(0, 2), "process runs": slice(2, 4), "observed runs": slice(4, 6), "bat speed": slice(6, 7)}
    rep["other_half"] = {k: ({} if k == "bat speed" else three(F[:, c], F[:, 2:4], i, j, w)) | {
        "observed": corr(total(F[:, c])[i], total(F[:, 4:6])[j], w)} for k, c in cols.items()}  # fmt: skip
    rep["half_against_half"] = three(F[:, :2], F[:, :2], i, j, w)
    print("\nThe other half: Process Contact, Power and Swing, and observed runs\n" + frame(rep["other_half"]))
    print("The grade against itself", {k: round(x, 3) for k, x in rep["half_against_half"].items()})

    # plain averages of k random swings of a half, over several draws
    draws, truth = [], total(F[:, 4:6])
    for seed in range(DRAWS):
        order = pd.Series(np.random.default_rng(seed).random(len(s))).groupby(code).rank(method="first").to_numpy()
        for k in SIZES:
            Z = means(V, code, m, order <= k)
            r, b = (n[i] >= k) & (n[j] >= 100), (n[i] >= k) & (n[j] >= k)
            draws += [(k, name, corr(total(Z[:, c])[i[r]], truth[j[r]], n[j][r])) for name, c in cols.items()]
            draws += [(k, f"{name}, itself", corr(total(Z[:, c])[i[b]], total(Z[:, c])[j[b]], np.ones(b.sum())))
                      for name, c in cols.items()]  # fmt: skip
    sizes = pd.DataFrame(draws, columns=["swings", "name", "r"]).groupby(["name", "swings"], sort=False)["r"].mean()
    rep["by_swings"] = {k: [float(sizes[k, z]) for z in SIZES] for k in dict.fromkeys(sizes.index.get_level_values(0))}
    print("\nObserved runs of the other half by number of swings\n" + pd.DataFrame(
        rep["by_swings"], index=SIZES).T.round(3).to_string())  # fmt: skip

    # the hitter's share of the loss, and the last season held out
    hold = lambda Z: next_season(Z, year + 1 == last)  # noqa: E731
    at_share = lambda keep, x: grade(crossfit(keep, x), XH, fold_of(H["batter"]))  # noqa: E731
    rep["shares"] = {f"{x:.0%} hitter": {"next season": next_season(at_share(every, x)),
                     f"into {last}, unseen": hold(at_share(early, x))} for x in (0, 0.1, 0.2, 0.5, 1)}  # fmt: skip
    print("\nThe hitter's share of the loss\n" + frame(rep["shares"]))
    rep["held_out"] = {"grade": hold(at_share(early, HITTER))} | {k: hold(Z) for k, Z in list(names.items())[1:]}
    print(f"\nFitted without {last}, predicting its observed runs", {k: round(x, 3) for k, x in rep["held_out"].items()})
    if a.report:
        a.report.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
