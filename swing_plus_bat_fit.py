"""Fits the per-swing Swing+ from bat tracking (swing_plus_bat.py) and measures it.

    python swing_plus_bat_fit.py swings_2023.parquet swings_2024.parquet ...

The files are swing_plus.py --swings files: their Process Contact and Power are the targets.

One set of curves has to do two jobs, and the loss is nine parts the first to one part the second:

    the swing     its grade against that swing's own Contact and Power
    the hitter    the average grade of their swings in a half-season against the Contact and Power
                  of their OTHER swings (the other half, and the next and last season's halves)

The first keeps a swing's grade equal to what swings like it were worth. The second keeps the curves
from reading what the pitch did to a swing as the hitter's skill, which matters most for Contact.
More weight on it ranks hitters hardly any better and drifts away from what single swings return.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import swing_plus_bat as bat
from swing_plus import spline
from swing_plus_fit import FOLDS, corr, pairs, season_to_season, three

KNOTS = 13
HITTER = 0.1  # the hitter's share of the loss
LAM = 1e-5  # curve smoothing
DRAWS = 10  # random samples behind each small-sample number


class Sums:
    """Least-squares sums per fold of hitters, so that any subset can be fitted at once."""

    def __init__(self, X, Y, w, fold):
        w = np.ones(len(X)) if w is None else w
        cut = [fold == k for k in range(FOLDS)]
        self.xx = np.stack([(X[r].T * w[r]) @ X[r] for r in cut])
        self.xy = np.stack([(X[r].T * w[r]) @ Y[r] for r in cut])
        self.yy = np.stack([w[r] @ Y[r] ** 2 for r in cut])
        self.w = np.array([w[r].sum() for r in cut])

    def scaled(self, keep, q):
        """The sums over the kept folds, for a loss of 1 when nothing is explained."""
        total = self.yy[keep, q].sum()
        return self.xx[keep].sum(0) / total, self.xy[keep, :, q].sum(0) / total


def solve(swing: Sums, hitter: Sums, keep, share=HITTER) -> np.ndarray:
    m = KNOTS + 2
    D = np.diff(np.eye(m), 2, axis=0)
    P = np.kron(np.eye(len(bat.FIELDS)), D.T @ D + 1e-3 * np.eye(m))
    out = []
    for q in (0, 1):
        a, b = swing.scaled(keep, q)
        c, d = hitter.scaled(keep, q)
        out.append(np.linalg.solve((1 - share) * a + share * c + LAM * P, (1 - share) * b + share * d))
    return np.stack(out, 1)


def slope(x, y, w=None) -> float:
    """Runs of result per run of grade: 1 is an honest scale."""
    w = np.ones(len(x)) if w is None else w
    x, y = x - np.average(x, weights=w), y - np.average(y, weights=w)
    return float((w * x * y).sum() / (w * x * x).sum())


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
    s = s[bat.tracked(s)].reset_index(drop=True)
    season = s["season"].to_numpy(int)
    seasons = sorted(int(y) for y in np.unique(season))
    at = np.searchsorted(seasons, season)

    # each swing's basis and results, over its season's average swing
    knots = np.stack([np.linspace(*np.nanpercentile(s[f], [0.5, 99.5]), KNOTS) for f in bat.FIELDS])
    X = np.hstack([spline(s[f].to_numpy(float), k) for f, k in zip(bat.FIELDS, knots)])
    center = np.stack([X[season == y].mean(0, dtype=float) for y in seasons])
    X -= center[at].astype(np.float32)
    R = np.column_stack([s["contact"], s["power"].fillna(0), s["runs_over"]]).astype(float)
    R -= np.stack([R[season == y].mean(0) for y in seasons])[at]

    # half-seasons by odd and even game day, and their pairs
    day = s[["season", "batter", "game_date"]].drop_duplicates().sort_values(["season", "batter", "game_date"])
    day["half"] = day.groupby(["season", "batter"]).cumcount() % 2
    half = s[["season", "batter", "game_date"]].merge(day, how="left")["half"]
    g = s[["season", "batter", "stand"]].assign(half=half).groupby(["season", "batter", "stand", "half"], sort=True)
    code, U = g.ngroup().to_numpy(), g.size().rename("n").reset_index()
    n, m, year = U["n"].to_numpy(float), len(U), U["season"].to_numpy()

    def means(V, rows=slice(None)):
        c = code[rows]
        count = np.maximum(np.bincount(c, minlength=m), 1)
        return np.stack([np.bincount(c, v, m) for v in V[rows].T], 1) / count[:, None]

    XU, YU = means(X), means(R)
    Y, actual = YU[:, :2], YU[:, 2]
    same, later = pairs(U, 0), pairs(U, 1)
    i, j, w = (np.concatenate(p) for p in zip(same, later))
    fold = (U["batter"].to_numpy() * 7919 % 104729) % FOLDS
    print(f"{len(s):,} swings, {m:,} half-seasons, {len(same[0]) // 2:,} same-season pairs")

    swing, hitter = Sums(X, R[:, :2], None, fold[code]), Sums(XU[i], Y[j], w, fold[i])
    coef = solve(swing, hitter, np.arange(FOLDS))
    arrays = {"knots": knots, "center": center.reshape(len(seasons), len(bat.FIELDS), -1),
              "coef": coef.reshape(len(bat.FIELDS), -1, 2)}  # fmt: skip
    meta = {"seasons": seasons, "fields": bat.FIELDS, "swings": len(s),
            "plus": {k: {"mean": 0.0, "sd": 1.0} for k in bat.PLUS}}  # fmt: skip
    pack = lambda: arrays | {"meta": np.frombuffer(json.dumps(meta).encode(), np.uint8)}  # noqa: E731
    graded = bat.Model(pack()).grade(s).assign(result_contact=R[:, 0], result_power=R[:, 1])
    d = bat.hitters(graded)
    d[["result_contact", "result_power"]] = graded.groupby(["season", "batter"])[
        ["result_contact", "result_power"]].mean().to_numpy()  # fmt: skip
    v = (d["swings"] * 0.9 ** (seasons[-1] - d["season"])).to_numpy(float)
    for k in bat.PLUS:
        x = d[f"{k}_runs"].to_numpy()
        mean = np.average(x, weights=v)
        meta["plus"][k] = {"mean": float(mean), "sd": float(np.sqrt(np.average((x - mean) ** 2, weights=v)))}
    np.savez_compressed(a.out, **pack())
    print(f"-> {a.out} ({a.out.stat().st_size / 1e3:.0f} KB)", json.dumps(meta["plus"]))

    # ---- measurements: every hitter graded by curves fitted to other hitters
    def crossfit(swing, hitter, share=HITTER):
        C = np.stack([solve(swing, hitter, np.arange(FOLDS) != k, share) for k in range(FOLDS)])
        return np.einsum("ij,ijq->iq", XU, C[fold]), C

    def against(Z, rows=lambda p: slice(None)):
        out = {}
        for label, p in (("other half", same), ("next or last season", later)):
            i, j, w = (q[rows(p)] for q in p)
            out[label] = three(Z, Y, i, j, w) | {"actual runs": corr(Z[i].sum(1), actual[j], w)}
        return out

    rep, frame = {}, lambda t: pd.DataFrame(t).T.round(3).to_string()  # noqa: E731
    G, C = crossfit(swing, hitter)
    table = {f"{name} -> {k}": v for name, Z in (("grade", G), ("results", Y)) for k, v in against(Z).items()}
    i, j, w = same
    table["grade, half against half"] = three(G, G, i, j, w)
    rep["table"] = table
    print(frame(table))

    each = np.concatenate([np.einsum("ij,ijq->iq", x, C[f]) for x, f in zip(
        np.array_split(X, 40), np.array_split(fold[code], 40))])  # fmt: skip
    seg = {"contact": (each[:, 0], R[:, 0]), "power": (each[:, 1], R[:, 1]), "swing": (each.sum(1), R[:, :2].sum(1))}
    unit = {"contact": (G[i, 0], Y[j, 0], w), "power": (G[i, 1], Y[j, 1], w), "swing": (G[i].sum(1), Y[j].sum(1), w)}
    one = np.ones(len(s))
    rep["swing"] = {"correlation with its own result": {k: corr(*x, one) for k, x in seg.items()},
                    "runs per run of grade, swings": {k: slope(*x) for k, x in seg.items()},
                    "runs per run of grade, hitters": {k: slope(*x) for k, x in unit.items()}}  # fmt: skip
    print("\nOne swing at a time\n" + frame(rep["swing"]))
    total, runs = seg["swing"]
    h = pd.Series(s["season"].astype(str) + s["batter"].astype(str))
    inside = total - pd.Series(total).groupby(h).transform("mean").to_numpy()
    own_runs = runs - pd.Series(runs).groupby(h).transform("mean").to_numpy()
    rep["tenths"] = {"all swings": tenths(total, s, runs), "within a hitter": tenths(inside, s, own_runs)}
    for k, t in rep["tenths"].items():
        print(f"\nTenths of the grade, {k}\n" + pd.DataFrame(t).T.round(2).to_string())

    rep["season_to_season"] = yearly = season_to_season(d)
    print(f"\nSeason to season, {yearly['pairs']:,} pairs weighted by the harmonic mean of swings\n" + pd.DataFrame(
        {k: yearly[k] for k in ("with itself", "with next season's runs")}).round(3).to_string())  # fmt: skip

    # plain averages of k random swings of a half against the other half, over several draws
    V, draws = np.column_stack([each, R[:, :2], s["bat_speed"]]), []
    for seed in range(DRAWS):
        order = pd.Series(np.random.default_rng(seed).random(len(s))).groupby(code).rank(method="first").to_numpy()
        for k in (25, 50, 100, 200, 400):
            Z = means(V, order <= k)
            grade, results = Z[:, :2], Z[:, 2:4]
            r, b = (n[i] >= k) & (n[j] >= 100), (n[i] >= k) & (n[j] >= k)
            row = {"grade": three(grade, Y, i[r], j[r], n[j][r]), "results": three(results, Y, i[r], j[r], n[j][r]),
                   "bat speed": {"swing": corr(Z[i[r], 4], Y[j[r]].sum(1), n[j][r])},
                   "grade repeats": three(grade, grade, i[b], j[b], np.ones(b.sum())),
                   "results repeat": three(results, results, i[b], j[b], np.ones(b.sum()))}  # fmt: skip
            draws += [(k, name, seg, x) for name, v in row.items() for seg, x in v.items()]
    mean = pd.DataFrame(draws, columns=["k", "name", "seg", "r"]).groupby(["k", "name", "seg"], sort=False)["r"].mean()
    sizes = {}
    for (k, name, seg), x in mean.items():
        sizes.setdefault(k, {}).setdefault(name, {})[seg] = float(x)
    rep["by_swings"] = sizes
    print("\nSwing by number of swings\n" + pd.DataFrame(
        {k: {x: v["swing"] for x, v in row.items()} for k, row in sizes.items()}).round(3).to_string())  # fmt: skip

    # the share of the loss, and the last season held out: neither it nor the hitters were seen
    shares = {f"{x:.0%} hitter": against(crossfit(swing, hitter, x)[0])["other half"] for x in (0, 0.1, 0.25, 0.5, 1)}
    rep["shares"] = shares
    print("\nShare of the loss, against the other half\n" + frame(shares))
    if len(seasons) > 1:
        old, i, j, w = season < seasons[-1], *(np.concatenate(p) for p in zip(same, later))
        r = (year[i] < seasons[-1]) & (year[j] < seasons[-1])
        H, _ = crossfit(Sums(X[old], R[old, :2], None, fold[code[old]]), Sums(XU[i[r]], Y[j[r]], w[r], fold[i[r]]))
        rep["held_out"] = {f"{name} -> {k}": v for name, Z in (("grade", H), ("results", Y))
                           for k, v in against(Z, lambda p: year[p[1]] == seasons[-1]).items()}  # fmt: skip
        print(f"\nFitted without {seasons[-1]}, tested on it\n" + frame(rep["held_out"]))
    if a.report:
        a.report.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
