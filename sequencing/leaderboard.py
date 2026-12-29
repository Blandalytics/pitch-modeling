"""The pitcher metric: how much his sequencing is worth, from the values of value.py.

    python leaderboard.py DATA_DIR OUT_DIR 2023=a.npz 2024=b.npz ...

The number: runs per 2,000 pitches after the first of a plate appearance (about 3,000 pitches in all), against the league that season,
+ = good for the pitcher, pulled toward average by how little he threw. First pitches do not count: their value predicts nothing about a
pitcher's other games, while the value of later ones does. Writes one file by season and one for all seasons together, and prints how far
the metric can be trusted: half-season reliability, season to season, and the slope of results in his other games on the number.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from value import KEY

UNIT, LEAST, LEAST_ALL = 2000, 700, 1500  # runs per so many pitches; the fewest for a percentile, in a season and in all of them
NAMES = {"raw": "before_pull", "beyond_plv": "results_beyond_plv", "plv": "plv_runs"}
rng = np.random.default_rng(0)


def load(data, season, file):
    d = pd.read_parquet(Path(data) / f"{season}.parquet", columns=KEY + ["pitcher", "pitcher_name", "y", "plv"])
    d = d.sort_values(KEY, ignore_index=True)
    d["pos"] = d.groupby(KEY[:3]).cumcount()
    z = np.load(file)
    k = z["keep"]
    row = z["pool"][k]
    C, P, M = (z[c][:, k].mean(0) for c in "CPM")
    parts = pd.DataFrame(z["key"][row], columns=KEY).assign(order=z["value"][row] - C - P + M, mix=M)
    d = d.merge(pd.DataFrame(z["key"], columns=KEY).assign(value=z["value"]), on=KEY, how="left", validate="one_to_one")
    d = d.merge(parts, on=KEY, how="left", validate="one_to_one")
    return d[d.y.notna()]


def halves(d):
    """0 or 1: every other game of each pitcher"""
    return d.groupby("pitcher").game_pk.transform(lambda g: pd.factorize(g)[0]) % 2


def covariance(x, y, w):
    return np.average((x - np.average(x, weights=w)) * (y - np.average(y, weights=w)), weights=w)


def pair(a, b, least):
    """Pitchers with enough pitches in both sets: their two means of value, and the weights"""
    g = [s.groupby("pitcher").value.agg(["mean", "size"]) for s in (a, b)]
    t = g[0].join(g[1], rsuffix="2", how="inner")
    t = t[(t["size"] >= least) & (t["size2"] >= least)]
    return t["mean"].to_numpy(), t["mean2"].to_numpy(), (1 / (1 / t["size"] + 1 / t["size2"])).to_numpy()


def correlation(x, y, w):
    r = lambda i: covariance(x[i], y[i], w[i]) / np.sqrt(covariance(x[i], x[i], w[i]) * covariance(y[i], y[i], w[i]))
    return r(np.arange(len(x))), np.std([r(rng.integers(0, len(x), len(x))) for _ in range(400)])


def board(d, least):
    """One row per pitcher. The spread between pitchers and the noise of one pitch come from comparing halves."""
    half = halves(d)
    x, y, w = pair(d[half == 0], d[half == 1], 100)
    spread, noise = covariance(x, y, w), np.mean((x - y) ** 2 * w)
    g = d.groupby("pitcher").agg(name=("pitcher_name", "last"), pitches=("y", "size"), raw=("value", "mean"), mix=("mix", "mean"),
                                 order=("order", "mean"), beyond_plv=("y", "mean"), plv=("plv", "mean"))
    keep = g.pitches / (g.pitches + noise / spread)
    g["value"] = UNIT * keep * g.raw
    g["give_or_take"] = UNIT * np.sqrt(spread * (1 - keep)) * 1.2816  # 80%
    g["total_runs"] = g.value * g.pitches / UNIT
    g[["raw", "mix", "order", "beyond_plv", "plv"]] *= UNIT
    q = g.pitches >= least
    g.loc[q, "percentile"] = (99 * g.value[q].rank(pct=True)).round().clip(1, 99)
    g["name"] = g.name.str.replace(r"^(.*), (.*)$", r"\2 \1", regex=True)
    g = g.reset_index().rename(columns=NAMES).sort_values("value", ascending=False)
    return g[["name", "pitcher", "pitches", "value", "give_or_take", "percentile", "total_runs", "before_pull", "mix", "order",
              "results_beyond_plv", "plv_runs"]].round(2)


def slope(D, where):
    """Results in his other games, on pitches `where`, for each run of the metric"""
    R = []
    for s, d in D.items():
        half, later = halves(d), d.pos > 0
        for h in (0, 1):
            x = d[(half == h) & later].groupby("pitcher").value.agg(["mean", "size"])
            q = d[(half != h) & where(d.pos)]
            y = q.groupby("pitcher").y.agg(["mean", "size"])
            t = x.join(y, rsuffix="2", how="inner").query("size >= 50")
            R.append(t.assign(mean2=t.mean2 - q.y.mean(), g=f"{s}{h}").reset_index())
    q = pd.concat(R)
    x, y, w0 = (q[c].to_numpy(float) for c in ("mean", "mean2", "size2"))
    g, p = pd.factorize(q.g)[0], pd.factorize(q.pitcher)[0]

    def fit(w):
        a, b = (v - (np.bincount(g, w * v) / np.bincount(g, w))[g] for v in (x, y))
        return (w * a * b).sum() / (w * a * a).sum()
    n = p.max() + 1
    return fit(w0), np.std([fit(w0 * np.bincount(rng.integers(0, n, n), minlength=n)[p]) for _ in range(400)])


def main():
    data, out = sys.argv[1], Path(sys.argv[2])
    D = {int(s): load(data, s, f) for s, f in (a.split("=") for a in sys.argv[3:])}
    L = {}
    for s, d in D.items():
        L[s] = d[d.pos > 0].copy()
        r, e = correlation(*pair(*(L[s][halves(d)[d.pos > 0] == h] for h in (0, 1)), 100))
        print(f"{s}: half-season reliability {r:.2f} ± {e:.2f}, full season {2*r/(1+r):.2f}")
        for c in ("value", "order", "mix", "y", "plv"):
            L[s][c] -= L[s][c].mean()
    for a, b in zip(sorted(L), sorted(L)[1:]):
        r, e = correlation(*pair(L[a], L[b], 300))
        print(f"{a} to {b}: r {r:.2f} ± {e:.2f}")
    for name, w in (("first pitches", lambda p: p == 0), ("second and third", lambda p: p.isin([1, 2])), ("fourth on", lambda p: p >= 3)):
        b, e = slope(D, w)
        print(f"results in his other games per run of the metric, {name}: {b:+.2f} ± {e:.2f}")
    out.mkdir(parents=True, exist_ok=True)
    seasons = [board(d, LEAST).assign(season=s) for s, d in sorted(L.items(), reverse=True)]
    pd.concat(seasons).to_csv(out / "sequencing_value_by_season.csv", index=False)
    everything = board(pd.concat(L.values()), LEAST_ALL)
    everything.to_csv(out / "sequencing_value_all_seasons.csv", index=False)
    print(everything[everything.percentile.notna()].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
