"""Fits Swing+ (swing_plus.py) and measures it: writes models/swing_plus.npz.

    python swing_plus.py savant/2025 --swings swings_2025.parquet --out /tmp/x.csv    # each season
    python swing_plus_fit.py swings_2023.parquet swings_2024.parquet ...

1. Context: a LightGBM model of each bat trait given the pitch, its location, the count and the
   hands. A swing's trait is what is left.
2. Curves: a hitter's swings are split into odd and even game days. One half's average basis values
   predict the OTHER half's Contact and Power, and either half's of the next or last season
   (penalized regression, both ways round). A trait earns weight only by predicting results that
   it was not measured on, so noise that a hitter's own results share with their traits earns none.
3. Weights by sample size: the covariance of a hitter's two halves is the traits' true covariance
   (signal), and the halves' differences are the noise of one swing. At n swings the best linear
   weights are solve(signal + noise / n, cross).
4. The plus scale: 100 + 15 z over hitter-seasons, weighted by swings and 0.9^(last - season).

Everything reported is for hitters the curves and weights did not see (10 folds of hitters), or,
in the last table, for a season they did not see. The exception is season to season, which compares
the finished grades. Pairs are weighted by the harmonic mean of their swings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import swing_plus as swp

LAM = 3e-4  # curve smoothing
MIN_HALF = 40  # swings in a half-season for it to enter a pair
FOLDS = 10
TREE = {"objective": "regression", "learning_rate": 0.12, "num_leaves": 63, "min_data_in_leaf": 400,
        "feature_fraction": 0.9, "verbose": -1, "max_bin": 127, "seed": 1}  # fmt: skip
LINEAR = {"whiffs": 0.02, "fouls": 0.02, "power": 0.02}


# ---- pieces ----------------------------------------------------------------------------------
def fit_context(s: pd.DataFrame, rows: int = 800_000) -> dict[str, lgb.Booster]:
    X, rng, out = swp.context(s), np.random.default_rng(1), {}
    for name, (column, _, limits) in swp.CURVES.items():
        y = s[column].to_numpy(float).clip(*limits)
        ok = np.flatnonzero(np.isfinite(y))
        ok = np.sort(rng.choice(ok, min(len(ok), rows), replace=False))
        out[name] = lgb.train(TREE, lgb.Dataset(X[ok], y[ok]), 70)
    return out


def rough(m: int) -> np.ndarray:
    """Second differences of neighboring coefficients."""
    D = np.diff(np.eye(m), 2, axis=0)
    return D.T @ D


def stack(parts: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, slice]]:
    """The traits' penalties on one diagonal, and where each trait's coefficients are."""
    at = np.cumsum([0, *map(len, parts.values())])
    P, where = np.zeros((at[-1], at[-1])), {}
    for (k, p), i, j in zip(parts.items(), at, at[1:]):
        P[i:j, i:j], where[k] = p, slice(i, j)
    return P, where


def penalties() -> dict[str, np.ndarray]:
    def surface(a, b):
        return np.kron(rough(a), np.eye(b)) + np.kron(np.eye(a), rough(b)) + 3e-3 * np.eye(a * b)

    la, ev, spray = (len(k) + 2 for k in (swp.LA_KNOTS, swp.EV_KNOTS, swp.SPRAY_KNOTS))
    parts = {k: rough(n + 2) + 1e-3 * np.eye(n + 2) for k, (_, n, _) in swp.CURVES.items()}
    parts |= {k: np.eye(1) * v for k, v in LINEAR.items()}
    parts |= {"ev_la": surface(ev, la), "la_spray": surface(la, spray)}
    return {k: parts[k] for k in swp.TRAITS}


def unit_means(parts: dict, code: np.ndarray, n: int, rows: np.ndarray | None = None) -> np.ndarray:
    """Each unit's mean basis values, trait after trait. parts are already centered."""
    out = []
    for ok, X in parts.values():
        c = code[ok]
        if rows is not None:
            r = rows[ok]
            c, X = c[r], X[r]
        count = np.maximum(np.bincount(c, minlength=n), 1)
        out.append(np.stack([np.bincount(c, x, n) for x in X.T], 1) / count[:, None])
    return np.hstack(out)


def pairs(U: pd.DataFrame, gap: int):
    """Half-seasons of the same hitter and side: (measured on, predicting, weight), both ways."""
    a = U[["season", "batter", "stand", "half", "n"]].reset_index()
    a = a[a["n"] >= MIN_HALF]
    o = a.merge(a, on=["batter", "stand"], suffixes=("", "_o"))
    d = (o["season_o"] - o["season"]).abs()
    o = o[(d == gap) & ((gap > 0) | (o["half"] != o["half_o"]))]
    return o["index"].to_numpy(), o["index_o"].to_numpy(), (2 / (1 / o["n"] + 1 / o["n_o"])).to_numpy()


def fit_curves(X, Y, use, keep, P, lam=LAM):
    i, j, w = (np.concatenate([p[q] for p in use]) for q in range(3))
    r = keep[i] & keep[j]
    i, j, w = i[r], j[r], w[r] / w[r].mean()
    x, y = X[i] - np.average(X[i], axis=0, weights=w), Y[j] - np.average(Y[j], axis=0, weights=w)
    return np.linalg.solve((x.T * w) @ x / len(i) + lam * P, (x.T * w) @ y / len(i))


def trait_values(X, coef, at) -> np.ndarray:
    """(units, 2K): every trait's word on Contact, then on Power."""
    return np.hstack([np.stack([X[:, a] @ coef[a, q] for a in at.values()], 1) for q in (0, 1)])


def moments(V, Y, n, same, keep) -> dict[str, np.ndarray]:
    a, b, _ = same
    r = (a < b) & keep[a]
    a, b = a[r], b[r]
    h = 1 / (1 / n[a] + 1 / n[b])
    w = h / h.sum()
    xa, xb, ya, yb = (Z - w @ Z for Z in (V[a], V[b], Y[a], Y[b]))
    signal = (xa.T * w) @ xb
    vals, vecs = np.linalg.eigh((signal + signal.T) / 2)
    signal = (vecs * vals.clip(vals.max() * 1e-4)) @ vecs.T
    truth = (ya.T * w) @ yb
    D = V[a] - V[b]
    return {"signal": signal, "noise": (D.T * (h / len(h))) @ D,
            "cross": ((xa.T * w) @ yb + (xb.T * w) @ ya) / 2, "truth": (truth + truth.T) / 2}  # fmt: skip


def corr(x, y, w) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, w = x[ok], y[ok], w[ok] / w[ok].sum()
    x, y = x - w @ x, y - w @ y
    return float(w @ (x * y) / np.sqrt((w @ x**2) * (w @ y**2)))


def three(G, Y, i, j, w) -> dict[str, float]:
    return {"contact": corr(G[i, 0], Y[j, 0], w), "power": corr(G[i, 1], Y[j, 1], w),
            "swing": corr(G[i].sum(1), Y[j].sum(1), w)}  # fmt: skip


def season_to_season(d: pd.DataFrame) -> dict:
    """Each hitter-season against the same hitter's next one, weighted by the harmonic mean of their
    swings in the two, so that no minimum is needed."""
    d = d.assign(runs=d["result_contact"] + d["result_power"])
    p = d.merge(d.assign(season=d["season"] - 1), on=["season", "batter"], suffixes=("", "_next"))
    w = (2 / (1 / p["swings"] + 1 / p["swings_next"])).to_numpy(float)
    names = {"Swing+": "swing_runs", "Contact+": "contact_runs", "Power+": "power_runs", "runs": "runs",
             "Contact runs": "result_contact", "Power runs": "result_power"}  # fmt: skip
    v = {k: (p[c].to_numpy(float), p[f"{c}_next"].to_numpy(float)) for k, c in names.items()}
    return {"pairs": len(p), "with itself": {k: corr(*x, w) for k, x in v.items()},
            "with next season's runs": {k: corr(v[k][0], v["runs"][1], w) for k in ("Swing+", "runs")}}  # fmt: skip


# ---- fit and measure -------------------------------------------------------------------------
class Study:
    """Half-seasons, their results, and grades for hitters the fit did not see. design(rows) gives
    every half-season's trait averages, from all its swings or only the chosen rows."""

    def __init__(self, s: pd.DataFrame, results: np.ndarray):
        day = s[["season", "batter", "game_date"]].drop_duplicates().sort_values(["season", "batter", "game_date"])
        day["half"] = day.groupby(["season", "batter"]).cumcount() % 2
        half = s[["season", "batter", "game_date"]].merge(day, how="left")["half"].to_numpy()
        g = s[swp.UNIT].assign(half=half).groupby([*swp.UNIT, "half"], sort=True)
        self.code, self.U = g.ngroup().to_numpy(), g.size().rename("n").reset_index()
        self.s, self.results = s, results
        self.n, self.m = self.U["n"].to_numpy(float), len(self.U)
        R = np.stack([np.bincount(self.code, x, self.m) for x in results.T], 1) / self.n[:, None]
        self.Y, self.actual = R[:, :2], R[:, 2]
        self.same, self.later = pairs(self.U, 0), pairs(self.U, 1)
        self.fold = (self.U["batter"].to_numpy() * 7919 % 104729) % FOLDS
        self.everyone = np.ones(self.m, bool)
        print(f"{len(s):,} swings, {self.m:,} half-seasons, {len(self.same[0]) // 2:,} same-season pairs")

    def setup(self, design, penalty: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Cross-fits the grades, then fits the finished coefficients and moments."""
        self.design = design
        self.X = design(None)
        self.P, self.at = stack(penalty)
        self.V, self.G, self.left, self.fits = self.crossfit(self.everyone)
        coef = fit_curves(self.X, self.Y, (self.same, self.later), self.everyone, self.P)
        return {f"coef_{k}": coef[a] for k, a in self.at.items()} | moments(
            self.V, self.Y, self.n, self.same, self.everyone)  # fmt: skip

    def crossfit(self, keep):
        """Grades for every unit from hitters in other folds (and only the kept units)."""
        X, Y, n, m, fold = self.X, self.Y, self.n, self.m, self.fold
        V, G, left, fits = np.zeros((m, 2 * len(self.at))), np.zeros((m, 2)), np.zeros((m, 3)), {}
        for k in range(FOLDS):
            coef = fit_curves(X, Y, (self.same, self.later), keep & (fold != k), self.P)
            fits[k] = [coef, None]
            V[fold == k] = trait_values(X[fold == k], coef, self.at)
        for k in range(FOLDS):
            fits[k][1] = swp.Model.__new__(swp.Model)
            fits[k][1].a = moments(V, Y, n, self.same, keep & (fold != k))
            for i in np.flatnonzero(fold == k):
                W, left[i] = fits[k][1].weights(n[i])
                G[i] = V[i] @ W
        return V, G, left, fits

    def report(self, d: pd.DataFrame) -> dict:
        """Every measurement; d has the finished hitter-seasons."""
        G, Y, n, m, actual, code, left = self.G, self.Y, self.n, self.m, self.actual, self.code, self.left
        rep, table = {}, {}
        for label, (i, j, w) in (("other half of the season", self.same), ("a half of the next or last season", self.later)):
            table[f"grade -> {label}"] = three(G, Y, i, j, w) | {"actual runs": corr(G[i].sum(1), actual[j], w)}
            table[f"results -> {label}"] = three(Y, Y, i, j, w) | {"actual runs": corr(Y[i].sum(1), actual[j], w)}
        i, j, w = self.same
        table["grade, half against half"] = three(G, G, i, j, w)
        z = (Y[j].sum(1) - G[i].sum(1)) ** 2
        noise = np.average((Y[i].sum(1) - Y[j].sum(1)) ** 2, weights=1 / (1 / n[i] + 1 / n[j])) / np.average(
            1 / n[i] + 1 / n[j], weights=1 / (1 / n[i] + 1 / n[j]))  # fmt: skip
        rep["error_ratio"] = float(np.sqrt(np.average(z / (left[i, 2] + noise / n[j]), weights=w)))
        rep["table"] = table
        print(pd.DataFrame(table).T.round(3).to_string())
        print(f"errors are {rep['error_ratio']:.2f} times the size the standard error says")
        rep["season_to_season"] = yearly = season_to_season(d)
        print(f"\nSeason to season, {yearly['pairs']:,} pairs weighted by the harmonic mean of swings\n" + pd.DataFrame(
            {k: yearly[k] for k in ("with itself", "with next season's runs")}).round(3).to_string())  # fmt: skip

        # by sample size: the first k swings of a half (random order) against the other half
        s, rng = self.s, np.random.default_rng(0)
        order = pd.Series(rng.random(len(s))).groupby(code).rank(method="first").to_numpy()
        bat = {"bat speed": s["bat_speed"].to_numpy(float),
               "exit velocity": s["launch_speed"].where(s["in_play"]).to_numpy(float)}  # fmt: skip
        if "a_bat_speed" in s:
            bat["bat speed"] = s["a_bat_speed"].to_numpy(float)
        sizes = {}
        for k in (25, 50, 100, 200, 400):
            rows = order <= k
            Xk, Gk = self.design(rows), np.zeros((m, 2))
            for q, (cf, mod) in self.fits.items():
                r = self.fold == q
                Gk[r] = trait_values(Xk[r], cf, self.at) @ mod.weights(k)[0]
            cnt = np.maximum(np.bincount(code[rows], minlength=m), 1)[:, None]
            Yk = np.stack([np.bincount(code[rows], x[rows], m) for x in self.results[:, :2].T], 1) / cnt
            r = (n[i] >= k) & (n[j] >= 100)
            b = (n[i] >= k) & (n[j] >= k)
            row = {"grade": three(Gk, Y, i[r], j[r], n[j][r]), "results": three(Yk, Y, i[r], j[r], n[j][r]),
                   "grade repeats": three(Gk, Gk, i[b], j[b], np.ones(b.sum())),
                   "results repeat": three(Yk, Yk, i[b], j[b], np.ones(b.sum()))}  # fmt: skip
            for name, v in bat.items():
                ok = rows & np.isfinite(v)
                mean = np.bincount(code[ok], v[ok], m) / np.maximum(np.bincount(code[ok], minlength=m), 1)
                row[name] = {"swing": corr(mean[i[r]], Y[j[r]].sum(1), n[j][r])}
            sizes[k] = row
        rep["by_swings"] = sizes
        print("\nSwing by number of swings\n" + pd.DataFrame(
            {k: {name: v["swing"] for name, v in row.items()} for k, row in sizes.items()}).round(3).to_string())  # fmt: skip

        # the last season held out: context models aside, nothing has seen it, nor the hitters
        year = self.U["season"].to_numpy()
        last = year == year.max()
        if not last.all():
            _, H, _, _ = self.crossfit(~last)
            hold = {}
            for label, (i, j, w), r in (("half to half", self.same, last[self.same[0]]),
                                        ("last season to this", self.later, last[self.later[1]])):  # fmt: skip
                for name, Z in (("grade", H), ("results", Y)):
                    hold[f"{name}, {label}"] = three(Z, Y, i[r], j[r], w[r]) | {
                        "actual runs": corr(Z[i[r]].sum(1), actual[j[r]], w[r])}  # fmt: skip
            rep["held_out"] = {"season": int(year.max()), "table": hold}
            print(f"\nFitted without {year.max()}, tested on it\n" + pd.DataFrame(hold).T.round(3).to_string())
        return rep


def plus_scale(d: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Mean and SD of each value over hitter-seasons, weighted by swings and recency."""
    w, out = (d["swings"] * 0.9 ** (d["season"].max() - d["season"])).to_numpy(float), {}
    for seg in ("swing", *swp.SEGMENTS):
        x = d[f"{seg}_runs"].to_numpy()
        mean = np.average(x, weights=w)
        out[seg] = {"mean": float(mean), "sd": float(np.sqrt(np.average((x - mean) ** 2, weights=w)))}
    return out


def finish(model_class, arrays: dict, meta: dict, raw: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Grades every hitter-season, sets the plus scale from them and writes the model."""
    pack = lambda: np.frombuffer(json.dumps(meta).encode(), np.uint8)  # noqa: E731
    model = model_class(arrays | {"meta": pack()})
    units = model.grade(model.traits(raw))
    d = model.combine(units.drop(columns=[c for c in units if c[:2] in ("c_", "p_")]))
    meta["plus"] = plus_scale(d)
    np.savez_compressed(out, **arrays | {"meta": pack()})
    print(f"-> {out} ({out.stat().st_size / 1e6:.2f} MB)", json.dumps(meta["plus"]))
    return d


def centered_results(s: pd.DataFrame, seasons: list[int]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Contact, Power and actual runs over the season's average swing, and those averages."""
    season = s["season"].to_numpy()
    results = np.column_stack([s["contact"], s["power"].fillna(0), s["runs_over"]]).astype(float)
    c = np.stack([results[season == y].mean(0) for y in seasons])
    names = ("contact", "power", "runs_over")
    return results - c[np.searchsorted(seasons, season)], {
        f"center_result_{k}": c[:, [q]] for q, k in enumerate(names)}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("swings", type=Path, nargs="+", help="swing_plus.py --swings files")
    ap.add_argument("--out", type=Path, default=swp.HERE / "models" / swp.MODEL)
    ap.add_argument("--report", type=Path, help="also write the measurements (.json)")
    a = ap.parse_args()
    raw = pd.concat([pd.read_parquet(f) for f in a.swings], ignore_index=True)
    s = raw[raw["tracked"].to_numpy(bool)].reset_index(drop=True)
    seasons = sorted(int(y) for y in s["season"].unique())
    season = s["season"].to_numpy()
    arrays = {"truth": np.eye(2)}

    # context, then each season centered on its own average
    boosters = fit_context(s)
    arrays |= {f"context_{k}": np.frombuffer(b.model_to_string().encode(), np.uint8) for k, b in boosters.items()}
    blank = {f"knots_{k}": np.zeros(1) for k in swp.CURVES} | {f"coef_{k}": np.zeros((1, 2)) for k in swp.TRAITS}
    ball = s["in_play"].to_numpy(bool) & s[["launch_speed", "launch_angle", "spray_angle"]].notna().all(axis=1)
    rank = swp.EVRank.fit(*(s.loc[ball, c].to_numpy(float) for c in ("launch_speed", "launch_angle", "spray_angle")))
    arrays["ev_rank"] = rank.table
    s = swp.Model(arrays | blank | {"meta": np.frombuffer(b'{"seasons": []}', np.uint8)}).adjust(s)
    for name, (column, knots, limits) in swp.CURVES.items():
        v = s[f"a_{name}"].to_numpy(float)
        before = s[column].to_numpy(float).clip(*limits)
        print(f"{name}: the pitch explains {1 - np.nanvar(v) / np.nanvar(before):.0%} of a swing's variance")
        c = np.array([[np.nanmean(v[season == y])] for y in seasons])
        s[f"a_{name}"] = v - c[np.searchsorted(seasons, season), 0]
        arrays[f"center_a_{name}"] = c
        arrays[f"knots_{name}"] = np.linspace(*np.nanpercentile(s[f"a_{name}"], [1, 99]), knots)
    parts = swp.basis(s, {k: arrays[f"knots_{k}"] for k in swp.CURVES}, rank)
    for name, (ok, X) in parts.items():
        c = np.stack([X[season[ok] == y].mean(0, dtype=float) for y in seasons])
        arrays[f"center_{name}"] = c
        parts[name] = ok, X - c[np.searchsorted(seasons, season[ok])].astype(np.float32)
    results, centers = centered_results(s, seasons)
    arrays |= centers

    study = Study(s, results)
    arrays |= study.setup(lambda rows: unit_means(parts, study.code, study.m, rows), penalties())
    d = finish(swp.Model, arrays, {"seasons": seasons, "traits": swp.TRAITS, "swings": len(s)}, raw, a.out)
    report = study.report(d)
    if a.report:
        a.report.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
