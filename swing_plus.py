"""Swing+: how many runs a hitter's swing is worth, whatever pitches they saw.

    python swing_plus.py savant/ --out swing_plus_2026.csv     # a folder of Statcast Search exports

A swing's value is what it added over what the models expected of a swing at that pitch, location
and count (hitter_response.py), in runs per 100 swings:

    Contact   the whiff, the foul or an average ball in play, less the expected swing
    Power     the batted ball less an average ball in play there; 0 without a ball in play
    Swing     Contact + Power

Results take most of a season to settle, so the grade is not the average result. Each swing is
scored on ten traits, and each trait's average is weighted by what it says about the runs the same
hitter adds on their OTHER swings (swing_plus_fit.py):

    bat_speed, attack_angle, attack_direction, tilt     how the bat moved
    squared                                            how much of the possible exit velocity they got
    whiffs, fouls                                      against what the pitch should have drawn
    ev_la, la_spray                                    where the batted balls are in EV x LA x spray
    power                                              the batted balls' value

The first five are taken against what hitters do with that pitch (location, velocity, movement,
approach angle, count, hands), so a hitter is not credited for the pitches they saw. Each trait goes
through a curve before it is averaged, as Stuff+ averages pitch values: the average of a curve
depends on the whole distribution of the hitter's swings, not only on their mean.

The weights depend on the number of swings. A trait's average over n swings is its true value plus
noise / n, so few swings lean on what settles at once (bat speed) and many lean on results.

    plus = 100 + 15 * (runs per 100 swings - mean) / sd         the scale of plus_scale_constants.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

import abs_2026
import hitter_response as hr
import savant_swings
import score_pitches as sp
import xwoba_ev

HERE = Path(__file__).resolve().parent
MODEL = "swing_plus.npz"
UNIT = ["season", "batter", "stand"]  # a switch hitter has two swings
SEGMENTS = ("contact", "power")
CONTEXT = ["x_b", "z_n", "velo", "mx_b", "ivb", "vaa", "haa", "balls", "strikes", "platoon",
           "stand_l", "grp"]  # fmt: skip
CURVES = {  # trait -> (the swing's column, number of knots, limits before the context model)
    "bat_speed": ("bat_speed", 7, (35, 95)),
    "attack_angle": ("attack_angle", 7, (-40, 60)),
    "attack_direction": ("attack_direction", 7, (-70, 70)),
    "tilt": ("tilt", 6, (-90, 90)),
    "squared": ("squared", 7, (0, 1.05)),
}
TRAITS = [*CURVES, "whiffs", "fouls", "ev_la", "la_spray", "power"]
LA_KNOTS = np.array([-40, -15, 0, 12, 25, 40, 65.0])
EV_KNOTS = np.linspace(0, 1, 5)
SPRAY_KNOTS = np.linspace(-50, 50, 5)
LEAGUE_SWINGS = 20_000  # a new season is centered on its own swings from here
FULL = 0.5  # share of swings that must have bat tracking for a grade


# ---- one row per swing -----------------------------------------------------------------------
def swings(raw: pd.DataFrame) -> pd.DataFrame:
    """Savant pitches -> every swing, valued against its context, with its bat tracking."""
    d = savant_swings.to_statfast(raw)
    models = sp.load_models(HERE / "models")
    by_count = sp.load_constants(HERE / "constants")[2]
    env = abs_2026.load(HERE / "constants" / abs_2026.FILE)
    df = hr.respond(hr.expected(d, models, env, "pre"), by_count, xwoba_ev.Model.load())
    df = hr.strike_zone(df)
    rv = by_count.to_numpy()[:, sp._count(df)]
    outcome = df["outcome"].map({o: i for i, o in enumerate(sp.OUTCOMES)}).to_numpy(int)
    df["runs"] = rv[outcome, np.arange(len(df))]
    s = df[df["swing"]].reset_index(drop=True)
    s["x_whiff"] = s["p_swinging_strike"] / s["x_swing"]
    s["x_foul"] = s["p_foul"] / s["x_swing"]

    # the pitch's angles as it reaches the plate, and its movement, from the hitter's side
    vy = -np.sqrt(s["vy0"] ** 2 - 2 * s["ay"] * (50 - 17 / 12))
    t = (vy - s["vy0"]) / s["ay"]
    side = np.where(s["stand"] == "R", -1, 1)
    s["vaa"] = np.degrees(np.arctan((s["vz0"] + (s["az"] - sp.G) * t) / -vy))
    s["haa"] = np.degrees(np.arctan((s["vx0"] + s["ax"] * t) / -vy)) * side
    s["mx_b"] = -s["hb"] * np.where(s["stand"] == "R", -1.0, 1.0)

    # what the bat did
    s["tracked"] = (s["bat_speed"].notna() & s["swing_length"].gt(0) & s["attack_angle"].notna()).to_numpy(bool)
    touched = s["tracked"] & s["launch_speed"].notna() & s["outcome"].ne("swinging_strike")
    s["squared"] = (s["launch_speed"] / (1.23 * s["bat_speed"] + 0.2116 * s["velo"])).where(touched)
    s["contact"] = 100 * s["contact"]
    s["power"] = 100 * s["power"].where(s["in_play"])
    s["runs_over"] = 100 * (s["runs"] - s["v_swing"])
    s["observed"] = 100 * s["delta_run_exp"]  # what the swing did to run expectancy, no model in it
    return s[SWING_COLS]


SWING_COLS = ["game_pk", "game_date", "season", "at_bat_index", "pitch_number", "batter",
              "batter_name", "bat_team", "stand", "pitcher", "pt", "group", "outcome", "in_play",
              "x_b", "z_n", "velo", "mx_b", "ivb", "vaa", "haa", "balls", "strikes", "platoon",
              "x_whiff", "x_foul", "v_swing", "contact", "power", "runs_over", "observed",
              "launch_speed", "launch_angle", "spray_angle", "tracked", "bat_speed",
              "swing_length", "attack_angle", "attack_direction", "tilt", "intercept_x",
              "squared"]  # fmt: skip


# ---- the ten traits of a swing ---------------------------------------------------------------
def context(s: pd.DataFrame) -> np.ndarray:
    group = s["group"].map({"Fastball": 0, "Breaking": 1, "Offspeed": 2})
    x = s.assign(stand_l=(s["stand"].to_numpy(object) == "L").astype(int), grp=group.to_numpy(float))
    return x[CONTEXT].to_numpy(np.float32)


def spline(x: np.ndarray, knots: np.ndarray, k: int = 3) -> np.ndarray:
    t = np.r_[[knots[0]] * k, knots, [knots[-1]] * k]
    x = np.clip(x, knots[0], knots[-1] - 1e-9)
    return BSpline.design_matrix(x, t, k).toarray().astype(np.float32)


def _tensor(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ik->ijk", a, b).reshape(len(a), -1)


class EVRank:
    """An exit velocity's percentile among batted balls of its launch angle (4 degree bins) and
    spray (10 degrees), or of its launch angle alone where those have fewer than 200 balls: how
    hard a ball was hit for the kind of ball it was."""

    GRID = np.linspace(0, 1, 101)

    def __init__(self, table: np.ndarray):
        self.table = table  # (35 launch-angle bins, 11 spray bins, 101 quantiles)

    @staticmethod
    def bins(la, spray):
        return ((np.clip(la, -60, 79) + 60) // 4).astype(int), ((np.clip(spray, -50, 50) + 50) // 10).astype(int)

    @classmethod
    def fit(cls, ev, la, spray, min_n: int = 200) -> EVRank:
        a, b = cls.bins(la, spray)
        table = np.zeros((35, 11, len(cls.GRID)), np.float32)
        for i in range(35):
            row = a == i
            near = row if row.sum() >= min_n else np.abs(a - i) <= 3
            table[i] = np.quantile(ev[near], cls.GRID)
            for j in range(11):
                cell = row & (b == j)
                if cell.sum() >= min_n:
                    table[i, j] = np.quantile(ev[cell], cls.GRID)
        return cls(table)

    def __call__(self, ev, la, spray) -> np.ndarray:
        a, b = self.bins(la, spray)
        out, cell = np.empty(len(ev)), a * 11 + b
        order = np.argsort(cell, kind="stable")
        for rows in np.split(order, np.flatnonzero(np.diff(cell[order])) + 1):
            if len(rows):
                out[rows] = np.interp(ev[rows], self.table[a[rows[0]], b[rows[0]]], self.GRID)
        return out


def basis(s: pd.DataFrame, knots: dict, rank: EVRank) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """trait -> (rows it is measured on, its curve's basis there). s has the context-adjusted
    columns a_<trait>."""
    out = {}
    for name in CURVES:
        v = s[f"a_{name}"].to_numpy(float)
        ok = np.isfinite(v)
        out[name] = ok, spline(v[ok], knots[name])
    every = np.ones(len(s), bool)
    outcome = s["outcome"].to_numpy(object)
    for name, what, chance in (("whiffs", "swinging_strike", "x_whiff"), ("fouls", "foul", "x_foul")):
        out[name] = every, ((outcome == what) - s[chance].to_numpy(float)).astype(np.float32)[:, None]
    ev, la, spray = (s[c].to_numpy(float) for c in ("launch_speed", "launch_angle", "spray_angle"))
    ok = s["in_play"].to_numpy(bool) & np.isfinite(ev) & np.isfinite(la) & np.isfinite(spray)
    by_la = spline(la[ok], LA_KNOTS)
    out["ev_la"] = ok, _tensor(spline(rank(ev[ok], la[ok], spray[ok]), EV_KNOTS), by_la)
    out["la_spray"] = ok, _tensor(by_la, spline(spray[ok], SPRAY_KNOTS))
    p = s["power"].to_numpy(float)
    ok = np.isfinite(p)
    out["power"] = ok, (p[ok, None] / 100).astype(np.float32)
    return out


# ---- the model -------------------------------------------------------------------------------
class Model:
    """What swing_plus_fit.py wrote to models/swing_plus.npz."""

    def __init__(self, arrays: dict):
        self.a = arrays
        self.meta = json.loads(bytes(arrays["meta"]).decode())
        self.knots = {k: arrays[f"knots_{k}"] for k in CURVES}
        self.rank = EVRank(arrays["ev_rank"])
        self.coef = {k: arrays[f"coef_{k}"] for k in TRAITS}  # (basis, segments)
        self.boosters = {k: lgb.Booster(model_str=bytes(arrays[f"context_{k}"]).decode()) for k in CURVES}

    @classmethod
    def load(cls, path: Path | None = None) -> Model:
        with np.load(path or HERE / "models" / MODEL) as z:
            return cls({k: z[k] for k in z.files})

    def adjust(self, s: pd.DataFrame) -> pd.DataFrame:
        """a_<trait>: the bat's movement less what that pitch usually draws, by season."""
        X, s = context(s), s.copy()
        for name, (column, _, limits) in CURVES.items():
            y = s[column].where(s["tracked"]).to_numpy(float).clip(*limits)
            ok = np.isfinite(y)
            y[ok] -= self.boosters[name].predict(X[ok])
            s[f"a_{name}"] = y
        return s

    def center(self, season: int, name: str, values: np.ndarray, n_swings: int) -> np.ndarray:
        """The league average to take off: the fitted season's, or this data's for a new one."""
        seasons = self.meta["seasons"]
        if season in seasons:
            return self.a[f"center_{name}"][seasons.index(season)]
        if n_swings >= LEAGUE_SWINGS:
            return values.mean(0)
        return self.a[f"center_{name}"][-1]

    def traits(self, s: pd.DataFrame, by: list[str] = UNIT) -> pd.DataFrame:
        """One row per unit: its swings, results, and what each trait's average says about its
        Contact (c_<trait>) and Power (p_<trait>)."""
        s = s[s["tracked"].to_numpy(bool)].reset_index(drop=True)
        s = self.adjust(s)
        season = s["season"].to_numpy()
        for name in CURVES:
            for y in np.unique(season):
                r = season == y
                v = s.loc[r, f"a_{name}"].to_numpy(float)
                s.loc[r, f"a_{name}"] = v - self.center(y, f"a_{name}", v[np.isfinite(v)][:, None], r.sum())[0]
        g = s.groupby(by, sort=True)
        code, n = g.ngroup().to_numpy(), len(g)
        out = g.agg(name=("batter_name", "last"), team=("bat_team", "last"), swings=("contact", "size"),
                    balls_in_play=("in_play", "sum")).reset_index()  # fmt: skip
        for name, (ok, X) in basis(s, self.knots, self.rank).items():
            v = np.empty((len(X), len(SEGMENTS)))
            for y in np.unique(season):
                r = season[ok] == y
                v[r] = (X[r] - self.center(y, name, X[r], (season == y).sum())) @ self.coef[name]
            count = np.maximum(np.bincount(code[ok], minlength=n), 1)
            for q, seg in enumerate(SEGMENTS):
                out[f"{seg[0]}_{name}"] = np.bincount(code[ok], v[:, q], n) / count
        results = {"contact": s["contact"], "power": s["power"].fillna(0), "runs_over": s["runs_over"]}
        for name, v in results.items():
            v = v.to_numpy(float).copy()
            for y in np.unique(season):
                r = season == y
                v[r] -= self.center(y, f"result_{name}", v[r][:, None], r.sum())[0]
            out[f"result_{name}"] = np.bincount(code, v, n) / out["swings"]
        return out

    def weights(self, n: float) -> tuple[np.ndarray, np.ndarray]:
        """For n swings: (2K, 2) weights on the c_ and p_ values, and the variances left over for
        the true Contact, Power and Swing."""
        W = np.linalg.solve(self.a["signal"] + self.a["noise"] / n, self.a["cross"])
        left = self.a["truth"] - self.a["cross"].T @ W
        return W, np.clip([left[0, 0], left[1, 1], left.sum()], 1e-6, None)

    def grade(self, units: pd.DataFrame) -> pd.DataFrame:
        """Runs per 100 swings for each unit, in total, by segment and by trait."""
        out = units.copy()
        K = len(TRAITS)
        V = out[[f"{q[0]}_{k}" for q in SEGMENTS for k in TRAITS]].to_numpy(float)
        rows = np.empty((len(V), 2 * K, 2))
        left = np.empty((len(V), 3))
        for n in out["swings"].unique():
            r = (out["swings"] == n).to_numpy()
            W, left[r] = self.weights(n)
            rows[r] = V[r][:, :, None] * W
        by_trait = rows[:, :K] + rows[:, K:]  # a trait speaks through both of its curves
        out["contact_runs"], out["power_runs"] = by_trait[:, :, 0].sum(1), by_trait[:, :, 1].sum(1)
        out["swing_runs"] = out["contact_runs"] + out["power_runs"]
        for q, seg in enumerate(SEGMENTS):
            for k, name in enumerate(TRAITS):
                out[f"{seg}_from_{name}"] = by_trait[:, k, q]
        for q, seg in enumerate((*SEGMENTS, "swing")):
            out[f"{seg}_var"] = left[:, q]
        return out

    def combine(self, sides: pd.DataFrame, by=("season", "batter")) -> pd.DataFrame:
        """A hitter's two sides, weighted by swings."""
        d, w = sides.copy(), sides["swings"]
        mean = [c for c in d if c.endswith("_runs") or "_from_" in c or c.startswith("result_")]
        var = [c for c in d if c.endswith("_var")]
        d[mean] = d[mean].mul(w, axis=0)
        d[var] = d[var].mul(w**2, axis=0)
        # name and team come from the side with more swings
        g = d.sort_values("swings", kind="stable").groupby(list(by), sort=True)
        out = g.agg(name=("name", "last"), team=("team", "last"), swings=("swings", "sum"),
                    balls_in_play=("balls_in_play", "sum"))  # fmt: skip
        out.insert(2, "bats", g["stand"].agg(lambda x: "S" if x.nunique() > 1 else x.iloc[0]))
        out[mean] = g[mean].sum().div(out["swings"], axis=0)
        out[var] = g[var].sum().div(out["swings"] ** 2, axis=0)
        return out.reset_index()

    def plus(self, d: pd.DataFrame) -> pd.DataFrame:
        """Adds Swing+, Contact+ and Power+, and one standard error of each."""
        d = d.copy()
        for seg, c in self.meta["plus"].items():
            title = f"{seg.capitalize()}+"
            d[title] = 100 + 15 * (d[f"{seg}_runs"] - c["mean"]) / c["sd"]
            d[f"{title} SE"] = 15 * np.sqrt(d[f"{seg}_var"]) / c["sd"]
        return d.drop(columns=[c for c in d if c.endswith("_var")])


def leaderboard(s: pd.DataFrame, model: Model | None = None, by_side: bool = False) -> pd.DataFrame:
    """One row per hitter-season (by_side: and side of the plate), best swing first."""
    model = model or Model.load()
    seen = s.groupby(["season", "batter"])["tracked"].mean().rename("tracked_share").reset_index()
    d = model.grade(model.traits(s))
    d = d.rename(columns={"stand": "bats"}).drop(columns=[c for c in d if c[:2] in ("c_", "p_")]) if by_side else (
        model.combine(d.drop(columns=[c for c in d if c[:2] in ("c_", "p_")])))  # fmt: skip
    d = model.plus(d).merge(seen, on=["season", "batter"], how="left")
    d = d[d["tracked_share"] >= FULL]
    first = ["season", "batter", "name", "team", "bats", "swings", "balls_in_play", "Swing+", "Contact+",
             "Power+", "Swing+ SE", "Contact+ SE", "Power+ SE", "swing_runs", "contact_runs",
             "power_runs"]  # fmt: skip
    d = d[first + [c for c in d if c not in first]]
    return d.sort_values(["season", "Swing+"], ascending=[True, False]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path, help="Savant pitches: a .csv / .parquet file or a folder of them; "
                    "or swings already valued (--swings)")
    ap.add_argument("--out", type=Path, required=True, help="one row per hitter-season (.csv or .parquet)")
    ap.add_argument("--by-side", action="store_true", help="one row per side for switch hitters")
    ap.add_argument("--min-swings", type=int, default=1)
    ap.add_argument("--swings", type=Path, help="also write every swing's values (.parquet)")
    a = ap.parse_args()
    raw = savant_swings.read(a.data)
    s = raw if "x_whiff" in raw else swings(raw)
    if a.swings:
        s.to_parquet(a.swings, index=False)
    d = leaderboard(s, by_side=a.by_side)
    d = d[d["swings"] >= a.min_swings].reset_index(drop=True)
    d.to_parquet(a.out, index=False) if a.out.suffix == ".parquet" else d.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"{len(s):,} swings, {len(d):,} hitter-seasons -> {a.out}")
    show = ["season", "name", "team", "bats", "swings", "Swing+", "Contact+", "Power+", "swing_runs"]
    regulars = d[d["swings"] >= d["swings"].max() / 3]
    print(regulars.nlargest(15, "Swing+")[show].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
