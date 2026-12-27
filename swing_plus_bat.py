"""Swing+ from bat tracking alone: the same grade read only from how the bat moved.

    python swing_plus_bat.py savant/ --out swing_plus_bat_2026.csv     # Statcast Search exports

The inputs are the seven fields Savant gives for a tracked swing, as it gives them: bat speed, swing
length, attack angle, attack direction, swing path tilt, and where the ball was met (how far from
the body and how far out front). Nothing about the pitch, the count, the result or the batted ball
goes in, so grading needs none of the pitch models. miss_distance is left out because it is only
filled in on whiffs, so having it gives the result away.

The targets are Process Contact and Power (hitter_response.py, runs per 100 swings), and as in
swing_plus.py each trait is weighted by what it says about the same hitter's OTHER swings:

    bat_speed, attack_angle, attack_direction, tilt     a curve each, averaged over the swings
    reach      how the swing moves with the ball's distance from the body
    depth      how the swing moves with how far out front the ball is met
    links      how speed, length and the angles move with each other

The last three are the hitter's own covariances between two fields, each measured from the hitter's
own average, so they say how a swing adjusts and not what it is on average.

The plus scale, sample-size weights, standard errors and switch hitters are swing_plus.py's.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import savant_swings
import swing_plus as swp

MODEL = "swing_plus_bat.npz"
FIELDS = ["bat_speed", "swing_length", "attack_angle", "attack_direction", "tilt", "intercept_x",
          "intercept_y"]  # fmt: skip
CURVES = ["bat_speed", "attack_angle", "attack_direction", "tilt"]
PAIRS = {  # trait -> the pairs of fields whose covariance it reads
    "reach": [(f, "intercept_x") for f in (*FIELDS[:5], "intercept_y")],
    "depth": [(f, "intercept_y") for f in FIELDS[:5]],
    "links": list(combinations(FIELDS[:5], 2)),
}
TRAITS = [*CURVES, *PAIRS]
SWINGS = ["S", "W", "F", "T", "X"]  # call codes: whiffs, fouls, foul tips, balls in play


def swings(raw: pd.DataFrame) -> pd.DataFrame:
    """Savant pitches -> every swing with its bat tracking. Bunts are not swings."""
    d = savant_swings.to_statfast(raw)
    code = d["call_code"].fillna("").to_numpy(object)
    bunt = d["event_desc"].fillna("").str.contains("bunt", case=False).to_numpy(bool) & (code == "X")
    keep = np.isin(code, SWINGS) & ~bunt
    s = d[keep].reset_index(drop=True)
    s["in_play"] = code[keep] == "X"
    s["tracked"] = (s["bat_speed"].notna() & s["swing_length"].gt(0) & s["attack_angle"].notna()).to_numpy(bool)
    return s


def covariances(Z: np.ndarray, code: np.ndarray, n: int) -> np.ndarray:
    """(units, 21): each unit's covariances between fields, in the order of PAIRS. Z is
    standardized; a swing missing a field is skipped."""
    ok = np.isfinite(Z).all(axis=1)
    Z, c = Z[ok], code[ok]
    count = np.bincount(c, minlength=n)
    mean = np.stack([np.bincount(c, z, n) for z in Z.T], 1) / np.maximum(count, 1)[:, None]
    R, at = Z - mean[c], {f: i for i, f in enumerate(FIELDS)}
    out = [np.bincount(c, R[:, at[a]] * R[:, at[b]], n) for pairs in PAIRS.values() for a, b in pairs]
    return np.stack(out, 1) / np.maximum(count - 1, 1)[:, None]


class Model(swp.Model):
    """What swing_plus_bat_fit.py wrote to models/swing_plus_bat.npz."""

    names = TRAITS

    def __init__(self, arrays: dict):
        self.a = arrays
        self.meta = swp.json.loads(bytes(arrays["meta"]).decode())

    @classmethod
    def load(cls, path: Path | None = None) -> Model:
        return super().load(path or swp.HERE / "models" / MODEL)

    def standardize(self, s: pd.DataFrame) -> np.ndarray:
        lo, hi, mean, sd = self.a["fields"]
        return (s[FIELDS].to_numpy(float).clip(lo, hi) - mean) / sd

    def traits(self, s: pd.DataFrame, by: list[str] = swp.UNIT) -> pd.DataFrame:
        """One row per unit: its swings, and what each trait says about Contact (c_<trait>) and
        Power (p_<trait>). Results are added when the swings carry them (swing_plus.swings)."""
        whole = s["tracked"].to_numpy(bool) & s[CURVES].notna().all(axis=1).to_numpy(bool)
        s = s[whole].reset_index(drop=True)
        season = s["season"].to_numpy()
        total = {y: int((season == y).sum()) for y in np.unique(season)}
        g = s.groupby(by, sort=True)
        code, n = g.ngroup().to_numpy(), len(g)
        out = g.agg(name=("batter_name", "last"), team=("bat_team", "last"), swings=("bat_speed", "size"),
                    balls_in_play=("in_play", "sum")).reset_index()  # fmt: skip
        count = out["swings"].to_numpy(float)
        for name in CURVES:
            X = swp.spline(s[name].to_numpy(float), self.a[f"knots_{name}"])
            v = np.empty((len(X), 2))
            for y in total:
                r = season == y
                v[r] = (X[r] - self.center(y, name, X[r], total[y])) @ self.a[f"coef_{name}"]
            for q, seg in enumerate(swp.SEGMENTS):
                out[f"{seg[0]}_{name}"] = np.bincount(code, v[:, q], n) / count
        C, i = covariances(self.standardize(s), code, n), 0
        for name, pairs in PAIRS.items():
            x = C[:, i : i + len(pairs)].copy()
            i += len(pairs)
            for y in total:
                r = (out["season"] == y).to_numpy()
                league = np.average(x[r], axis=0, weights=count[r])
                x[r] -= self.center(y, name, league[None], total[y])
            v = x / self.a[f"scale_{name}"] @ self.a[f"coef_{name}"]
            for q, seg in enumerate(swp.SEGMENTS):
                out[f"{seg[0]}_{name}"] = v[:, q]
        if "contact" in s:
            for name, x in (("contact", s["contact"]), ("power", s["power"].fillna(0)), ("runs_over", s["runs_over"])):
                x = x.to_numpy(float).copy()
                for y in total:
                    r = season == y
                    x[r] -= self.center(y, f"result_{name}", x[r][:, None], total[y])[0]
                out[f"result_{name}"] = np.bincount(code, x, n) / count
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path, help="Savant pitches: a .csv / .parquet file or a folder of them")
    ap.add_argument("--out", type=Path, required=True, help="one row per hitter-season (.csv or .parquet)")
    ap.add_argument("--by-side", action="store_true", help="one row per side for switch hitters")
    ap.add_argument("--min-swings", type=int, default=1)
    a = ap.parse_args()
    s = swings(savant_swings.read(a.data))
    d = swp.leaderboard(s, Model.load(), a.by_side)
    d = d[d["swings"] >= a.min_swings].reset_index(drop=True)
    d.to_parquet(a.out, index=False) if a.out.suffix == ".parquet" else d.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"{len(s):,} swings, {len(d):,} hitter-seasons -> {a.out}")
    show = ["season", "name", "team", "bats", "swings", "Swing+", "Contact+", "Power+", "swing_runs"]
    regulars = d[d["swings"] >= d["swings"].max() / 3]
    print(regulars.nlargest(15, "Swing+")[show].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
