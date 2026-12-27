"""Swing+ from the bat's path alone: a grade for every swing, read only from how the bat moved.

    python swing_plus_bat.py savant/ --out swings.csv --hitters hitters.csv    # Statcast exports

Each swing is graded by five of the fields Savant gives for it, as it gives them: bat speed, attack
angle, attack direction, swing path tilt and how far from the body the ball was met. The pitch, the
count, the result and the batted ball stay out, so grading needs none of the pitch models.

    contact_runs = sum of the four parts below              runs per 100 swings like this one
    power_runs   = the same with its own four
    swing_runs   = contact_runs + power_runs

    bat_speed           a curve
    attack_angle        a curve
    attack_direction    a surface: the direction for where the ball was met
    tilt                a surface: the tilt for that direction

Every run of a swing's grade belongs to one part ({contact,power}_from_<part>). swing_plus_bat_fit.py
fitted them so that a hitter's average predicts their observed runs on swings next season, while a
swing's grade stays near what swings like it were worth.

A hitter's grade is the average of their swings, and the plus scale is Stuff+'s:

    plus = 100 + 15 * (runs per 100 swings - mean) / sd

100 is that season's average swing and 15 points is one standard deviation between hitter-seasons,
so single swings range much wider than hitters do.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import savant_swings
from swing_plus import FULL, LEAGUE_SWINGS, spline

MODEL = Path(__file__).resolve().parent / "models" / "swing_plus_bat.npz"
FIELDS = ["bat_speed", "attack_angle", "attack_direction", "tilt", "intercept_x"]
PARTS = {  # part of the grade -> the fields it reads
    "bat_speed": ["bat_speed"],
    "attack_angle": ["attack_angle"],
    "attack_direction": ["attack_direction", "intercept_x"],
    "tilt": ["attack_direction", "tilt"],
}
SEGMENTS = ("contact", "power")
SWINGS = ["S", "W", "F", "T", "X"]  # call codes: whiffs, fouls, foul tips, balls in play
ID = ["season", "game_date", "game_pk", "at_bat_index", "pitch_number", "batter", "batter_name",
      "bat_team", "stand"]  # fmt: skip
PLUS = {"swing": "Swing+", "contact": "Contact+", "power": "Power+"}


def swings(raw: pd.DataFrame) -> pd.DataFrame:
    """Savant pitches -> every swing with its bat tracking. Bunts are not swings."""
    d = savant_swings.to_statfast(raw)
    code = d["call_code"].fillna("").to_numpy(object)
    bunt = d["event_desc"].fillna("").str.contains("bunt", case=False).to_numpy(bool) & (code == "X")
    return d[np.isin(code, SWINGS) & ~bunt].reset_index(drop=True)


def tracked(s: pd.DataFrame) -> np.ndarray:
    return s[FIELDS].notna().all(axis=1).to_numpy(bool)


class Model:
    """What swing_plus_bat_fit.py wrote to models/swing_plus_bat.npz."""

    def __init__(self, arrays: dict):
        self.a = arrays
        self.meta = json.loads(bytes(arrays["meta"]).decode())

    @classmethod
    def load(cls, path: Path | None = None) -> Model:
        with np.load(path or MODEL) as z:
            return cls({k: z[k] for k in z.files})

    def raw(self, s: pd.DataFrame) -> np.ndarray:
        """(swings, parts, Contact and Power), before the league's average comes off."""
        basis = {f: spline(s[f].to_numpy(float), self.a[f"knots_{f}"]) for f in FIELDS}
        out = np.empty((len(s), len(PARTS), 2))
        for k, (part, fields) in enumerate(PARTS.items()):
            coef, first = self.a[f"coef_{part}"], basis[fields[0]]
            if len(fields) == 1:
                out[:, k] = first @ coef
            else:
                for q in (0, 1):
                    out[:, k, q] = ((first @ coef[:, :, q]) * basis[fields[1]]).sum(axis=1)
        return out

    def center(self, season: int, runs: np.ndarray) -> np.ndarray:
        """The league's average swing by part: the fitted season's, this data's for a new season
        with enough swings, else the last fitted one's."""
        seasons = self.meta["seasons"]
        if season not in seasons and len(runs) >= LEAGUE_SWINGS:
            return runs.mean(axis=0)
        return self.a["center"][seasons.index(season) if season in seasons else -1]

    def grade(self, s: pd.DataFrame) -> pd.DataFrame:
        """One row per swing with bat tracking (the index is kept): runs per 100 swings in total,
        by segment and by part, and Swing+, Contact+ and Power+."""
        s = s[tracked(s)]
        out = s[[c for c in (*ID, *FIELDS) if c in s]].copy()
        season = s["season"].to_numpy(int)
        by_part = self.raw(s)
        for y in np.unique(season):
            r = season == y
            by_part[r] -= self.center(y, by_part[r])
        for q, seg in enumerate(SEGMENTS):
            out[f"{seg}_runs"] = by_part[:, :, q].sum(axis=1)
        out["swing_runs"] = out["contact_runs"] + out["power_runs"]
        for q, seg in enumerate(SEGMENTS):
            for k, part in enumerate(PARTS):
                out[f"{seg}_from_{part}"] = by_part[:, k, q]
        return self.plus(out)

    def plus(self, d: pd.DataFrame) -> pd.DataFrame:
        return d.assign(**{title: 100 + 15 * (d[f"{seg}_runs"] - self.meta["plus"][seg]["mean"])
                           / self.meta["plus"][seg]["sd"] for seg, title in PLUS.items()})  # fmt: skip


def hitters(graded: pd.DataFrame, by: tuple[str, ...] = ("season", "batter")) -> pd.DataFrame:
    """The average of each hitter's swings (or of any other group of them), and one standard error
    of Swing+: how far another sample of as many swings would move it."""
    g = graded.sort_values(["game_date", "at_bat_index", "pitch_number"], kind="stable").groupby(list(by), sort=True)
    out = g.agg(name=("batter_name", "last"), team=("bat_team", "last"),
                bats=("stand", lambda x: "S" if x.nunique() > 1 else x.iloc[0]), swings=("stand", "size"))  # fmt: skip
    values = [*PLUS.values(), *(c for c in graded if c.endswith("_runs") or "_from_" in c), *FIELDS]
    out[values] = g[values].mean()
    out.insert(out.columns.get_loc("Swing+") + 1, "Swing+ SE", g["Swing+"].std() / np.sqrt(out["swings"]))
    return out.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path, help="Savant pitches: a .csv / .parquet file or a folder of them")
    ap.add_argument("--out", type=Path, help="one row per swing (.csv or .parquet)")
    ap.add_argument("--hitters", type=Path, help="one row per hitter-season (.csv or .parquet)")
    ap.add_argument("--by-side", action="store_true", help="--hitters: one row per side of the plate")
    ap.add_argument("--min-swings", type=int, default=1, help="--hitters: leave out smaller samples")
    a = ap.parse_args()
    s = swings(savant_swings.read(a.data))
    graded = Model.load().grade(s)
    d = hitters(graded, ("season", "batter", "stand") if a.by_side else ("season", "batter"))
    share = s.assign(ok=tracked(s)).groupby(["season", "batter"])["ok"].mean().rename("tracked_share")
    d = d.merge(share.reset_index(), on=["season", "batter"])
    d = d[(d["tracked_share"] >= FULL) & (d["swings"] >= a.min_swings)]
    d = d.sort_values(["season", "Swing+"], ascending=[True, False]).reset_index(drop=True)
    for table, path in ((graded, a.out), (d, a.hitters)):
        if path:
            table.to_parquet(path, index=False) if path.suffix == ".parquet" else table.to_csv(
                path, index=False, encoding="utf-8-sig")  # fmt: skip
    print(f"{len(s):,} swings, {len(graded):,} graded, {len(d):,} hitter-seasons")
    show = ["season", "name", "team", "bats", "swings", "Swing+", "Contact+", "Power+", "swing_runs"]
    regulars = d[d["swings"] >= d["swings"].max() / 3]
    print(regulars.nlargest(15, "Swing+")[show].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
