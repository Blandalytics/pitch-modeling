"""Swing+ from the bat's path alone: a grade for every swing, read only from how the bat moved.

    python swing_plus_bat.py savant/ --out swings.csv --hitters hitters.csv    # Statcast exports

Each swing is graded by four of the fields Savant gives for it: bat speed, attack angle, attack
direction and swing path tilt. The pitch's location, the count and the hands are controlled for, the
way Stuff+ controls for them, and are never graded themselves. The result, the batted ball and the
pitch's own quality stay out, so grading needs none of the pitch models.

    contact_runs = sum of the four parts below              runs per 100 swings like this one
    power_runs   = the same with its own four               over the league's average swing at
    swing_runs   = contact_runs + power_runs                that location, in that count

    bat_speed           a curve
    attack_angle        a surface with the pitch's height
    attack_direction    a surface with the pitch's distance in or out from the hitter
    tilt                a surface with the pitch's height

Each part also has a curve of its own for two strikes. From every part comes off what the league's
swings earn from it at the same location (batter-relative side, height in the zone), count and hands
(the hitter's and the pitcher's), so a hitter gets nothing for the pitches they swing at.

Every run of a swing's grade belongs to one part ({contact,power}_from_<part>). swing_plus_bat_fit.py
fitted them to observed runs on swings with the same context taken out.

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

import abs_2026
import savant_swings
from swing_plus import FULL, LEAGUE_SWINGS, spline

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "swing_plus_bat.npz"
PARTS = {"bat_speed": None, "attack_angle": "z_n", "attack_direction": "x_b", "tilt": "z_n"}  # part -> location
FIELDS = list(PARTS)
CONTEXT = ["x_b", "z_n", "balls", "strikes", "stand", "platoon"]
LOCATION = {"x_b": np.linspace(-1.2, 1.2, 5), "z_n": np.linspace(-0.3, 1.1, 5)}  # knots in the surfaces
FINE = {"x_b": np.linspace(-1.6, 1.6, 7), "z_n": np.linspace(-0.6, 1.4, 7)}  # and in the context,
COARSE = {"x_b": np.linspace(-1.4, 1.4, 3), "z_n": np.linspace(-0.4, 1.2, 3)}  # by hands and by count
ROWS = 50_000  # swings handled at once
SEGMENTS = ("contact", "power")
SWINGS = ["S", "W", "F", "T", "X"]  # call codes: whiffs, fouls, foul tips, balls in play
ID = ["season", "game_date", "game_pk", "at_bat_index", "pitch_number", "batter", "batter_name",
      "bat_team", "stand"]  # fmt: skip
PLUS = {"swing": "Swing+", "contact": "Contact+", "power": "Power+"}


def swings(raw: pd.DataFrame) -> pd.DataFrame:
    """Savant pitches -> every swing with its bat tracking and context. Bunts are not swings."""
    d = abs_2026.apply_zone(savant_swings.to_statfast(raw), abs_2026.load(HERE / "constants" / abs_2026.FILE))
    code = d["call_code"].fillna("").to_numpy(object)
    bunt = d["event_desc"].fillna("").str.contains("bunt", case=False).to_numpy(bool) & (code == "X")
    d = d[np.isin(code, SWINGS) & ~bunt].reset_index(drop=True)
    d["x_b"] = d["plate_x"] * np.where(d["stand"] == "R", -1.0, 1.0)  # as in Stuff+ (score_pitches.py)
    d["z_n"] = (d["plate_z"] - d["sz_bot"]) / (d["sz_top"] - d["sz_bot"])
    d["platoon"] = (d["p_throws"] == d["stand"]).astype(int)
    return d


def tracked(s: pd.DataFrame) -> np.ndarray:
    known = s[[*FIELDS, *CONTEXT]].notna().all(axis=1) & s["balls"].between(0, 3) & s["strikes"].between(0, 2)
    return known.to_numpy(bool)


def tensor(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ik->ijk", a, b).reshape(len(a), -1)


def design(s: pd.DataFrame, knots: dict) -> np.ndarray:
    """What a swing is graded on: for each part its curve or surface, then its two-strike curve."""
    two = s["strikes"].eq(2).to_numpy(np.float32)[:, None]
    place = {c: spline(s[c].to_numpy(float), k) for c, k in LOCATION.items()}
    out = []
    for part, where in PARTS.items():
        curve = spline(s[part].to_numpy(float), knots[part])
        out += [curve if where is None else tensor(curve, place[where]), curve * two]
    return np.hstack(out)


def context(s: pd.DataFrame) -> np.ndarray:
    """The league's context: location by the two hands, and a coarser location by count."""
    fine, coarse = (tensor(*(spline(s[c].to_numpy(float), k) for c, k in knots.items())) for knots in (FINE, COARSE))
    hands = 2 * s["stand"].eq("L").to_numpy(int) + s["platoon"].to_numpy(int)
    count = 3 * s["balls"].to_numpy(int) + s["strikes"].to_numpy(int)
    return np.hstack([tensor(np.eye(4, dtype=np.float32)[hands], fine), tensor(np.eye(12, dtype=np.float32)[count], coarse)])


def chunks(n: int) -> list[slice]:
    return [slice(a, a + ROWS) for a in range(0, n, ROWS)]


class Model:
    """What swing_plus_bat_fit.py wrote to models/swing_plus_bat.npz."""

    def __init__(self, arrays: dict):
        self.a = arrays
        self.meta = json.loads(bytes(arrays["meta"]).decode())
        self.knots = {f: arrays[f"knots_{f}"] for f in FIELDS}

    @classmethod
    def load(cls, path: Path | None = None) -> Model:
        with np.load(path or MODEL) as z:
            return cls({k: z[k] for k in z.files})

    def parts(self, s: pd.DataFrame) -> np.ndarray:
        """(swings, parts, Contact and Power), over the league's average swing in that context.
        A season's own level still has to come off."""
        out = np.empty((len(s), len(PARTS), 2))
        for r in chunks(len(s)):
            X, W = design(s.iloc[r], self.knots), context(s.iloc[r])
            own = np.stack([X[:, a:b] @ self.a["coef"][a:b] for a, b in zip(self.a["at"], self.a["at"][1:])], 1)
            out[r] = own - np.einsum("ij,jkq->ikq", W, self.a["context"], optimize=True)
        return out

    def level(self, season: int, runs: np.ndarray) -> np.ndarray:
        """The league's average by part: the fitted season's, this data's for a new season with
        enough swings, else the last fitted one's."""
        seasons = self.meta["seasons"]
        if season not in seasons and len(runs) >= LEAGUE_SWINGS:
            return runs.mean(axis=0)
        return self.a["level"][seasons.index(season) if season in seasons else -1]

    def grade(self, s: pd.DataFrame) -> pd.DataFrame:
        """One row per swing with bat tracking (the index is kept): runs per 100 swings in total,
        by segment and by part, and Swing+, Contact+ and Power+."""
        s = s[tracked(s)]
        out = s[[c for c in dict.fromkeys((*ID, *FIELDS, *CONTEXT)) if c in s]].copy()
        season = s["season"].to_numpy(int)
        by_part = self.parts(s)
        for y in np.unique(season):
            r = season == y
            by_part[r] -= self.level(y, by_part[r])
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
