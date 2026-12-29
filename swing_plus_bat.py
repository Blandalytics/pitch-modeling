"""Swing+: a grade for every swing, from how the bat moved, whether it met the ball and how squarely.

    python swing_plus_bat.py savant/ --out swings.csv --hitters hitters.csv    # Statcast exports

As in Stuff+ (score_pitches.py), outcomes are predicted first and priced after. It takes two steps.

1. The bat's path: bat speed, swing path tilt, attack direction and attack angle, as Savant gives them.
Two models are chained:

    contact       whiff / foul / in play                    for every swing
    batted ball   out / single / double / triple / home run for a ball in play

Both are sequential logits: whiff or not, then foul or in play, then out or hit, and so on up the
bases. A stage's log-odds are

    league(context) + effect(count) * (index(bat path) - the league's index in that context)

where the context is the pitch's batter-relative side, its height in the zone, the count and both
hands. So a swing that moved like the league's average one on that pitch gets the league's outcomes
there. The index adds one value for each part of the bat's path, listed here and everywhere by how
much of the difference between hitters' Swing+ they explain:

    bat_speed           a curve
    tilt                a surface with the pitch's height
    attack_direction    a surface with the pitch's distance in or out from the hitter
    attack_angle        a surface with the pitch's height

2. What the bat did to the ball. A miss (foul tips are misses) is a whiff for certain. Contact rules
the whiff out, and the later stages are read again with how squared up the ball was: its exit velocity
as a share of the most that bat speed and pitch speed allow (1.23 * bat speed + 0.2116 * pitch speed).

    a stage's log-odds = level + slope * (its log-odds from step 1) + surface(squared up, bat speed)

What became of the ball (its launch angle, where it went, whether it was caught) is never used. Contact
without an exit velocity, one foul in eight, is graded on its path and that it was contact.

Part of a miss, and most of how flush one ball was hit, is the pitcher and luck. So a swing gets 60% of what
the miss or contact changed and 40% of what squaring it up did (CREDIT): about the shares that carry over to
the hitter's next season.

The seven outcomes are then priced at the count's run values (constants/run_values_by_count.csv, the
table Stuff+ uses), per 100 swings and over the league's average swing in the same context:

    contact_runs     = from the path: whiffs and fouls at their price, a ball in play at that context's average one
    power_runs       = from the path: chance of a ball in play * (what the batted-ball model says it is worth - that
                       average)
    bat_to_ball_runs = the credit for step 2: what the miss or contact, and squaring it up, changed
    swing_runs       = contact_runs + power_runs + bat_to_ball_runs

So Contact+ and Power+ grade how the bat moved, and Bat-to-Ball+ what the hitter did with that swing: whether they
met the ball and how squarely, against what the same bat path usually does on that pitch.

HR Power+ is the home run share of Power. A ball in play's chances add to one, so Power is a sum over
what it could become, and this is the last term of it:

    hr_power_runs = chance of a ball in play * chance it is a home run * (a home run - that average)

Every run of a swing's grade belongs to one part. The four of the bat's path ({contact,power}_from_<part>)
are averaged over the orders in which they could be put in (Shapley values). bat_to_ball_from_made_contact is
the credit for whether the bat met the ball, and bat_to_ball_from_squared_up for how squarely.
Path+ is the grade of step 1 alone, Contact and Power together.

A hitter's grade is the average of their swings. A switch hitter has two swings, so each side of the
plate is graded as a hitter of its own, here and in the fit. The plus scale is Stuff+'s:

    plus = 100 + 15 * (runs per 100 swings - mean) / sd

100 is that season's average swing and 15 points is one standard deviation between hitter-seasons,
so single swings range much wider than hitters do.
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd

import abs_2026
import savant_swings
from swing_plus import FULL, LEAGUE_SWINGS, UNIT, spline, switch_hitters

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "swing_plus_bat.npz"
PRICES = HERE / "constants" / "run_values_by_count.csv"
PARTS = {"bat_speed": None, "tilt": "z_n", "attack_direction": "x_b", "attack_angle": "z_n"}  # part -> location
FIELDS = list(PARTS)
CREDIT = {"made_contact": 0.6, "squared_up": 0.4}  # the parts of step 2, and how much of each is the swing's
MET = list(CREDIT)
SQUARE = {"squared_up": np.linspace(0.4, 1.05, 14), "bat_speed": np.linspace(48, 81, 5)}  # knots of its surface
MODELS = {  # each model's outcomes in order; every one but the last is a stage
    "contact": ("whiff", "foul", "in_play"),
    "batted_ball": ("out", "single", "double", "triple", "home_run"),
}
STAGES = [(m, o) for m, outcomes in MODELS.items() for o in outcomes[:-1]]
OUTCOMES = {"swinging_strike": "whiff", "foul": "foul", "field_out": "out", "single": "single",
            "double": "double", "triple": "triple", "home_run": "home_run"}  # fmt: skip
CONTEXT = ["x_b", "z_n", "balls", "strikes", "stand", "platoon"]
LOCATION = {"x_b": np.linspace(-1.2, 1.2, 5), "z_n": np.linspace(-0.3, 1.1, 5)}  # knots in the surfaces
FINE = {"x_b": np.linspace(-1.6, 1.6, 7), "z_n": np.linspace(-0.6, 1.4, 7)}  # and in the context,
COARSE = {"x_b": np.linspace(-1.4, 1.4, 3), "z_n": np.linspace(-0.4, 1.2, 3)}  # by hands and by count
ROWS = 50_000  # swings handled at once
SEGMENTS = ("contact", "power", "bat_to_ball")  # the first two are from PARTS, the last from MET
SWINGS = ["S", "W", "F", "T", "X"]  # call codes: whiffs, fouls, foul tips, balls in play
ID = ["season", "game_date", "game_pk", "at_bat_index", "pitch_number", "batter", "batter_name",
      "bat_team", "stand"]  # fmt: skip
PLUS = {"swing": "Swing+", "contact": "Contact+", "power": "Power+", "bat_to_ball": "Bat-to-Ball+",
        "hr_power": "HR Power+", "path": "Path+"}  # fmt: skip


def swings(raw: pd.DataFrame) -> pd.DataFrame:
    """Savant pitches -> every swing with its bat tracking, context and contact. Bunts are not swings."""
    d = abs_2026.apply_zone(savant_swings.to_statfast(raw), abs_2026.load(HERE / "constants" / abs_2026.FILE))
    code = d["call_code"].fillna("").to_numpy(object)
    bunt = d["event_desc"].fillna("").str.contains("bunt", case=False).to_numpy(bool) & (code == "X")
    d = d[np.isin(code, SWINGS) & ~bunt].reset_index(drop=True)
    d["x_b"] = d["plate_x"] * np.where(d["stand"] == "R", -1.0, 1.0)  # as in Stuff+ (score_pitches.py)
    d["z_n"] = (d["plate_z"] - d["sz_bot"]) / (d["sz_top"] - d["sz_bot"])
    d["platoon"] = (d["p_throws"] == d["stand"]).astype(int)
    d["missed"] = d["call_code"].isin(["S", "W", "T"]).to_numpy(bool)
    d["squared_up"] = (d["launch_speed"] / (1.23 * d["bat_speed"] + 0.2116 * d["release_speed"])).mask(d["missed"])
    return d


def tracked(s: pd.DataFrame) -> np.ndarray:
    known = s[[*FIELDS, *CONTEXT]].notna().all(axis=1) & s["balls"].between(0, 3) & s["strikes"].between(0, 2)
    return known.to_numpy(bool)


def tensor(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ik->ijk", a, b).reshape(len(a), -1)


def count_of(s: pd.DataFrame) -> np.ndarray:
    return 3 * s["balls"].to_numpy(int) + s["strikes"].to_numpy(int)


def design(s: pd.DataFrame, knots: dict) -> np.ndarray:
    """What the index is made of: each part's curve or surface."""
    place = {c: spline(s[c].to_numpy(float), k) for c, k in LOCATION.items()}
    curves = {p: spline(s[p].to_numpy(float), knots[p]) for p in PARTS}
    return np.hstack([curves[p] if c is None else tensor(curves[p], place[c]) for p, c in PARTS.items()])


def square(s: pd.DataFrame) -> np.ndarray:
    """What the second step is made of: a surface of squared up by bat speed."""
    return tensor(*(spline(s[c].to_numpy(float), k) for c, k in SQUARE.items()))


def context(s: pd.DataFrame, seasons: list[int]) -> np.ndarray:
    """The league's context: location by the two hands, a coarser location by count, and the season
    (one outside the fitted seasons counts as the nearest)."""
    fine, coarse = (tensor(*(spline(s[c].to_numpy(float), k) for c, k in knots.items())) for knots in (FINE, COARSE))
    hands = 2 * s["stand"].eq("L").to_numpy(int) + s["platoon"].to_numpy(int)
    year = np.searchsorted(seasons, s["season"].to_numpy(int).clip(seasons[0], seasons[-1]))
    one = lambda k, n: np.eye(n, dtype=np.float32)[k]
    return np.hstack([tensor(one(hands, 4), fine), tensor(one(count_of(s), 12), coarse), one(year, len(seasons))])


def prices() -> np.ndarray:
    """(counts, the seven outcomes): the run values Stuff+ uses, per 100 swings."""
    return 100 * pd.read_csv(PRICES, index_col="outcome").loc[list(OUTCOMES)].to_numpy().T


def chances(odds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The six stages' log-odds -> each model's outcome probabilities: whiff, foul and in play, and
    what a ball in play becomes."""
    q, out, k = 1 / (1 + np.exp(-odds)), [], 0
    for outcomes in MODELS.values():
        left, p = 1.0, []
        for _ in outcomes[:-1]:
            p.append(left * q[..., k])
            left, k = left * (1 - q[..., k]), k + 1
        out.append(np.stack([*p, left], axis=-1))
    return out[0], out[1]


def value(contact: np.ndarray, batted: np.ndarray, price: np.ndarray, average) -> np.ndarray:
    """(swings, Contact and Power): the chances at their prices, with the context's average ball in play."""
    ball = (batted * price[:, 2:]).sum(axis=1)
    return np.column_stack([(contact[:, :2] * price[:, :2]).sum(axis=1) + contact[:, 2] * average,
                            contact[:, 2] * (ball - average)])  # fmt: skip


def home_runs(contact: np.ndarray, batted: np.ndarray, price: np.ndarray, average) -> np.ndarray:
    """(swings,): the part of Power in value() that home runs bring."""
    return contact[:, 2] * batted[:, -1] * (price[:, -1] - average)


def met(odds: np.ndarray, missed: np.ndarray) -> np.ndarray:
    """The stages' log-odds once it is known whether the swing missed (1, 0, or nan: not known)."""
    first = np.where(np.isnan(missed), odds[:, 0], np.where(missed == 1, 50.0, -50.0))
    return np.column_stack([first, odds[:, 1:]])


def credit(path: np.ndarray, touched: np.ndarray, last: np.ndarray) -> np.ndarray:
    """What each part of step 2 adds, from the values before it, after the miss or contact, and after squared up."""
    return np.stack([CREDIT["made_contact"] * (touched - path), CREDIT["squared_up"] * (last - touched)], axis=1)


def shapley(run, n: int) -> np.ndarray:
    """What each of n parts adds to run(which parts are in), averaged over every order of adding them."""
    runs = {on: run(on) for on in product((False, True), repeat=n)}
    out = []
    for k in range(n):
        total = 0.0
        for on, r in runs.items():
            if not on[k]:
                size = sum(on)
                share = factorial(size) * factorial(n - size - 1) / factorial(n)
                total = total + share * (runs[(*on[:k], True, *on[k + 1 :])] - r)
        out.append(total)
    return np.stack(out, axis=1)


def chunks(n: int) -> list[slice]:
    return [slice(a, a + ROWS) for a in range(0, n, ROWS)]


class Model:
    """What swing_plus_bat_fit.py wrote to models/swing_plus_bat.npz: the two outcome models, stage by
    stage (coef, effect, and the league's log-odds and index by context), and the league's averages of
    what comes out of them."""

    def __init__(self, arrays: dict):
        self.a = arrays
        self.meta = json.loads(bytes(arrays["meta"]).decode())
        if self.meta["fields"] != FIELDS:  # the coefficients are laid out in this order
            raise ValueError(f"the model was fitted with {self.meta['fields']}, not {FIELDS}: refit it")
        self.knots = {f: arrays[f"knots_{f}"] for f in FIELDS}
        self.price = prices()

    @classmethod
    def load(cls, path: Path | None = None) -> Model:
        with np.load(path or MODEL) as z:
            return cls({k: z[k] for k in z.files})

    def odds(self, s: pd.DataFrame, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each stage's log-odds for the league in the context (swings, stages), and what each part of
        the swing adds to them (swings, parts, stages)."""
        X, at, coef = design(s, self.knots), self.a["at"], self.a["coef"]
        index = np.stack([X[:, a:b] @ coef[a:b] for a, b in zip(at, at[1:])], 1)
        index = index - np.einsum("ij,jkq->ikq", W, self.a["league_index"], optimize=True)
        return W @ self.a["league_odds"], index * self.a["effect"][count_of(s)][:, None, :]

    def chances(self, s: pd.DataFrame) -> pd.DataFrame:
        """Both models' probabilities for every swing, from the bat's path alone. The batted-ball ones are for
        a ball in play."""
        out = []
        for r in chunks(len(s)):
            league, parts = self.odds(s.iloc[r], context(s.iloc[r], self.meta["seasons"]))
            out.append(np.hstack(chances(league + parts.sum(axis=1))))
        names = [f"p_{o}" for outcomes in MODELS.values() for o in outcomes]
        return pd.DataFrame(np.concatenate(out), columns=names, index=s.index)

    def squared(self, s: pd.DataFrame, odds: np.ndarray) -> np.ndarray:
        """The stages after contact, read again with how squared up the ball was (the rest are left alone)."""
        level, slope, surface = self.a["square"][0], self.a["square"][1], self.a["square"][2:]
        return np.column_stack([odds[:, 0], level + slope * odds[:, 1:] + square(s) @ surface])

    def parts(self, s: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(swings, PARTS and MET, SEGMENTS) in runs per 100 swings, over the league in that context, and
        (swings,) the home run share of Power. PARTS make Contact and Power, and MET makes Bat-to-Ball."""
        out, homers = np.zeros((len(s), len(PARTS) + len(MET), len(SEGMENTS))), np.empty(len(s))
        missed, share = (s[c].to_numpy(float) if c in s else np.full(len(s), np.nan) for c in ("missed", "squared_up"))
        for r in chunks(len(s)):
            W = context(s.iloc[r], self.meta["seasons"])
            league, parts = self.odds(s.iloc[r], W)
            price, average = self.price[count_of(s.iloc[r])], W @ self.a["league_ball"]

            def run(on):
                return value(*chances(league + parts[:, list(on)].sum(axis=1)), price, average)

            path = league + parts.sum(axis=1)
            touched, flush = met(path, missed[r]), (missed[r] == 0) & np.isfinite(share[r])
            sure = s.iloc[r].assign(squared_up=np.where(flush, share[r], 1))
            last = np.where(flush[:, None], self.squared(sure, touched), touched)
            steps = [chances(odds) for odds in (path, touched, last)]
            out[r, : len(PARTS), :2] = shapley(run, len(PARTS))
            out[r, len(PARTS) :, 2] = credit(*(value(*step, price, average) for step in steps)).sum(axis=2)
            out[r] -= np.einsum("ij,jkq->ikq", W, self.a["league_runs"], optimize=True)
            out[r][np.isnan(missed[r]), len(PARTS) :] = 0  # nothing known, nothing added
            hr, usual = (home_runs(*step, price, average) for step in (steps[0], chances(league)))
            homers[r] = hr - usual - W @ self.a["league_homers"]
        return out, homers

    def level(self, season: int, runs: np.ndarray) -> np.ndarray:
        """The league's average by part that still has to come off: a season the fit did not have, with
        enough swings, is centered on itself."""
        new = season not in self.meta["seasons"] and len(runs) >= LEAGUE_SWINGS
        return runs.mean(axis=0) if new else np.zeros(runs.shape[1:])

    def grade(self, s: pd.DataFrame, probs: bool = False) -> pd.DataFrame:
        """One row per swing with bat tracking (the index is kept): runs per 100 swings in total, by segment and
        by part, and the grades of PLUS. missed and squared_up may be missing: such a swing is graded on what is known.
        probs adds both models' chances from the bat's path."""
        s = s[tracked(s)]
        out = s[[c for c in dict.fromkeys((*ID, *FIELDS, *CONTEXT, "missed", "squared_up")) if c in s]].copy()
        season = s["season"].to_numpy(int)
        by_part, homers = self.parts(s)
        for y in np.unique(season):
            r = season == y
            by_part[r] -= self.level(y, by_part[r])
            homers[r] -= self.level(y, homers[r])
        for q, seg in enumerate(SEGMENTS):
            out[f"{seg}_runs"] = by_part[:, :, q].sum(axis=1)
        out["path_runs"] = out["contact_runs"] + out["power_runs"]
        out["swing_runs"] = out["path_runs"] + out["bat_to_ball_runs"]
        out["hr_power_runs"] = homers
        for q, seg in enumerate(SEGMENTS):
            for k, part in enumerate([*PARTS, *MET]):
                if (part in MET) == (seg == "bat_to_ball"):
                    out[f"{seg}_from_{part}"] = by_part[:, k, q]
        out = self.plus(out)
        return out.join(self.chances(s)) if probs else out

    def plus(self, d: pd.DataFrame) -> pd.DataFrame:
        return d.assign(**{title: 100 + 15 * (d[f"{seg}_runs"] - self.meta["plus"][seg]["mean"])
                           / self.meta["plus"][seg]["sd"] for seg, title in PLUS.items()})  # fmt: skip


def hitters(graded: pd.DataFrame, by: tuple[str, ...] = tuple(UNIT)) -> pd.DataFrame:
    """The average of each hitter's swings from one side of the plate in a season (or of any other group
    of them), and one standard error of Swing+: how far another sample of as many swings would move it."""
    g = graded.sort_values(["game_date", "at_bat_index", "pitch_number"], kind="stable").groupby(list(by), sort=True)
    out = g.agg(name=("batter_name", "last"), team=("bat_team", "last"), swings=("game_date", "size"))
    values = [c for c in graded if c.endswith("_runs") or "_from_" in c or c.startswith("p_")]
    values = [*PLUS.values(), *values, *FIELDS, *(c for c in ("missed", "squared_up") if c in graded)]
    out[values] = g[values].mean()
    batted = [f"p_{o}" for o in MODELS["batted_ball"] if f"p_{o}" in graded]
    if batted:  # chances for a ball in play: by how likely each swing was to put one there
        by_ball = graded[batted].mul(graded["p_in_play"], axis=0).groupby([graded[c] for c in by]).sum()
        out[batted] = by_ball.div(g["p_in_play"].sum(), axis=0)
    out.insert(out.columns.get_loc("Swing+") + 1, "Swing+ SE", g["Swing+"].std() / np.sqrt(out["swings"]))
    out = out.reset_index().rename(columns={"stand": "bats"})
    if "batter" in out:
        out.insert(out.columns.get_loc("swings"), "switch_hitter", out["batter"].isin(switch_hitters(graded)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path, help="Savant pitches: a .csv / .parquet file or a folder of them")
    ap.add_argument("--out", type=Path, help="one row per swing (.csv or .parquet)")
    ap.add_argument("--hitters", type=Path, help="one row per season, hitter and side of the plate (.csv or .parquet)")
    ap.add_argument("--min-swings", type=int, default=1, help="--hitters: leave out smaller samples")
    ap.add_argument("--probs", action="store_true", help="add both models' outcome probabilities")
    a = ap.parse_args()
    s = swings(savant_swings.read(a.data))
    graded = Model.load().grade(s, a.probs)
    d = hitters(graded)
    share = s.assign(ok=tracked(s)).groupby(["season", "batter"])["ok"].mean().rename("tracked_share")
    d = d.merge(share.reset_index(), on=["season", "batter"])
    d = d[(d["tracked_share"] >= FULL) & (d["swings"] >= a.min_swings)]
    d = d.sort_values(["season", "Swing+"], ascending=[True, False]).reset_index(drop=True)
    for table, path in ((graded, a.out), (d, a.hitters)):
        if path:
            table.to_parquet(path, index=False) if path.suffix == ".parquet" else table.to_csv(
                path, index=False, encoding="utf-8-sig")  # fmt: skip
    print(f"{len(s):,} swings, {len(graded):,} graded, {len(d):,} hitter-seasons by side of the plate")
    show = ["season", "name", "team", "bats", "swings", *PLUS.values(), "swing_runs"]
    regulars = d[d["swings"] >= d["swings"].max() / 3]
    print(regulars.nlargest(15, "Swing+")[show].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
