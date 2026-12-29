"""Swing changes: which hitters changed their swing, when, and whether it was the bat's path or the timing.

    python swing_changes.py savant/2025 savant/2026 --out changes.csv [--games games.parquet]

Give one Statcast export (a file or a folder) per season, or several seasons in one. Every hitter with
MIN_SWINGS tracked swings gets a row for each season, split at the date that best divides it, and one for
each pair of seasons in a row. A switch hitter has two swings, so each side of the plate is compared only
with itself, and gets its own rows once it has 2 * MIN_SIDE swings.

1. Each swing is taken over the league's average swing on the same pitch: batter-relative location,
   count, both hands and season (the context of swing_plus_bat.py), and velocity by pitch family.
   Without the last, facing other pitches passes for a change, most of all for one in timing.
2. Attack direction and attack angle mostly say how far in front the ball was met: the bat is still
   turning and still rising. So they are read at equal contact depth, and the depth is a stat of its own.
3. Ballparks read up to a couple of degrees apart. What visiting hitters read in a park, against their
   own other road games, comes off every swing there.
4. Swings are summed by game (a doubleheader is one), and games are the unit of noise, so day-to-day
   wobble counts as noise.

A stat has changed when its average moved by a full step, one standard deviation between hitters, and
by more than SURE standard errors. A season's split also has to beat the best split of the same games
in random order (P_SPLIT). Then

    path      bat speed, tilt, or attack direction or angle at equal contact depth changed
    timing    contact depth changed
    both      both did

Swing+ (swing_plus_bat.py) does not decide any of it. It is there to say whether the change helped,
with a 95% margin: it needs several hundred swings on both sides to tell. Path+, from the bat's path alone,
needs about half as many.
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import savant_swings
import swing_plus_bat as bat
from pitch_groups import FALLBACK
from swing_plus import spline
from swing_plus_bat_fit import League

PATH = ["bat_speed", "tilt", "direction", "angle"]  # in the order of swing_plus_bat.PARTS
STATS = [*PATH, "depth"]
RAW = {"bat_speed": "bat_speed", "tilt": "tilt", "direction": "attack_direction", "angle": "attack_angle",
       "depth": "intercept_y"}  # fmt: skip
GRADES = {"swing_runs": "Swing+", "contact_runs": "Contact+", "power_runs": "Power+",
          "bat_to_ball_runs": "Bat-to-Ball+", "path_runs": "Path+"}  # fmt: skip
WHO = ["batter", "stand", "season"]
SPEEDS = np.linspace(74, 100, 5)  # knots of the velocity curves, mph
MIN_SWINGS = 300  # by a hitter in a season
MIN_SIDE = 75  # on each side of a split
STEP = 1.0  # standard deviations between hitters
SURE = 3.0  # standard errors
P_SPLIT = 0.01
SHUFFLES = 300
PARK_SWINGS = 300  # a park's reading is pulled toward zero as if it had this many more swings at zero


def load(paths: list[Path]) -> pd.DataFrame:
    """Every tracked swing with a contact depth, and its runs from swing_plus_bat.py."""
    model, out = bat.Model.load(), []
    for path in paths:
        s = bat.swings(savant_swings.read(path))
        s = s[bat.tracked(s) & s[["intercept_y", "release_speed"]].notna().all(axis=1)].reset_index(drop=True)
        keep = [*WHO, "game_date", "batter_name", "bat_team", "home_team", "pitch_type", "release_speed",
                *RAW.values(), *bat.CONTEXT]  # fmt: skip
        out.append(s[list(dict.fromkeys(keep))].join(model.grade(s)[list(GRADES)]))
    return pd.concat(out, ignore_index=True)


def pitch(s: pd.DataFrame) -> np.ndarray:
    """A velocity curve for each pitch family (a type in none of them counts as a fastball)."""
    family = np.column_stack([s["pitch_type"].isin(FALLBACK[g]) for g in ("Breaking", "Offspeed")]).astype(np.float32)
    speed = spline(s["release_speed"].to_numpy(float).clip(SPEEDS[0] - 4, SPEEDS[-1] + 2), SPEEDS)
    return bat.tensor(np.column_stack([1 - family.sum(axis=1), family]), speed).astype(np.float32)


def by_game(s: pd.DataFrame) -> pd.DataFrame:
    """One row per hitter, side and game: swings, and sums of STATS over the league and of GRADES."""
    seasons = sorted(s["season"].unique())
    league = League(
        np.concatenate([np.hstack([bat.context(s.iloc[r], seasons), pitch(s.iloc[r])]) for r in bat.chunks(len(s))])
    )
    raw = np.column_stack([s[c].clip(*np.percentile(s[c], [0.5, 99.5])) for c in RAW.values()]).astype(float)
    d = pd.DataFrame(league.over(raw), columns=STATS)
    code = s.groupby(WHO).ngroup().to_numpy()
    own = lambda x: x - (np.bincount(code, x) / np.bincount(code))[code]
    depth = own(d["depth"].to_numpy())
    slopes = {c: own(d[c].to_numpy()) @ depth / (depth @ depth) for c in ("direction", "angle")}
    for c, b in slopes.items():
        d[c] -= b * d["depth"]
    d = pd.concat([s[[*WHO, "game_date", "batter_name", "bat_team", "home_team", *GRADES]], d], axis=1)
    g = d.assign(n=1.0).groupby([*WHO, "game_date"], sort=True)
    G = g[["n", *STATS, *GRADES]].sum().join(g[["batter_name", "bat_team", "home_team"]].last()).reset_index()
    G = without_parks(G)
    G.attrs["slopes"] = {c: float(b) for c, b in slopes.items()}  # degrees per inch
    G.attrs["league"] = {
        str(y): dict(zip(STATS, raw[(s["season"] == y).to_numpy()].mean(axis=0).tolist())) for y in seasons
    }
    return G


def without_parks(G: pd.DataFrame) -> pd.DataFrame:
    """Takes off how each park reads each season: its visitors against their own other road games."""
    G, n = G.copy(), G["n"].to_numpy()
    who, park = G.groupby(WHO).ngroup().to_numpy(), G.groupby(["home_team", "season"]).ngroup().to_numpy()
    w = n * (G["home_team"] != G["bat_team"]).to_numpy()
    mean = lambda code, x: np.bincount(code, x * w) / np.maximum(np.bincount(code, w), 1)
    there = np.bincount(park, w)
    for c in STATS:
        value = G[c].to_numpy() / n
        reading = np.zeros(park.max() + 1)
        for _ in range(8):
            reading = mean(park, value - mean(who, value - reading[park])[who])
        G[c] -= n * (reading * there / (there + PARK_SWINGS))[park]
    return G


def noise(G: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Covariance of an average of cols, times its swings: how much games differ within a season."""
    who, n, A = G.groupby(WHO).ngroup().to_numpy(), G["n"].to_numpy(), G[cols].to_numpy()
    games, total = np.bincount(who).astype(float), np.bincount(who, n)
    mean = np.stack([np.bincount(who, a) for a in A.T], 1) / total[:, None]
    e = (A - n[:, None] * mean[who]) * np.sqrt(games / np.maximum(games - 1, 1))[who, None]
    return e.T @ e / n.sum()


def seasons_of(G: pd.DataFrame) -> pd.DataFrame:
    """One row per hitter, side and season: averages, for hitters with MIN_SWINGS and sides that can be split."""
    g = G.groupby(WHO)
    H = g[["n", *STATS, *GRADES]].sum().join(g[["batter_name", "bat_team"]].last()).reset_index()
    H[[*STATS, *GRADES]] = H[[*STATS, *GRADES]].div(H["n"], axis=0)
    both = H.groupby(["batter", "season"])["n"].transform("sum")
    return H[(both >= MIN_SWINGS) & (H["n"] >= 2 * MIN_SIDE)].reset_index(drop=True)


class Yardstick:
    """How big a change in each stat is (step) and how surely it is there (cov, per swing)."""

    def __init__(self, G: pd.DataFrame):
        H = seasons_of(G)
        H = H[H["n"] >= MIN_SWINGS]
        full = G.merge(H[WHO], on=WHO)
        self.cov, self.grade_var = noise(full, STATS), np.diag(noise(full, list(GRADES)))
        X, w = H[STATS].to_numpy(), H["n"].to_numpy()
        spread = np.average((X - np.average(X, axis=0, weights=w)) ** 2, axis=0, weights=w)
        self.step = np.sqrt(spread - np.diag(self.cov) / w.mean())
        self.whiten = np.linalg.cholesky(np.linalg.inv(self.cov))

    def moved(self, change: np.ndarray, n0: np.ndarray, n1: np.ndarray) -> np.ndarray:
        """Which stats (rows, STATS) changed by a full step, and surely."""
        se = np.sqrt((1 / n0 + 1 / n1)[:, None] * np.diag(self.cov))
        return (np.abs(change) >= STEP * self.step) & (np.abs(change) > SURE * se)


def label(moved: np.ndarray) -> np.ndarray:
    path, timing = moved[:, :-1].any(axis=1), moved[:, -1]
    return np.select([path & timing, path, timing], ["both", "path", "timing"], "none")


def splits(Z: np.ndarray, n: np.ndarray) -> np.ndarray:
    """For whitened sums by game (..., games, stats): how strongly the games up to each one differ from
    the ones after it (Hotelling's T2), or -1 without MIN_SIDE swings on both sides."""
    s, m = np.cumsum(Z, -2), np.cumsum(n, -1)
    total, swings = s[..., -1:, :], m[..., -1:]
    gap = (total - s) / np.maximum(swings - m, 1)[..., None] - s / m[..., None]
    ok = (m >= MIN_SIDE) & (swings - m >= MIN_SIDE)
    return np.where(ok, (gap**2).sum(-1) * m * (swings - m) / swings, -1.0)


def best_split(Z: np.ndarray, n: np.ndarray, seed: int, shuffles: int = SHUFFLES) -> tuple[int, float, float]:
    """The last game before the change, its T2, and how often games in random order split as well."""
    t = splits(Z, n)
    k = int(t.argmax())
    order = np.argsort(np.random.default_rng(seed).random((shuffles, len(n))), axis=1)
    return k, t[k], (1 + (splits(Z[order], n[order]).max(axis=1) >= t[k]).sum()) / (shuffles + 1)


def _season(task: tuple) -> tuple:
    (batter, stand, season), A, B, n, dates, whiten = task
    k, _, p = best_split(A @ whiten, n, batter)
    before = slice(None, k + 1), slice(k + 1, None)
    return (batter, stand, season, p, dates[k + 1], *(n[r].sum() for r in before),
            *(x for r in before for V in (A, B) for x in V[r].sum(axis=0) / n[r].sum()))  # fmt: skip


def within_seasons(G: pd.DataFrame, yard: Yardstick) -> pd.DataFrame:
    H = seasons_of(G)
    tasks = [(k, g[STATS].to_numpy(), g[list(GRADES)].to_numpy(), g["n"].to_numpy(), g["game_date"].to_numpy(), yard.whiten)
             for k, g in G.merge(H[WHO], on=WHO).groupby(WHO)]  # fmt: skip
    with Pool() as pool:
        rows = pool.map(_season, tasks, chunksize=20)
    sides = [f"{c}_{side}" for side in ("before", "after") for c in (*STATS, *GRADES)]
    R = pd.DataFrame(rows, columns=[*WHO, "p", "date", "swings_before", "swings_after", *sides])
    return finish(R.merge(H[[*WHO, "batter_name", "bat_team"]], on=WHO), yard, "within")


def between_seasons(G: pd.DataFrame, yard: Yardstick) -> pd.DataFrame:
    """season is the later of the two."""
    H = seasons_of(G).rename(columns={"n": "swings"})
    R = H.merge(H.assign(season=H["season"] + 1), on=WHO, suffixes=("_after", "_before"))
    R = R.rename(columns={"batter_name_after": "batter_name", "bat_team_after": "bat_team"})
    return finish(R, yard, "between")


def finish(R: pd.DataFrame, yard: Yardstick, kind: str) -> pd.DataFrame:
    """The label, the size of every change in steps, and what it did to Swing+."""
    side = lambda cols, s: R[[f"{c}_{s}" for c in cols]].to_numpy(float)
    change = side(STATS, "after") - side(STATS, "before")
    n0, n1 = R["swings_before"].to_numpy(float), R["swings_after"].to_numpy(float)
    steps = change / yard.step
    moved = yard.moved(change, n0, n1)
    if kind == "within":
        moved &= (R["p"] < P_SPLIT).to_numpy()[:, None]
    out = pd.DataFrame(
        {"kind": kind, "change": label(moved), "season": R["season"], "batter": R["batter"], "stand": R["stand"]}
    )
    out["name"] = [" ".join(reversed([x.strip() for x in str(n).split(",", 1)])) for n in R["batter_name"]]
    out["team"], out["team_before"] = R["bat_team"], R.get("bat_team_before", R["bat_team"])
    out["date"] = R["date"] if kind == "within" else ""
    out["swings_before"], out["swings_after"] = n0.astype(int), n1.astype(int)
    out["p_split"] = R["p"] if kind == "within" else np.nan
    out["moved"] = [", ".join(np.array(STATS)[m]) for m in moved]
    out["most"], out["size"] = np.array(STATS)[np.abs(steps).argmax(1)], np.abs(steps).max(1)
    for i, c in enumerate(STATS):
        out[f"{c}_before"], out[f"{c}_after"], out[f"{c}_steps"] = R[f"{c}_before"], R[f"{c}_after"], steps[:, i]
    scale = bat.Model.load().meta["plus"]
    for i, (c, title) in enumerate(GRADES.items()):
        m = scale[c.removesuffix("_runs")]
        for s in ("before", "after"):
            out[f"{title} {s}"] = 100 + 15 * (R[f"{c}_{s}"] - m["mean"]) / m["sd"]
        out[f"{title} margin"] = 1.96 * 15 / m["sd"] * np.sqrt(yard.grade_var[i] * (1 / n0 + 1 / n1))
    return out


def find(G: pd.DataFrame, yard: Yardstick) -> pd.DataFrame:
    R = pd.concat([within_seasons(G, yard), between_seasons(G, yard)], ignore_index=True)
    return R.sort_values(["season", "kind", "size"], ascending=[True, True, False], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path, nargs="+", help="Savant pitches, one file or folder at a time in memory")
    ap.add_argument(
        "--out", type=Path, help="one row per side of a hitter, for seasons and pairs of them (.csv or .parquet)"
    )
    ap.add_argument("--games", type=Path, help="one row per hitter and game: swings and sums (.parquet)")
    a = ap.parse_args()
    G = by_game(load(a.data))
    yard = Yardstick(G)
    R = find(G, yard)
    if a.games:
        G.to_parquet(a.games, index=False)
    if a.out:
        R.to_parquet(a.out, index=False) if a.out.suffix == ".parquet" else R.to_csv(
            a.out, index=False, encoding="utf-8-sig"
        )
    print("a full step:", ", ".join(f"{c} {x:.2f}" for c, x in zip(STATS, yard.step)))
    print(R.groupby("kind")["change"].value_counts(normalize=True).unstack().round(3).to_string())
    last = R[(R["season"] == R["season"].max()) & (R["change"] != "none")]
    show = [
        "name",
        "stand",
        "change",
        "date",
        "swings_before",
        "swings_after",
        "most",
        "size",
        "Swing+ before",
        "Swing+ after",
        "Swing+ margin",
    ]
    for kind, d in last.groupby("kind"):
        print(f"\n{kind}, {R['season'].max()}\n{d.nlargest(12, 'size')[show].round(1).to_string(index=False)}")


if __name__ == "__main__":
    main()
