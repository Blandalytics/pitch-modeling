"""Entropy profile of a pitcher's Location and Pitching (PLV) value, and the entropy-adjusted values.

    python pitch_entropy.py statfast_2026.parquet --out entropy_2026.csv
    python pitch_entropy.py statfast_2023.parquet ... statfast_2026.parquet --validate

The pitching version of Marc Lamberts' entropy-adjusted xG (xG-adj = xG x stability):
https://marclamberts.medium.com/introducing-entropy-adjusted-expected-goals-xg-adj-bea333c1e5ad
Each entropy is Shannon's, over shares of a pitcher-season's value, divided by its maximum (0-1):

    pitch entropy     how evenly the value is spread over the single pitches       / ln(pitches)
    spatial entropy   ... over a 5 x 5 grid: the zone's thirds and a border all round     / ln 25
    type entropy      ... over the pitch types: TYPES and one for the rest                / ln 10

    stability = mean(1 - pitch entropy, 1 - spatial entropy, 1 - type entropy, zone rate)
    adjusted  = value x stability

with the zone rate (the ball's center in the strike zone) for his share of shots in the penalty
area, and his equal weights. xG is never negative, but a pitch's value is, and shares need amounts,
so a pitch's share is of |value|: the runs its location (or the whole pitch) moved either way.
By pitch type there is only one type, so stability is the mean of the other three.

--validate asks whether stability does its job, on every pair of back-to-back seasons: does the
adjusted value predict the next season better than the plain one, does a value carry over better
when stability is high (value x stability), and do stable pitchers miss their projection by less?
2023-26 say no (README, Entropy): read these as a profile, not as a correction.

Scoring takes a couple of minutes a season. --scored keeps the scored pitches, and a file it wrote
can be passed in place of the pitches.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import abs_2026
import score_pitches as sp

HERE = Path(__file__).resolve().parent
VALUES = {"location": "location_rv", "plv": "pitching_rv"}
TYPES = ["FF", "SI", "FC", "SL", "ST", "CU", "KC", "CH", "FS"]
HALF_PLATE = 0.83  # ft: the plate and a ball's radius
X_EDGES = np.array([-HALF_PLATE, -HALF_PLATE / 3, HALF_PLATE / 3, HALF_PLATE])
Z_EDGES = np.array([0, 1 / 3, 2 / 3, 1])  # of the zone's height
CELLS = (len(X_EDGES) + 1) * (len(Z_EDGES) + 1)
KEEP = ["game_pk", "season", "pitcher", "pitcher_name", "pt", "x_b", "z_n", "stuff_rv",
        *VALUES.values(), "observed_rv"]  # fmt: skip
STARTER = 50  # pitches a game


def load(path: Path, count: str = "post", use_abs: bool = True) -> pd.DataFrame:
    """Scored pitches: from a file --scored wrote, or by scoring statfast ones."""
    raw = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if {"x_b", "z_n", *VALUES.values()} <= set(raw.columns):
        return raw[[c for c in KEEP if c in raw]]
    if "game_type" in raw:  # the site's season files carry the postseason too
        raw = raw[raw["game_type"] == "R"].reset_index(drop=True)
    mix, _, by_count = sp.load_constants(HERE / "constants")
    env = abs_2026.load(HERE / "constants" / abs_2026.FILE) if use_abs else None
    out, _ = sp.score(raw, sp.load_models(HERE / "models"), mix, by_count, count, env)
    return out[[c for c in KEEP if c in out]]


# ---- entropy --------------------------------------------------------------------------------
def entropy(amount: np.ndarray, unit: np.ndarray, part: np.ndarray, units: int) -> np.ndarray:
    """Nats per unit, of the shares of ``amount`` its parts hold."""
    cell, idx = np.unique(unit * (part.max() + 1) + part, return_inverse=True)
    held, owner = np.bincount(idx, weights=amount), cell // (part.max() + 1)
    share = held / np.bincount(owner, weights=held, minlength=units)[owner]
    return -np.bincount(owner, weights=share * np.log(np.where(share > 0, share, 1)), minlength=units)


def profile(df: pd.DataFrame, by_type: bool = False) -> pd.DataFrame:
    """One row per pitcher-season (and pitch type): values per 100 pitches, entropies, stability."""
    g = df.groupby(["season", "pitcher"] + ["pt"] * by_type, observed=True)
    unit, out = g.ngroup().to_numpy(), g.agg(pitches=("x_b", "size"), games=("game_pk", "nunique"))
    if "pitcher_name" in df:
        out.insert(0, "pitcher_name", g["pitcher_name"].last())
    n, x, z = out["pitches"].to_numpy(), df["x_b"].to_numpy(), df["z_n"].to_numpy()
    cell = np.digitize(z, Z_EDGES) * (len(X_EDGES) + 1) + np.digitize(x, X_EDGES)
    kind = df["pt"].astype(str).map({t: i for i, t in enumerate(TYPES)}).fillna(len(TYPES))
    kind = kind.to_numpy(np.int64)
    inside = (np.abs(x) <= HALF_PLATE) & (z >= 0) & (z <= 1)
    out["zone_rate"] = np.bincount(unit, weights=inside) / n
    for name, col in VALUES.items():
        moved = df[col].abs().to_numpy()
        h = {"pitch": entropy(moved, unit, np.arange(len(df)), len(n)) / np.log(np.maximum(n, 2)),
             "spatial": entropy(moved, unit, cell, len(n)) / np.log(CELLS)}  # fmt: skip
        if not by_type:
            h["type"] = entropy(moved, unit, kind, len(n)) / np.log(len(TYPES) + 1)
        for k, v in h.items():
            out[f"{name}_{k}_entropy"] = v
        out[f"{name}_stability"] = np.mean([1 - v for v in h.values()] + [out["zone_rate"]], axis=0)
        out[name] = 100 * g[col].mean()
        out[f"{name}_adj"] = out[name] * out[f"{name}_stability"]
    if "observed_rv" in df:
        out["stuff"], out["observed"] = 100 * g["stuff_rv"].mean(), 100 * g["observed_rv"].mean()
    return out.reset_index()


# ---- does it work? --------------------------------------------------------------------------
def corr(x, y, w) -> float:
    c = np.cov(x, y, aweights=w)
    return c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])


def fit(X: list, y, w, cluster) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least squares on z-scored columns, an intercept first: (coefficients, t), the
    errors clustered by pitcher."""
    X = np.column_stack([np.ones(len(y)), *[(np.asarray(x) - np.mean(x)) / np.std(x) for x in X]])
    bread = np.linalg.inv(X.T @ (X * w[:, None]))
    b = bread @ (X.T @ (w * y))
    s = pd.DataFrame(X * (w * (y - X @ b))[:, None]).groupby(cluster).sum().to_numpy()
    return b, b / np.sqrt(np.diag(bread @ s.T @ s @ bread) * len(s) / (len(s) - 1))


def validate(units: pd.DataFrame, least: int) -> pd.DataFrame:
    """Season to next season, pitchers with ``least`` pitches in both, weighted by pitches."""
    t = units[units["pitches"] >= least]
    m = t.merge(t.assign(season=t["season"] - 1), on=["season", "pitcher"], suffixes=("", "_next"))
    w = (2 / (1 / m["pitches"] + 1 / m["pitches_next"])).to_numpy()
    who, per_game = m["pitcher"].to_numpy(), m["pitches"] / m["games"]
    role = [per_game >= STARTER, m["pitches_next"] / m["games_next"] >= STARTER, np.log(per_game)]
    rows = []
    for name in VALUES:
        v, s = m[name].to_numpy(), m[f"{name}_stability"].to_numpy()
        three = 1 - m[[f"{name}_{k}_entropy" for k in ("pitch", "spatial", "type")]].mean(axis=1)
        zv, zs = (v - v.mean()) / v.std(), (s - s.mean()) / s.std()
        for target in dict.fromkeys([name, "observed"]):
            y = m[f"{target}_next"].to_numpy()
            both = fit([v, s, zv * zs], y, w, who)
            alone = fit([v, s, *role, m["stuff"]], y, w, who)
            off = np.abs(y - np.polyval(np.polyfit(v, y, 1, w=np.sqrt(w)), v))
            miss = fit([np.log(m["pitches"]), np.log(m["pitches_next"]), *role, s], off,
                       np.ones(len(m)), who)  # fmt: skip
            rows.append({
                "value": name, "next season's": target, "pairs": len(m), "r plain": corr(v, y, w),
                "r adjusted": corr(m[f"{name}_adj"], y, w), "r three entropies": corr(v * three, y, w),
                "t value x stability": both[1][3], "t stability": both[1][2],
                "t stability | role, stuff": alone[1][2], "t size of miss | role": miss[1][-1],
            })  # fmt: skip
    return pd.DataFrame(rows).set_index(["value", "next season's"]).T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path, nargs="+", help="statfast-format pitches, or --scored files")
    ap.add_argument("--out", type=Path, help="one row per pitcher-season (.csv)")
    ap.add_argument("--by-type", action="store_true", help="one row per pitcher-season-pitch type")
    ap.add_argument("--min", type=int, default=500, help="fewest pitches (default 500)")
    ap.add_argument("--scored", type=Path, help="keep the scored pitches (.parquet)")
    ap.add_argument("--validate", action="store_true", help="test it on back-to-back seasons")
    ap.add_argument("--count", choices=["post", "pre"], default="post")
    ap.add_argument("--no-abs", action="store_true")
    a = ap.parse_args()
    if not (a.out or a.scored or a.validate):
        ap.error("nothing to do: pass --out, --scored or --validate")
    df = pd.concat([load(p, a.count, not a.no_abs) for p in a.data], ignore_index=True)
    if a.scored:
        df.to_parquet(a.scored, index=False)
        print(f"{len(df):,} scored pitches -> {a.scored}")
    if a.out:
        out = profile(df, a.by_type)
        out = out[out["pitches"] >= a.min]
        out.round(4).to_csv(a.out, index=False, encoding="utf-8-sig")
        print(f"{len(out):,} rows -> {a.out}")
    if a.validate:
        if "observed_rv" not in df or df["season"].nunique() < 2:
            ap.error("--validate needs two or more seasons, with call_code and events")
        print(validate(profile(df), a.min).round(3).to_string())


if __name__ == "__main__":
    main()
