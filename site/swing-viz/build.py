"""The Swing Viz page's data: each hitter's average swing, and what each part of it does to their outcomes.

    python site/swing-viz/build.py savant/2026 --out site/swing-viz/hitters.json

`savant/2026` holds one season of Statcast Search exports. The models are bat path Swing+'s
(swing_plus_bat.py, on the Swing Grade branch until it is merged).

For every swing the two models give the chance of a whiff, and of an out and a home run on a ball in
play. Each part of the bat's path is credited with what it adds to those chances (Shapley values, as
swing_plus_bat.py credits runs), less what that part adds to the league's average swing in the same
context: location, count and both hands. So 0 is MLB average on the same pitches, and the four parts add up to
the hitter's predicted rate less the league's.

    whiff    per swing
    bacon    1 - outs per ball in play
    hr       home runs per ball in play
             (both weighted by each swing's chance of a ball in play, as swing_plus_bat.hitters does)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import savant_swings
import swing_plus_bat as bat

POOL = 300  # swings from one side of the plate to count among "other hitters"
LISTED = 100  # and to be on the page
RIDGE = 0.5  # as swing_plus_bat_fit.League
PLATE = 17 / 12  # ft, the front of the plate


def rates(odds: np.ndarray) -> np.ndarray:
    """(swings, 3): whiff, BAcon and HR per ball in play."""
    contact, batted = bat.chances(odds)
    return np.column_stack([contact[:, 0], 1 - batted[:, 0], batted[:, -1]])


def over_league(V: np.ndarray, W: np.ndarray, w: np.ndarray) -> np.ndarray:
    """V less the league's average in its context, for swings weighted by w."""
    U = V.reshape(len(V), -1)
    xx = sum((W[r].T * w[r]) @ W[r] for r in bat.chunks(len(W))).astype(float)
    xy = sum((W[r].T * w[r]) @ U[r] for r in bat.chunks(len(W))).astype(float)
    coef = np.linalg.solve(xx + RIDGE * np.eye(len(xx)), xy)
    return (U - np.concatenate([W[r] @ coef for r in bat.chunks(len(W))])).reshape(V.shape)


def effects(model: bat.Model, s: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(swings, parts, 3 rates) over the league, and each swing's chance of a ball in play."""
    out, ball, W = np.empty((len(s), len(bat.PARTS), 3)), np.empty(len(s)), []
    for r in bat.chunks(len(s)):
        W.append(bat.context(s.iloc[r], model.meta["seasons"]).astype(np.float32))
        league, parts = model.odds(s.iloc[r], W[-1])
        out[r] = bat.shapley(lambda on: rates(league + parts[:, list(on)].sum(axis=1)), len(bat.PARTS))
        ball[r] = bat.chances(league + parts.sum(axis=1))[0][:, 2]
    W = np.concatenate(W)
    out[:, :, 0] = over_league(out[:, :, 0], W, np.ones(len(s)))
    out[:, :, 1:] = over_league(out[:, :, 1:], W, ball)
    return out, ball


def approach(s: pd.DataFrame) -> float:
    """The average pitch's vertical angle as it reaches the plate, over the swings taken at them."""
    vy = -np.sqrt(s["vy0"] ** 2 - 2 * s["ay"] * (50 - PLATE))
    return float(np.degrees(np.arctan2(s["vz0"] + s["az"] * (vy - s["vy0"]) / s["ay"], -vy)).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path, help="one season of Statcast Search exports: a file or a folder of them")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    s = bat.swings(savant_swings.read(a.data))
    share = s.assign(ok=bat.tracked(s)).groupby("batter")["ok"].mean()
    s = s[bat.tracked(s)].reset_index(drop=True)
    seasons = s["season"].unique()
    if len(seasons) != 1:
        raise SystemExit(f"one season at a time, not {sorted(seasons)}")
    model = bat.Model.load()
    each, ball = effects(model, s)
    d = bat.hitters(model.grade(s))
    d = d[d["batter"].map(share) >= bat.FULL]

    unit = [s["batter"], s["stand"]]

    def mean(x: np.ndarray, w: np.ndarray) -> pd.Series:
        return pd.Series(x * w).groupby(unit).sum() / pd.Series(w).groupby(unit).sum()

    one = np.ones(len(s))
    add = {(p, q): mean(each[:, k, q], one if q == 0 else ball) for k, p in enumerate(bat.PARTS) for q in range(3)}

    pool = d[d["swings"] >= POOL]
    fields = {f: {"avg": round(float(s[f].mean()), 2), "p5": round(float(pool[f].quantile(0.05)), 2),
                  "p95": round(float(pool[f].quantile(0.95)), 2)} for f in bat.FIELDS}  # fmt: skip
    grades = ["Swing+", "Contact+", "Power+"]
    plus = {g: {"p5": round(float(pool[g].quantile(0.05)), 1), "p95": round(float(pool[g].quantile(0.95)), 1)} for g in grades}
    rows = []
    for r in d[d["swings"] >= LISTED].sort_values("Swing+", ascending=False).to_dict("records"):
        key = (r["batter"], r["bats"])
        rows.append({
            "id": int(r["batter"]), "name": " ".join(reversed(str(r["name"]).split(", "))), "team": r["team"],
            "bats": r["bats"], "both": bool(r["switch_hitter"]), "swings": int(r["swings"]),
            "plus": [round(float(r[g]), 1) for g in grades], "is": [round(float(r[f]), 2) for f in bat.FIELDS],
            "adds": [[round(100 * float(add[p, q][key]), 2) for q in range(3)] for p in bat.PARTS],
        })  # fmt: skip
    out = {"season": int(seasons[0]), "swings": len(s), "pool": POOL, "poolSize": len(pool), "fields": fields, "plus": plus,
           "pitch": round(approach(s), 2), "hitters": rows}  # fmt: skip
    text = json.dumps({k: v for k, v in out.items() if k != "hitters"})[:-1]
    a.out.write_text(text + ', "hitters": [\n' + ",\n".join(json.dumps(r) for r in rows) + "\n]}\n")
    print(f"{len(s):,} swings, {len(rows)} hitters listed, {len(pool)} in the pool, pitch {out['pitch']}°")
    print(json.dumps(fields, indent=1))


if __name__ == "__main__":
    main()
