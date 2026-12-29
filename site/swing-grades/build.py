"""The Swing Grades page's data (blandalytics.com/swing-grades/): each hitter's grades, average swing and
predicted outcomes, and what each part of the swing does to those outcomes.

    python site/swing-grades/build.py savant/2023 savant/2024 savant/2025 savant/2026 --out OUT_DIR

Each argument is one season of Statcast Search exports, a file or a folder of them. OUT_DIR gets an index.json,
which lists the seasons, and a <season>.json for each, which is all the page loads to show that season. The models
are bat path Swing+'s (swing_plus_bat.py, on the Swing Grade branch until it is merged).

A season's hitters are columns, in Swing+ order, a hitter's place in each being the same. Numbers are whole ones,
in the last digit the page shows: tenths of a mph, degree or percent, and thousandths of BAcon.

For every swing the two models give the chance of each outcome. Each part of the bat's path is credited with what it
adds to three of them (Shapley values, as swing_plus_bat.py credits runs), less what that part adds to the league's
average swing in the same context: location, count and both hands. So 0 is MLB average on the same pitches, and the
four parts add up to the hitter's predicted rate less the league's.

    whiff    per swing
    bacon    1 - outs per ball in play
    hr       home runs per ball in play
             (both weighted by each swing's chance of a ball in play, as swing_plus_bat.hitters does)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import savant_swings
import swing_plus_bat as bat

POOL = 300  # swings from one side of the plate, over a full season, to count among "other hitters"
GAMES = 2430  # in a full season
LISTED = 100  # swings to be on the page
GRADES = {
    "swing": "Swing+",
    "contact": "Contact+",
    "power": "Power+",
    "hr_power": "HR Power+",
    "path": "Path+",
    "bat_to_ball": "Bat-to-Ball+",
}  # column -> swing_plus_bat's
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


def whole(x: pd.Series, scale: int = 1) -> list[int]:
    """In units of 1/scale, halves up, as the page would round them."""
    return np.floor(scale * x.to_numpy(float) + 0.5).astype(int).tolist()


def build(path: Path, model: bat.Model) -> tuple[dict, dict]:
    """A season's entry in the index, and its file."""
    s = bat.swings(savant_swings.read(path))
    share = s.assign(ok=bat.tracked(s)).groupby("batter")["ok"].mean()
    s = s[bat.tracked(s)].reset_index(drop=True)
    seasons = s["season"].unique()
    if len(seasons) != 1:
        raise SystemExit(f"{path}: one season at a time, not {sorted(seasons)}")
    each, ball = effects(model, s)
    d = bat.hitters(model.grade(s, probs=True))
    d = d[d["batter"].map(share) >= bat.FULL]

    unit = [s["batter"], s["stand"]]
    one = np.ones(len(s))

    def mean(x: np.ndarray, w: np.ndarray) -> pd.Series:
        return pd.Series(x * w).groupby(unit).sum() / pd.Series(w).groupby(unit).sum()

    need = 50 * round(
        POOL * s["game_pk"].nunique() / GAMES / 50
    )  # tracking began in July 2023, and skipped games since
    pool = d[d["swings"] >= need]
    fields = {f: {"avg": round(float(s[f].mean()), 2), "p5": round(float(pool[f].quantile(0.05)), 2),
                  "p95": round(float(pool[f].quantile(0.95)), 2)} for f in bat.FIELDS}  # fmt: skip
    d = d[d["swings"] >= LISTED].sort_values("Swing+", ascending=False)
    key = pd.MultiIndex.from_frame(d[["batter", "bats"]])
    adds = [
        whole(100 * mean(each[:, k, q], ball if q else one).reindex(key), 10)
        for k in range(len(bat.PARTS))
        for q in range(3)
    ]
    rates = {
        o: whole(100 * d[f"p_{o}"], 10) for outcomes in bat.MODELS.values() for o in outcomes if o != "out"
    }
    columns = {
        "id": d["batter"].astype(int).tolist(),
        "name": [" ".join(reversed(n.split(", "))) for n in d["name"].astype(str)],
        "team": d["team"].tolist(),
        "bats": "".join(d["bats"]),
        "both": "".join("01"[b] for b in d["switch_hitter"].astype(int)),
        "swings": d["swings"].astype(int).tolist(),
        **{c: whole(d[g]) for c, g in GRADES.items()},
        **{f: whole(d[f], 10) for f in bat.FIELDS},
        "adds": adds,  # by part, in `fields`' order, then whiff, bacon and hr
        **rates,
        "bacon": whole(100 * (1 - d["p_out"]), 10),
    }
    season = int(seasons[0])
    print(f"{season}: {len(s):,} swings, {len(d)} hitters listed, {len(pool)} with {need}+")
    return (
        {"season": season, "through": str(s["game_date"].max()), "pool": need, "hitters": len(d)},
        {
            "season": season,
            "pool": need,
            "pitch": round(approach(s), 2),
            "fields": fields,
            "hitters": columns,
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "data", type=Path, nargs="+", help="one season of Statcast Search exports each: a file or a folder"
    )
    ap.add_argument(
        "--out", type=Path, required=True, help="the folder for index.json and the seasons' files"
    )
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model, entries, texts = bat.Model.load(), [], []
    for path in a.data:
        entry, doc = build(path, model)
        texts.append(json.dumps(doc, ensure_ascii=False, separators=(",", ":")))
        (a.out / f"{entry['season']}.json").write_text(texts[-1], encoding="utf-8")
        entries.append(entry)
    entries.sort(key=lambda e: -e["season"])
    v = hashlib.sha256("".join(sorted(texts)).encode()).hexdigest()[
        :10
    ]  # the page asks for the seasons' files at ?v=
    index = {"v": v, "listed": LISTED, "seasons": entries}
    (a.out / "index.json").write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
