"""STUD% (Strikes That Utterly Dominate): how thoroughly a pitcher's pitches beat hitters.

Built from pitch outcomes alone:

    STUD% = 100 x (whiffs + 1/2 called strikes + 1/3 fouls - 3/4 hard hits) / pitches

A hard hit is a ball in play at 95+ mph (Statcast's hard-hit cutoff) with a launch angle above
0 degrees, which leaves out balls hit into the ground. Balls and all other balls in play score
0. League average is 22.4% (2023-26; 22.3% in 2026).

    python stud.py savant.csv [more files] --season 2026 --min 500 --out board.csv
    python stud.py savant.csv --by pitch_type --min 200

Input is Baseball Savant's Statcast search export (.csv or .parquet), one row per pitch.
"""

import argparse

import numpy as np
import pandas as pd

WEIGHTS = {"whiff": 1.0, "called_strike": 1 / 2, "foul": 1 / 3, "hard_hit": -3 / 4, "other_bip": 0.0,
           "ball": 0.0}  # fmt: skip
# bunts, pitchouts, and automatic balls and strikes are not swing/take contests: left out
OUTCOME = {"swinging_strike": "whiff", "swinging_strike_blocked": "whiff", "foul_tip": "whiff",
           "called_strike": "called_strike", "foul": "foul", "ball": "ball",
           "blocked_ball": "ball", "hit_by_pitch": "ball", "hit_into_play": "other_bip"}  # fmt: skip
HARD_HIT = 95.0  # mph, off a ball in play; one with no exit velocity or launch angle scores 0
MIN_ANGLE = 0.0  # degrees; a hard hit must be above this, so balls hit into the ground score 0
COLS = ["game_pk", "at_bat_number", "pitch_number", "game_year", "game_type", "pitcher",
        "player_name", "pitch_type", "description", "events", "launch_speed", "launch_angle"]  # fmt: skip


def classify(df: pd.DataFrame) -> pd.Series:
    """Each pitch's scored outcome (a key of WEIGHTS), or NaN if the pitch is not scored."""
    out = df["description"].astype(object).map(OUTCOME)
    hard = ((out == "other_bip") & (df["launch_speed"] >= HARD_HIT)
            & (df["launch_angle"] > MIN_ANGLE))  # fmt: skip
    bunt = df["events"].astype(object).fillna("").str.contains("bunt")
    return out.mask(hard, "hard_hit").mask(bunt)


def score(df: pd.DataFrame) -> pd.DataFrame:
    """The scored pitches, with their `outcome` and `stud` points (-3/4 to 1)."""
    df = df.assign(outcome=classify(df))
    df = df[df["outcome"].notna()]
    return df.assign(stud=df["outcome"].map(WEIGHTS).astype(float))


def leaderboard(scored: pd.DataFrame, keys: list[str], min_pitches: int = 1) -> pd.DataFrame:
    """STUD% (`stud_pct`) and its parts, all per 100 pitches; `se` is STUD%'s sampling error."""
    g = scored.groupby(keys, observed=True)
    board = g.agg(name=("player_name", "last"), pitches=("stud", "size"),
                  stud_pct=("stud", "mean"), sd=("stud", "std"))  # fmt: skip
    board["se"] = board.pop("sd") / np.sqrt(board["pitches"])
    for o in ("whiff", "called_strike", "foul", "hard_hit"):
        board[o] = (scored["outcome"] == o).groupby([scored[k] for k in keys], observed=True).mean()
    rates = ["stud_pct", "se", "whiff", "called_strike", "foul", "hard_hit"]
    board[rates] *= 100
    board = board[board["pitches"] >= min_pitches]
    return board.sort_values("stud_pct", ascending=False).reset_index()


def read(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path, columns=COLS)
    return pd.read_csv(path, encoding="utf-8-sig", usecols=COLS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--season", type=int)
    ap.add_argument("--by", choices=["pitcher", "pitch_type"], default="pitcher")
    ap.add_argument("--min", type=int, default=500, help="minimum pitches")
    ap.add_argument("--out", help="write the full board to this .csv")
    a = ap.parse_args()
    df = pd.concat([read(f) for f in a.files], ignore_index=True)
    df = df[df["game_type"] == "R"].drop_duplicates(["game_pk", "at_bat_number", "pitch_number"])
    if a.season:
        df = df[df["game_year"] == a.season]
    keys = ["pitcher", "game_year"] + (["pitch_type"] if a.by == "pitch_type" else [])
    board = leaderboard(score(df), keys, a.min)
    if a.out:
        board.to_csv(a.out, index=False, float_format="%.2f")
    print(board.head(25).to_string(index=False, float_format="%.1f"))


if __name__ == "__main__":
    main()
