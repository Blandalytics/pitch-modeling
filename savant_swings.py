"""Statcast Search pitches (Baseball Savant CSV exports) in the statfast format the models read.

    raw = savant_swings.read("savant/")               # a folder of Statcast Search exports
    pitches = savant_swings.to_statfast(raw)          # then hitter_response / swing_plus

Run the search with Player Type set to Batter: player_name is whoever it was run by, and the hitters' names
come from it. to_statfast stops if they are someone else's.

Savant and statfast (the MLB Stats API) carry the same pitches with these differences:

* release_pos_x / release_pos_z are at the release point in Savant and on the y = 50 ft plane of the
  9-parameter fit in statfast, so they are carried back along the fit.
* balls / strikes are the count before the pitch in Savant (score with count="pre").
* a pitch's result is a description, not a call code.
* bat tracking (bat speed, swing length, attack angle ...) is only in Savant. It starts 2023-07-14.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HOME_PLATE = (125.42, 198.27)  # hc_x, hc_y of home plate, as statfast
CALL_CODES = {
    "ball": "B", "blocked_ball": "*B", "called_strike": "C", "swinging_strike": "S",
    "swinging_strike_blocked": "W", "foul": "F", "foul_tip": "T", "hit_into_play": "X",
    "hit_by_pitch": "H", "foul_bunt": "L", "missed_bunt": "M", "bunt_foul_tip": "O",
    "pitchout": "P", "automatic_ball": "VB", "automatic_strike": "VS",
}  # fmt: skip
SAME = ["game_pk", "game_date", "batter", "pitcher", "stand", "p_throws", "pitch_type", "balls",
        "strikes", "plate_x", "plate_z", "sz_top", "sz_bot", "release_speed", "release_extension",
        "release_spin_rate", "spin_axis", "vx0", "vy0", "vz0", "ax", "ay", "az", "pitch_number",
        "launch_speed", "launch_angle", "home_team", "events"]  # fmt: skip
BAT = {  # bat tracking: Savant's name -> ours
    "bat_speed": "bat_speed", "swing_length": "swing_length", "attack_angle": "attack_angle",
    "attack_direction": "attack_direction", "swing_path_tilt": "tilt",
    "intercept_ball_minus_batter_pos_x_inches": "intercept_x",
    "intercept_ball_minus_batter_pos_y_inches": "intercept_y", "miss_distance": "miss_distance",
}  # fmt: skip
EXTRA = ["delta_run_exp", "woba_value", "estimated_woba_using_speedangle"]
KEYS = ["game_pk", "at_bat_index", "pitch_number"]


def to_statfast(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per pitch in statfast's columns, plus bat tracking (BAT) and EXTRA."""
    raw = raw.drop_duplicates(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)
    # a pitcher's name covers every hitter they faced. Two hitters in a game can share one (Max Muncy, twice)
    if (raw.groupby(["game_pk", "player_name"])["batter"].nunique() > 2).any():
        raise ValueError("player_name is not the hitter's in these pitches, or not in all of them. Export them "
                         "from Statcast Search again with Player Type set to Batter")  # fmt: skip
    d = raw[SAME].copy()
    num = [c for c in SAME if c not in ("game_date", "stand", "p_throws", "pitch_type", "home_team", "events")]
    d[num] = d[num].apply(pd.to_numeric, errors="coerce")
    d["game_date"] = d["game_date"].astype(str).str[:10]
    d["season"] = d["game_date"].str[:4].astype(int)
    d["at_bat_index"] = pd.to_numeric(raw["at_bat_number"]).astype(int) - 1
    d["call_code"] = raw["description"].astype("string").map(CALL_CODES).astype("string")
    d["event_desc"] = raw["des"].astype("string")
    d["events"] = d["events"].astype("string")
    d["batter_name"] = raw["player_name"].astype("string")
    top = raw["inning_topbot"].astype(str).str.startswith("Top").to_numpy()
    d["bat_team"] = np.where(top, raw["away_team"], raw["home_team"])

    # back along the fit from the release plane to y = 50 ft
    y_rel = 60.5 - d["release_extension"]
    t = (-np.sqrt(d["vy0"] ** 2 + 2 * d["ay"] * (y_rel - 50)) - d["vy0"]) / d["ay"]
    for c in "xz":
        rel = pd.to_numeric(raw[f"release_pos_{c}"], errors="coerce")
        d[f"release_pos_{c}"] = rel - d[f"v{c}0"] * t - 0.5 * d[f"a{c}"] * t**2
    d["release_pos_y"] = 50.0
    d["hb"] = -12 * pd.to_numeric(raw["pfx_x"], errors="coerce")
    d["ivb"] = 12 * pd.to_numeric(raw["pfx_z"], errors="coerce")

    angle = np.degrees(np.arctan2(pd.to_numeric(raw["hc_x"], errors="coerce") - HOME_PLATE[0],
                                  HOME_PLATE[1] - pd.to_numeric(raw["hc_y"], errors="coerce")))
    d["spray_angle"] = np.where(d["stand"] == "L", -angle, angle)  # 0 = center, pull side negative

    for theirs, ours in BAT.items():
        d[ours] = pd.to_numeric(raw[theirs], errors="coerce") if theirs in raw else np.nan
    for c in EXTRA:
        d[c] = pd.to_numeric(raw[c], errors="coerce") if c in raw else np.nan
    return d


def read(path: Path | str) -> pd.DataFrame:
    """A .csv / .parquet file, or every one in a folder."""
    path = Path(path)
    files = sorted(f for f in path.iterdir() if f.suffix in (".csv", ".parquet")) if path.is_dir() else [path]
    parts = [pd.read_parquet(f) if f.suffix == ".parquet" else
             pd.read_csv(f, encoding="utf-8-sig", low_memory=False) for f in files]  # fmt: skip
    return pd.concat([p for p in parts if len(p)], ignore_index=True)
