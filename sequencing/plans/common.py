"""Shared by every step: the folders, who is in, which pitches count, and the pitch before.

The folders come from the environment:
  SEQ_DATA  the four seasons written by sequencing/base.py            (default: data)
  SEQ_WORK  everything these scripts write                            (default: work)
  SEQ_FIT   the sequencing model fit on 2023 to 2025 by value.py      (default: fit_2325.pkl)
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA, WORK = Path(os.environ.get("SEQ_DATA", "data")), Path(os.environ.get("SEQ_WORK", "work"))
FIT = Path(os.environ.get("SEQ_FIT", "fit_2325.pkl"))
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "sequencing")]
WORK.mkdir(parents=True, exist_ok=True)

SEASON = 2026  # the season the plans are made from
MIN = 700  # rated pitches to get a plan: below this the plans stopped holding up on other games
KEY = ["game_pk", "at_bat_index", "pitch_number"]
MERGE = {"KC": "CU", "CS": "CU", "FO": "FS"}
TYPES = ["FF", "SI", "FC", "SL", "ST", "SV", "CU", "CH", "FS"]
HARD = {"FF", "SI"}
RESULTS = ["ball", "called", "late", "on", "early"]  # of the last pitch; the last three are swings, by their timing
PARTS = ["p_ball", "p_called_strike", "p_swinging_strike", "p_foul", "p_field_out", "p_single", "p_double", "p_triple", "p_home_run", "plv",
         "x_swing", "x_inplay", "v_swing", "v_take", "v_inplay"]  # fmt: skip


def his():
    """Every pitch of the pitchers who qualify, with its row number in the rating files."""
    d = pd.read_parquet(WORK / "his.parquet")
    d["row"] = np.arange(len(d))
    n = d[d.scored].groupby("pitcher").size()
    d = d[d.pitcher.isin(n[n >= MIN].index)].reset_index(drop=True)
    d["pitch_type"] = d.pitch_type.astype(object).replace(MERGE)
    return d.astype({"stand": str, "p_throws": str})


def kept(d):
    """The pitches he has for each side: 25 or more, and 3% or more of what he throws that side."""
    c = d[d.scored & d.pitch_type.isin(TYPES)].groupby(["pitcher", "stand", "pitch_type"]).size().rename("n").reset_index()
    c = c.merge(d[d.scored].groupby(["pitcher", "stand"]).size().rename("tot").reset_index())
    return c[(c.n >= 25) & (c.n / c.tot >= 0.03)]


def last(d):
    """The pitch before, and what the hitter did with it: ball, called, or a swing (foul or miss) that was late, on time or early."""
    d = d.sort_values(["pitcher", *KEY]).reset_index(drop=True).merge(pd.read_parquet(WORK / "timing.parquet"), on=KEY, how="left")
    r = d.outcome.astype(object).map({"ball": "ball", "called_strike": "called", "foul": "swing", "swinging_strike": "swing"})
    g = d.assign(r=r.where(r != "swing", d.timing.fillna("on"))).groupby(["pitcher", *KEY[:2]], sort=False)
    d["l_type"], d["l_res"] = g.pitch_type.shift(1), g.r.shift(1)
    return d
