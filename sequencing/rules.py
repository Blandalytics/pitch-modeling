"""Test simple sequencing rules: with what just happened held fixed, is one kind of next pitch worth more than another?

y is the run value beyond PLV, the pitch on its own and the hitter. Each pitcher's own level with each pitch type, to each
side, comes off first, so a rule cannot win because better pitches or pitchers follow it. Then D (rule followed or not) is
compared inside cells of pitcher-season x side x count x the pitch before. Runs per 100 pitches, + = good for the
pitcher; standard errors cluster by pitcher.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
import time
from pathlib import Path
import numpy as np, pandas as pd
C = ["season", "game_pk", "at_bat_index", "pitch_number", "pitcher", "stand", "p_throws", "pitch_type", "group", "balls", "strikes",
     "release_speed", "x_b", "z_n", "outcome", "swing", "in_play", "intercept_y", "attack_direction", "ax_m", "az", "vx0", "vy0", "vz0",
     "ax", "ay", "release_pos_x", "release_pos_z", "plate_x", "plate_z", "y", "launch_speed"]


def codes(d, cols):
    return d.groupby(cols, sort=False, dropna=False, observed=True).ngroup().to_numpy()


def center(v, c):
    n = np.bincount(c)
    return v - (np.bincount(c, v) / n)[c]


def load(data, seasons):
    d = pd.concat([pd.read_parquet(Path(data) / f"{s}.parquet", columns=C) for s in seasons], ignore_index=True)
    for c in ("stand", "p_throws", "pitch_type", "group", "outcome"):
        d[c] = d[c].astype("category")
    d = d.sort_values(["season", "game_pk", "at_bat_index", "pitch_number"], ignore_index=True)
    # where the ball is 0.167 s before the plate (about when a swing must start), for tunneling
    vyf = -np.sqrt(d.vy0**2 - 2 * d.ay * (50 - 17 / 12)); t = (vyf - d.vy0) / d.ay - 0.167
    d["dx"] = d.release_pos_x + d.vx0 * t + 0.5 * d.ax * t**2
    d["dz"] = d.release_pos_z + d.vz0 * t + 0.5 * d.az * t**2  # az already has gravity in it
    # swing timing: contact point against what is usual for that speed, spot, group and side
    s = d.swing.eq(1) & d.intercept_y.notna()
    q = d[s]; X = np.column_stack([np.ones(len(q)), q.release_speed, q.x_b, q.z_n, q.x_b**2, q.z_n**2, q.x_b * q.z_n,
                                  q.group.eq("Breaking"), q.group.eq("Offspeed"), q.stand.eq("L")]).astype(float)
    b = np.linalg.lstsq(X, q.intercept_y.to_numpy(float), rcond=None)[0]
    d.loc[s, "front"] = q.intercept_y - X @ b  # + = out in front (early), - = deep (late)
    pa = d.groupby(["season", "game_pk", "at_bat_index"], sort=False)
    for c in ("pitch_type", "group", "release_speed", "x_b", "z_n", "outcome", "front", "dx", "dz", "plate_x", "plate_z", "swing"):
        d[f"p_{c}"] = pa[c].shift(1)
    d["p2_type"] = pa["pitch_type"].shift(2)
    d["nth"] = d.groupby(["season", "game_pk", "at_bat_index", "pitch_type"], sort=False, observed=True).cumcount()
    d["n"] = pa.cumcount()
    ok = d.y.notna()
    d["r"] = np.nan
    d.loc[ok, "r"] = center(d.y[ok].to_numpy(float), codes(d[ok], ["season", "pitcher", "pitch_type", "stand"]))
    return d[ok & (d.n > 0)].reset_index(drop=True)


CELL = ["season", "pitcher", "stand", "balls", "strikes", "p_group"]


def effect(d, where, rule, value, cell=CELL):
    q = d[where]
    x, r, c = rule[q.index].to_numpy(float), q[value].to_numpy(float), codes(q, cell)
    x, r = center(x, c), center(r, c)
    b = x @ r / (x @ x)
    cl = codes(q, ["pitcher", "season"])
    s = np.sqrt((np.bincount(cl, x * (r - b * x)) ** 2).sum()) / (x @ x)
    by = [100 * (x[k] @ r[k]) / (x[k] @ x[k]) for k in (q.season.to_numpy() == t for t in np.unique(q.season))]
    return 100 * b, 100 * s, by, len(q), rule[q.index].mean()


def shuffled(d, seed):
    """The pitch before comes from another plate appearance: same pitcher, season, side, count and group before."""
    rng = np.random.default_rng(seed)
    order, c = np.lexsort((rng.random(len(d)), codes(d, CELL))), codes(d, CELL)
    home = np.argsort(c, kind="stable")
    src = np.empty(len(d), int); src[home] = order
    out = d.copy()
    before = [x for x in d if x.startswith(("p_", "p2_")) and x != "p_throws"]
    out[before] = d[before].iloc[src].reset_index(drop=True)
    return out


def rules(d):
    out = []
    def test(d, name, where, rule):
        out.append((name, where, rule))
    def head(name):
        out.append((name, None, None))
    same = d.pitch_type.astype(str) == d.p_pitch_type.astype(str)
    fb, br, os_ = (d.group == g for g in ("Fastball", "Breaking", "Offspeed"))
    pf, pb, po = (d.p_group == g for g in ("Fastball", "Breaking", "Offspeed"))
    allp = pd.Series(True, index=d.index)
    dv = d.release_speed - d.p_release_speed
    move = np.hypot(d.x_b - d.p_x_b, d.plate_z - d.p_plate_z)
    whiff, foul, cs, ball = (d.p_outcome == o for o in ("swinging_strike", "foul", "called_strike", "ball"))
    head("-- Doubling up: same pitch type as the last one, against any other")
    test(d, "Same pitch type again", allp, same)
    for n, w in (("fastball", pf), ("breaking ball", pb), ("offspeed", po)):
        test(d, f"  after a {n}", w, same)
    for n, w in (("whiff", whiff), ("foul", foul), ("called strike", cs), ("ball", ball)):
        test(d, f"  after a {n}", w, same)
    test(d, "Third straight of a type (given two straight)", d.pitch_type.astype(str).eq(d.p_pitch_type.astype(str)) & d.p2_type.notna(), d.p2_type.astype(str) == d.pitch_type.astype(str))
    head("-- Changing speeds")
    test(d, "8+ mph change from the last pitch", allp, dv.abs() >= 8)
    test(d, "  slower by 8+", pf, dv <= -8)
    test(d, "  harder by 8+", pb | po, dv >= 8)
    test(d, "Different pitch, within 4 mph (given a different pitch)", ~same, dv.abs() < 4)
    head("-- Moving it around")
    test(d, "Lands 1.5+ ft from the last pitch", allp, move >= 1.5)
    test(d, "Within 6 in of the last pitch", allp, move < 0.5)
    test(d, "  same type, within 6 in (given the same type)", same, move < 0.5)
    test(d, "  different type, within 6 in (given a different type)", ~same, move < 0.5)
    up, down = d.z_n > 0.67, d.z_n < 0.33
    test(d, "Fastball: up, after a pitch down (given fastball up)", fb & up, d.p_z_n < 0.33)
    test(d, "Breaking/offspeed: down, after a pitch up (given one down)", ~fb & down, d.p_z_n > 0.67)
    test(d, "Crosses the plate: in after away, or away after in", d.p_x_b.abs() > 0.3, (np.sign(d.x_b) != np.sign(d.p_x_b)) & (d.x_b.abs() > 0.3))
    head("-- Tunneling (given a different pitch)")
    near = np.hypot(d.dx - d.p_dx, d.dz - d.p_dz)
    apart = np.hypot(d.plate_x - d.p_plate_x, d.plate_z - d.p_plate_z)
    test(d, "Looks the same at decision time (within 6 in)", ~same, near < 0.5)
    test(d, "  same look, then 1+ ft apart at the plate", ~same & (near < 0.75), apart > 1)
    head("-- Reading the last swing (bat tracking, from July 2023)")
    late, early = d.p_front < d.p_front.quantile(.25), d.p_front > d.p_front.quantile(.75)
    test(d, "Late on a fastball: another fastball", pf & late, fb)
    test(d, "Early on a fastball: another fastball", pf & early, fb)
    test(d, "Early on a breaking/offspeed pitch: another one like it", (pb | po) & early, ~fb)
    test(d, "Late on a breaking/offspeed pitch: another one like it", (pb | po) & late, ~fb)
    head("-- Found in the model, then tested")
    test(d, "Mistimed swing: hard if he was late, soft if he was early", late | early, fb == late)
    test(d, "  late on anything: a fastball", late, fb)
    test(d, "  early on anything: soft", early, ~fb)
    fair = (d.p_outcome == "foul") | whiff
    test(d, "  the same, last pitch a foul", (late | early) & foul, fb == late)
    test(d, "  the same, last pitch a whiff", (late | early) & whiff, fb == late)
    test(d, "  the same, before two strikes", (late | early) & (d.strikes < 2), fb == late)
    test(d, "  the same, with two strikes", (late | early) & (d.strikes == 2), fb == late)
    test(d, "Took the last pitch: the same type again", d.p_swing != 1, same)
    test(d, "Took a soft pitch: soft again", (d.p_swing != 1) & (pb | po), ~fb)
    test(d, "Took a fastball: another fastball", (d.p_swing != 1) & pf, fb)
    test(d, "Lands within 20 in of the last pitch", allp, move < 1.68)
    return out
