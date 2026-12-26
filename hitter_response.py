"""Per-pitch hitter response values from the pitch models: what the hitter did with each pitch
against what the models expected from it.

    python hitter_response.py statfast_2026.parquet --out response_2026.parquet

Each pitch gets the nine outcome probabilities behind Pitching (score_pitches.py: its location,
count and stuff), valued at the count it was thrown in (constants/run_values_by_count.csv, + = good
for the hitter). Working back up the chain of models gives the value of each choice and result:

    v_inplay   the predicted batted-ball mix, given a ball in play
    v_swing    the predicted whiff / foul / in-play mix, given a swing (in play worth v_inplay)
    v_take     the predicted called strike / ball mix, given a take
    v_pitch    x_swing * v_swing + (1 - x_swing) * v_take

The response is the difference at each step, so on a ball in play the three values sum to the
batted ball's value less v_pitch:

    aggression   swing (1 / 0) - x_swing                                  every pitch
    decisions    v_swing or v_take, whichever they chose, - v_pitch       every pitch
    contact      the whiff, the foul or v_inplay, - v_swing               swings
    power        the batted ball - v_inplay                               balls in play

The batted ball is worth its outcome probabilities given exit velocity, launch angle and spray
(xwoba_ev.py), priced at the same count's run values: an xwOBA in runs.

The hitter-aware values swap the league's value of contact for the hitter's own, by location.
Power_h(x, z) and AwareContact_h(x, z) are kernel averages of the hitter's values around the
strike zone, leaving out the pitch being valued:

    aware_contact    contact with a ball in play worth v_inplay + Power_h. That is contact
                     weighted by 1 + Power_h / (v_inplay - a strike) before two strikes, where a
                     foul is worth what a whiff is.
    aware_decisions  decisions with a swing worth v_swing + AwareContact_h + P(in play | swing) *
                     Power_h: the choice is worth more where they make more and harder contact.

Decisions and aware_decisions also split into the value added on pitches in the zone and out of it
(summary: *_in_zone + *_out_zone = the total). In the zone means any part of the ball touches it.

Dropped: pitches that ended in something the models do not predict (errors, interference, hit by
pitch), and, by score_pitches.features, bunts, pitchouts and automatic balls and strikes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import abs_2026
import score_pitches as sp
import xwoba_ev

HERE = Path(__file__).resolve().parent
OUTS = frozenset(["field_out", "force_out", "grounded_into_double_play", "double_play",
                  "triple_play", "fielders_choice", "fielders_choice_out", "sac_fly",
                  "sac_fly_double_play"])  # fmt: skip
NOT_PREDICTED = frozenset(["hit_by_pitch", "catcher_interf", "batter_interference",
                           "fan_interference", "runner_interference"])  # fmt: skip
SWING = ("swinging_strike", "foul", *sp.BATTED)
TAKE = ("ball", "called_strike")
COMPONENTS = {  # value -> what one of it is per
    "aggression": "pitch", "decisions": "pitch", "contact": "swing", "power": "ball in play",
    "aware_contact": "swing", "aware_decisions": "pitch",
}  # fmt: skip
ID_COLS = ["game_pk", "game_date", "season", "at_bat_index", "pitch_number", "batter",
           "batter_name", "bat_team", "stand", "pitcher", "pitcher_name", "p_throws", "pt", "group",
           "balls", "strikes", "plate_x", "plate_z", "zone_x", "zone_z", "zone_top", "zone_bot",
           "in_zone", "outcome", "swing", "in_play"]  # fmt: skip
BALL = abs_2026.EDGE_X - 17 / 24  # ft: the ball's radius


# ---- expected outcomes ----------------------------------------------------------------------
def expected(raw: pd.DataFrame, models: list[dict], env=None, count="post") -> pd.DataFrame:
    """The scoreable pitches with p_<outcome>, score()'s Pitching probabilities (p_*_pitching)
    without the Stuff ones, which take most of its time and are not needed here."""
    if env:
        raw = abs_2026.apply_zone(raw, env)
    last = raw.groupby(["game_pk", "at_bat_index"])["pitch_number"].transform("max")
    df = sp.features(raw.assign(last_pitch=raw["pitch_number"] == last), count)
    known = set.intersection(*(set(m["groups"]) for m in models))
    df = df[df["model"].isin(known)].reset_index(drop=True)
    P = np.empty((len(df), len(sp.OUTCOMES)))
    for name, rows in df.groupby("model", sort=False).indices.items():
        sub, probs = df.iloc[rows].reset_index(drop=True), []
        for stage, model in zip(sp.MODEL_FILES, models, strict=True):
            gm = model["groups"][name]
            p = abs_2026.adjust(stage, sp._full_probs(gm, sub, sp._stuff_index(gm, sub)), sub, env)
            if stage == "swing_take":
                p = sp._swing_layer(model["_layer"][name.split(" vs ")[0]], sub, p)
            probs.append(p)
        P[rows] = sp._chain(*probs)
    return pd.concat([df, pd.DataFrame(P, columns=[f"p_{o}" for o in sp.OUTCOMES])], axis=1)


def outcomes(df: pd.DataFrame) -> pd.Series:
    """Each pitch's outcome among sp.OUTCOMES; missing when it was something else."""
    code, event = df["call_code"].astype("string"), df["events"].astype("string").fillna("")
    out = code.map(sp.OBSERVED).astype("string")
    batted = event.map({**sp.HITS, **dict.fromkeys(OUTS, "field_out")}).astype("string")
    out = out.mask(code.isin(sp.IN_PLAY_CODES), batted)
    other = (code == "H") | (df["last_pitch"] & event.isin(NOT_PREDICTED))
    return out.mask(other.to_numpy(bool))


# ---- response values ------------------------------------------------------------------------
def respond(df: pd.DataFrame, by_count: pd.DataFrame, xwoba: xwoba_ev.Model) -> pd.DataFrame:
    """The four response values on every pitch with a predicted outcome (see the module's top)."""
    df = df.assign(outcome=outcomes(df))
    df = df[df["outcome"].notna()].reset_index(drop=True)
    rv = pd.DataFrame(by_count.to_numpy()[:, sp._count(df)].T, columns=list(sp.OUTCOMES))
    p = df[[f"p_{o}" for o in sp.OUTCOMES]].set_axis(list(sp.OUTCOMES), axis=1)

    def given(names):  # probability of any of them, and the value of their mix
        total = p[list(names)].sum(axis=1)
        return total, (p[list(names)] * rv[list(names)]).sum(axis=1) / total

    df["x_swing"], v_swing = given(SWING)
    x_play, df["v_inplay"] = given(sp.BATTED)
    df["x_inplay"] = x_play / df["x_swing"]  # given a swing
    df["v_swing"], df["v_take"] = v_swing, given(TAKE)[1]
    df["v_pitch"] = df["x_swing"] * df["v_swing"] + (1 - df["x_swing"]) * df["v_take"]

    df["swing"] = df["outcome"].isin(SWING)
    df["in_play"] = df["outcome"].isin(sp.BATTED)
    contact = np.select([df["in_play"], df["outcome"] == "foul"],
                        [df["v_inplay"], rv["foul"]], rv["swinging_strike"])  # fmt: skip
    df["aggression"] = df["swing"] - df["x_swing"]
    df["decisions"] = np.where(df["swing"], df["v_swing"], df["v_take"]) - df["v_pitch"]
    df["contact"] = np.where(df["swing"], contact - df["v_swing"], np.nan)

    ball = df.assign(spray=df["spray_angle"].astype(float) + 45)
    ball = ball[df["in_play"] & ball[list(xwoba_ev.INPUTS)].notna().all(axis=1)]
    q = xwoba.predict(ball)
    df["xwoba"] = pd.Series(q @ xwoba_ev.WOBA, index=ball.index)
    df["v_batted"] = pd.Series((q * rv.loc[ball.index, list(sp.BATTED)].to_numpy()).sum(axis=1),
                               index=ball.index)  # fmt: skip
    df["power"] = df["v_batted"] - df["v_inplay"]
    return df


# ---- location -------------------------------------------------------------------------------
def strike_zone(df: pd.DataFrame) -> pd.DataFrame:
    """zone_x, zone_z: where the pitch crossed the plate in feet, with the height moved from the
    pitch's own zone to the hitter's usual one (zone_bot, zone_top: their season median), so every
    pitch can sit on one drawing of the zone. in_zone: whether the ball touched the pitch's own
    zone. In 2026 it is the ABS zone, the one being called."""
    abs_zone = "sz_top_abs" in df
    top = df["sz_top_abs"].fillna(df["sz_top"]) if abs_zone else df["sz_top"]
    bot = df["sz_bot_abs"].fillna(df["sz_bot"]) if abs_zone else df["sz_bot"]
    who = [df["batter"], df["season"]]
    df["zone_top"], df["zone_bot"] = (s.groupby(who).transform("median") for s in (top, bot))
    share = (df["plate_z"] - bot) / (top - bot)
    df["zone_z"] = df["zone_bot"] + share * (df["zone_top"] - df["zone_bot"])
    df["zone_x"] = df["plate_x"].astype(float)
    df["in_zone"] = (df["zone_x"].abs() <= abs_2026.EDGE_X) & df["plate_z"].between(bot - BALL, top + BALL)
    return df


# ---- a hitter's surfaces --------------------------------------------------------------------
# Kernel width (ft); the weight, in pitches, of the hitter's own average at each point; and the
# weight of the league's zero in that average. Chosen by leave-one-out error (--tune) on 2026,
# and within a hair of the best on 2025 too.
SMOOTH = {"power": (0.5, 50.0, 400.0), "aware_contact": (0.35, 10.0, 100.0)}


def surface(x, z, v, at_x, at_z, width, prior, league, own=None) -> np.ndarray:
    """The hitter's mean of ``v`` around each point (at_x, at_z): a Gaussian kernel average leaning
    on their overall mean by ``prior`` pitches, and that on 0 by ``league``. ``own[k]`` is the index
    in ``v`` of point k's own value, left out of its average (-1: none)."""
    d2 = (at_x[:, None] - x) ** 2 + (at_z[:, None] - z) ** 2
    K = np.exp(-0.5 * d2 / width**2)
    total, n = np.full(len(at_x), v.sum()), np.full(len(at_x), float(len(v)))
    if own is not None:
        k = np.flatnonzero(own >= 0)
        K[k, own[k]] = 0
        total[k] -= v[own[k]]
        n[k] -= 1
    return (K @ v + prior * total / (n + league)) / (K.sum(axis=1) + prior)


def _surface_at_pitches(g: pd.DataFrame, column: str) -> np.ndarray:
    """The surface of ``column`` at every pitch of one hitter-side, each pitch's own value left out."""
    v, x, z = (g[c].to_numpy(float) for c in (column, "zone_x", "zone_z"))
    has = np.isfinite(v)
    if not has.any():
        return np.zeros(len(g))
    own = np.where(has, np.cumsum(has) - 1, -1)
    return surface(x[has], z[has], v[has], x, z, *SMOOTH[column], own=own)


HITTER = ["batter", "season", "stand"]  # a switch hitter's sides are smoothed apart


def aware(df: pd.DataFrame) -> pd.DataFrame:
    """Adds power_h and contact_h, the hitter's surfaces at each pitch, and the aware values."""
    groups = list(df.groupby(HITTER, sort=False).indices.values())

    def at_pitches(column):
        out, d = np.empty(len(df)), df[[column, "zone_x", "zone_z"]]
        for rows in groups:
            out[rows] = _surface_at_pitches(d.iloc[rows], column)
        return out

    df["power_h"] = at_pitches("power")
    # v_inplay + power_h in place of v_inplay, in the outcome and in v_swing alike
    df["aware_contact"] = df["contact"] + (df["in_play"] - df["x_inplay"]) * df["power_h"]
    df["contact_h"] = at_pitches("aware_contact")
    v_swing = df["v_swing"] + df["contact_h"] + df["x_inplay"] * df["power_h"]
    df["aware_decisions"] = df["aggression"] * (v_swing - df["v_take"])
    return df


# ---- tuning and summaries -------------------------------------------------------------------
def tune(df: pd.DataFrame, column: str, min_n: int = 100) -> pd.DataFrame:
    """Leave-one-out squared error of each smoothing choice, as the share of the values' variance
    it explains (x 1000), over hitters with ``min_n`` values."""
    d = df[df[column].notna()]
    d = d[d.groupby(HITTER)[column].transform("size") >= min_n]
    err, base = {}, float((d[column] ** 2).sum())
    for _, g in d.groupby(HITTER):
        x, z, v = (g[c].to_numpy(float) for c in ("zone_x", "zone_z", column))
        d2, rest = (x[:, None] - x) ** 2 + (z[:, None] - z) ** 2, v.sum() - v
        for width in (0.25, 0.35, 0.5, 0.75, 1.0, 1.5):
            K = np.exp(-0.5 * d2 / width**2)
            near, n = K @ v - v, K.sum(axis=1) - 1  # each pitch's own value left out
            for prior in (5, 10, 20, 50, 100, 200):
                for league in (25, 50, 100, 200, 400, 800):
                    fit = (near + prior * rest / (len(v) - 1 + league)) / (n + prior)
                    key = (width, prior, league)
                    err[key] = err.get(key, 0.0) + ((v - fit) ** 2).sum()
    rows = [(*k, 1000 * (1 - e / base)) for k, e in err.items()]
    out = pd.DataFrame(rows, columns=["width", "prior", "league", "explained"])
    return out.sort_values("explained", ascending=False)


def summary(df: pd.DataFrame, by=("batter", "season")) -> pd.DataFrame:
    """Each value per hitter: aggression in points of swing rate, the others in runs per 100 of
    what each is measured on (COMPONENTS). The *_in_zone and *_out_zone values are both per 100 of
    all pitches, so they add up to the decision value they split."""
    parts = {f"{c}_{side}_zone": df[c].where(df["in_zone"] == (side == "in"), 0.0)
             for c in ("decisions", "aware_decisions") for side in ("in", "out")}  # fmt: skip
    g = df.assign(**parts).groupby(list(by))
    out = g.agg(name=("batter_name", "last"), team=("bat_team", "last"), pitches=("swing", "size"),
                swings=("swing", "sum"), balls_in_play=("power", "count"), xwoba_contact=("xwoba", "mean"),
                zone_rate=("in_zone", "mean"))  # fmt: skip
    return out.join(100 * g[[*COMPONENTS, *parts]].mean()).reset_index()


def build(raw: pd.DataFrame, count: str = "post", use_abs: bool = True) -> pd.DataFrame:
    """raw statfast pitches -> every response value per pitch."""
    models = sp.load_models(HERE / "models")
    _, _, by_count = sp.load_constants(HERE / "constants")
    env = abs_2026.load(HERE / "constants" / abs_2026.FILE) if use_abs else None
    df = respond(expected(raw, models, env, count), by_count, xwoba_ev.Model.load())
    return aware(strike_zone(df))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", help="statfast-format pitches (.parquet or .csv), whole games")
    ap.add_argument("--out", type=Path, required=True, help="per-pitch values (.parquet or .csv)")
    ap.add_argument("--summary", type=Path, help="also write one row per hitter-season (.csv)")
    ap.add_argument("--count", choices=["post", "pre"], default="post")
    ap.add_argument("--no-abs", action="store_true")
    ap.add_argument("--tune", action="store_true", help="score the smoothing choices and stop")
    a = ap.parse_args()
    raw = pd.read_parquet(a.data) if a.data.endswith(".parquet") else pd.read_csv(a.data)
    if "game_type" in raw:  # the site's season files carry the postseason too
        raw = raw[raw["game_type"] == "R"].reset_index(drop=True)
    df = build(raw, a.count, not a.no_abs)
    if a.tune:
        for column in SMOOTH:
            print(f"\n{column}\n{tune(df, column).head(12).to_string(index=False)}")
        return
    cols = ID_COLS + [f"p_{o}" for o in sp.OUTCOMES] + [
        "x_swing", "x_inplay", "v_pitch", "v_take", "v_swing", "v_inplay", "v_batted", "xwoba",
        "power_h", "contact_h", *COMPONENTS]  # fmt: skip
    out = df[[c for c in cols if c in df]]
    out.to_parquet(a.out, index=False) if a.out.suffix == ".parquet" else out.to_csv(a.out, index=False)
    print(f"{len(raw):,} input rows, {len(out):,} pitches valued -> {a.out}")
    print((100 * out[list(COMPONENTS)].mean()).round(3).to_string())
    if a.summary:
        summary(df).round(4).to_csv(a.summary, index=False, encoding="utf-8-sig")
        print(f"-> {a.summary}")


if __name__ == "__main__":
    main()
