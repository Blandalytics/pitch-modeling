"""Fit game_state.py's constants from statsapi_pitches.py seasons.

    python fit_game_state.py p2023.parquet p2024.parquet p2025.parquet p2026.parquet

constants/run_expectancy_state.json
    V        expected runs to the end of the half-inning by bases, outs and count (288 states),
             solved as a Markov chain over every row of the ledger, V(s) = E[runs + V(next)], so
             values add up across an inning. What happens in each of the 288 states is shrunk to
             the league's rates in that count by SHRINK rows (bases loaded, 3-0 is rare); what a
             batted ball does from each of the 24 base-out states is pooled over counts.
    contact  mean runs + V after each batted-ball result, by bases and outs
    dp_ground, hbp_share
    play_weights  how much more or less often each play happens in each of the 24 base-out states
             than the pitch models expect. The models do not see the runners, and hitters do
             better with men on (first baseman holding, infield in, a sacrifice fly will do);
             without this every pitcher looks unlucky with runners on.

constants/pla_league.json  (--steps pla, on game_state.py's outputs instead of seasons)
    by season: earned_runs_per_pitch, which every pitch's PLA runs start from, the mean run values
    they are measured against, and ERA. For strikeouts (k) and walks (bb): *_per_pitch, *_by_count,
    the chance that a plate appearance ends in one from each of the 12 counts, and *_added, the
    mean change in that chance per pitch

models/out_type_lgb_2326.json
    P(ground / air / popup | field out) from the pitch, with location (Pitching) and without
    (Stuff). Cross-validated by pitcher.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import abs_2026
import game_state as gs
import score_pitches as sp

SHRINK = 300
ITERATIONS = 200
WEIGHT_SHRINK = 50  # plays, toward no change
PARAMS = {"objective": "multiclass", "num_class": 3, "learning_rate": 0.05, "num_leaves": 31,
          "min_data_in_leaf": 300, "feature_fraction": 0.8, "bagging_fraction": 0.8,
          "bagging_freq": 1, "lambda_l2": 10, "verbosity": -1, "seed": 7}  # fmt: skip
ROUNDS = 300
FOLDS = 5
# how a row moves the state: pitches that leave the count to decide, then everything else
KINDS = ("ball", "hbp", "strike", "foul", *gs.CONTACT, "bunt_other", "event")


def kinds(df: pd.DataFrame) -> np.ndarray:
    """Each row's KIND. bunt_other: bunts in play and outs without a trajectory; event: rows
    between pitches, and pitches on which the runners moved without the ball in play."""
    code = df["call_code"].astype("string").fillna("")
    contact = sp.observed(df.assign(call_code=code))
    contact = contact.where(contact != "field_out", df["trajectory"].map(gs.TRAJECTORY))
    bunt = df["trajectory"].astype("string").str.contains("bunt").fillna(False)
    k = np.select(
        [df["row_type"] != "pitch", code == "H", code.isin(["B", "*B", "P", "V", "I"]),
         code.isin(["C", "S", "W", "T", "Q", "M", "A", "K", "O"]), code.isin(["F", "L", "R"]),
         code.isin(["X", "D", "E"]) & ~bunt & contact.isin(gs.CONTACT)],
        ["event", "hbp", "ball", "strike", "foul", contact.astype("object")],
        default="bunt_other")  # fmt: skip
    return pd.Categorical(k, categories=KINDS).codes


LEDGER = ["game_pk", "game_date", "inning", "top", "at_bat_index", "event_index", "row_type",
          "bases", "outs", "balls", "strikes", "bases_post", "outs_post", "balls_post",
          "strikes_post", "runs", "last_of_pa", "call_code", "events", "event_desc",
          "trajectory"]  # fmt: skip


def run_expectancy(df: pd.DataFrame) -> gs.RunExpectancy:
    b, o = df["bases"].to_numpy(int), df["outs"].to_numpy(int)
    c = np.minimum(df["balls"], 3).to_numpy(int) * 3 + np.minimum(df["strikes"], 2).to_numpy(int)
    after = (df["bases_post"].to_numpy(int), np.minimum(df["outs_post"], 3).to_numpy(int),
             np.minimum(df["balls_post"], 3).to_numpy(int) * 3
             + np.minimum(df["strikes_post"], 2).to_numpy(int))  # fmt: skip
    k, runs = kinds(df), df["runs"].to_numpy(float)
    n = np.zeros((8, 3, 12, len(KINDS)))
    np.add.at(n, (b, o, c, k), 1)
    league = n.sum((0, 1)) / n.sum((0, 1, 3))[:, None]  # [count, kind]
    p = (n + SHRINK * league) / (n.sum(3, keepdims=True) + SHRINK)
    # events happen with men on; the league rate would put them in empty-base states
    p[0, :, :, -1] = 0
    p /= p.sum(3, keepdims=True)
    balls = n[..., 0].sum((0, 1)) + n[..., 1].sum((0, 1))
    hbp = n[..., 1].sum((0, 1)) / balls
    pooled = n.sum(2)  # [bases, outs, kind]
    dp = np.zeros((8, 3))
    ground = k == KINDS.index("ground_out")
    np.add.at(dp, (b, o), (ground & gs.ground_dp(df)).astype(float))
    dp /= np.maximum(pooled[..., KINDS.index("ground_out")], 1)
    dp[:, 2] = 0
    dp[[0, 2, 4, 6]] = 0  # no man on first
    first = KINDS.index("ground_out")
    V = np.zeros((8, 3, 12))
    for _ in range(ITERATIONS):
        full = np.zeros((8, 4, 12))
        full[:, :3] = V
        mean = np.zeros((8, 3, len(KINDS)))  # runs + V after, or the change in V for events
        gain = runs + full[after]
        gain = np.where(k == len(KINDS) - 1, gain - full[b, o, c], gain)
        np.add.at(mean, (b, o, k), gain)
        mean /= np.maximum(pooled, 1)
        for bb in range(8):  # a triple or homer has one usual result; the rare cells are noise
            mean[bb, :, KINDS.index("home_run")] = bin(bb).count("1") + 1 + full[0, :3, 0]
            mean[bb, :, KINDS.index("triple")] = bin(bb).count("1") + full[4, :3, 0]
        re = gs.RunExpectancy(V, mean[..., first : first + len(gs.CONTACT)], np.zeros(12), dp)
        A = np.zeros((8, 3, 12, len(KINDS)))
        A[..., 0], A[..., 2], A[..., 3] = re.after[..., 0], re.after[..., 1], re.after[..., 3]
        for bb in range(8):
            wb, wr = gs.walk(bb)
            A[bb, :, :, 1] = (wr + full[wb, :3, 0])[:, None]
        A[..., 4:-1] = mean[:, :, None, 4:-1]
        A[..., -1] = V + mean[:, :, None, -1]
        new = (p * A).sum(3)
        done = np.abs(new - V).max() < 1e-7
        V = new
        if done:
            break
    contact = mean[..., first : first + len(gs.CONTACT)]
    return gs.RunExpectancy(V, contact, hbp, dp)


def check(re: gs.RunExpectancy, df: pd.DataFrame) -> pd.DataFrame:
    """V at 0-0 beside the plain average of runs scored afterwards, in full half-innings."""
    d = df[(df["inning"] <= 8)].copy()
    g = d.groupby(gs.CHAIN)
    d["rest"] = g["runs"].transform("sum") - (g["runs"].cumsum() - d["runs"])
    d = d[(d["balls"] == 0) & (d["strikes"] == 0) & (d["row_type"] == "pitch")]
    t = d.groupby(["bases", "outs"])["rest"].agg(["mean", "sem", "size"]).reset_index()
    t["V"] = re.V[t["bases"], t["outs"], 0]
    t["z"] = (t["V"] - t["mean"]) / t["sem"]
    return t


def field_outs(files: list[str], env: dict) -> pd.DataFrame:
    parts = []
    for f in files:
        df = sp.features(abs_2026.apply_zone(pd.read_parquet(f), env), "pre")
        df = df[df["model"].str.startswith(sp.pitch_groups.GROUPS)]
        df = df[sp.observed(df).eq("field_out") & df["trajectory"].isin(list(gs.TRAJECTORY))]
        parts.append(df[["pitcher", "p_throws", "season", "trajectory",
                         *[c for c in gs.OUT_TYPE_COLS if c != "lefty"]]])  # fmt: skip
    return pd.concat(parts, ignore_index=True)


def fit_out_type(df: pd.DataFrame) -> dict:
    y = pd.Categorical(df["trajectory"].map(gs.TRAJECTORY), categories=gs.OUT_TYPES).codes
    fold = pd.factorize(df["pitcher"])[0]
    fold = np.random.default_rng(7).permutation(fold.max() + 1)[fold] % FOLDS
    rate = np.bincount(y) / len(y)
    base = -np.log(rate[y]).mean()
    print(f"{len(y):,} field outs; ground / air / popup {np.round(rate, 3)}; base log loss {base:.4f}")
    out = {}
    for name, cols in (("pitching", gs.OUT_TYPE_COLS), ("stuff", gs.OUT_TYPE_STUFF)):
        X, P = gs.out_type_matrix(df, cols), np.zeros((len(y), 3))
        for f in range(FOLDS):
            m = lgb.train(PARAMS, lgb.Dataset(X[fold != f], y[fold != f]), ROUNDS)
            P[fold == f] = m.predict(X[fold == f])
        ll = -np.log(P[np.arange(len(y)), y]).mean()
        dec = pd.qcut(P[:, 0], 10, labels=False)
        cal = pd.DataFrame({"p": P[:, 0], "y": y == 0}).groupby(dec).mean().round(3)
        print(f"{name}: held-out log loss {ll:.4f}; ground-out share by decile (p, actual)")
        print(cal.T.to_string(header=False))
        out[name] = lgb.train(PARAMS, lgb.Dataset(X, y), ROUNDS).model_to_string()
    return out


def play_weights(files: list[str], a, env: dict) -> np.ndarray:
    """[bases, outs, PLAYS] multipliers that make the reweighted, renormalized probabilities
    match how often each play happened in each base-out state (raking)."""
    models, out_type = sp.load_models(a.models), gs.load_out_type(a.models / gs.OUT_TYPE_FILE)
    mix, _, by_count = sp.load_constants(a.constants)
    P, cell, play = [], [], []
    for f in files:
        rows = pd.read_parquet(f).reset_index(drop=True)
        # a zero count mix skips count-neutral Stuff, the slow part, which is not used here
        scored, _ = sp.score(rows, models, mix * 0, by_count, "pre", env)
        k = gs.observed_play(scored)
        state = rows.loc[scored["input_row"], ["bases", "outs"]].to_numpy(int)
        P.append(gs.play_probs(scored, out_type)[k >= 0].astype(np.float32))
        cell.append((state[:, 0] * 3 + state[:, 1])[k >= 0])
        play.append(k[k >= 0])
        print(f"{f}: {len(k):,} pitches scored", flush=True)
    P, cell, play = np.concatenate(P), np.concatenate(cell), np.concatenate(play)
    w = np.ones((24, len(gs.PLAYS)))
    got = np.zeros_like(w)
    np.add.at(got, (cell, play), 1)
    for _ in range(20):
        for s in range(24):
            Q = P[cell == s] * w[s]
            exp = (Q / Q.sum(1, keepdims=True)).sum(0)
            w[s] *= (got[s] + WEIGHT_SHRINK) / (exp + WEIGHT_SHRINK)
        w /= (w * got).sum(1, keepdims=True) / got.sum(1, keepdims=True)
    return w.reshape(8, 3, -1)


def pla_league(files: list[str], hbp: np.ndarray) -> dict:
    """By season: earned runs, strikeouts and walks per pitch, ERA, the chance that a plate
    appearance ends in a strikeout or a walk from each count, and the mean of each pitch value that
    PLA, plv_k and plv_bb are measured against."""
    values = list(gs.PLA_RUNS.values())
    cols = ["game_pk", "at_bat_index", "event_index", "game_date", "row_type", "events",
            "earned_runs", "outs_made", "balls", "strikes", *values,
            *(f"p_{o}" for o in gs.COUNT_PLAYS)]  # fmt: skip
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files])
    df = df.sort_values(["game_pk", "at_bat_index", "event_index"]).reset_index(drop=True)
    year = df["game_date"].str[:4]
    pitch, count = df["row_type"].eq("pitch"), gs.count_index(df["balls"], df["strikes"])
    t = df.assign(pitches=pitch).groupby(year)[["earned_runs", "pitches", "outs_made"]].sum()
    league = {"earned_runs_per_pitch": (t["earned_runs"] / t["pitches"]).round(6).to_dict(),
              "era": (27 * t["earned_runs"] / t["outs_made"]).round(4).to_dict(),
              **df.groupby(year)[values].mean().round(6).to_dict()}  # fmt: skip
    pa = ["game_pk", "at_bat_index"]
    ended = df.groupby(pa)["events"].transform("last")
    last = ~df.duplicated(pa, keep="last")
    for end, names in gs.PA_ENDS.items():
        hit = ended.isin(names)
        by_count = hit[pitch].groupby([year[pitch], count[pitch]]).mean().unstack()
        added = gs.end_chance(df, end, by_count.loc[year].to_numpy(), hbp)
        league |= {
            f"{end}_per_pitch": ((hit & last).groupby(year).sum() / t["pitches"]).round(6).to_dict(),
            f"{end}_by_count": {y: v.round(5).tolist() for y, v in by_count.iterrows()},
            f"{end}_added": pd.Series(added).groupby(year).mean().round(6).to_dict(),
        }
    return league


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", nargs="+", help="statsapi_pitches.py seasons (.parquet)")
    ap.add_argument("--constants", type=Path, default=sp._default_dir("constants"))
    ap.add_argument("--models", type=Path, default=sp._default_dir("models"))
    ap.add_argument("--steps", nargs="+", default=["re", "out_type", "weights"],
                    choices=["re", "out_type", "weights", "pla"], help="refit only these, in order")
    a = ap.parse_args()
    path, env = a.constants / gs.STATE_FILE, abs_2026.load(a.constants / abs_2026.FILE)
    if "pla" in a.steps:
        league = pla_league(a.data, gs.RunExpectancy.load(path).hbp)
        print(pd.DataFrame({k: v for k, v in league.items() if "by_count" not in k}).to_string())
        (a.constants / gs.PLA_FILE).write_text(json.dumps(league, indent=1))
        return
    if "re" in a.steps:
        df = pd.concat([pd.read_parquet(f, columns=LEDGER) for f in a.data], ignore_index=True)
        df = df.sort_values(gs.ORDER, kind="stable").reset_index(drop=True)
        re = run_expectancy(df)
        print(check(re, df).round(3).to_string(index=False))
        path.write_text(json.dumps({
            "seasons": sorted(int(y) for y in df["game_date"].str[:4].unique()), "rows": len(df),
            "axes": "V[bases][outs][count]; bases bit mask 1B=1 2B=2 3B=4; "
                    "count = balls*3 + strikes",
            "V": re.V[:, :3].round(5).tolist(), "contact_plays": list(gs.CONTACT),
            "contact": re.contact.round(5).tolist(), "dp_ground": re.dp_ground.round(4).tolist(),
            "hbp_share": re.hbp.round(5).tolist()}))  # fmt: skip
    if "out_type" in a.steps:
        models = fit_out_type(field_outs(a.data, env))
        (a.models / gs.OUT_TYPE_FILE).write_text(json.dumps(models))
    if "weights" in a.steps:
        w = play_weights(a.data, a, env)
        names = [f"{'1' if b & 1 else '-'}{'2' if b & 2 else '-'}{'3' if b & 4 else '-'} {o}"
                 for b in range(8) for o in range(3)]  # fmt: skip
        print(pd.DataFrame(w.reshape(24, -1), names, gs.PLAYS).round(3).to_string())
        d = json.loads(path.read_text())
        d.update(plays=list(gs.PLAYS), play_weights=w.round(4).tolist())
        path.write_text(json.dumps(d))


if __name__ == "__main__":
    main()
