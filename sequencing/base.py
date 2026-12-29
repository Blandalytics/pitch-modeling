"""Take out of ``miss`` what the pitch on its own and the hitter explain, so what is left can only come from what was
thrown before it (or from the pitcher: deception is not controlled for yet).

    python base.py PREP_DIR DATA_DIR

base is out of fold by game: five models on 2023-25, each leaving out a fifth of the games. 2026 gets their average and
never trains anything. y = miss - base.
"""
import sys, time
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd

FOLDS = 5
TRAITS = {"aggression": 300, "contact": 200, "power": 100, "miss": 600}  # shrinkage, in pitches / swings / balls in play
X = ["velo", "ax_m", "az", "rel_x_m", "rel_z", "release_extension", "release_spin_rate", "spin_eff", "axis_diff", "velo_diff",
     "ax_diff", "az_diff", "is_primary", "x_b", "z_n", "vaa", "haa", "balls", "strikes", "lefty", "platoon", "grp", "arm_angle",
     *[f"p_{o}" for o in ("ball", "called_strike", "swinging_strike", "foul", "field_out", "single", "double", "triple", "home_run")],
     "plv", "x_swing", "v_swing", "v_take", "v_inplay", *[f"h_{t}" for t in TRAITS]]
P = dict(objective="l2", learning_rate=0.05, num_leaves=31, min_data_in_leaf=3000, feature_fraction=0.5, bagging_fraction=0.7,
         bagging_freq=1, lambda_l2=50, num_threads=4, max_bin=127, verbose=-1, seed=7)


def features(d):
    d = d.copy()
    vy = -np.sqrt(d.vy0**2 - 2 * d.ay * (50 - 17 / 12))
    t = (vy - d.vy0) / d.ay
    d["vaa"] = np.degrees(np.arctan2(d.vz0 + d.az * t, -vy))
    d["haa"] = np.degrees(np.arctan2(d.vx0 + d.ax * t, -vy)) * np.where(d.p_throws == "R", -1, 1)
    d["lefty"], d["platoon"] = (d.p_throws == "L").astype("float32"), (d.p_throws == d.stand).astype("float32")
    d["grp"] = d.group.map({"Fastball": 0, "Breaking": 1, "Offspeed": 2}).astype("float32")
    for c, k in TRAITS.items():  # the hitter in his other games that season
        g = d.assign(v=d[c].fillna(0), n=d[c].notna()).groupby(["batter", "game_pk"])[["v", "n"]].sum()
        rest = g.groupby(level=0).transform("sum") - g
        d[f"h_{c}"] = (d[["batter", "game_pk"]].merge((rest.v / (rest.n + k)).rename("h"), left_on=["batter", "game_pk"],
                                                      right_index=True, how="left")["h"]).to_numpy("float32")
    return d[X].astype("float32")


def main():
    prep, data = map(Path, sys.argv[1:3])
    t0, seasons = time.time(), {}
    for s in (2023, 2024, 2025, 2026):
        d = pd.read_parquet(prep / f"{s}.parquet")
        seasons[s] = (d, features(d))
        assert len(seasons[s][0]) == len(seasons[s][1])
    pool = [s for s in seasons if s != 2026]
    F = pd.concat([seasons[s][1][seasons[s][0].scored] for s in pool], ignore_index=True)
    m = np.concatenate([seasons[s][0].miss[seasons[s][0].scored] for s in pool])
    game = np.concatenate([seasons[s][0].game_pk[seasons[s][0].scored] for s in pool])
    print(f"{len(F):,} training pitches, {time.time()-t0:.0f}s", flush=True)
    data_all = lgb.Dataset(F, m, params=P, free_raw_data=False).construct()
    models = [lgb.train(P, data_all.subset(np.flatnonzero(game % FOLDS != f)), 120) for f in range(FOLDS)]
    for s, (d, f) in seasons.items():
        preds = np.column_stack([b.predict(f) for b in models])
        base = preds.mean(1) if s == 2026 else preds[np.arange(len(d)), d.game_pk.to_numpy() % FOLDS]
        d["base"] = np.where(d.scored, base, np.nan).astype("float32")
        d["y"] = (d.miss - d.base).astype("float32")
        d.to_parquet(data / f"{s}.parquet", index=False)
        k = d[d.scored]
        where = "2026" if s == 2026 else (
            f"{s}: base explains {1e4*(1-((k.miss-k.base)**2).sum()/((k.miss-k.miss.mean())**2).sum()):.1f} bp of miss out of fold, sd(y) {k.y.std():.4f}")
        print(where, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
