"""One season of Savant days -> every pitch in order, with PLV's expectation and the run value beyond it.

    python prep.py RAW/2025 OUT.parquet [max_days]

miss = what the pitcher got beyond PLV (runs, + = good for him). A ball in play is worth its outcome probabilities
given exit velocity, launch angle and spray (xwoba_ev.py), so the defense, the park and luck are out of it.
Pitches PLV does not score (bunts, pitchouts, automatic calls, hit by pitch, errors) stay in, unscored: the hitter saw them.
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.parquet as pq
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(Path(__file__).parent)]
import abs_2026, hitter_response as hr, savant_swings as ss, score_pitches as sp, xwoba_ev

KEYS = ["game_pk", "at_bat_index", "pitch_number"]
MORE = ["fielder_2", "inning", "inning_topbot", "outs_when_up", "on_1b", "on_2b", "on_3b", "bat_score_diff", "arm_angle",
        "n_thruorder_pitcher", "n_priorpa_thisgame_player_at_bat", "player_name"]
NEED = [*ss.SAME, *ss.BAT, *ss.EXTRA, *MORE, "at_bat_number", "description", "des", "away_team", "release_pos_x",
        "release_pos_z", "release_pos_y", "pfx_x", "pfx_z", "hc_x", "hc_y"]


def load(folder, days):
    parts = []
    for f in sorted(folder.glob("*.parquet"))[:days]:
        have = pq.read_schema(f).names
        parts.append(pd.read_parquet(f, columns=[c for c in dict.fromkeys(NEED) if c in have]))
    raw = pd.concat(parts, ignore_index=True)
    return raw.drop_duplicates(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)


def main():
    t0, folder, out = time.time(), Path(sys.argv[1]), Path(sys.argv[2])
    raw = load(folder, int(sys.argv[3]) if len(sys.argv) > 3 else None)
    d = ss.to_statfast(raw)
    assert len(d) == len(raw)
    # One zone per hitter: through 2025 Savant measures it anew on a take but repeats a stock value on a swing, so a pitch's
    # own zone gives its swing away (99% against 1%) once it is set beside the hitter's other pitches.
    for c in ("sz_top", "sz_bot"):
        d[c] = d.groupby("batter")[c].transform("median")
    d["catcher"] = pd.to_numeric(raw["fielder_2"]).fillna(0).astype(int)
    d["pitcher_name"] = raw["player_name"].astype("string")
    d["fld_team"] = np.where(raw["inning_topbot"].eq("Top"), raw["home_team"], raw["away_team"])
    d["runners"] = sum(k * raw[f"on_{b}b"].notna().astype(int) for k, b in ((1, 1), (2, 2), (4, 3)))
    for ours, theirs in {"inning": "inning", "outs": "outs_when_up", "bat_lead": "bat_score_diff", "arm_angle": "arm_angle",
                         "times_through": "n_thruorder_pitcher", "prior_pa": "n_priorpa_thisgame_player_at_bat"}.items():
        d[ours] = pd.to_numeric(raw[theirs], errors="coerce")
    del raw
    models = sp.load_models(REPO / "models"); _, _, by = sp.load_constants(REPO / "constants")
    e = hr.expected(d, models, abs_2026.load(REPO / "constants" / abs_2026.FILE), "pre")
    plv = -(e[[f"p_{o}" for o in sp.OUTCOMES]].to_numpy() * by.to_numpy()[:, sp._count(e)].T).sum(1)
    e["plv"] = plv
    r = hr.respond(e, by, xwoba_ev.Model.load())
    rv = by.to_numpy()[:, sp._count(r)].T
    o = pd.Categorical(r["outcome"], categories=list(sp.OUTCOMES)).codes
    result = rv[np.arange(len(r)), o]  # hitter's side
    r["miss_actual"] = -result - r["plv"]
    r["miss"] = -np.where(r["in_play"], r["v_batted"], result) - r["plv"]  # nan: an untracked ball in play
    chain = -(r["decisions"] + r["contact"] + r["power"].fillna(0))  # hitter_response's steps add up to the same on swings
    ok = r["swing"] & r["miss"].notna()
    assert np.allclose(r.loc[ok, "miss"], chain[ok], atol=1e-5)
    new = ["group", "velo", "ax_m", "rel_x_m", "rel_z", "spin_eff", "axis_diff", "velo_diff", "ax_diff", "az_diff", "is_primary",
           "x_b", "z_n", *[f"p_{x}" for x in sp.OUTCOMES], "plv", "x_swing", "x_inplay", "v_swing", "v_take", "v_inplay",
           "outcome", "swing", "in_play", "aggression", "contact", "power", "xwoba", "miss", "miss_actual"]
    d = d.merge(r[KEYS + new], on=KEYS, how="left", validate="one_to_one")
    d["scored"] = d["miss"].notna()
    d = d.drop(columns=[c for c in ("release_pos_y", "event_desc", *ss.EXTRA) if c in d])
    d = d.sort_values(["game_date", *KEYS]).reset_index(drop=True)
    for c in ("swing", "in_play"):  # 1, 0, or missing where PLV has no say
        d[c] = d[c].astype("Float32").astype("float32")
    for c in d.select_dtypes("float64"):
        d[c] = d[c].astype("float32")
    d.to_parquet(out, index=False)
    s = d[d.scored]
    bip = d[d.in_play == 1]
    print(f"{out.stem}: {d.game_pk.nunique()} games, {len(d):,} pitches, {len(s):,} scored | per 100: plv {100*s.plv.mean():.3f} "
          f"miss {100*s.miss.mean():.3f} (actual results {100*s.miss_actual.mean():.3f}) | sd {s.miss.std():.3f} vs {s.miss_actual.std():.3f} | "
          f"balls in play untracked {bip.miss.isna().mean():.4f} | {time.time()-t0:.0f}s")


main()
