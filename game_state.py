"""In-game run values: every pitch priced in the count, bases and outs it was thrown in.

    python game_state.py pitches.parquet --out game.csv [--innings innings.csv]
                         [--games games.csv] [--pitcher ...]

``pitches`` comes from statsapi_pitches.py: a ledger with one row per pitch, and one per event
between pitches (steals, wild pitches, pickoffs, intentional walks), each with the state before
and after it. V(bases, outs, count) is the league's expected runs from a state to the end of the
half-inning (fit_game_state.py). Each row gets, in runs from the pitcher's side (+ = good):

    actual_rv    V(before) - V(after) - runs scored: what the row did to the inning
    state_rv     what the pitch deserved here: the nine Pitching outcome probabilities, each
                 priced from this state (outs split into ground / air / popup, so a grounder is
                 worth its double-play chance with a man on first), after a league-wide shift
                 for how hitters and defenses play each base-out state
    result_rv    the outcome it got (at the league's usual runner advancement), less state_rv
    play_rv      the rest: extra bases taken or denied, double plays turned or missed, errors'
                 extra bases, steals, wild pitches, and every row the models do not score

    actual_rv = state_rv + result_rv + play_rv

and because V telescopes, over any stretch of a half-inning

    sum(actual_rv) = V(at the start) - V(at the end) - runs allowed

state_rv splits further: state_stuff_rv (league location mix) + state_location_rv. ``context_rv``
is state_rv - pitching_rv: what this base-out state added to the same pitch's count-only value.
PLA_RUNS restates the values as earned runs (see pitch_runs()): the league's earned runs per pitch,
less how far pitching_rv (``pla_runs``) or state_rv (``narrative_pla_runs``) is above the league's.
PLA is their sum x 9 / IP; from state_rv it is Narrative PLA. ``x_dp`` is the pitch's double-play
chance (0 without a man on first and under two outs).

``plv_k`` and ``plv_bb`` do the same in strikeouts and walks (see pitch_ends()): the league's per
pitch, plus how far the pitch's ``p_*``, its Pitching chances of the four outcomes that move the
count, raise the chance that the plate appearance ends in one. Over PA, their sums are PLV K% and BB%.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import abs_2026
import score_pitches as sp

STATE_FILE = "run_expectancy_state.json"  # constants/
OUT_TYPE_FILE = "out_type_lgb_2326.json"  # models/
PLA_FILE = "pla_league.json"  # constants/
PLA_RUNS = {"pla_runs": "pitching_rv", "narrative_pla_runs": "state_rv"}
OUT_TYPES = ("ground_out", "air_out", "popup_out")
CONTACT = (*OUT_TYPES, "single", "double", "triple", "home_run")
PLAYS = ("ball", "called_strike", "swinging_strike", "foul", *CONTACT)  # OUTCOMES, outs split
TRAJECTORY = {"ground_ball": "ground_out", "popup": "popup_out", "fly_ball": "air_out",
              "line_drive": "air_out"}  # fmt: skip
COUNT_PLAYS = ("ball", "called_strike", "swinging_strike", "foul")
PA_ENDS = {"k": frozenset(["strikeout", "strikeout_double_play"]),
           "bb": frozenset(["walk", "intent_walk"])}  # fmt: skip
PLV_ENDS = [f"plv_{e}" for e in PA_ENDS]
OUT_TYPE_COLS = sp.LAYER_COLS  # location, count, hands and stuff
OUT_TYPE_STUFF = [c for c in OUT_TYPE_COLS if c not in ("x_b", "z_n")]
DP_EVENTS = frozenset(["grounded_into_double_play", "double_play", "triple_play"])
JAM = 0.9  # expected runs at the start of a plate appearance that make it a jam
QUALITY = 0.1  # narrative_pla_runs under / over the league's for his outs: pitched well / poorly
CHAIN = ["game_pk", "inning", "top"]
ORDER = [*CHAIN, "at_bat_index", "event_index"]


def count_index(balls, strikes) -> np.ndarray:
    """0-11, balls x 3 + strikes. Counts past 3-2, on a few rows, are read as full."""
    return np.minimum(balls, 3) * 3 + np.minimum(strikes, 2)


def walk(bases: int) -> tuple[int, int]:
    """Bases and runs after a walk: only forced runners move."""
    if not bases & 1:
        return bases | 1, 0
    if not bases & 2:
        return bases | 2, 0
    return 7, int(bases == 7)


class RunExpectancy:
    """V[bases, outs, count] with a zero layer at outs = 3, and the plays priced from it."""

    def __init__(self, V, contact, hbp, dp_ground, weights=None):
        self.V = np.zeros((8, 4, sp.N_COUNT))
        self.V[:, :3] = V
        self.contact = np.asarray(contact, float)  # [bases, outs, CONTACT]: runs + V after
        self.hbp = np.asarray(hbp, float)  # share of balls that hit the batter, by count
        self.dp_ground = np.asarray(dp_ground, float)  # [bases, outs]: P(double play | ground out)
        # [bases, outs, PLAYS]: how much more often each play happens in a base-out state than
        # the models, which do not see the runners, expect (see fit_game_state.play_weights)
        self.weights = np.ones((8, 3, len(PLAYS))) if weights is None else np.asarray(weights, float)
        self.after = self._after()

    @classmethod
    def load(cls, path: Path) -> "RunExpectancy":
        d = json.loads(Path(path).read_text())
        return cls(d["V"], d["contact"], d["hbp_share"], d["dp_ground"], d.get("play_weights"))

    def _after(self) -> np.ndarray:
        """[bases, outs, count, PLAYS]: runs + V after each play."""
        A = np.zeros((8, 3, sp.N_COUNT, len(PLAYS)))
        A[..., 4:] = self.contact[:, :, None, :]
        for b in range(8):
            wb, wr = walk(b)
            for o in range(3):
                on_base, k = wr + self.V[wb, o, 0], self.V[b, o + 1, 0]
                for c in range(sp.N_COUNT):
                    balls, strikes = divmod(c, 3)
                    ball = self.V[b, o, c + 3] if balls < 3 else on_base
                    A[b, o, c, 0] = self.hbp[c] * on_base + (1 - self.hbp[c]) * ball
                    A[b, o, c, 1:3] = self.V[b, o, c + 1] if strikes < 2 else k
                    A[b, o, c, 3] = self.V[b, o, min(c + 1, balls * 3 + 2)]
        return A

    def value(self, bases, outs, balls, strikes) -> np.ndarray:
        """V of each row's state (0 once the third out is made)."""
        return self.V[bases, np.minimum(outs, 3), count_index(balls, strikes)]


    def reweight(self, plays: np.ndarray, bases: np.ndarray, outs: np.ndarray) -> np.ndarray:
        """PLAYS probabilities moved to the league's behavior in each pitch's base-out state."""
        P = plays * self.weights[bases, outs]
        return P / P.sum(1, keepdims=True)


# ---- type of out ----------------------------------------------------------------------------
def out_type_matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    lefty = (df["p_throws"] == "L").to_numpy(np.float32)
    return np.column_stack([lefty if c == "lefty" else df[c].to_numpy(np.float32) for c in cols])


def load_out_type(path: Path) -> dict:
    blob = json.loads(Path(path).read_text())
    return {k: lgb.Booster(model_str=blob[k]) for k in ("pitching", "stuff")}


def split_outs(P: np.ndarray, share: np.ndarray) -> np.ndarray:
    """The nine OUTCOMES -> PLAYS: field_out divided into ground, air and popup outs."""
    return np.column_stack([P[:, :4], P[:, [4]] * share, P[:, 5:]])


def play_probs(scored: pd.DataFrame, out_type: dict, kind: str = "pitching") -> np.ndarray:
    """PLAYS probabilities of each pitch at its location (pitching) or over the league's (stuff)."""
    src, cols = {"pitching": ("pitching", OUT_TYPE_COLS),
                 "stuff": ("stuff_asused", OUT_TYPE_STUFF)}[kind]  # fmt: skip
    P = scored[[f"p_{o}_{src}" for o in sp.OUTCOMES]].to_numpy()
    return split_outs(P, out_type[kind].predict(out_type_matrix(scored, cols)))


def observed_play(df: pd.DataFrame) -> np.ndarray:
    """Index into PLAYS of what happened (-1: none, or an out with no trajectory)."""
    obs = df["observed"].astype("object")
    out = obs == "field_out"
    obs = obs.where(~out, df["trajectory"].map(TRAJECTORY))
    return pd.Categorical(obs, categories=list(PLAYS)).codes.astype(int)


def ground_dp(df: pd.DataFrame) -> pd.Series:
    """Double plays on ground balls (bunts excluded: their trajectories are bunt_*)."""
    return df["last_of_pa"] & df["events"].isin(DP_EVENTS) & (df["trajectory"] == "ground_ball")


# ---- values ---------------------------------------------------------------------------------
def ledger(rows: pd.DataFrame, re: RunExpectancy) -> pd.DataFrame:
    """Every row in game order with V before and after it, and actual_rv."""
    df = rows.sort_values(ORDER, kind="stable").reset_index(drop=True)
    df["re_before"] = re.value(*(df[c].to_numpy(int) for c in ("bases", "outs", "balls", "strikes")))
    df["re_after"] = re.value(
        *(df[f"{c}_post"].to_numpy(int) for c in ("bases", "outs", "balls", "strikes")))
    df["outs_made"] = df["outs_post"] - df["outs"]
    df["actual_rv"] = df["re_before"] - df["re_after"] - df["runs"]
    return df


def price(df: pd.DataFrame, scored: pd.DataFrame, re: RunExpectancy, out_type: dict) -> pd.DataFrame:
    """Add the pitch values. ``df`` is ledger()'s frame, ``scored`` score_pitches.score() of it."""
    at = scored["input_row"].to_numpy()
    state = df.loc[at, ["bases", "outs"]].to_numpy(int)
    cell = (state[:, 0], state[:, 1], sp._count(scored))
    after, before = re.after[cell], re.V[cell]
    new = pd.DataFrame(index=at)
    for kind, src in (("state_rv", "pitching"), ("state_stuff_rv", "stuff")):
        plays = re.reweight(play_probs(scored, out_type, src), *state.T)
        new[kind] = before - (plays * after).sum(1)
        if kind == "state_rv":
            new["x_dp"] = plays[:, PLAYS.index("ground_out")] * re.dp_ground[cell[:2]]
            new["x_ground_out"] = plays[:, PLAYS.index("ground_out")]
    new["state_location_rv"] = new["state_rv"] - new["state_stuff_rv"]
    for c in ("pt", "group", "observed", "stuff_rv", "pitching_rv", "location_rv", "observed_rv"):
        new[c] = scored[c].to_numpy()
    new["context_rv"] = new["state_rv"] - new["pitching_rv"]
    for o in COUNT_PLAYS:
        new[f"p_{o}"] = scored[f"p_{o}_pitching"].to_numpy()
    out = df.join(new)
    k = observed_play(out.loc[at])
    got = np.where(k >= 0, before - after[np.arange(len(at)), np.maximum(k, 0)], np.nan)
    # an out with no trajectory: price it at what the play itself did
    got = np.where(np.isnan(got), out.loc[at, "actual_rv"], got)
    out["result_rv"] = pd.Series(got - new["state_rv"].to_numpy(), index=at)
    out["play_rv"] = out["actual_rv"] - out["state_rv"].fillna(0) - out["result_rv"].fillna(0)
    out["dp"] = ground_dp(out)
    return out


def load_pla(path: Path) -> dict[str, dict]:
    return {k: {int(y): v for y, v in d.items()} for k, d in json.loads(Path(path).read_text()).items()}


def by_season(table: pd.DataFrame, rates: dict[int, float]) -> pd.Series:
    """Each row's league rate. A season without one takes the nearest."""
    years = pd.to_datetime(table["game_date"]).dt.year
    return years.map({y: rates[min(rates, key=lambda b: abs(b - y))] for y in years.unique()})


def pitch_runs(df: pd.DataFrame, league: dict) -> pd.DataFrame:
    """Add each pitch's value in earned runs: the league's per pitch, less the pitch's run value
    over the league's mean (about 0.001), so that a season's pitches sum to its earned runs.

    An average pitch is worth about 0.028, and a very good one is below 0. A pitch the models do
    not score counts as average, and a row that is not a pitch as nothing."""
    rate = by_season(df, league["earned_runs_per_pitch"])
    pitch = df["row_type"].eq("pitch")
    return df.assign(**{new: (rate - (df[col] - by_season(df, league[col])).fillna(0)).where(pitch, 0.0)
                        for new, col in PLA_RUNS.items()})  # fmt: skip


def pla(table: pd.DataFrame) -> pd.DataFrame:
    """Add IP, ERA and PLA (9 x PLA_RUNS / IP) to a table with summed earned_runs, outs_made and
    PLA_RUNS. No outs: neither. The ERA counts the runs that scored while he pitched, not the ones
    charged to him, so it can differ from the official one when runners are inherited."""
    ip = table["outs_made"] / 3
    per9 = 9 / ip.where(ip > 0)
    return table.assign(ip=ip, era=table["earned_runs"] * per9, pla=table["pla_runs"] * per9,
                        narrative_pla=table["narrative_pla_runs"] * per9)  # fmt: skip


def end_chance(df: pd.DataFrame, end: str, by_count: np.ndarray, hbp: np.ndarray) -> np.ndarray:
    """How much each scored pitch moves the chance that its plate appearance ends in ``end``, from
    its chances of a ball, called strike, whiff and foul (a ball in play or a hit batter: to 0).
    ``by_count`` [rows, counts] is the league's chance of that end from each count."""
    ball, called, whiff, foul = (df[f"p_{o}"].to_numpy(float) for o in COUNT_PLAYS)
    count, at = count_index(*(df[c].to_numpy(int) for c in ("balls", "strikes"))), np.arange(len(df))
    balls, strikes = np.divmod(count, 3)
    now = by_count[at, count]
    longer = by_count[at, np.minimum(count + 3, sp.N_COUNT - 1)]
    deeper = by_count[at, np.minimum(count + 1, sp.N_COUNT - 1)]
    after_ball = np.where(balls < 3, longer, float(end == "bb"))
    after_strike = np.where(strikes < 2, deeper, float(end == "k"))
    after_foul = np.where(strikes < 2, deeper, now)
    return (ball * (1 - hbp[count]) * after_ball + (called + whiff) * after_strike
            + foul * after_foul - now)  # fmt: skip


def pitch_ends(df: pd.DataFrame, league: dict, hbp: np.ndarray) -> pd.DataFrame:
    """Add each pitch's value in strikeouts (``plv_k``) and walks (``plv_bb``), built like
    pitch_runs(): the league's per pitch, plus the pitch's end_chance() over the league's mean, so
    that a season's pitches sum to its strikeouts and walks (intentional ones included).

    An average pitch is worth about 0.057 K and 0.022 BB. A first-pitch ball costs strikeouts, so a
    pitch can be below 0. Unscored pitches and other rows count as in pitch_runs()."""
    pitch, new = df["row_type"].eq("pitch"), {}
    for end in PA_ENDS:
        by_count = np.stack(by_season(df, league[f"{end}_by_count"]).tolist())
        added = pd.Series(end_chance(df, end, by_count, hbp), df.index)
        over = (added - by_season(df, league[f"{end}_added"])).fillna(0)
        new[f"plv_{end}"] = (by_season(df, league[f"{end}_per_pitch"]) + over).where(pitch, 0.0)
    return df.assign(**new)


def pa_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Add 0/1 columns for the end of a plate appearance (``pa``), a strikeout and a walk."""
    end = df["last_of_pa"].fillna(False).astype(bool)
    return df.assign(pa=end.astype(int), **{e: (end & df["events"].isin(names)).astype(int)
                                            for e, names in PA_ENDS.items()})  # fmt: skip


def pa_rates(table: pd.DataFrame) -> pd.DataFrame:
    """Add K% and BB%, actual and PLV, as fractions, to a table with summed pa, k, bb and
    PLV_ENDS. No plate appearance finished: neither."""
    pa = table["pa"].where(table["pa"] > 0)
    return table.assign(**{f"{c}_pct": table[c] / pa for c in (*PA_ENDS, *PLV_ENDS)})


def games(df: pd.DataFrame) -> pd.DataFrame:
    """One row per pitcher and game: runs, the summed values, PLA, and K% and BB%."""
    g = pa_counts(df).groupby(["game_pk", "game_date", "pitcher"], sort=False)
    out = g.agg(
        pitcher_name=("pitcher_name", "first"),
        pitches=("row_type", lambda s: int((s == "pitch").sum())),
        outs_made=("outs_made", "sum"), runs=("runs", "sum"),
        earned_runs=("earned_runs", "sum"),
        **{c: (c, "sum") for c in ("pitching_rv", "state_rv", "state_stuff_rv",
                                   "state_location_rv", "result_rv", "play_rv", "actual_rv",
                                   "x_dp", "dp", *PLA_RUNS, "pa", *PA_ENDS, *PLV_ENDS)},
    ).reset_index()  # fmt: skip
    return pa_rates(pla(out))


def innings(df: pd.DataFrame, league: dict) -> pd.DataFrame:
    """One row per pitcher and half-inning: what he came into, what he allowed, and why.

    re_start - runs - re_left = state_rv + result_rv + play_rv. A jam starts at the first plate
    appearance (or pitching change) with JAM or more expected runs; jam_* cover the rest of his
    inning from there, so jam_saved = the runs the jam was worth, less those that scored."""
    d = pa_counts(df).assign(
        pa_start=(df["balls"] == 0) & (df["strikes"] == 0),
        new=df.groupby(CHAIN)["pitcher"].shift().ne(df["pitcher"]),
    )
    key = [*CHAIN, "pitcher"]
    hot = (d["pa_start"] | d["new"]) & (d["re_before"] >= JAM)
    d["in_jam"] = hot.groupby([d[k] for k in key]).cummax()
    g = d.groupby(key, sort=False)
    out = g.agg(
        game_date=("game_date", "first"), pitcher_name=("pitcher_name", "first"),
        pitches=("row_type", lambda s: int((s == "pitch").sum())),
        bases_start=("bases", "first"), outs_start=("outs", "first"),
        re_start=("re_before", "first"), re_peak=("re_before", "max"),
        re_left=("re_after", "last"), outs_end=("outs_post", "last"), runs=("runs", "sum"),
        earned_runs=("earned_runs", "sum"),
        outs_made=("outs_made", "sum"), state_rv=("state_rv", "sum"), stuff=("state_stuff_rv", "sum"),
        location=("state_location_rv", "sum"), result_rv=("result_rv", "sum"),
        play_rv=("play_rv", "sum"), actual_rv=("actual_rv", "sum"),
        pitching_rv=("pitching_rv", "sum"), x_dp=("x_dp", "sum"), dp=("dp", "sum"),
        **{c: (c, "sum") for c in (*PLA_RUNS, "pa", *PA_ENDS, *PLV_ENDS)},
    )  # fmt: skip
    jam = d[d["in_jam"]].groupby(key, sort=False).agg(
        jam_re=("re_before", "first"), jam_runs=("runs", "sum"), jam_saved=("actual_rv", "sum"),
        jam_state_rv=("state_rv", "sum"))  # fmt: skip
    out = pa_rates(pla(out.join(jam).reset_index()))
    expected = by_season(out, league["era"]) * out["ip"] / 9
    out["story"] = [story(r, d) for r, d in
                    zip(out.itertuples(), expected - out["narrative_pla_runs"])]  # fmt: skip
    return out


def story(r, saved: float) -> str:
    """A short label: what happened, how he pitched (``saved``: runs under the league's for the outs
    he got), and whether the two disagree. (A scoreless
    inning always beats its half run of expectation, so only a mismatch is called out.)"""
    well, poorly = saved >= QUALITY, saved <= -QUALITY
    if r.runs:
        what = f"{r.runs} Run{'s' if r.runs > 1 else ''} In"
    elif r.outs_end < 3:
        what = "Left Mid-Inning"
    elif r.jam_re == r.jam_re:  # not NaN
        what = "Escaped a Jam"
    else:
        what = "Scoreless"
    how = "Pitched Well" if well else "Pitched Poorly" if poorly else "Pitched About Average"
    if well and r.actual_rv <= -0.5:
        how += ", Deserved Better"
    if poorly and not r.runs and r.outs_end >= 3:
        how += ", Got Away With It"
    return f"{what}: {how}"


def run(rows: pd.DataFrame, models, mix, by_count, env, re, out_type) -> pd.DataFrame:
    """Ledger, pitch models and state values for statsapi_pitches rows."""
    df = ledger(rows, re)
    scored, _ = sp.score(df, models, mix, by_count, "pre", env)
    return price(df, scored, re, out_type)


OUT_COLS = ["game_pk", "game_date", "inning", "top", "at_bat_index", "event_index", "pitch_number",
            "row_type", "pitcher", "pitcher_name", "batter", "batter_name", "stand", "outs",
            "bases", "balls", "strikes", "pt", "group", "plate_x", "plate_z", "observed", "events",
            "trajectory", "runs", "earned_runs", "outs_made", "re_before", "re_after", "stuff_rv",
            "pitching_rv", "location_rv", "observed_rv", "state_rv", "state_stuff_rv",
            "state_location_rv", "context_rv", "result_rv", "play_rv", "actual_rv", *PLA_RUNS,
            "x_dp", "dp", *PLV_ENDS, *(f"p_{o}" for o in COUNT_PLAYS)]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", help="statsapi_pitches.py output (.parquet or .csv)")
    ap.add_argument("--out", required=True, help="per-row values (.parquet or .csv)")
    ap.add_argument("--innings", help="also write one row per pitcher and half-inning")
    ap.add_argument("--games", help="also write one row per pitcher and game")
    ap.add_argument("--pitcher", nargs="+", help="only these pitchers (names or MLBAM ids)")
    ap.add_argument("--models", type=Path, default=sp._default_dir("models"))
    ap.add_argument("--constants", type=Path, default=sp._default_dir("constants"))
    a = ap.parse_args()
    rows = pd.read_parquet(a.data) if a.data.endswith(".parquet") else pd.read_csv(a.data)
    if a.pitcher:
        rows = rows[rows["pitcher_name"].isin(a.pitcher)
                    | rows["pitcher"].astype(str).isin(a.pitcher)]  # fmt: skip
    if rows.empty:
        raise SystemExit("no rows to score")
    mix, _, by_count = sp.load_constants(a.constants)
    re = RunExpectancy.load(a.constants / STATE_FILE)
    df = run(rows, sp.load_models(a.models), mix, by_count,
             abs_2026.load(a.constants / abs_2026.FILE), re,
             load_out_type(a.models / OUT_TYPE_FILE))  # fmt: skip

    def write(frame: pd.DataFrame, path: str) -> None:
        if path.endswith(".parquet"):
            frame.to_parquet(path, index=False)
        else:
            frame.to_csv(path, index=False, encoding="utf-8-sig")

    league = load_pla(a.constants / PLA_FILE)
    df = pitch_ends(pitch_runs(df, league), league, re.hbp)
    write(df[OUT_COLS], a.out)
    print(f"{len(df):,} rows, {df['state_rv'].notna().sum():,} pitches scored -> {a.out}")
    for path, table, unit in ((a.innings, lambda: innings(df, league), "innings"),
                              (a.games, lambda: games(df), "games")):  # fmt: skip
        if path:
            table = table()
            write(table, path)
            print(f"{len(table):,} pitcher {unit} -> {path}")


if __name__ == "__main__":
    main()
