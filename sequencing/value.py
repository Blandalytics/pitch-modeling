"""Fit the sequencing model, and value every pitch of a season with it.

    python value.py fit DATA_DIR STATE.pkl 2023 2024 2025      about 9 minutes for two seasons on 3 cores, 15 for three; 7 GB
    python value.py value DATA_DIR STATE.pkl 2026 OUT.npz      about 20 minutes a season on 3 cores; 6 GB

Value a season with a fit that never saw it. What comes out, per pitch, in runs with + = good for the pitcher:

value    what the pitches before this one change (model.py). This is the metric.
order    its match with the pitches before it and nothing else: V(before, pitch) - V(before, another) - V(others, pitch) + V(others,
         another). "Another" and "others" are the same pitcher's, at the same count and batter side. Whatever depends on the pitch
         alone, or on what came before alone, cancels. Two independent draws, so noise in the draws adds nothing to match_bp.
mix      V(others, another): what his pitches do for each other in any order.
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import model

KEY = ["season", "game_pk", "at_bat_index", "pitch_number"]
# what the model must not see: names, and what already holds the pitch's result against expectation
HIDE = ["miss", "miss_actual", "base", "y", "aggression", "contact", "power", "xwoba", "pitcher_name", "batter_name", "home_team",
        "bat_team", "fld_team"]
# where a pitch is thrown stays with the pitch being valued when the pitches before it are swapped
SITUATION = ["pa", "game_pk", "game_date", "season", "at_bat_index", "batter", "inning", "outs", "runners", "bat_lead",
             "times_through", "prior_pa", "catcher", "sz_top", "sz_bot"]


def load(data, seasons, seed):
    """Pitches in order, with ids relabeled so nothing learned about a named player carries over."""
    d = pd.concat([pd.read_parquet(Path(data) / f"{s}.parquet") for s in seasons], ignore_index=True)
    d = d.sort_values(["game_date", "game_pk", "at_bat_index", "pitch_number"], ignore_index=True)
    rng = np.random.default_rng(seed)
    for c in ("pitcher", "batter", "catcher"):
        u = d[c].unique()
        d[c] = d[c].map(dict(zip(u, rng.permutation(len(u)) + 1)))
    d["pa"] = d.groupby(["game_pk", "at_bat_index"], sort=False).ngroup()
    return d


def donors(cell, pool, rng):
    """For each row of the pool, another one of its cell at random (itself when it is alone)."""
    order = np.lexsort((rng.random(len(pool)), cell))
    c = cell[order]
    start = np.r_[True, c[1:] != c[:-1]]
    first = np.flatnonzero(start)[np.cumsum(start) - 1]
    after = np.minimum(np.arange(len(c)) + 1, len(c) - 1)
    after = np.where((after > np.arange(len(c))) & (c[after] == c), after, first)
    out = np.empty(len(pool), int)
    out[order] = pool[order][after]
    return out


def pieces(X, y, state, seed=5, half=None):
    """value for every pitch; C = V(before, another), P = V(others, pitch), M = V(others, another) for those with one before them."""
    pos, pa = X.groupby("pa").cumcount().to_numpy(), X.pa.to_numpy()
    v = model.value(X.copy(), X, state)
    rng, use = np.random.default_rng(seed), (pos > 0) & np.isfinite(y)
    if half is not None:  # half of the games, for a quicker score
        use &= pd.factorize(X.game_pk)[0] % 2 == half
    pool = np.flatnonzero(use)
    cell = X.iloc[pool].groupby(["pitcher", "stand", "balls", "strikes"], sort=False).ngroup().to_numpy()

    def swapped(context, last):
        k = pos[context]
        own = np.repeat(np.arange(len(context)), k + 1)
        step = np.arange(len(own)) - np.repeat(np.cumsum(k + 1) - (k + 1), k + 1)
        end = step == k[own]
        rows = X.iloc[np.where(end, last[own], context[own] - k[own] + step)].reset_index(drop=True)
        real = X.iloc[pool[own]]
        for c in SITUATION:
            rows[c] = real[c].to_numpy()
        rows["pa"], rows["pitch_number"] = own, step + 1
        return model.value(rows, X, state)[end]

    C, P, M, keep = [], [], [], np.ones(len(pool), bool)
    for _ in range(2):
        another, others = donors(cell, pool, rng), donors(cell, pool, rng)
        keep &= (pa[another] != pa[pool]) & (pa[others] != pa[pool]) & (pa[another] != pa[others])
        C.append(swapped(pool, another)); P.append(swapped(others, pool)); M.append(swapped(others, another))
    return dict(value=v, pool=pool, keep=keep, C=np.array(C), P=np.array(P), M=np.array(M))


def explained(y, a, b, game):
    """bp of the variance of y explained by a value seen through two independent draws, and its standard error by game"""
    y, a, b = y - y.mean(), a - a.mean(), b - b.mean()
    e = 1e4 * pd.Series(y * (a + b) - a * b).groupby(np.asarray(game)).sum() / (y @ y)
    return e.sum(), np.sqrt(len(e) * e.var())


def main():
    t, (what, data, state), rest = time.time(), sys.argv[1:4], sys.argv[4:]
    if what == "fit":
        d = load(data, rest, 1)
        pickle.dump(model.fit(d.drop(columns=[c for c in HIDE if c != "y"])), open(state, "wb"))
        return print(f"fit on {' '.join(rest)}, {time.time()-t:.0f}s")
    season, out, half = rest[0], rest[1], int(rest[2]) if len(rest) > 2 else None
    d = load(data, [season], 2)
    y = d.y.to_numpy(float)
    p = pieces(d.drop(columns=HIDE), y, pickle.load(open(state, "rb")), half=half)
    np.savez(out, key=d[KEY].to_numpy(np.int64), y=y, **p)
    ok, k = np.isfinite(y), p["keep"]
    r, game = p["pool"][k], d.game_pk.to_numpy()
    fit = [p["value"][r] - p["C"][i, k] - p["P"][i, k] + p["M"][i, k] for i in (0, 1)]
    for name, e in (("score_bp", explained(y[ok], p["value"][ok], p["value"][ok], game[ok])), ("match_bp", explained(y[r], *fit, game[r]))):
        print(f"{season} {name} {e[0]:.2f} ± {e[1]:.2f}")
    print(f"{time.time()-t:.0f}s")


if __name__ == "__main__":
    main()
