"""How far to trust swing_changes.py: measured on the games it writes.

    python swing_changes.py savant/2023 ... savant/2026 --games games.parquet
    python swing_changes_check.py games.parquet [--report report.json]

* unseen games: the split is found and labeled on every other game, then measured on the ones between
* next season: how much of a season's change is still there the year after
* live: how many swings after a full step it takes to notice, checking after every game, when an
  unchanged hitter sets off a false alarm in 1 season in 20. The games are real ones in random order,
  so nothing else is changing, with the step added after 300 swings.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import swing_changes as sc

CHANGE_AT, LIVE_BEFORE, LIVE_SINCE, FALSE_ALARMS = 300, 100, 20, 0.05
LIVE_HITTERS, LIVE_REPEATS = 400, 3


def halves(task: tuple) -> list:
    A, n, dates, whiten, seed = task
    odd, rows = np.arange(len(n)) % 2 == 1, []
    for a, b in ((~odd, odd), (odd, ~odd)):
        if n[a].sum() < 2 * sc.MIN_SIDE:
            continue
        k, t, p = sc.best_split(A[a] @ whiten, n[a], seed, 200)
        early, late = dates[b] <= dates[a][k], np.arange(a.sum()) > k
        if t < 0 or min(n[b][early].sum(), n[b][~early].sum()) < 40:
            continue
        mean = lambda half, r: A[half][r].sum(axis=0) / n[half][r].sum()
        rows.append(
            np.r_[
                p, n[a][~late].sum(), n[a][late].sum(), mean(a, late) - mean(a, ~late), mean(b, ~early) - mean(b, early)
            ]
        )
    return rows


def alarm(Z: np.ndarray, n: np.ndarray) -> np.ndarray:
    """After every game: the strongest split between the games so far and the latest ones."""
    s, m = np.cumsum(Z, 0), np.cumsum(n)
    since = m[:, None] - m[None]
    ok = (m[None] >= LIVE_BEFORE) & (since >= LIVE_SINCE)
    gap = (s[:, None] - s[None]) / np.maximum(since, 1)[..., None] - (s / m[:, None])[None]
    return ((gap**2).sum(-1) * np.where(ok, m[None] * since / m[:, None], 0)).max(axis=1)


def live(task: tuple) -> list:
    A, n, whiten, step, seed = task
    rng, out = np.random.default_rng(seed), []
    for _ in range(LIVE_REPEATS):
        order = rng.permutation(len(n))
        Z, m = A[order] @ whiten, n[order]
        swings = np.cumsum(m)
        k = int(np.searchsorted(swings, CHANGE_AT))
        after = (m * (np.arange(len(m)) > k))[:, None]
        shifted = [alarm(Z + after * (np.eye(len(step))[i] * step) @ whiten, m) for i in range(len(step))]
        out.append((alarm(Z, m).max(), swings - swings[k], shifted))
    return out


def share(found: np.ndarray, there: np.ndarray) -> float:
    return float((found * there).sum() / (found**2).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("games", type=Path)
    ap.add_argument("--report", type=Path, help="also write the measurements (.json)")
    a = ap.parse_args()
    G = pd.read_parquet(a.games)
    yard, H = sc.Yardstick(G), sc.seasons_of(G)
    each = [
        (g[sc.STATS].to_numpy(), g["n"].to_numpy(), g["game_date"].to_numpy())
        for _, g in G.merge(H[sc.WHO], on=sc.WHO).groupby(sc.WHO)
    ]
    regular = [e for e in each if e[1].sum() >= 700]
    picked = np.random.default_rng(1).choice(len(regular), min(LIVE_HITTERS, len(regular)), replace=False)
    with Pool() as pool:
        Z = np.array(
            [z for r in pool.map(halves, [(*e, yard.whiten, i) for i, e in enumerate(each)], chunksize=20) for z in r]
        )
        runs = [
            z
            for r in pool.map(live, [(*regular[i][:2], yard.whiten, yard.step, int(i)) for i in picked], chunksize=10)
            for z in r
        ]
    R = sc.find(G, yard)
    per = np.sqrt(np.diag(yard.cov))
    out = {"step": dict(zip(sc.STATS, yard.step)), "noise": dict(zip(sc.STATS, per)), "slopes": G.attrs["slopes"], "league": G.attrs["league"],
           "swings each side": dict(zip(sc.STATS, 8 * (per / yard.step) ** 2))}  # fmt: skip
    plus, wait = sc.bat.Model.load().meta["plus"], {}
    for i, (col, title) in enumerate(sc.GRADES.items()):
        wait[title] = 8 * yard.grade_var[i] / plus[col.removesuffix("_runs")]["sd"] ** 2
    out["swings each side to see 15 points"] = wait
    out["shares"] = {
        k: d["change"].value_counts(normalize=True).to_dict() | {"hitters": len(d)} for k, d in R.groupby("kind")
    }

    found, there = Z[:, 3:8] / yard.step, Z[:, 8:] / yard.step
    m = (Z[:, 0] < sc.P_SPLIT) & yard.moved(Z[:, 3:8], Z[:, 1], Z[:, 2]).any(axis=1)
    main_one = (np.sign(found) * there)[np.arange(len(Z)), np.abs(found).argmax(1)]
    out["unseen games"] = {"flags": int(m.sum()), "same direction": float(((found[m] * there[m]).sum(1) > 0).mean()),
                           "share of its size": share(found[m], there[m]), "main stat still over half a step": float((main_one[m] > 0.5).mean())}  # fmt: skip

    for title in ("Swing+", "Path+"):
        helped = lambda d: (d[f"{title} after"] - d[f"{title} before"]) / d[f"{title} margin"]  # noqa: B023, E731
        out[f"{title} clearly"] = {k: {"up": float((helped(d) > 1).mean()), "down": float((helped(d) < -1).mean())}
                                   for k, d in R[R["change"] != "none"].groupby("kind")}  # fmt: skip
    w = R[(R["kind"] == "within") & (R["change"] != "none")]
    after = G.groupby(sc.WHO)[["n", *sc.STATS]].sum()
    after = after[after["n"] >= 200]
    nxt = w.merge(
        after.div(after["n"], axis=0).drop(columns="n").reset_index().assign(season=lambda d: d["season"] - 1),
        on=sc.WHO,
    )
    was, now = (nxt[[f"{c}_{s}" for c in sc.STATS]].to_numpy() / yard.step for s in ("before", "after"))
    out["next season"] = {
        "hitters": len(nxt),
        "share still there": share(now - was, nxt[sc.STATS].to_numpy() / yard.step - was),
    }

    cut = np.quantile([r[0] for r in runs], 1 - FALSE_ALARMS)
    out["live"] = {}
    for i, c in enumerate(sc.STATS):
        wait = np.array(
            [
                swings[hit[0]] if len(hit := np.flatnonzero((t[i] > cut) & (swings > 0))) else np.inf
                for _, swings, t in runs
            ]
        )
        out["live"][c] = {
            "median swings": float(np.median(wait)),
            "within 100": float((wait <= 100).mean()),
            "within 200": float((wait <= 200).mean()),
        }
    if a.report:
        a.report.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
