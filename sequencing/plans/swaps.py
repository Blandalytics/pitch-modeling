"""What the pitches before it add to each of his pitches, from the sequencing model fit on 2023 to 2025.

    python swaps.py <part> <parts> [draw]     about 2 minutes a part with 5 parts on 4 cores; the plans use draws 0 and 1

Up to 600 spots from each pitcher's season (only pitches that followed another), with one of his own pitches of every type put into each.
"""

import pickle
import time

from common import *
import model
import numba as nb
import value


def spots(d, who, types, rng):
    """(spot, his pitch to put there, its type), as row numbers of d."""
    spot, pitch, kind = [], [], []
    for p, g in d[d.pitcher.isin(who)].groupby("pitcher"):
        i = g.index[(g.nth > 0) & g.scored].to_numpy()
        i = np.sort(rng.choice(i, min(600, len(i)), replace=False))
        q = g[g.scored]
        same = {k: h.to_numpy() for k, h in q.groupby(["stand", "strikes", "pitch_type"]).groups.items()}
        side = {k: h.to_numpy() for k, h in q.groupby(["stand", "pitch_type"]).groups.items()}
        for (s, k), h in g.loc[i].groupby(["stand", "strikes"]).groups.items():
            for t in types[p, s]:
                pool = same.get((s, k, t), [])
                spot.append(h.to_numpy())
                pitch.append(rng.choice(pool if len(pool) >= 15 else side[s, t], len(h)))
                kind += [t] * len(h)
    spot, pitch, kind = np.concatenate(spot), np.concatenate(pitch), np.array(kind)
    o = np.argsort(spot, kind="stable")
    return spot[o], pitch[o], kind[o]


def main():
    part, parts, draw, t0 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0, time.time()
    model.CORES = min(4, os.cpu_count())
    nb.set_num_threads(min(model.CORES, nb.config.NUMBA_NUM_THREADS))
    X = value.load(DATA, [str(SEASON)], 1)
    X = X.drop(columns=[c for c in value.HIDE if c in X])
    nth = X.groupby("pa").cumcount().to_numpy()
    d = his()
    d = d.merge(X[KEY].assign(at=np.arange(len(X))), on=KEY, how="left").astype({"at": int})
    d["nth"] = nth[d["at"]]
    types = kept(d).groupby(["pitcher", "stand"]).pitch_type.apply(list).to_dict()
    spot, pitch, kind = spots(d, sorted(d.pitcher.unique())[part::parts], types, np.random.default_rng(100 + part + 1000 * draw))

    # each swap is its own plate appearance: the real pitches before the spot, then his pitch in place of the real one
    at, row, balls, strikes = (d[c].to_numpy() for c in ("at", "row", "balls", "strikes"))
    there = at[spot]
    k = nth[there]
    own = np.repeat(np.arange(len(spot)), k + 1)
    step = np.arange(len(own)) - np.repeat(np.cumsum(k + 1) - (k + 1), k + 1)
    end = step == k[own]
    r = X.iloc[np.where(end, at[pitch][own], there[own] - k[own] + step)].reset_index(drop=True)
    real = X.iloc[there[own]]
    for c in value.SITUATION:
        r[c] = real[c].to_numpy()
    r["pa"], r["pitch_number"] = own, step + 1
    e = np.flatnonzero(end)
    r.loc[e, "balls"], r.loc[e, "strikes"] = balls[spot], strikes[spot]
    rated = np.empty((len(spot), len(PARTS)), np.float32)  # his pitch at the spot's count, not at its own
    for b in range(4):
        for s in range(3):
            w = (balls[spot] == b) & (strikes[spot] == s)
            rated[w] = np.load(WORK / f"count_{b}_{s}.npy", mmap_mode="r")[row[pitch[w]]]
    for j, c in enumerate(PARTS):
        if c in r:
            v = r[c].to_numpy().copy()
            v[e] = rated[:, j]
            r[c] = v
    del real
    added = 100 * model.value(r, X, pickle.load(open(FIT, "rb")))[end]
    pd.DataFrame({"row": row[spot], "type": kind, "seq": added}).to_parquet(WORK / f"swap_{part + parts * draw}.parquet", index=False)
    print(f"{len(spot)} swaps, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
