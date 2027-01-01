"""Two tables for every pitcher, in runs per 100 pitches, + = good for him.

rate  what each pitch is worth at each side and count: the league's value, plus his own part pulled toward zero by how few he's thrown
seq   what the last pitch and its result add to it, from the swaps
"""

from common import *
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

# Chosen on half of each pitcher's games and read on the other half. First-pitch gaps are halved: real results came in at about half the size.
PULL, SPREAD, FIRST = (400, 1500, 1500), 1.19, 0.5
COUNT = ["p_throws", "stand", "balls", "strikes"]
PITCH = ["pitcher", "pitch_type"]
CELL = ["stand", "strikes", "l_type", "l_res", "type"]
LEAGUE = [("same", "type"), ("same", "type", "strikes"), ("type", "l_type", "two"), ("type", "l_type", "two", "same"),
          ("type", "l_res", "two"), ("type", "l_res", "hard", "two"), ("type", "l_res", "same", "two"),
          ("type", "l_type", "l_res", "two")]  # fmt: skip
OWN = [("stand", "type"), ("stand", "type", "strikes"), ("type", "l_type"), ("type", "l_type", "two"), ("type", "l_type", "two", "stand"),
       ("type", "l_res", "two"), ("type", "l_res", "hard", "two"), ("type", "l_res", "stand", "two"),
       ("type", "l_type", "l_res", "two")]  # fmt: skip
CODES = {"type": TYPES, "l_type": TYPES, "l_res": RESULTS, "stand": ["L", "R"], "strikes": [0, 1, 2], "two": [False, True],
         "hard": [False, True], "same": [False, True]}  # fmt: skip


def league():
    """The league's value of a pitch type at a count, 2023 to 2026, pulled toward the count's own level when there are few."""
    q = pd.concat(
        [pd.read_parquet(DATA / f"{y}.parquet", columns=[*COUNT, "pitch_type", "plv", "scored"]).query("scored") for y in (2026, 2023, 2024, 2025)],
        ignore_index=True,
    )
    q["pitch_type"] = q.pitch_type.astype(object).replace(MERGE)
    q["plv"] *= 100
    q = q.astype({"p_throws": str, "stand": str})
    g = q.groupby([*COUNT, "pitch_type"]).plv.agg(["sum", "count"]).join(q.groupby(COUNT).plv.mean().rename("level"), on=COUNT)
    return (g.level + (g["sum"] - g["count"] * g.level) / (g["count"] + 300)).rename("lg")


def fit_own(t):
    """His own part (column dv), in three layers: the pitch, the pitch to that side, and that with two strikes."""
    t, out, e = t.assign(two=t.strikes == 2), [], t.dv
    for by, k in zip((PITCH, [*PITCH, "stand"], [*PITCH, "stand", "two"]), PULL):
        g = e.groupby([t[c] for c in by]).agg(["sum", "count"])
        s = (g["sum"] / (g["count"] + k)).rename("o")
        out.append((by, s))
        e = e - t.join(s, on=by)["o"]
    return out


def own(x, layers):
    x = x.assign(two=x.strikes == 2)
    return sum(x.join(s, on=by)["o"].fillna(0) for by, s in layers)


def rate(x, mine, cell):
    """The league's value plus his own part. cell says what one spot is, for widening the league's gaps and halving the first pitch's."""
    r = x.lg + (SPREAD - 1) * (x.lg - x.groupby(cell).lg.transform("mean")) + np.asarray(mine)
    first = (x.balls == 0) & (x.strikes == 0)
    r[first] = FIRST * r[first] + (1 - FIRST) * r[first].groupby([x.loc[first, c] for c in cell]).transform("mean")
    return r


def swapped(d):
    """One row per swap, with the spot it was put into."""
    s = pd.concat([pd.read_parquet(f) for f in sorted(WORK.glob("swap_*.parquet"))], ignore_index=True)
    s = s.merge(d[["row", "pitcher", "game_pk", "p_throws", "stand", "strikes", "l_type", "l_res"]], on="row")
    return s[s.l_res.isin(RESULTS) & s.l_type.isin(TYPES)]


def dress(a):
    return a.assign(two=a.strikes == 2, hard=a.l_type.isin(HARD), same=a.stand == a.p_throws)


def combos(a, sets):
    """Each combination of columns as one whole number, for one-hot coding."""
    c, out = {k: pd.Categorical(a[k], categories=v).codes.astype(np.int64) + 1 for k, v in CODES.items() if k in a}, {}
    for i, names in enumerate(sets):
        z = np.zeros(len(a), np.int64)
        for k in names:
            assert (c[k] > 0).all(), k
            z = z * (len(CODES[k]) + 1) + c[k]
        out[str(i)] = z
    return pd.DataFrame(out)


def seq(s, grid, league_pull=100, own_pull=500):
    """The league's pattern first, then each pitcher's own difference from it. `grid` lists the cells wanted for each pitcher."""
    hand = ["p_throws", *CELL]
    c = dress(s.groupby(hand, as_index=False).seq.agg(["mean", "count"]))
    coder = OneHotEncoder(handle_unknown="ignore").fit(combos(c, LEAGUE))
    m = Ridge(alpha=league_pull).fit(coder.transform(combos(c, LEAGUE)), c["mean"], sample_weight=c["count"])

    def base(x):
        return x[hand].assign(base=m.predict(coder.transform(combos(x, LEAGUE))))

    g = dress(grid).reset_index(drop=True)
    u = g.drop_duplicates(hand)
    g = g.merge(base(u), on=hand, how="left")
    h = dress(s.groupby(["pitcher", *hand], as_index=False).seq.agg(["mean", "count"]).merge(base(c), on=hand))
    names = [*CELL, "two", "hard", "same"]
    coder = OneHotEncoder(handle_unknown="ignore").fit(combos(pd.concat([h[names], u[names]]), OWN))
    H, G, out = coder.transform(combos(h, OWN)).tocsr(), coder.transform(combos(g, OWN)).tocsr(), np.zeros(len(g))
    have = h.groupby("pitcher").indices
    for p, i in g.groupby("pitcher").indices.items():
        if p not in have:
            continue
        j = have[p]
        keep = np.flatnonzero(np.asarray(H[j].sum(0)).ravel())
        r = Ridge(alpha=own_pull).fit(H[j][:, keep].toarray(), (h["mean"] - h.base).to_numpy()[j], sample_weight=h["count"].to_numpy()[j])
        out[i] = r.predict(G[i][:, keep].toarray())
    g["seq"] = g.base + out
    return g


def cells(d, types):
    """Every side x strikes x last pitch x last result x pitch a pitcher could be asked about."""
    out = []
    for (p, hand), t in types.merge(d[["pitcher", "p_throws"]].drop_duplicates()).groupby(["pitcher", "p_throws"]):
        before = sorted(set(t.pitch_type), key=TYPES.index)
        for s, q in t.groupby("stand"):
            out += [(p, hand, s, k, l, r, x) for k in range(3) for l in before for r in RESULTS for x in q.pitch_type]
    return pd.DataFrame(out, columns=["pitcher", "p_throws", *CELL])
