"""Do real results follow the values the plans are built on?

    python test_calls.py     after build.py, under a minute

Each pitch's value is made from half of a pitcher's games and read on his other half, inside pitcher x side x count, so a pitcher's level and
the count's both drop out. The sequencing part comes from a model that never saw a 2026 result, but the spots its swaps were put into are
from all of his games.
"""

from common import *
from values import COUNT, fit_own, league, own, rate

CELL = ["pitcher", "stand", "balls", "strikes"]


def valued():
    d = last(his())
    q = d[d.scored].join(league(), on=[*COUNT, "pitch_type"])
    q["res"], q["dv"] = 100 * (q.plv + q.miss), 100 * q.plv - q.lg
    q = q.merge(kept(d)[["pitcher", "stand", "pitch_type"]]).reset_index(drop=True)
    half = q.groupby("pitcher").game_pk.transform(lambda g: pd.factorize(g)[0] % 2)
    on = ["pitcher", "stand", "strikes", "l_type", "l_res", "pitch_type"]
    q = q.assign(half=half).merge(pd.read_parquet(WORK / "seq.parquet").rename(columns={"type": "pitch_type"})[[*on, "seq"]], on=on, how="left")
    b, k = q.balls, q.strikes
    q["part"] = np.select([(b == 0) & (k == 0), (b == 3) & (k == 2), k == 2], ["first", "full", "two"], "early")
    q = q[q.seq.notna() | (q.part == "first")].fillna({"seq": 0})
    out = []
    for h in (0, 1):
        t = q[q.half != h].reset_index(drop=True)
        out.append(t.assign(own=own(t, fit_own(q[q.half == h]))))
    q = pd.concat(out, ignore_index=True)
    q["pitch"] = rate(q, q.own, CELL)
    return q.assign(call=q.pitch + q.seq)


def slope(x, names):
    """Real runs per run of value, with errors by pitcher."""
    c, who = x.groupby(CELL).ngroup().to_numpy(), pd.factorize(x.pitcher)[0]

    def inside(v):
        return v - (np.bincount(c, v) / np.bincount(c))[c]

    M, y = np.column_stack([inside(x[k].to_numpy(float)) for k in names]), inside(x.res.to_numpy(float))
    inv = np.linalg.inv(M.T @ M)
    b = inv @ M.T @ y
    Z = np.column_stack([np.bincount(who, m * (y - M @ b)) for m in M.T])
    return "  ".join(f"{k} {u:+.2f} ± {v:.2f}" for k, u, v in zip(names, b, np.sqrt(np.diag(inv @ (Z.T @ Z) @ inv))))


def main():
    q = valued()
    print(f"{q.pitcher.nunique()} pitchers, {len(q)} pitches | {slope(q, ['call'])} | {slope(q, ['pitch', 'seq'])}")
    for k in ("first", "early", "two", "full"):
        print(f"{k:6s} {slope(q[q.part == k], ['call'])}")
    n = q.groupby("pitcher").pitcher.transform("size")
    for a, b in ((0, 1000), (1000, 1500), (1500, 9999)):
        print(f"{a} to {b} pitches: {slope(q[(n >= a) & (n < b)], ['call'])}")
    x, y = (q[c] - q.groupby(CELL)[c].transform("mean") for c in ("call", "res"))
    quarter = pd.qcut(x, 4, labels=False)
    for i in range(4):
        r = y[quarter == i]
        print(f"quarter {i + 1} of calls: value {x[quarter == i].mean():+.2f}, real {r.mean():+.2f} ± {r.std() / len(r) ** 0.5:.2f} per 100")


if __name__ == "__main__":
    main()
