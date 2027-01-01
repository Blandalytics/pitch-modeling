"""Test 2: when a pitcher really moved a pitch from one season to the next, did results follow?

    python targets_test2.py         the movers, and the checks that need no results
    python targets_test2.py open    the answer

Every pitcher, side and pitch thrown 100+ times in both seasons. Movers: the average spot, for the count and against the league, moved 2+
inches and more than twice its error. The stand-in saw neither season. The real change is regressed on what it says the move alone is worth,
and on what it says of everything else that changed (stuff, counts).
"""

from targets import *

LEAST, OFF = 100, 4.45  # pitches a season; inches from the edge of the zone to a ball's center that count as a miss of 3


def missed(px, above_bottom, tall):
    return 100.0 * ((px.abs() > 8.5 + OFF) | (above_bottom < -OFF) | (above_bottom - 12 * tall > OFF))


def pair(d, a):
    """One row per pitcher, side and pitch: season a against the one after."""
    b, m = a + 1, standin(a, a + 1)
    g = d[d.season.isin([a, b])].groupby(["season", *PITCH])[["rx", "rz"]].agg(["mean", "std", "size"])
    j = g.loc[a].join(g.loc[b], lsuffix="0", rsuffix="1", how="inner")
    j = j[(j["rx0", "size"] >= LEAST) & (j["rx1", "size"] >= LEAST)]
    mx, mz = j["rx1", "mean"] - j["rx0", "mean"], j["rz1", "mean"] - j["rz0", "mean"]
    far = np.hypot(mx, mz)
    along = [((mx / far * j[f"rx{i}", "std"]) ** 2 + (mz / far * j[f"rz{i}", "std"]) ** 2) / j[f"rx{i}", "size"] for i in (0, 1)]
    k = pd.DataFrame(dict(mx=mx, mz=mz, far=far, z=far / np.sqrt(sum(along)), n0=j["rx0", "size"], n1=j["rx1", "size"])).reset_index()
    q = d[d.season.isin([a, b])].merge(k[[*PITCH, "mx", "mz"]], on=PITCH)
    q["v"], q["foot"] = value(m, inputs(q)), 12 * q.z_n * q.tall
    q["miss"] = missed(q.px, q.foot, q.tall)
    old = q[q.season == a].copy()
    old["v_moved"], old["miss_moved"] = value(m, inputs(old, old.mx, old.mz)), missed(old.px + old.mx, old.foot + old.mz, old.tall)
    k = k.join(old.groupby(PITCH)[["v", "v_moved", "miss", "miss_moved", "y"]].mean(), on=PITCH)
    k = k.join(q[q.season == b].groupby(PITCH)[["v", "miss", "y"]].mean().add_suffix("_new"), on=PITCH)
    return k.assign(season=a, mover=(k.far >= 2) & (k.z > 2))


def slopes(k, y, on, draws=1000, seed=12):
    """Weighted least squares with a constant, resampling whole pitchers."""
    w, X, Y = np.sqrt(k.w.to_numpy()), np.column_stack([np.ones(len(k)), k[on]]), k[y].to_numpy()
    rows, rng = list(k.reset_index(drop=True).groupby("pitcher").indices.values()), np.random.default_rng(seed)

    def solve(i):
        return np.linalg.lstsq(X[i] * w[i, None], Y[i] * w[i], rcond=None)[0][1:]

    return solve(np.arange(len(k))), np.array([solve(np.concatenate([rows[j] for j in rng.integers(len(rows), size=len(rows))])) for _ in range(draws)])


def main():
    d = load()
    count = d.groupby(["season", *SPOT])[["px", "pz"]].transform("mean")
    d["rx"], d["rz"] = d.px - count.px, d.pz - count.pz
    k = pd.concat([pair(d, a) for a in (2023, 2024, 2025)], ignore_index=True)
    k["w"] = 1 / (1 / k.n0 + 1 / k.n1)
    k["move"], k["rest"], k["real"] = k.v_moved - k.v, k.v_new - k.v_moved, 100 * (k.y_new - k.y)
    k["slid"], k["went"] = k.miss_moved - k.miss, k.miss_new - k.miss
    mv = k[k.mover]
    spread = (mv.w * (mv.move - np.average(mv.move, weights=mv.w)) ** 2).sum()
    print(f"{len(k)} thrown {LEAST}+ times in both seasons, {len(mv)} movers, {mv.pitcher.nunique()} pitchers | expected error {16 / spread**0.5:.2f}")
    t, b = slopes(mv, "went", ["slid"])
    print(f"misses 3+ inches off the zone: {t[0]:.2f} of what a rigid slide would do ({span(b[:, 0])})")
    if "open" in sys.argv:
        for name, q in (("movers", mv), ("everyone", k), *[(f"movers {a} to {a + 1}", mv[mv.season == a]) for a in (2023, 2024, 2025)]):
            t, b = slopes(q, "real", ["move", "rest"])
            print(f"{name:22s} real change per run of the move {t[0]:+.2f} ({span(b[:, 0])}), of everything else {t[1]:+.2f} ({span(b[:, 1])})")


if __name__ == "__main__":
    main()
