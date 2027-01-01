"""Test 1: do custom targets hold up on pitches that already landed there?

    python targets_test1.py pick 2025             targets picked on 2024, with a stand-in that never saw 2025; also 2024 and 2026
    python targets_test1.py plv <part> <parts>    PLV itself at nine spots for every 2026 pitch, about 10 minutes in all
    python targets_test1.py pick same             targets picked on 2026 by PLV, the way the plans first did
    python targets_test1.py read                  the checks that need no results
    python targets_test1.py read open             the answer

A custom target is the best of nine spots 3 inches apart. It has to win on games it wasn't picked from, by twice its error.
"""

from targets import *


def season(d, y):
    """Scored pitches of the pitchers with enough of them."""
    p = d[(d.season == y) & ~d.hbp]
    return p[p.groupby("pitcher").stand.transform("size") >= MIN].reset_index(drop=True)


def counted(z):
    """Targets can be for every count, before two strikes or with two."""
    return z[(z.part == "all") | ((z.part == "early") & (z.strikes < 2)) | ((z.part == "two") & (z.strikes == 2))].reset_index(drop=True)


def pick(p, V, splits=300, seed=5):
    """The spot is chosen on half of his games and read on the other half, 300 times both ways. V: value at each of the nine spots."""
    rng, n = np.random.default_rng(seed), p.groupby(PITCH).size()
    often = set(n[(n >= 25) & (n >= 0.03 * n.groupby(level=[0, 1]).transform("sum"))].index)
    strikes, games, out = p.strikes.to_numpy(), p.game_pk.to_numpy(), []
    for key, i in p.groupby(PITCH).indices.items():
        for part, j in (("all", i), ("early", i[strikes[i] < 2]), ("two", i[strikes[i] == 2])) if key in often else ():
            if len(j) < 40:
                continue
            g, names = pd.factorize(games[j])
            total, count = np.zeros((len(names), 9)), np.bincount(g, minlength=len(names)).astype(float)
            np.add.at(total, g, V[j])
            half, gain = (np.argsort(rng.random((splits, len(names))), 1) < len(names) // 2).astype(float), []
            for h in (half, 1 - half):
                best, a, b = (h @ total).argmax(1), h @ count, (1 - h) @ count
                other = ((1 - h) @ total) / np.maximum(b, 1)[:, None]
                gain.append((other[np.arange(splits), best] - other[:, STAY])[(a >= 10) & (b >= 10)])
            gain, best = np.concatenate(gain), int(V[j].mean(0).argmax())
            if len(gain):
                error = float((V[j][:, best] - V[j][:, STAY]).std() / len(j) ** 0.5)
                out.append((*key, part, len(j), *GRID[best], float(gain.mean()), error))
    a = pd.DataFrame(out, columns=[*PITCH, "part", "n", "dx", "dz", "promised", "error"])
    a = a[(a.promised > 0) & (a.promised >= 2 * a.error)]
    a = a.assign(all=a.part == "all", size=a.promised * a.n).sort_values(["all", "size"], ascending=False)
    return a.drop_duplicates(PITCH).drop(columns=["all", "size"])


def rate_plv(part, parts):
    """Hit batters are left out, as PLV leaves them out."""
    from rate import RAW, Plv

    d, plv = pd.read_parquet(DATA / "2026.parquet"), Plv()
    d = d[d.scored].reset_index(drop=True)
    for i in range(9)[part::parts]:
        e = plv(d[[c for c in RAW if c in d]].assign(plate_x=d.plate_x + GRID[i][0] / 12, plate_z=d.plate_z + GRID[i][1] / 12))
        e[[*KEY, "plv"]].to_parquet(WORK / f"plv_slid_{i}.parquet")


def rated_by_plv(p):
    """PLV at the nine spots for these pitches, runs per 100."""
    V = pd.concat([pd.read_parquet(WORK / f"plv_slid_{i}.parquet").set_index(KEY).plv.rename(i) for i in range(9)], axis=1)
    return 100 * V.loc[pd.MultiIndex.from_frame(p[KEY])].to_numpy(float)


def read(open_):
    d, sets = load(), (("2024", 2024), ("2025", 2025), ("2026", 2026), ("same", 2026))
    slide, kept_ = Slide(d), []
    level = d.groupby(["season", *SPOT]).y.transform("mean")
    h = d.assign(off=100 * (d.y - level)).groupby(["season", "batter"]).off.agg(["sum", "size"])
    hitter = (h["sum"] / (h["size"] + 500)).rename("hitter")
    for name, y in sets:
        if not (WORK / f"picks_{name}.parquet").exists():
            continue
        z = counted(d[d.season == y].merge(pd.read_parquet(WORK / f"picks_{name}.parquet").drop(columns="n"), on=PITCH))
        z = slide.prepare(toward_middle(z[z.groupby(PITCH).px.transform("size") >= 40].reset_index(drop=True))).join(hitter, on=["season", "batter"])
        z = toward_middle(z, np.hypot(z.dx, z.dz)).assign(set=name)
        m = standin(y)
        z["model"], z["slid"] = value(m, inputs(z)), value(m, inputs(z, z.dx, z.dz))
        z["w"], z["w_middle"], z["real_hitter"] = slide.weights(z, "dx", "dz") - 1, slide.weights(z, "to_x", "to_z") - 1, z.real - z.hitter
        error = np.sqrt((z.w**2).sum()) * z.real.std() / len(z)
        print(f"{name}: {z.groupby(PITCH).ngroups} targets, {len(z)} pitches | promised when picked {z.promised.mean():+.2f} | stand-in, slid "
              f"{(z.slid - z.model).mean():+.2f}, through the weights {(z.w * z.model).mean():+.2f} | expected error {error:.3f}")  # fmt: skip
        kept_.append(z)
    if not open_:
        return
    z = pd.concat(kept_, ignore_index=True)
    for name, q in (("picked a year earlier", z[z.set != "same"]), ("picked on the same season", z[z.set == "same"])):
        print(f"\n{name}")
        if not len(q):
            continue
        ways = {"real": q.w * q.real, "hit batters as balls": q.w * q.real_ball, "adjusted for the hitter": q.w * q.real_hitter,
                "same pitches toward the middle": q.w_middle * q.real, "target minus middle": (q.w - q.w_middle) * q.real}  # fmt: skip
        t, b = resampled(q.pitcher, np.column_stack([q.w * q.model, *ways.values()]), np.ones(len(q)))
        print(f"  model {t[0]:+.3f} a pitch through the same weights, {q.promised.mean():+.2f} when picked")
        for i, k in enumerate(ways, 1):
            print(f"  {k:32s} {t[i]:+.3f} ({span(b[:, i])})")
        inward = q.dx * q.sign
        for k, u in (("toward the hitter", inward > 0), ("away from the hitter", inward < 0), ("up or down only", inward == 0)):
            t, b = resampled(q.pitcher[u], (q.w * q.real)[u].to_numpy()[:, None], np.ones(u.sum()))
            print(f"  {k:32s} {t[0]:+.3f} ({span(b[:, 0])})")
        mix = q.groupby(["season", *PITCH]).real.transform(lambda r: np.random.default_rng(4).permutation(r.to_numpy()))
        print(f"  results scrambled within a pitch  {(q.w * mix).mean():+.3f}")


if __name__ == "__main__":
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "plv":
        rate_plv(*map(int, rest))
    elif what == "pick":
        d = load()
        if rest[0] == "same":
            p = season(d, 2026)
            V = rated_by_plv(p)
        else:
            p, m = season(d, int(rest[0]) - 1), standin(int(rest[0]))
            V = np.column_stack([value(m, inputs(p, *g)) for g in GRID])
        a = pick(p, V)
        a.to_parquet(WORK / f"picks_{rest[0]}.parquet", index=False)
        print(f"{rest[0]}: {len(a)} targets")
    else:
        read("open" in rest)
