"""The rule the plans use: before two strikes, up to 3 inches toward the middle of the zone.

    python targets_rule.py league     3 inches toward the middle for every pitch, before and with two strikes, by season
    python targets_rule.py set        the scale and the arrow cutoff, from 2024 and 2025 results only
    python targets_rule.py confirm    the same scale and cutoff on 2026 results
    python targets_rule.py page       the model's gain for each 2026 pitch, for build.py

One direction for everyone, so there is no best-of-nine to get lucky. A pitch's gain comes from the season before the one it is read on:
the stand-in's gain from the slide, less the cost of extra hit batters, pulled toward the league's for that pitch, side and hand by its error.
"""

from targets import *

LOOK = ["x_b", "z_n", "platoon", "lefty", "velo", "ax_m"]


def hit_batters(d, out):
    """The chance a pitch hits him, from every other season."""
    t = d[d.season != out]
    p = dict(objective="binary", num_leaves=15, learning_rate=0.05, min_data_in_leaf=2000, verbose=-1, num_threads=2, seed=1)
    return lgb.train(p, lgb.Dataset(t[LOOK].to_numpy("float32"), t.hbp.to_numpy(float)), 120)


def expected(d, y, unseen):
    """The model's gain for every pitch of season y, from models that never saw `unseen`."""
    z = d[d.season == y]
    size = z.groupby(PITCH).stand.transform("size")
    z = z[(z.groupby("pitcher").stand.transform("size") >= MIN) & (size >= 25) & (z.strikes < 2)]
    z = toward_middle(z[z.groupby(PITCH).stand.transform("size") >= 15].reset_index(drop=True))
    m, hb, (level, walk) = standin(unseen), hit_batters(d, unseen), count_values()
    extra = 100 * (walk - level - RV.loc["ball"].to_numpy())[at(z)]  # a hit batter over a ball

    def worth(dx, dz):
        A = inputs(z, dx, dz)
        return value(m, A) - extra * hb.predict(np.column_stack([A[:, :2], z[LOOK[2:]].to_numpy("float32")]), num_threads=2)

    z["g"] = worth(z.to_x, z.to_z) - worth(0.0, 0.0)
    p = z.groupby(PITCH).agg(g=("g", "mean"), sd=("g", "std"), n=("g", "size"), far=("far", "first"), platoon=("platoon", "first")).reset_index()
    same, error = [p.stand, p.pitch_type, p.platoon], p.sd**2 / p.n
    league = (p.g * p.n).groupby(same).transform("sum") / p.n.groupby(same).transform("sum")
    true = max(float(np.average((p.g - league) ** 2 - error, weights=p.n)), 0.0025)
    return p.assign(gain=league + (p.g - league) * true / (true + error))


def real(d, y):
    """The real gain in season y for every pitch rated the season before."""
    z = d[(d.season == y) & (d.strikes < 2)].merge(expected(d, y - 1, y)[[*PITCH, "gain"]], on=PITCH)
    slide = Slide(d[d.season == y])
    z = slide.prepare(toward_middle(z[z.groupby(PITCH).stand.transform("size") >= 30].reset_index(drop=True)))
    z["a"] = (slide.weights(z, "to_x", "to_z") - 1) * z.real
    s = z.groupby(PITCH).agg(a=("a", "sum"), n=("a", "size"), gain=("gain", "first"), far=("far", "first")).reset_index()
    return s[s.far >= 1]  # closer than an inch, there is nowhere to go


def line(s):
    """Real gain per 100 pitches = a + b x the model's, weighted by pitches."""
    w = np.sqrt(s.n.to_numpy(float))
    return np.linalg.lstsq(np.column_stack([w, w * s.gain]), w * s.a / s.n, rcond=None)[0]


def say(name, s, scaled=False):
    t, b = resampled(s.pitcher, s.a.to_numpy()[:, None], s.n)
    g = np.average(real_gain(s.gain) if scaled else s.gain, weights=s.n)
    print(f"{name:26s} {len(s):5d} pitches rated | {'expected' if scaled else 'model'} {g:+.3f} | real {t[0]:+.3f} ({span(b[:, 0])})")


def main():
    d, what = load(), sys.argv[1]
    if what == "league":
        for y in (2024, 2025, 2026):
            q = d[(d.season == y) & ~d.hbp]
            q = d[(d.season == y) & d.pitcher.isin(q.pitcher.value_counts().loc[lambda n: n >= MIN].index)]
            q = toward_middle(q[q.groupby(PITCH).stand.transform("size") >= 40].reset_index(drop=True))
            slide = Slide(d[d.season == y])
            z = slide.prepare(q)
            a = (slide.weights(z, "to_x", "to_z") - 1) * z.real
            for name, u in (("every count", z.strikes >= 0), ("before two strikes", z.strikes < 2), ("with two strikes", z.strikes == 2)):
                t, b = resampled(z.pitcher[u], a[u].to_numpy()[:, None], np.ones(u.sum()))
                print(f"{y} {name:20s} {t[0]:+.3f} ({span(b[:, 0])})")
    elif what == "set":
        s = pd.concat([real(d, 2024), real(d, 2025)], ignore_index=True)
        print("real = {:.3f} + {:.3f} x the model's gain".format(*line(s)))
        for i, q in s.groupby(pd.qcut(s.gain, 10, labels=False)):
            say(f"tenth {i + 1}", q)
        say(f"{ARROW} or more", s[s.gain >= ARROW])
        say("the rest", s[s.gain < ARROW])
    elif what == "confirm":
        s = real(d, 2026)
        for name, q in (("arrows", s[s.gain >= ARROW]), ("the rest", s[s.gain < ARROW]), ("all", s)):
            say(name, q, True)
    else:
        p = expected(d, SEASON, SEASON)
        p[[*PITCH, "gain"]].to_parquet(WORK / "targets_page.parquet", index=False)
        print(f"{len(p)} pitches rated, {(p.gain >= ARROW).sum()} at {ARROW} or more")


if __name__ == "__main__":
    main()
