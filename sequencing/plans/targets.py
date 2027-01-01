"""Where to aim: the rule the plans use, and what its tests share. TARGETS.md has the tests and their results.

    python targets.py data               the pitches of all four seasons, hit batters included
    python targets.py fit 2024,2025      a stand-in for PLV that never saw those seasons, about 40 seconds on 4 cores

The rule: before two strikes, up to 3 inches from a pitch's usual spot toward the middle of the zone.
"""

import pickle

from common import *
import lightgbm as lgb

LINE = (0.048, 0.403)  # real runs per 100 pitches = 0.048 + 0.403 x the model's gain, set on 2024 and 2025 results
ARROW = 0.17  # model gain from which a pitch gets an arrow: the bigger half of them in 2024 and 2025

PITCH = ["pitcher", "stand", "pitch_type"]
SPOT = ["stand", "pitch_type", "balls", "strikes"]
STUFF = ["velo", "ax_m", "az", "rel_x_m", "rel_z", "release_extension", "release_spin_rate", "spin_eff", "axis_diff", "velo_diff", "ax_diff",
         "az_diff", "is_primary"]  # fmt: skip
INPUTS = ["x_b", "z_n", "balls", "strikes", "lefty", "platoon", "group", *STUFF]
GRID = [(x, z) for x in (-3, 0, 3) for z in (-3, 0, 3)]
STAY = GRID.index((0, 0))
COUNTS = [f"{b}-{k}" for b in range(4) for k in range(3)]
RV = pd.read_csv(REPO / "constants" / "run_values_by_count.csv", index_col=0)[COUNTS]  # the hitter's side


def real_gain(g):
    return LINE[0] + LINE[1] * g


def count_values():
    """What each count is worth to the hitter against 0-0, and what a walk is."""
    v = {"0-0": 0.0}
    for b in range(3):
        v[f"{b + 1}-0"] = v[f"{b}-0"] + RV.loc["ball", f"{b}-0"]
    for b in range(4):
        for k in range(2):
            v[f"{b}-{k + 1}"] = v[f"{b}-{k}"] + RV.loc["called_strike", f"{b}-{k}"]
    return np.array([v[c] for c in COUNTS]), v["3-0"] + RV.loc["ball", "3-0"]


def at(d):
    """Each pitch's count as a column number of RV."""
    return (d.balls * 3 + d.strikes).astype(int).to_numpy()


def data():
    """Scored pitches plus hit batters. A hit batter costs a walk from that count (PLV counts a ball): y has the cost, y_ball doesn't."""
    level, walk = count_values()
    cols = [*KEY, "batter", "pitcher", "stand", "p_throws", "pitch_type", "balls", "strikes", "plate_x", "plate_z", "group", "x_b", "z_n", "call_code",
            "outcome", "swing", "in_play", "plv", "miss", "scored", *STUFF]  # fmt: skip
    out = []
    for y in (2023, 2024, 2025, 2026):
        d = pd.read_parquet(DATA / f"{y}.parquet", columns=cols).assign(season=y)
        d["pitch_type"], d["hbp"] = d.pitch_type.astype(object).replace(MERGE), d.call_code == "H"
        d = d.astype({"stand": str, "p_throws": str})
        # x_b is plate_x seen from the hitter's side, z_n the height in his zone: their scales, read back from the scored pitches
        s = d[d.scored]
        sign = s.groupby("stand")[["x_b", "plate_x"]].apply(lambda g: np.sign((g.x_b * g.plate_x).sum()))
        fits = {b: np.polyfit(g.z_n, g.plate_z, 1) for b, g in s.groupby("batter") if len(g) > 3 and g.z_n.std() > 0}
        d = d.join(pd.DataFrame.from_dict(fits, orient="index", columns=["tall", "bottom"]), on="batter")
        d = d[(d.scored | d.hbp) & d.plate_x.notna() & d.tall.notna() & d.pitch_type.notna()].copy()
        d["sign"], h, same = d.stand.map(sign), d.hbp.to_numpy(), ["pitcher", "pitch_type"]
        d["x_b"] = np.where(h, d.plate_x * d.sign, d.x_b)
        d["z_n"] = np.where(h, (d.plate_z - d.bottom) / d.tall, d.z_n)
        for c in STUFF:  # a hit batter's pitch gets his usual stuff for that pitch
            d[c] = d[c].astype("float32")
            d[c] = np.where(h, d.groupby(same)[c].transform("mean"), d[c])
        d["group"] = d.group.astype(object)
        d["group"] = np.where(h, d.groupby(same).group.transform("first"), d.group)
        d = d[d.velo.notna() & d.group.notna()].copy()
        c, hit = at(d), d.hbp.to_numpy()
        d["y"] = np.where(hit, -(walk - level[c]), d.plv + d.miss)
        d["y_ball"] = np.where(hit, -RV.loc["ball"].to_numpy()[c], d.y)
        d["lefty"], d["platoon"] = (d.stand == "L").astype(int), (d.stand == d.p_throws).astype(int)
        d["px"], d["pz"] = 12 * d.plate_x, 12 * d.plate_z
        d["middle"] = 12 * (d.bottom + 0.5 * d.tall)
        out.append(d.drop(columns=["scored", "call_code", "p_throws", "bottom"]))
    d = pd.concat(out, ignore_index=True)
    d[d.select_dtypes("float64").columns] = d.select_dtypes("float64").astype("float32")
    d.to_parquet(WORK / "targets.parquet", index=False)
    print(f"{len(d):,} pitches, {int(d.hbp.sum()):,} hit batters")


def load(columns=None):
    d = pd.read_parquet(WORK / "targets.parquet", columns=columns)
    return d[d.pitch_type.isin(TYPES)].reset_index(drop=True)


# ---- the stand-in for PLV -------------------------------------------------------------------
def inputs(d, dx=0.0, dz=0.0):
    """The stand-in's inputs, with every pitch slid dx and dz inches."""
    group = d.group.map({"Fastball": 0, "Breaking": 1, "Offspeed": 2})
    A = np.column_stack([(group if c == "group" else d[c]).to_numpy("float32") for c in INPUTS])
    assert np.nanmean(A[:, INPUTS.index("az")]) < -10, "az is the pitch's vertical acceleration, in feet per second squared"
    A[:, 0] += (d.sign.to_numpy() * np.asarray(dx) / 12).astype("float32")
    A[:, 1] += (np.asarray(dz) / 12 / d.tall.to_numpy()).astype("float32")
    return A


def fit(out, threads=4):
    """PLV's stages with its inputs and much the same trees: swing, called strike if taken, miss, foul, and value in play. The repo has
    PLV's models but not the code that trained them, so PLV itself can't be refit without a season."""
    d = pd.read_parquet(WORK / "targets.parquet")
    d = d[~d.season.isin(out) & ~d.hbp].reset_index(drop=True)
    A, o, m = inputs(d), d.outcome.astype(object).to_numpy(), {}
    swing, play = (d.swing == 1).to_numpy(), (d.in_play == 1).to_numpy()
    base = dict(learning_rate=0.08, lambda_l2=5, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, max_bin=127,
                num_threads=threads, verbose=-1, seed=1)  # fmt: skip
    for name, rows, y, objective, trees, leaves, least in (
        ("swing", np.ones(len(d), bool), swing, "binary", 250, 63, 500),
        ("strike", ~swing, o == "called_strike", "binary", 200, 63, 500),
        ("whiff", swing, o == "swinging_strike", "binary", 200, 63, 500),
        ("foul", swing & (o != "swinging_strike"), o == "foul", "binary", 150, 31, 500),
        ("play", play, -d.y.to_numpy() - RV.loc["field_out"].to_numpy()[at(d)], "regression", 120, 15, 1000),
    ):
        p = dict(base, objective=objective, num_leaves=leaves, min_data_in_leaf=least)
        m[name] = lgb.train(p, lgb.Dataset(A[rows], np.asarray(y, float)[rows]), trees)
    (WORK / f"standin_{'_'.join(map(str, out))}.pkl").write_bytes(pickle.dumps(m))


def standin(*out):
    f = WORK / f"standin_{'_'.join(map(str, out))}.pkl"
    if not f.exists():
        fit(out)
    return pickle.loads(f.read_bytes())


def value(m, A, threads=4):
    """Runs per 100 pitches, + = good for the pitcher."""
    c = (A[:, 2] * 3 + A[:, 3]).astype(int)
    swing, strike, whiff, foul, play = (m[k].predict(A, num_threads=threads) for k in ("swing", "strike", "whiff", "foul", "play"))
    rv = {o: RV.loc[o].to_numpy()[c] for o in RV.index}
    hit = foul * rv["foul"] + (1 - foul) * (rv["field_out"] + play)
    take = strike * rv["called_strike"] + (1 - strike) * rv["ball"]
    return -100 * (swing * (whiff * rv["swinging_strike"] + (1 - whiff) * hit) + (1 - swing) * take)


# ---- reading a slide on real results ---------------------------------------------------------
def toward_middle(d, most=3.0):
    """to_x, to_z: inches from each pitch's usual spot toward the middle of the zone, `most` at most."""
    g = d.groupby(["season", *PITCH])
    x, z, middle = (g[c].transform("mean") for c in ("px", "pz", "middle"))
    far = np.hypot(x, middle - z)
    step = np.minimum(most, far) / far
    return d.assign(far=far, to_x=-x * step, to_z=(middle - z) * step)


class Slide:
    """What real results say about moving a pitch. Within a pitcher, side and pitch, each pitch is weighted by how much likelier it would be
    if his whole pattern slid: a normal pattern around his own spot for the count. Real gain = weighted mean result - plain mean."""

    def __init__(self, d):
        cols = ["px", "pz", "y", "y_ball"]
        self.count, kind = d.groupby(["season", *SPOT])[cols].mean(), d.groupby(["season", *SPOT[:2]])[["px", "pz"]]
        self.mean, self.spread = kind.mean(), kind.cov()

    def prepare(self, z):
        """Take out what the count alone does to the spot and the result."""
        z = z.join(self.count.add_suffix("_c"), on=["season", *SPOT]).join(self.mean.add_suffix("_m"), on=["season", *SPOT[:2]])
        z["ox"], z["oz"] = z.px - (z.px_c - z.px_m), z.pz - (z.pz_c - z.pz_m)
        z["real"], z["real_ball"] = 100 * (z.y - z.y_c), 100 * (z.y_ball - z.y_ball_c)
        return z

    def weights(self, z, dx, dz):
        w, dx, dz, X = np.ones(len(z)), np.asarray(z[dx], float), np.asarray(z[dz], float), z[["ox", "oz"]].to_numpy(float)
        for (_, season, stand, kind), i in z.groupby(["pitcher", "season", *SPOT[:2]]).indices.items():
            e, n = X[i] - X[i].mean(0), len(i)
            S = (e.T @ e + 30 * self.spread.loc[(season, stand, kind)].to_numpy()) / (n + 30)
            move = np.array([dx[i[0]], dz[i[0]]])
            a = np.linalg.solve(S, move)
            r = np.exp(e @ a - 0.5 * move @ a)
            w[i] = r / r.mean()
        return w


def resampled(pitcher, total, n, draws=2000, seed=11):
    """total (one column per measure) over n, and its value in samples of whole pitchers."""
    t = pd.DataFrame(np.column_stack([total, n])).groupby(np.asarray(pitcher)).sum().to_numpy(float)
    k = len(t)
    W = np.random.default_rng(seed).multinomial(k, np.ones(k) / k, draws) @ t
    return t[:, :-1].sum(0) / t[:, -1].sum(), W[:, :-1] / W[:, -1:]


def span(a):
    return f"{np.percentile(a, 2.5):+.2f} to {np.percentile(a, 97.5):+.2f}"


if __name__ == "__main__":
    if sys.argv[1] == "data":
        data()
    else:
        fit([int(y) for y in sys.argv[2].split(",")], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
