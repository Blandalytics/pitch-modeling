"""Sequencing value of each pitch: what the pitches before it change about the hitter's swing, contact and the call.

A pitch's run value is noisy, so it is split into five steps that are not: swing, called strike if taken, miss if swung at,
in play if hit, and run value in play.

  1  Inputs. Reference: the pitch, the situation, the pitcher's habits, the hitter's tendencies, and the pitches he saw lately from
     anyone. Sequence: this plate appearance, his earlier ones tonight, what the pitcher has thrown tonight, what the hitter should
     have expected (a net that predicts the next pitch, and a kernel guess from how the pitch looks at the decision point), how he
     answers such sequences, and the timing of his last swings.
  2  Trees on the reference inputs correct PLV (each season by a model of the other): what to expect of a pitch without its sequence.
  3  Surprises. A swing at a pitch nobody chases says more than a swing down the middle. So each earlier pitch of the plate appearance
     carries what step 2 expected of it and what the hitter (or the umpire) did beyond that. They show what he is looking for right
     now, and count for this pitch as far as it is like that one.
  4  Nets learn the five steps from there. Each earlier pitch is a token set beside the current one, and attention picks the ones
     that matter. Two nets read little else, since inputs that repeat the tokens only add noise; one reads everything. They learn the
     bat's and the ball's path at the same time (bat speed, timing, contact point, exit velocity ...): far less noisy than runs, and
     only ever a target, never an input for the pitch itself.
  5  A last net learns what the reference inputs alone say of the runs step 4 expects.

value = runs expected by 4 - runs expected by 5, so a good pitch, pitcher or hitter is worth nothing by itself. The surprises are
swings, misses and calls (not runs) of this plate appearance only; no player's results against expectation are averaged over his
games, and no ids are used.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import lightgbm as lgb
import numba as nb
import numpy as np
import pandas as pd
from scipy.special import ndtri
from threadpoolctl import threadpool_limits  # comes with scikit-learn

GROUP = {"Fastball": 0, "Breaking": 1, "Offspeed": 2}
BALL, CALLED, FOUL, MISS, TIP, PLAY = 0, 1, 2, 3, 4, 7
CODE = {"B": BALL, "*B": BALL, "VB": BALL, "P": BALL, "V": BALL, "C": CALLED, "VS": MISS, "F": FOUL, "R": FOUL, "S": MISS, "W": MISS,
        "M": MISS, "Q": MISS, "T": TIP, "O": TIP, "L": 5, "H": 6, "X": PLAY}
nb.set_num_threads(min(3, nb.config.NUMBA_NUM_THREADS))
F, CORES = np.float32, 3
STEPS = {"swing": 200, "call": 120, "miss": 120, "inplay": 80, "power": 50}  # trees of the reference
OUTCOMES = ["ball", "called_strike", "foul", "swinging_strike"]


class Table(dict):
    """Columns by name, kept in single precision: a season has 200 of them."""

    def __setitem__(self, name, a):
        super().__setitem__(name, np.asarray(a, np.float32))


def num(d, c):
    return d[c].to_numpy(np.float64, na_value=np.nan)


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ---------------------------------------------------------------- features

def describe(d):
    """(what each pitch was, what came of it), x from the hitter's side. d*: 24 ft from the plate, where he must decide."""
    side = np.where((d["stand"] == "R").to_numpy(), 1.0, -1.0)
    vy, ay = num(d, "vy0"), num(d, "ay")
    t, plate = ((-vy - np.sqrt(np.maximum(vy**2 - 2 * ay * (50 - y), 1e-6))) / ay for y in (24.0, 17 / 12))
    f = {"velo": num(d, "release_speed"), "xb": num(d, "x_b"), "zn": num(d, "z_n"), "px": num(d, "plate_x") * side, "pz": num(d, "plate_z"),
         "hb": num(d, "hb") * side, "ivb": num(d, "ivb"), "ax": num(d, "ax") * side, "az": num(d, "az"),
         "dx": (num(d, "release_pos_x") + num(d, "vx0") * t + num(d, "ax") * t**2 / 2) * side,
         "dz": num(d, "release_pos_z") + num(d, "vz0") * t + num(d, "az") * t**2 / 2,
         "dvx": (num(d, "vx0") + num(d, "ax") * t) * side, "dvz": num(d, "vz0") + num(d, "az") * t, "left": plate - t, "time": plate,
         "rx": num(d, "release_pos_x") * side, "rz": num(d, "release_pos_z"), "ext": num(d, "release_extension"),
         "arm": num(d, "arm_angle"), "spin": num(d, "release_spin_rate"), "grp": d["group"].map(GROUP).to_numpy(np.float64, na_value=np.nan),
         "vdiff": num(d, "velo_diff"), "prim": num(d, "is_primary"), "pball": num(d, "p_ball"), "xsw": num(d, "x_swing"),
         "pmiss": num(d, "p_swinging_strike"), "pcs": num(d, "p_called_strike")}
    code = d["call_code"].map(CODE).to_numpy(np.float64, na_value=np.nan)
    r = {"code": code, "swing": np.isin(code, [FOUL, MISS, TIP, 5, PLAY]).astype(float), "bat": num(d, "bat_speed"),
         "len": num(d, "swing_length"), "iy": num(d, "intercept_y"), "ix": num(d, "intercept_x"), "dir": num(d, "attack_direction"),
         "ang": num(d, "attack_angle"), "tilt": num(d, "tilt"), "by": num(d, "miss_distance"), "ls": num(d, "launch_speed"),
         "la": num(d, "launch_angle")}
    return f, r


# What makes two pitches alike to the hitter: 1 / (feet, mph or inches)^2. Spot over the plate; spot, speed and shape; and spot
# 24 ft out with the speed, which is all he has when he decides.
LIKE_COLS = ["px", "pz", "velo", "dx", "dz", "hb", "ivb"]
LIKE = {"spot": [4, 4, 0, 0, 0, 0, 0], "pitch": [4, 4, 0.04, 0, 0, 0.02, 0.02], "early": [0, 0, 0.02, 4, 4, 0, 0]}
LOOSELY = [1, 1, 0.01, 0, 0, 0, 0]
ZONE_COLS = ["px", "pz", "velo", "hb", "ivb"]
ZONE = {"spot": [6, 6, 0, 0, 0], "pitch": [6, 6, 0.02, 0.01, 0.01]}
HERE = ["gap", "code", "ago", "n", "swings", "misses", "called", "balls", "fouls"]  # of the closest one, then of all, by likeness
EARLIER = ["gap", "n", "swings", "misses", "called"]


@nb.njit(parallel=True, cache=False)
def alike(first, Z, code, order, lo, hi, Zh, codeh, W):
    """Pitches like this one he has already seen: in this plate appearance (rows first..i), then in his earlier ones tonight
    (history rows order[lo:hi]). Counts are weighted by likeness."""
    n, kinds, here, earlier = len(first), len(W), 9, 5
    out = np.full((n, kinds * (here + earlier)), np.nan, np.float32)
    for i in nb.prange(n):
        for w in range(kinds):
            for tonight in range(2):
                a, b = (lo[i], hi[i]) if tonight else (first[i], i)
                if a >= b:
                    continue
                best, closest, total, of = 1e18, a, 0.0, np.zeros(8)
                for m in range(a, b):
                    j = order[m] if tonight else m
                    q = 0.0
                    for c in range(Z.shape[1]):
                        gap = Z[i, c] - (Zh[j, c] if tonight else Z[j, c])
                        if gap == gap:
                            q += W[w, c] * gap * gap
                    if q < best:
                        best, closest = q, j
                    k, o = np.exp(-q / 2), codeh[j] if tonight else code[j]
                    total += k
                    if o == o:
                        of[int(o)] += k
                swings = of[FOUL] + of[MISS] + of[TIP] + of[PLAY]
                if tonight:
                    out[i, kinds * here + w * earlier:kinds * here + (w + 1) * earlier] = np.array([np.sqrt(best), total, swings, of[MISS], of[CALLED]])
                else:
                    out[i, w * here:(w + 1) * here] = np.array(
                        [np.sqrt(best), code[closest], i - closest, total, swings, of[MISS], of[CALLED], of[BALL], of[FOUL]])
    return out


@nb.njit(parallel=True, cache=False)
def zone_habits(Z, two, lo, hi, Zh, twoh, swing, miss, W):
    """How often the hitter has swung at, and missed, pitches like this one this season: raw rates, and with as many strikes."""
    out = np.full((len(Z), 5), np.nan, np.float32)
    for i in nb.prange(len(Z)):
        if Z[i, 0] != Z[i, 0]:
            continue
        n = swings = misses = n2 = swings2 = 0.0
        for j in range(lo[i], hi[i]):
            q = 0.0
            for c in range(Z.shape[1]):
                q += W[c] * (Z[i, c] - Zh[j, c]) ** 2
            if q < 12:
                k = np.exp(-q / 2)
                n, swings, misses = n + k, swings + k * swing[j], misses + k * miss[j]
                if two[i] == twoh[j]:
                    n2, swings2 = n2 + k, swings2 + k * swing[j]
        out[i, 0], out[i, 3] = n, n2
        if n > 0.5:
            out[i, 1] = swings / n
        if swings > 0.5:
            out[i, 2] = misses / swings
        if n2 > 0.5:
            out[i, 4] = swings2 / n2
    return out


def type_codes(*frames):
    names = [d["pitch_type"].astype(object).fillna("NA") for d in frames]
    code = {t: i for i, t in enumerate(pd.unique(np.concatenate([n.to_numpy() for n in names])))}
    return code, [n.map(code).to_numpy(np.int64) for n in names]


def this_plate_appearance(d, f, r, kind):
    """The pitches before in the plate appearance: one, two and three back, the last of this type, and running counts."""
    n, pa, S = len(d), d["pa"].to_numpy(np.int64), Table()
    row = np.arange(n)
    first = np.maximum.accumulate(np.where(np.r_[True, pa[1:] != pa[:-1]], row, 0))
    pos = row - first

    def back(a, k):
        out = np.full(n, np.nan)
        at = np.flatnonzero(pos >= k)
        out[at] = a[at - k]
        return out

    def so_far(a):
        c = np.r_[0, np.cumsum(np.nan_to_num(a))]
        return c[row] - c[first]

    S["pos"] = pos.astype(float)
    for k in (1, 2, 3):
        for c in ("velo", "xb", "zn", "hb", "ivb"):
            before = back(f[c], k)
            S[f"d_{c}_{k}"] = f[c] - before
            if k < 3:
                S[f"l_{c}_{k}"] = before
        S[f"same_{k}"] = np.where(pos >= k, kind == back(kind, k), np.nan)
        for name, a in (("grp", f["grp"]), ("code", r["code"]), ("pball", f["pball"]), ("xsw", f["xsw"])):
            S[f"l_{name}_{k}"] = back(a, k)
        for name, a, b in (("plate", "px", "pz"), ("tunnel", "dx", "dz"), ("release", "rx", "rz")):  # feet apart
            S[f"{name}_{k}"] = np.hypot(f[a] - back(f[a], k), f[b] - back(f[b], k))
        # how far this pitch ends up from where it would, had it moved from the decision point like the one before
        T = back(f["left"], k)
        S[f"fool_x_{k}"] = f["px"] - (f["dx"] + f["dvx"] * T + back(f["ax"], k) * T**2 / 2)
        S[f"fool_z_{k}"] = f["pz"] - (f["dz"] + f["dvz"] * T + back(f["az"], k) * T**2 / 2)
        S[f"fool_t_{k}"] = f["time"] - back(f["time"], k)
    for c in ("bat", "len", "iy", "ix", "dir", "ang", "by", "ls", "la"):
        S[f"l_{c}"] = back(r[c], 1)
    S["d_arm"], S["d_spin"] = f["arm"] - back(f["arm"], 1), f["spin"] - back(f["spin"], 1)
    swing, out = r["swing"], (f["pball"] > 0.5).astype(float)
    for name, a in (("swings", swing), ("xsw", f["xsw"]), ("fouls", np.isin(r["code"], [FOUL, TIP])), ("misses", r["code"] == MISS),
                    ("called", r["code"] == CALLED), ("out", out), ("chases", out * swing), ("in", 1 - out), ("in_swings", (1 - out) * swing),
                    ("g0", f["grp"] == 0), ("g1", f["grp"] == 1), ("g2", f["grp"] == 2)):
        S[f"n_{name}"] = so_far(a)
    for c in ("velo", "xb", "zn"):
        S[f"m_{c}"] = f[c] - np.where(pos > 0, so_far(f[c]) / np.maximum(pos, 1), np.nan)
    by_type = pd.Series(row).groupby(pa * 64 + kind, sort=False)
    S["n_type"] = by_type.cumcount().to_numpy(float)
    last = by_type.shift(1).to_numpy()
    at = np.flatnonzero(np.isfinite(last))
    last = last[at].astype(int)
    for name, a in (("xb", f["xb"][at] - f["xb"][last]), ("zn", f["zn"][at] - f["zn"][last]), ("velo", f["velo"][at] - f["velo"][last]),
                    ("code", r["code"][last]), ("ago", at - last)):
        S[f"type_{name}"] = np.full(n, np.nan)
        S[f"type_{name}"][at] = a
    for name, of in (("swung", r["swing"] == 1), ("took", r["swing"] == 0), ("fouled", r["code"] == FOUL)):  # the last one he ...
        at = np.maximum.accumulate(np.where(of, row, -1))
        at = np.where(pos > 0, np.r_[-1, at[:-1]], -1)
        for c in ("px", "pz", "velo"):
            S[f"{name}_{c}"] = np.where(at >= first, f[c] - f[c][at], np.nan)
    speed = pd.Series(f["velo"]).groupby(pa)
    S["d_fastest"], S["d_slowest"] = f["velo"] - back(speed.cummax().to_numpy(), 1), f["velo"] - back(speed.cummin().to_numpy(), 1)
    return S


class Past:
    """Sums over the pitches of earlier plate appearances that share a key."""

    def __init__(self, history, pas):
        games = pd.concat([d[["game_date", "game_pk"]] for d in (history, pas)]).drop_duplicates().sort_values(["game_date", "game_pk"])
        order = pd.Series(np.arange(len(games)), index=games["game_pk"].to_numpy())
        self.game, self.game_now = (order.reindex(d["game_pk"].to_numpy()).to_numpy(np.int64) for d in (history, pas))
        self.when = self.game * 1000 + history["at_bat_index"].to_numpy(np.int64)
        self.now = self.game_now * 1000 + pas["at_bat_index"].to_numpy(np.int64)
        self.known = {}

    def rows(self, key, key_now):
        """(order, lo, hi): the earlier pitches with the key of row i are history rows order[lo[i]:hi[i]]"""
        tag = hash((key.tobytes(), key_now.tobytes()))
        if tag not in self.known:
            ids = np.unique(np.concatenate([key, key_now]), return_inverse=True)[1].astype(np.int64) * 10**8
            k, k_now = ids[:len(key)] + self.when, ids[len(key):]
            order = np.argsort(k, kind="stable")
            k = k[order]
            self.known[tag] = order, np.searchsorted(k, k_now), np.searchsorted(k, k_now + self.now)
        return self.known[tag]

    def sums(self, key, key_now, cols, last_n=None):
        """(one array of sums per column, row of the latest of those pitches or -1)"""
        order, lo, hi = self.rows(key, key_now)
        latest = np.where(hi > lo, order[np.maximum(hi - 1, 0)], -1)
        if last_n:
            lo = np.maximum(lo, hi - last_n)
        out = []
        for c in cols:
            s = np.r_[0, np.cumsum(np.nan_to_num(np.asarray(c, float)[order]))]
            out.append(s[hi] - s[lo])
        return out, latest


def league(d):
    """League rates that the habits of players with few pitches are pulled to."""
    f, r = describe(d)
    known, out = np.isfinite(f["grp"]), f["pball"] > 0.5
    rate = lambda a, m: float(np.mean(a[m]))
    usual_swing = {c: float(np.nanmean(r[c])) for c in ("iy", "ix", "dir", "ang", "tilt", "bat", "len")}
    return {"swing": usual_swing, "in": rate(r["swing"], known & ~out), "out": rate(r["swing"], known & out), "miss": rate(r["code"] == MISS, known & (r["swing"] == 1)),
            "first": rate(r["swing"], known & (d["pitch_number"] == 1).to_numpy()),
            "type": d["pitch_type"].astype(object).fillna("NA").value_counts(normalize=True).to_dict(),
            "expect": [float(np.mean(f["grp"] == g)) for g in range(3)] + [float(np.nansum(f[c]) / len(d)) for c in ("velo", "xb", "zn", "pball")]}


def features(pas, history, past, f, r, h, hr, prior):
    """(reference inputs, sequence inputs), each a dict of arrays."""
    names, (kind_h, kind) = type_codes(history, pas)
    S = this_plate_appearance(pas, f, r, kind)
    n, one = len(pas), np.ones(len(history))
    grp_h, grp = (np.nan_to_num(a["grp"], nan=3).astype(np.int64) for a in (h, f))
    bat_h, bat = history["batter"].to_numpy(np.int64), pas["batter"].to_numpy(np.int64)
    pit_h, pit = history["pitcher"].to_numpy(np.int64), pas["pitcher"].to_numpy(np.int64)
    vs_h, vs = (d["pitcher"].to_numpy(np.int64) * 2 + (d["stand"] == "R").to_numpy(int) for d in (history, pas))
    when_h, when = (np.where(d["strikes"] == 2, 2, np.where(d["balls"] > d["strikes"], 1, 0)) for d in (history, pas))

    A = Table()
    for c in f:
        A[c] = f[c]
    A["same_side"] = (pas["stand"] == pas["p_throws"]).to_numpy(float)
    for c in ("balls", "strikes", "outs", "runners", "inning", "bat_lead", "times_through", "prior_pa"):
        A[c] = num(pas, c)

    # the hitter's tendencies: raw rates of swinging and missing, this season
    known, out, swing = np.isfinite(h["grp"]) * 1.0, (h["pball"] > 0.5) * 1.0, hr["swing"]
    miss = (hr["code"] == MISS) * 1.0

    def rate(key, key_now, hits, chances, mean, weight, last_n=None):
        (a, b), _ = past.sums(key, key_now, [hits * chances, chances], last_n)
        return (a + weight * mean) / (b + weight)

    for name, hits, chances, mean in (("in", swing, (1 - out) * known, prior["in"]), ("out", swing, out * known, prior["out"]),
                                      ("miss", miss, swing * known, prior["miss"])):
        A[f"h_{name}"] = rate(bat_h, bat, hits, chances, mean, 60)
        A[f"h_{name}_grp"] = rate(bat_h * 4 + grp_h, bat * 4 + grp, hits, chances, mean, 60)
        if name != "miss":
            A[f"h_{name}_lately"] = rate(bat_h, bat, hits, chances, mean, 30, 150)
    A["h_first"] = rate(bat_h, bat, swing, (history["pitch_number"] == 1).to_numpy() * known, prior["first"], 40)

    Z, Zh = (np.stack([a[c] for c in ZONE_COLS], 1).astype(F) for a in (f, h))
    order, lo, hi = past.rows(bat_h, bat)
    two_h, two = ((d["strikes"] == 2).to_numpy() for d in (history, pas))
    sorted_h = [a[order] for a in (np.nan_to_num(Zh, nan=1e6), two_h, swing, miss)]
    for name, W in ZONE.items():
        t = zone_habits(Z, two, lo, hi, *sorted_h, np.array(W, F))
        for i, c in enumerate(("n", "swing", "miss", "n_now", "swing_now")):
            A[f"zone_{name}_{c}"] = t[:, i]

    # the pitcher's habits: how often he throws this type, to this side, in this kind of count, and after the pitch before
    def share(key, key_now, mean):
        (a,), _ = past.sums(key * 32 + kind_h, key_now * 32 + kind, [one])
        (b,), _ = past.sums(key, key_now, [one])
        return (a + 20 * mean) / (b + 20), b

    pa_h, pa = history["game_pk"].to_numpy(np.int64) * 1000 + history["at_bat_index"].to_numpy(np.int64), pas["pa"].to_numpy(np.int64)
    mean = np.array([prior["type"].get(t, 1e-3) for t in names])[kind]
    for key, key_now in ((pit_h, pit), (vs_h, vs), (vs_h * 3 + when_h, vs * 3 + when)):
        mean, seen = share(key, key_now, mean)
    A["mix"], A["mix_n"] = mean, seen
    S["after"], _ = share(vs_h * 32 + previous(pa_h, kind_h, 31), vs * 32 + previous(pa, kind, 31), mean)
    S["after_vs_mix"] = np.log(S["after"] / mean)
    for c in ("xb", "zn", "velo", "hb", "ivb", "dx", "dz", "rx", "rz", "ext"):
        (a, b), _ = past.sums(vs_h * 32 + kind_h, vs * 32 + kind, [h[c], np.isfinite(h[c])])
        A[f"usual_{c}"] = f[c] - np.where(b >= 5, a / np.maximum(b, 1), np.nan)

    # what he throws in this count, and after the last pitch, before we know which pitch this is
    cols = [grp_h == g for g in range(3)] + [h[c] for c in ("velo", "xb", "zn", "pball")] + [one]
    count_h, count = (d["balls"].to_numpy(np.int64) * 3 + d["strikes"].to_numpy(np.int64) for d in (history, pas))
    mean = np.repeat(np.array(prior["expect"])[:, None], n, 1)
    for name, key, key_now in (("", pit_h, pit), ("side", vs_h, vs), ("count", vs_h * 12 + count_h, vs * 12 + count),
                               ("last", (vs_h * 3 + when_h) * 4 + previous(pa_h, grp_h, 3), (vs * 3 + when) * 4 + previous(pa, grp, 3))):
        s = np.stack(past.sums(key, key_now, cols)[0])
        expect = (s[:-1] + 15 * (side if name == "last" else mean)) / (s[-1] + 15)
        mean = expect
        if name == "side":
            side = expect
        if name:
            for c, a in zip(("g0", "g1", "g2", "velo", "xb", "zn", "pball"), expect):
                (S if name == "last" else A)[f"expect_{name}_{c}"] = a

    # the pitches the hitter saw lately, from anyone
    def compared(D, name, key, key_now, last_n):
        s, _ = past.sums(key, key_now, [grp_h == g for g in range(3)] + [h["velo"], h["xb"], h["zn"], one], last_n)
        m = np.where(s[-1] > 0, s[-1], np.nan)
        D[f"{name}_share"] = np.where(grp < 3, np.stack(s[:3])[np.minimum(grp, 2), np.arange(n)] / m, np.nan)
        for c, a in zip(("velo", "xb", "zn"), s[3:6]):
            D[f"{name}_{c}"] = f[c] - a / m

    compared(A, "lately", bat_h, bat, 60)
    compared(A, "season", bat_h, bat, 300)

    # tonight: what the hitters before him saw, what he saw, and what he did with it
    tonight_h, tonight = past.game * 5000 + pit_h, past.game_now * 5000 + pit
    compared(S, "just", tonight_h, tonight, 12)
    compared(S, "tonight", tonight_h, tonight, None)
    (A["pitches"],), _ = past.sums(tonight_h, tonight, [one])
    (A["type_tonight"],), _ = past.sums(tonight_h * 32 + kind_h, tonight * 32 + kind, [one])
    duel_h, duel = bat_h * 5000 + pit_h, bat * 5000 + pit
    (S["seen_him"],), _ = past.sums(duel_h, duel, [one])
    (S["seen_group"],), _ = past.sums(duel_h * 4 + grp_h, duel * 4 + grp, [one])
    his_h, his = past.game * 5000 + bat_h, past.game_now * 5000 + bat
    first = (history["pitch_number"] == 1).to_numpy() * 1.0
    (a, b, S["his_n"], S["his_swings"], S["his_out"], S["his_chases"]), last = past.sums(
        his_h, his, [first * swing, first, one, swing, out * known, out * known * swing])
    S["his_first_swing"] = np.where(b > 0, a / np.maximum(b, 1), np.nan)
    (S["his_type_n"], S["his_type_swings"], S["his_type_misses"]), last_type = past.sums(his_h * 32 + kind_h, his * 32 + kind, [one, swing, miss])
    for name, at in (("his_last", last), ("his_type", last_type)):
        for c in ("xb", "zn", "velo"):
            S[f"{name}_{c}"] = np.where(at >= 0, f[c] - h[c][at], np.nan)
        S[f"{name}_code"] = np.where(at >= 0, hr["code"][at], np.nan)
    S["his_last_same"] = np.where(last >= 0, kind_h[last] == kind, np.nan)
    first = np.maximum.accumulate(np.where(np.r_[True, pa[1:] != pa[:-1]], np.arange(n), 0))
    Z, Zh = (np.stack([a[c] for c in LIKE_COLS], 1) for a in (f, h))
    t = alike(first, Z, r["code"], *past.rows(his_h, his), Zh, hr["code"], np.array(list(LIKE.values()), float))
    for i, c in enumerate([f"like_{k}_{c}" for k in LIKE for c in HERE] + [f"his_like_{k}_{c}" for k in LIKE for c in EARLIER]):
        S[c] = t[:, i]
    return A, S


# ---------------------------------------------------------------- the hitter's guess, his timing, his answers to sequences

LOOK_COLS, LOOK = ["dx", "dz", "velo", "dvx", "dvz"], np.array([25, 25, 0.16, 1 / 16, 1 / 16], F)  # at the decision point
END_COLS, END = ["px", "pz", "velo", "hb", "ivb"], np.array([6.25, 6.25, 1 / 9, 1 / 36, 1 / 36], F)  # over the plate
ANSWER = np.array([4, 4, 1 / 36, 0.01, 0.01], F)
BELIEF = [f"{who}_{c}" for who in ("season_guess", "tonight_guess") for c in ("n", "x", "z", "same", "velo")] + [
    "rare", "rare_count", "rare_after", "rare_spot", "rare_spot_count", "rare_spot_after", "rare_type", "rare_type_count", "rare_type_after",
    "rare_mix", "guess_shift_x", "guess_shift_z", "guess_shift_same"]
BELIEF_SEQUENCE = {c for c in BELIEF if c.startswith(("tonight", "guess")) or c.endswith("after")}
ANSWERS = ["answer_n", "answer_result", "answer_group", "answer_miss_result", "answer_miss_group", "near_swing", "near_swing_now", "near_miss"]


@nb.njit(parallel=True, cache=False)
def belief(E, L, kind, cls, before, lo, hi, Eh, Lh, kindh, clsh, beforeh, first, night, tonight, WE, WL):
    """Where the hitter should think this pitch ends, and what it is, from its look at the decision point and what the pitcher has
    thrown: over the season, and with the pitches he saw himself tonight counting far more. Then how rare the pitch is for this
    pitcher: overall, in this kind of count, and after the pitch before (type, spot and speed; spot; type)."""
    out = np.full((len(E), 23), np.nan, np.float32)
    for i in nb.prange(len(E)):
        if E[i, 0] != E[i, 0]:
            continue
        acc, tot, near, spot, typ = np.zeros((2, 5)), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
        for j in range(lo[i], hi[i]):
            if Eh[j, 0] != Eh[j, 0]:
                continue
            q = ql = qa = 0.0
            for c in range(5):
                q += WE[c] * (E[i, c] - Eh[j, c]) ** 2
                qa += WL[c] * (L[i, c] - Lh[j, c]) ** 2
                if c == 1:
                    ql = qa
            count = cls[i] == clsh[j]
            after = count and before[i] == beforeh[j]
            ka, kl = np.exp(-qa / 2) if qa < 18 else 0.0, np.exp(-ql / 2) if ql < 18 else 0.0
            for s in range(3):
                if s == 0 or (s == 1 and count) or (s == 2 and after):
                    tot[s] += 1
                    near[s] += ka
                    spot[s] += kl
                    typ[s] += kindh[j] == kind[i]
            if q < 18:
                k = np.exp(-q / 2) * (1.0 if count else 0.5)
                for r in range(2):
                    w = k * 25 if r == 1 and night[j] == tonight[i] else k
                    acc[r, 0] += w
                    acc[r, 1] += w * Lh[j, 0]
                    acc[r, 2] += w * Lh[j, 1]
                    acc[r, 3] += w * (kindh[j] == kind[i])
                    acc[r, 4] += w * Lh[j, 2]
        for j in range(first[i], i):  # this plate appearance, the latest most
            if E[j, 0] != E[j, 0]:
                continue
            q = 0.0
            for c in range(5):
                q += WE[c] * (E[i, c] - E[j, c]) ** 2
            if q < 18:
                acc[1] += np.exp(-q / 2) * 50 * 0.8 ** (i - 1 - j) * np.array([1.0, L[j, 0], L[j, 1], kind[j] == kind[i], L[j, 2]])
        for r in range(2):
            a = acc[r, 0]
            out[i, r * 5] = np.log(a + 0.01)
            if a > 1e-3:
                out[i, r * 5 + 1:r * 5 + 5] = np.array([L[i, 0] - acc[r, 1] / a, L[i, 1] - acc[r, 2] / a, acc[r, 3] / a, L[i, 2] - acc[r, 4] / a])
        if tot[0] >= 30:
            for u, (a, base, pull) in enumerate(((near, 0.02, 30.0), (spot, 0.05, 30.0), (typ, 0.3, 15.0))):
                p0 = (a[0] + base) / (tot[0] + 1)
                p1 = (a[1] + pull * p0) / (tot[1] + pull)
                p2 = (a[2] + pull * p1) / (tot[2] + pull)
                out[i, 10 + 3 * u], out[i, 11 + 3 * u], out[i, 12 + 3 * u] = np.log(p0), np.log(p1 / p0), np.log(p2 / p1)
            out[i, 19] = out[i, 10] - out[i, 13] - out[i, 16]
        for c in range(3):
            out[i, 20 + c] = out[i, 6 + c] - out[i, 1 + c]
    return out


@nb.njit(parallel=True, cache=False)
def answers(L, two, res, grp, lo, hi, Lh, twoh, resh, grph, swing, miss, W):
    """How much more often this hitter swings at (and misses) pitches near this one after the same result, or the same kind of
    pitch, than he does otherwise; raw rates this season."""
    out = np.full((len(L), 8), np.nan, np.float32)
    for i in nb.prange(len(L)):
        if L[i, 0] != L[i, 0]:
            continue
        t, s, w = np.zeros(4), np.zeros(4), np.zeros(4)
        for j in range(lo[i], hi[i]):
            q = 0.0
            for c in range(5):
                q += W[c] * (L[i, c] - Lh[j, c]) ** 2
            if q < 14:
                k, same = np.exp(-q / 2), two[i] == twoh[j]
                for u in range(4):
                    if u == 0 or (u == 1 and same and res[i] == resh[j]) or (u == 2 and grp[i] == grph[j]) or (u == 3 and same):
                        t[u] += k
                        s[u] += k * swing[j]
                        w[u] += k * miss[j]
        b, mb = (s[0] + 1.5) / (t[0] + 3), (w[0] + 0.5) / (s[0] + 2)
        b3 = (s[3] + 4 * b) / (t[3] + 4)
        out[i] = np.array([t[1], (s[1] + 4 * b3) / (t[1] + 4) - b3, (s[2] + 4 * b) / (t[2] + 4) - b, (w[1] + 3 * mb) / (s[1] + 3) - mb,
                           (w[2] + 3 * mb) / (s[2] + 3) - mb, b, b3, mb], np.float32)
    return out


@nb.njit(parallel=True, cache=False)
def zone_tonight(P, lo, hi, order, Ph, code, pcs):
    """The umpire's calls so far tonight near this spot: how many, and called strikes beyond what PLV expected."""
    out = np.full((len(P), 2), np.nan, np.float32)
    for i in nb.prange(len(P)):
        if P[i, 0] != P[i, 0]:
            continue
        n = more = 0.0
        for m in range(lo[i], hi[i]):
            j = order[m]
            if code[j] == BALL or code[j] == CALLED:
                q = ((P[i, 0] - Ph[j, 0]) ** 2 + (P[i, 1] - Ph[j, 1]) ** 2) / 0.35**2
                if q < 18:
                    k = np.exp(-q / 2) * pcs[j] * (1 - pcs[j]) * 4
                    n += k
                    more += k * (code[j] - pcs[j])
        out[i, 0], out[i, 1] = n, more / (n + 1)
    return out


def previous(pa, a, none):
    """a one pitch back in the plate appearance"""
    return np.where(np.r_[True, pa[1:] != pa[:-1]], none, np.r_[none, a[:-1]])


def more_features(pas, history, past, f, r, h, hr, prior, A, S):
    """Adds the hitter's guess, his answers to sequences and his timing to the reference (A) and sequence (S) inputs."""
    _, (kind_h, kind) = type_codes(history, pas)
    grp_h, grp = (np.nan_to_num(a["grp"], nan=3).astype(np.int64) for a in (h, f))
    bat_h, bat = history["batter"].to_numpy(np.int64), pas["batter"].to_numpy(np.int64)
    vs_h, vs = (d["pitcher"].to_numpy(np.int64) * 2 + (d["stand"] == "R").to_numpy(int) for d in (history, pas))
    pa_h, pa = history["game_pk"].to_numpy(np.int64) * 1000 + history["at_bat_index"].to_numpy(np.int64), pas["pa"].to_numpy(np.int64)
    row = np.arange(len(pas))
    first = np.maximum.accumulate(np.where(np.r_[True, pa[1:] != pa[:-1]], row, 0))
    cls_h, cls = (np.where(d["strikes"] == 2, 2, np.where(d["balls"] > d["strikes"], 1, 0)).astype(np.int64) + 3 * (d["balls"].to_numpy() == 3)
                  for d in (history, pas))
    his_h, his = past.game * 5000 + bat_h, past.game_now * 5000 + bat

    (E, Eh), (L, Lh) = ([np.stack([a[c] for c in cols], 1).astype(F) for a in (f, h)] for cols in (LOOK_COLS, END_COLS))
    order, lo, hi = past.rows(vs_h, vs)
    sorted_h = [a[order] for a in (Eh, Lh, kind_h, cls_h, previous(pa_h, kind_h, 99))]
    t = belief(E, L, kind, cls, previous(pa, kind, 99), lo, hi, *sorted_h, first, his_h[order], his, LOOK, END)
    for i, c in enumerate(BELIEF):
        (S if c in BELIEF_SEQUENCE else A)[c] = t[:, i]

    def result(code):
        return np.where(np.isnan(code), 9, np.where(np.isin(code, [FOUL, TIP]), 2, np.where(np.isin(code, [BALL, CALLED, MISS]), code, 5))).astype(np.int64)

    two_h, two = ((d["strikes"] == 2).to_numpy() for d in (history, pas))
    order, lo, hi = past.rows(bat_h, bat)
    sorted_h = [a[order] for a in (np.nan_to_num(Lh, nan=1e6), two_h, previous(pa_h, result(hr["code"]), 8), previous(pa_h, grp_h, 7), hr["swing"],
                                   (hr["code"] == MISS) * 1.0)]
    t = answers(L, two, previous(pa, result(r["code"]), 8), previous(pa, grp, 7), lo, hi, *sorted_h, ANSWER)
    for i, c in enumerate(ANSWERS):
        (A if c.startswith("near") else S)[c] = t[:, i]

    P, Ph = np.stack([num(pas, "plate_x"), f["zn"] * 1.8], 1), np.nan_to_num(np.stack([num(history, "plate_x"), h["zn"] * 1.8], 1), nan=1e6)
    pcs = h["pcs"] / (h["pcs"] + h["pball"])
    order, lo, hi = past.rows(past.game, past.game_now)
    t = zone_tonight(P, lo, hi, order, Ph, np.where(np.isfinite(pcs), np.nan_to_num(hr["code"], nan=-1), -1.0), np.nan_to_num(pcs))
    A["umpire_n"], A["umpire"] = t[:, 0], t[:, 1]

    # timing: the shape of his last swing, and of tonight's, against his usual one for that kind of pitch
    self = Past(history, history)
    for c in ("iy", "ix", "dir", "ang", "tilt", "bat", "len"):
        limit = {"dir": 60, "ang": 50}.get(c, np.inf)
        v, v_now = (np.where(np.abs(a[c]) < limit, a[c], np.nan) for a in (hr, r))
        seen = np.isfinite(v)

        def usual(p, key, key_now):
            (a, b), _ = p.sums(key, key_now, [v, seen])
            (a4, b4), _ = p.sums(key * 4 + grp_h, key_now * 4 + (grp_h if p is self else grp), [v, seen])
            return (a4 + 10 * (a + 10 * prior["swing"][c]) / (b + 10)) / (b4 + 10)

        A[f"bat_{c}"] = now = usual(past, bat_h, bat)
        off = v - usual(self, bat_h, bat_h)
        (a, b), _ = past.sums(his_h, his, [off, seen])
        S[f"swings_{c}"] = np.where(b > 0, a / np.maximum(b, 1), np.nan)
        off = v_now - now
        at = np.r_[-1, np.maximum.accumulate(np.where(np.isfinite(off), row, -1))[:-1]]
        S[f"swing_{c}"] = np.where(at >= first, off[at], np.nan)
    at = np.r_[-1, np.maximum.accumulate(np.where(r["swing"] == 1, row, -1))[:-1]]
    had = at >= first
    S["swing_ago"], S["swing_code"] = np.where(had, row - at, np.nan), np.where(had, r["code"][at], np.nan)
    for c in ("velo", "px", "pz", "hb", "ivb", "time"):
        S[f"swing_d_{c}"] = np.where(had, f[c] - f[c][at], np.nan)

    # angles of approach to the plate and out of the hand, and their change from the pitches before
    side, vy = np.where((pas["stand"] == "R").to_numpy(), 1.0, -1.0), num(pas, "vy0")
    end = -(vy + num(pas, "ay") * f["time"])
    angles = {"drop": (num(pas, "vz0") + f["az"] * f["time"]) / end, "sweep": (num(pas, "vx0") * side + f["ax"] * f["time"]) / end,
              "drop_out": num(pas, "vz0") / -vy, "sweep_out": num(pas, "vx0") * side / -vy}
    for c, a in angles.items():
        A[c] = a = np.degrees(np.arctan(a))
        for k in (1, 2):
            S[f"d_{c}_{k}"] = np.where(row - first >= k, a - a[np.maximum(row - k, 0)], np.nan)

    # how his last plate appearance tonight ended
    end = history["events"].astype(object).map({"strikeout": 1, "walk": 2, "single": 3, "double": 3, "triple": 3, "home_run": 4, "field_out": 5})
    _, last = past.sums(his_h, his, [])
    for c, a in (("event", end.fillna(0).to_numpy(float)), ("ls", hr["ls"]), ("la", hr["la"]), ("length", num(history, "pitch_number"))):
        S[f"last_pa_{c}"] = np.where(last >= 0, a[last], np.nan)


# ---------------------------------------------------------------- what surprised in the pitches before

@nb.njit(parallel=True, cache=False)
def surprises_so_far(first, Z, grp, E, W):
    """What the surprises E (swing, call, miss: what he did less what was expected of that pitch) of the pitches before in the plate
    appearance say of this one: the last three, their sums, the sums weighted by likeness (one per row of W), over the same and the
    other kinds of pitch, and swing and miss surprises times how far this pitch is from that one (across, up, faster)."""
    n, kinds = len(Z), len(W)
    out = np.zeros((n, 24 + 3 * kinds), np.float32)
    for i in nb.prange(n):
        for j in range(first[i], i):
            near = np.empty(kinds)
            for w in range(kinds):
                q = 0.0
                for c in range(Z.shape[1]):
                    gap = Z[i, c] - Z[j, c]
                    if gap == gap:
                        q += W[w, c] * gap * gap
                near[w] = np.exp(-q / 2)
            for c in range(3):
                if i - j <= 3:
                    out[i, 3 * (i - j - 1) + c] = 2 * E[j, c]
                out[i, 9 + c] += E[j, c]
                out[i, (12 if grp[i] == grp[j] else 15) + c] += E[j, c]
                for w in range(kinds):
                    out[i, 24 + 3 * w + c] += 2 * near[w] * E[j, c]
            for c, unit in ((0, 1.0), (1, 1.0), (2, 8.0)):
                gap = (Z[i, c] - Z[j, c]) / unit
                if gap == gap:
                    gap = max(-2.0, min(2.0, gap))
                    out[i, 18 + c] += E[j, 0] * gap
                    out[i, 21 + c] += E[j, 2] * gap
    return out


def surprises(f, r, z):
    """Swing, called strike if taken, miss if swung at: what happened to each pitch less what the reference expected of it."""
    swing = r["swing"]
    E = np.stack([swing - sigmoid(z["swing"]), (1 - swing) * ((r["code"] == CALLED) - sigmoid(z["call"])),
                  swing * ((r["code"] == MISS) - sigmoid(z["miss"]))], 1)
    return np.where((np.isfinite(f["grp"]) & np.isfinite(r["code"]))[:, None], E, 0).astype(F)


# ---------------------------------------------------------------- what to expect before the pitch

KNOWN = ["same_side", "balls", "strikes", "outs", "runners", "inning", "bat_lead", "times_through", "prior_pa", "h_in", "h_out", "h_miss",
         "h_in_lately", "h_out_lately", "h_first", "pitches"]
KNOWN_SEQUENCE = ["pos", "his_n", "his_swings", "his_out", "his_chases", "his_first_swing", "his_last_code", "seen_him"]
SHAPE = {"velo": (89, 6), "px": (0, 0.8), "zn": (0.4, 0.5), "pball": (0.35, 0.38), "hb": (0, 10), "ivb": (7, 8.5)}


def tonight_so_far(pas, history, past, f, h):
    """The pitcher's mix and spots tonight: to everyone, lately, and to this hitter."""
    grp = np.nan_to_num(h["grp"], nan=3)
    pit_h, pit = history["pitcher"].to_numpy(np.int64), pas["pitcher"].to_numpy(np.int64)
    bat_h, bat = history["batter"].to_numpy(np.int64), pas["batter"].to_numpy(np.int64)
    key_h, key = past.game * 5000 + pit_h, past.game_now * 5000 + pit
    cols, out = [grp == 0, grp == 1, grp == 2, h["velo"], h["px"], h["zn"], h["pball"], np.ones(len(h["velo"]))], Table()
    for name, k_h, k, last_n in (("all", key_h, key, None), ("lately", key_h, key, 15), ("him", key_h * 2000 + bat_h, key * 2000 + bat, None)):
        s, _ = past.sums(k_h, k, cols, last_n)
        for c, a in zip(("g0", "g1", "g2", "velo", "px", "zn", "pball"), s):
            out[f"mix_{name}_{c}"] = a / np.maximum(s[-1], 1)
        out[f"mix_{name}_n"] = np.log1p(s[-1])
    return out


def shapes(f):
    """The pitch as the expectation net predicts it: group, then speed, spot, ball chance and movement, scaled."""
    return np.stack([f["grp"] == g for g in range(3)] + [np.clip(np.nan_to_num((f[c] - m) / s), -4, 4) for c, (m, s) in SHAPE.items()], 1).astype(F)


def shares(o):
    p = np.exp(o[:, :3] - o[:, :3].max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def fit_expectation(X, Y):
    scale = Scale(X)
    rows = np.flatnonzero(np.isfinite(X[:, 0]) & (Y[:, :3].sum(1) > 0))

    def loss(o, r):
        y = Y[rows[r]]
        return np.concatenate([shares(o) - y[:, :3], o[:, 3:] - y[:, 3:]], 1)

    return vars(scale), train_net(scale(X), rows, None, loss, 9, epochs=2, width=128, drop=0.1, decay=0.1).weights()


def surprise(X, Y, model):
    """What the net expected, how sure it was, and how far the pitch was from it."""
    scale, net = model
    o = predict([net], Scale(saved=scale)(X), np.arange(len(X)), None)
    p = shares(o)
    own = (p * Y[:, :3]).sum(1)
    return np.concatenate([np.log(own + 1e-3)[:, None], -(p * np.log(p + 1e-9)).sum(1)[:, None], p, o[:, 3:], Y[:, 3:] - o[:, 3:]], 1).astype(F)


# ---------------------------------------------------------------- neural net

UNIT = 40  # inputs are kept as whole 40ths in a byte


@nb.njit(parallel=True, cache=False)
def rescale(X, Q, G, gaps, code_col, code_val):
    n, m, k = len(X), X.shape[1], Q.shape[1]
    out = np.zeros((n, m + len(gaps) + len(code_col)), np.int8)
    for i in nb.prange(n):
        for c in range(m):
            x, q = X[i, c], Q[c]
            if x != x:
                continue
            if x <= q[0]:
                g = G[c, 0]
            elif x >= q[k - 1]:
                g = G[c, k - 1]
            else:
                lo, hi = 0, k - 1
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if q[mid] <= x:
                        lo = mid
                    else:
                        hi = mid
                w = (x - q[lo]) / (q[hi] - q[lo]) if q[hi] > q[lo] else 0.5
                g = G[c, lo] * (1 - w) + G[c, hi] * w
            out[i, c] = int(round(max(-127.0, min(127.0, g * UNIT))))
        for a in range(len(gaps)):
            out[i, m + a] = UNIT if X[i, gaps[a]] != X[i, gaps[a]] else 0
        for a in range(len(code_col)):
            out[i, m + len(gaps) + a] = UNIT if X[i, code_col[a]] == code_val[a] else 0
    return out


class Scale:
    """Net inputs: every column halfway between standard and normal scores, a flag for each pattern of gaps, and results one-hot."""

    def __init__(self, X=None, codes=(), saved=None):
        if saved:  # what vars() gave
            self.__dict__.update(saved)
            return
        X = X[np.sort(np.random.default_rng(0).choice(len(X), min(len(X), 60_000), replace=False))]
        self.Q, self.G = np.zeros((2, X.shape[1], 65), F)
        gaps = {}
        for c in range(X.shape[1]):
            v = X[:, c][np.isfinite(X[:, c])]
            if len(v) < 0.997 * len(X):
                gaps.setdefault(np.isfinite(X[:, c]).tobytes(), c)
            if len(v) >= 50:
                q, v = np.quantile(v, np.linspace(0.002, 0.998, 65)), np.sort(v)
                rank = (np.searchsorted(v, q, "left") + np.searchsorted(v, q, "right")) / 2 / len(v)
                z = np.clip((q - v.mean()) / (v.std() + 1e-9), -3, 3)
                self.Q[c], self.G[c] = q, (ndtri(np.clip(rank, 0.002, 0.998)) + z) / 2
        self.gaps = np.array(list(gaps.values()), np.int64)
        pairs = [(c, v) for c in codes for v in (0, 1, 2, 3, 4, 5, 7)]
        self.code_col, self.code_val = np.array([c for c, _ in pairs], np.int64), np.array([v for _, v in pairs], F)

    def columns(self, of, n):
        """Net inputs that come from the columns in of, and any past the first n (the offsets)."""
        source = np.r_[np.arange(self.Q.shape[0]), self.gaps, self.code_col]
        return np.flatnonzero(np.isin(source, of) | (source >= n))

    def __call__(self, X):
        return rescale(X, self.Q, self.G, self.gaps, self.code_col, self.code_val)


# what an earlier pitch looks like to the net: the pitch, the count, what came of it; then its differences from the pitch now
PITCH = {"px": (0, 0.8), "zn": (0.4, 0.5), "velo": (89, 6), "hb": (0, 10), "ivb": (7, 8.5), "dx": (0, 0.8), "dz": (3.5, 0.8), "rx": (0, 2),
         "rz": (5.7, 0.6), "pball": (0.35, 0.38), "xsw": (0.48, 0.32), "pmiss": (0.12, 0.1), "pcs": (0.17, 0.21)}
SWING = {"iy": (30, 11), "ix": (37, 7), "dir": (0, 20), "ang": (9, 12), "tilt": (32, 7), "bat": (69, 9), "len": (7.2, 1), "by": (3, 3),
         "ls": (82, 15), "la": (17, 33)}
N_PITCH, N_NOW = len(PITCH), len(PITCH) + 5
HERE_MOST = 8  # tokens kept of this plate appearance
N_SURPRISE = 7  # three surprises and what the reference expected: swing, call, miss, in play
N_TOKEN = N_NOW + 7 + len(SWING) + 2 + N_SURPRISE + N_PITCH + 4 + N_NOW + 6


def token_base(d, f, r):
    X = [np.clip(np.nan_to_num((f[c] - m) / s), -5, 5) for c, (m, s) in PITCH.items()]
    X += [f["grp"] == g for g in range(3)] + [num(d, "balls") / 2, num(d, "strikes")]
    X += [r["code"] == k for k in (BALL, CALLED, FOUL, MISS, TIP, PLAY)] + [r["swing"] == 1]
    for c, (m, s) in SWING.items():
        v = np.where(np.abs(r[c]) < {"dir": 60, "ang": 50}.get(c, np.inf), r[c], np.nan)
        X.append(np.clip(np.nan_to_num((v - m) / s), -4, 4))
    X += [np.isfinite(r["iy"]), np.isfinite(r["ls"])]
    return np.stack([np.asarray(x, F) for x in X], 1)


@nb.njit(nogil=True, cache=False)
def write_tokens(P, H, kind, kindh, rows, first, lo, hi, order, most, start, T):
    c = 0
    for q in range(len(rows)):
        i = rows[q]
        start[q] = c
        for here in (False, True):
            v = i if here else hi[i]
            for m in range(max(first[i], v - HERE_MOST) if here else max(lo[i], v - most), v):
                j = m if here else order[m]
                Q, t, k = P if here else H, T[c], P.shape[1]
                t[:k] = Q[j]
                for z in range(N_PITCH):
                    t[k + z] = P[i, z] - Q[j, z]
                k += N_PITCH
                t[k] = np.sqrt((P[i, 0] - Q[j, 0]) ** 2 + (P[i, 1] - Q[j, 1]) ** 2) - 1  # over the plate
                t[k + 1] = np.sqrt((P[i, 5] - Q[j, 5]) ** 2 + (P[i, 6] - Q[j, 6]) ** 2) - 1  # at the decision point
                t[k + 2] = abs(P[i, 2] - Q[j, 2]) - 1  # speed
                t[k + 3] = np.sqrt((P[i, 3] - Q[j, 3]) ** 2 + (P[i, 4] - Q[j, 4]) ** 2) - 1  # movement
                k += 4
                t[k:k + N_NOW] = P[i, :N_NOW]
                k += N_NOW
                t[k], t[k + 1], t[k + 2] = here, here and v - m == 1, here and v - m == 2
                t[k + 3], t[k + 4] = 2 / (1 + v - m), (v - m) / 10
                t[k + 5] = kind[i] == (kind[j] if here else kindh[j])
                c += 1
    start[len(rows)] = c


class Tokens:
    """The earlier pitches each pitch is set beside: this plate appearance and the hitter's earlier ones tonight, the latest of each."""

    def __init__(self, pas, history, past, f, r, h, hr):
        self.P = token_base(pas, f, r)
        self.H = self.P if pas is history else token_base(history, h, hr)
        bat_h, bat = history["batter"].to_numpy(np.int64), pas["batter"].to_numpy(np.int64)
        self.order, self.lo, self.hi = past.rows(past.game * 5000 + bat_h, past.game_now * 5000 + bat)
        _, (self.kindh, self.kind) = type_codes(history, pas)
        pa, row = pas["pa"].to_numpy(np.int64), np.arange(len(pas))
        self.first = np.maximum.accumulate(np.where(np.r_[True, pa[1:] != pa[:-1]], row, 0))
        self.f, self.r = {c: f[c] for c in ("grp", *LIKE_COLS)}, {c: r[c] for c in ("swing", "code")}

    def surprise(self, z):
        """Adds to each pitch of the plate appearance what the reference (z) expected of it and what surprised, and returns the
        inputs made of the surprises so far."""
        E = surprises(self.f, self.r, z)
        expected = np.stack([np.clip(z[k] + shift, -3, 3) / 2 for k, shift in (("swing", 0), ("call", 1.5), ("miss", 1.5), ("inplay", 0))], 1)
        self.H = np.concatenate([self.H, np.zeros((len(self.H), N_SURPRISE), F)], 1)
        self.P = np.concatenate([self.P, 2 * E, expected.astype(F)], 1)
        Z, W = np.stack([self.f[c] for c in LIKE_COLS], 1), np.array([*LIKE.values(), LOOSELY], float)
        out = surprises_so_far(self.first, Z, np.nan_to_num(self.f["grp"], nan=3), E, W)
        return np.clip(np.round(out * UNIT), -127, 127).astype(np.int8)

    def __call__(self, rows, tonight):
        n = np.minimum(rows - self.first[rows], HERE_MOST) + np.minimum(self.hi[rows] - self.lo[rows], tonight)
        T, start = np.empty((int(n.sum()), N_TOKEN), F), np.empty(len(rows) + 1, np.int64)
        write_tokens(self.P, self.H, self.kind, self.kindh, rows, self.first, self.lo, self.hi, self.order, tonight, start, T)
        return T, start


@nb.njit(nogil=True, fastmath=True, cache=False)
def silu(h, seed, drop):
    """(activation, slope), with dropout"""
    a, d, one = np.empty_like(h), np.empty_like(h), F(1)
    scale, x, below = F(1 / (1 - drop)), np.uint32(seed % 4294967290 + 1), np.uint32(drop * 4294967295)
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            z = h[i, j]
            e = one / (one + np.exp(-z))
            a[i, j], d[i, j] = z * e, e + z * e * (one - e)
        if drop > 0:
            for j in range(h.shape[1]):
                x ^= np.uint32(x << np.uint32(13))
                x ^= np.uint32(x >> np.uint32(17))
                x ^= np.uint32(x << np.uint32(5))
                keep = scale if x >= below else F(0)
                a[i, j] *= keep
                d[i, j] *= keep
    return a, d


@nb.njit(nogil=True, fastmath=True, cache=False)
def attend(V, L, start):
    """Each pitch's average of its tokens' values V (n, heads * size), weighted within a head by the softmax of L (n, heads)."""
    K, D = L.shape[1], V.shape[1] // L.shape[1]
    out, w = np.zeros((len(start) - 1, K * D), F), np.empty_like(L)
    for q in range(len(start) - 1):
        a, b = start[q], start[q + 1]
        for k in range(K):
            if a == b:
                continue
            top, total = L[a, k], F(0)
            for t in range(a, b):
                top = max(top, L[t, k])
            for t in range(a, b):
                w[t, k] = np.exp(L[t, k] - top)
                total += w[t, k]
            for t in range(a, b):
                w[t, k] /= total
                for z in range(k * D, k * D + D):
                    out[q, z] += w[t, k] * V[t, z]
    return out, w


@nb.njit(nogil=True, fastmath=True, cache=False)
def attend_back(V, w, start, g):
    K, D = w.shape[1], V.shape[1] // w.shape[1]
    gV, gL = np.empty_like(V), np.empty_like(w)
    for q in range(len(start) - 1):
        a, b = start[q], start[q + 1]
        for k in range(K):
            mean = F(0)
            for t in range(a, b):
                s = F(0)
                for z in range(k * D, k * D + D):
                    gV[t, z] = w[t, k] * g[q, z]
                    s += V[t, z] * g[q, z]
                gL[t, k] = s
                mean += w[t, k] * s
            for t in range(a, b):
                gL[t, k] = w[t, k] * (gL[t, k] - mean)
    return gV, gL


@nb.njit(nogil=True, fastmath=True, cache=False)
def adam(p, g, m, v, rate, t, decay):
    c1, c2 = F(rate / (1 - 0.9**t)), F(1 / (1 - 0.99**t))
    shrink = F(rate * decay)
    for i in range(p.size):
        m[i] = F(0.9) * m[i] + F(0.1) * g[i]
        v[i] = F(0.99) * v[i] + F(0.01) * g[i] * g[i]
        p[i] -= c1 * m[i] / (np.sqrt(v[i] * c2) + F(1e-8)) + shrink * p[i]


class Net:
    """Residual net of two layers. With tokens, each earlier pitch goes through a layer of its own and attention heads average
    them into further inputs."""

    TOKEN, HEADS, SIZE = 128, 6, 16

    def __init__(self, inputs, width, outputs, tokens, seed=0, flat=None):
        self.args, self.inputs, self.tokens = (inputs, width, outputs, tokens), inputs, tokens
        pooled = self.HEADS * self.SIZE if tokens else 0
        shapes = [(inputs + pooled, width), (width,)] + [(width, width), (width,)] * 2 + [(width, outputs), (outputs,)]
        if tokens:
            shapes += [(N_TOKEN, self.TOKEN), (self.TOKEN,), (self.TOKEN, pooled), (pooled,), (self.TOKEN, self.HEADS), (self.HEADS,)]
        self.shapes, self.at = shapes, np.r_[0, np.cumsum([int(np.prod(s)) for s in shapes])]
        self.flat = np.zeros(self.at[-1], F) if flat is None else flat
        self.P = self.split(self.flat)
        if flat is None:
            rng = np.random.default_rng(seed)
            for k, size in ((0, 1), (2, 0.7), (4, 0.7), (8, 1), (10, 1), (12, 0.3))[:6 if tokens else 3]:
                self.P[k][:] = rng.normal(size=self.P[k].shape) * size / np.sqrt(self.P[k].shape[0])

    def split(self, flat):
        return [flat[a:b].reshape(s) for a, b, s in zip(self.at[:-1], self.at[1:], self.shapes)]

    def weights(self):
        return (*self.args, 0, self.flat)

    def forward(self, x, tokens, drop=0.0, seed=0):
        P, tape = self.P, []
        if self.tokens:
            T, start = tokens
            a, d = silu(T @ P[8] + P[9], seed + 7, drop / 2)
            V = a @ P[10] + P[11]
            pooled, w = attend(V, a @ P[12] + P[13], start)
            tape.append((T, a, d, V, w, start))
            x = np.concatenate([x, pooled], 1)
        h = x @ P[0] + P[1]
        for k in (2, 4, 6):
            a, d = silu(h, seed + k, drop)
            tape.append((a, d))
            if k < 6:
                h += a @ P[k] + P[k + 1]
        return a @ P[6] + P[7], (x, tape)

    def backward(self, tape, g):
        P, (x, tape) = self.P, tape
        out = np.empty_like(self.flat)
        G = self.split(out)

        def layer(k, a, g):
            G[k][:], G[k + 1][:] = a.T @ g, g.sum(0)
            return g @ P[k].T

        a, d = tape[-1]
        g = layer(6, a, g) * d
        for k in (4, 2):
            a, d = tape[k // 2 - 4]
            g = g + layer(k, a, g) * d
        G[0][:], G[1][:] = x.T @ g, g.sum(0)
        if self.tokens:
            T, a, d, V, w, start = tape[0]
            gV, gL = attend_back(V, w, start, np.ascontiguousarray(g @ P[0][self.inputs:].T))
            layer(8, T, (layer(10, a, gV) + layer(12, a, gL)) * d)
        return out


def predict(nets, Z, rows, tokens, block=4096):
    """The mean output of the nets, which read the same inputs."""
    nets = [Net(*w) for w in nets]

    def work(i):
        at = rows[i:i + block]
        x, seen = Z[at].astype(F) / UNIT, tokens and tokens(at)
        return np.mean([net.forward(x, seen)[0] for net in nets], 0)

    with threadpool_limits(1), ThreadPoolExecutor(CORES) as pool:
        return np.concatenate(list(pool.map(work, range(0, len(rows), block))))


def train_net(Z, rows, tokens, loss, outputs, epochs, width, drop, decay, rate=2e-3, batch=2048, seed=0):
    """Adam on random batches, the rate falling to zero, and the weights averaged over the second half. loss(o, r) gives the slope of
    the loss in the outputs for rows[r]. The cores share each batch."""
    net, rng = Net(Z.shape[1], width, outputs, tokens is not None, seed), np.random.default_rng(seed)
    p, m, v = net.flat, np.zeros_like(net.flat), np.zeros_like(net.flat)
    steps, t = epochs * (len(rows) // batch), 0
    parts = [slice(len(p) * i // CORES, len(p) * (i + 1) // CORES) for i in range(CORES)]
    with threadpool_limits(1), ThreadPoolExecutor(CORES) as pool:
        for _ in range(epochs):
            mixed = rng.permutation(len(rows))
            for b in range(len(rows) // batch):
                pick, seeds = np.sort(mixed[b * batch:(b + 1) * batch]), rng.integers(1, 2**30, CORES)

                def work(i):
                    r = pick[i::CORES]
                    o, tape = net.forward(Z[rows[r]].astype(F) / UNIT, tokens and tokens(rows[r]), drop, int(seeds[i]))
                    return net.backward(tape, (loss(o, r) / batch).astype(F))

                g = sum(pool.map(work, range(CORES)))
                now = rate * min(1, (t + 1) / 200) * (0.49 * (1 + np.cos(np.pi * t / steps)) + 0.02)
                t += 1
                list(pool.map(lambda s: adam(p[s], g[s], m[s], v[s], now, t, decay), parts))
                if t == steps // 2:
                    mean = p.copy()
                elif t > steps // 2:
                    mean += F(0.01) * (p - mean)
    p[:] = mean
    return net


# ---------------------------------------------------------------- model

def plv_view(d):
    """PLV's starting point for each step: log odds, or runs in play for the pitcher."""
    p_swing, p_miss = num(d, "x_swing"), num(d, "p_swinging_strike") / num(d, "x_swing")
    z = {"swing": logit(p_swing), "call": logit(num(d, "p_called_strike") / (num(d, "p_called_strike") + num(d, "p_ball"))),
         "miss": logit(p_miss), "inplay": logit(num(d, "x_inplay") / np.maximum(1 - p_miss, 1e-3)), "power": -num(d, "v_inplay")}
    return {k: np.nan_to_num(v) for k, v in z.items()}


def targets(d):
    """step -> (rows it is learned on, what happened)"""
    o, swing, play = d["outcome"].astype(object).fillna("NA").to_numpy(), num(d, "swing"), num(d, "in_play") == 1
    ok = d["scored"].to_numpy(bool) & np.isfinite(num(d, "x_swing"))
    runs = num(d, "y") + num(d, "plv")
    return {"swing": (ok, swing), "call": (ok & (swing == 0), o == "called_strike"), "miss": (ok & (swing == 1), o == "swinging_strike"),
            "inplay": (ok & (swing == 1) & (o != "swinging_strike"), play), "power": (ok & play & np.isfinite(runs), runs)}


def count_values(d):
    """Runs to the pitcher of a ball, called strike, foul and swinging strike in each count."""
    count = (d["balls"] * 3 + d["strikes"]).to_numpy()
    t = pd.DataFrame({"count": count, "o": d["outcome"].astype(object), "v": num(d, "y") + num(d, "plv")})
    return t[t["o"].isin(OUTCOMES)].pivot_table(index="count", columns="o", values="v", aggfunc="mean").reindex(range(12))[OUTCOMES].to_numpy(float)


def expected_runs(z, d, R):
    R = R[(d["balls"] * 3 + d["strikes"]).to_numpy()]
    swing, call, miss, inplay = (sigmoid(z[k]) for k in ("swing", "call", "miss", "inplay"))
    hit = inplay * z["power"] + (1 - inplay) * R[:, 2]
    return swing * (miss * R[:, 3] + (1 - miss) * hit) + (1 - swing) * (call * R[:, 1] + (1 - call) * R[:, 0])


def boost(X, y, start, step, trees, **more):
    p = dict(objective="binary", learning_rate=0.05, num_leaves=48, min_data_in_leaf=400, feature_fraction=0.4, bagging_fraction=0.7,
             bagging_freq=1, lambda_l2=20, max_bin=127, num_threads=3, seed=1, verbose=-1)
    if step == "power":
        p |= dict(objective="l2", num_leaves=15, min_data_in_leaf=1000, learning_rate=0.03)
    data = lgb.Dataset(X, np.asarray(y, float), init_score=start, params=p | more).construct()
    del X  # the binned copy is all it needs
    return pack(lgb.train(p | more, data, trees))


def pack(booster):
    """The trees as bit masks, seven times faster to evaluate than LightGBM: a node that sends a row right strikes out the leaves
    on its left, and the first leaf standing is the row's. Arrays: feature, cut, does missing go left, mask, tree starts, leaves."""
    feature, cut, left, mask, start, leaves = [], [], [], [], [0], []

    def walk(node, values):
        if "split_feature" not in node:
            values.append(node["leaf_value"])
            return 1 << (len(values) - 1)
        i = len(feature)
        feature.append(node["split_feature"])
        cut.append(node["threshold"])
        left.append(node["default_left"] if node["missing_type"] == "NaN" else node["threshold"] >= 0)
        mask.append(0)
        below = walk(node["left_child"], values)
        mask[i] = ~below & (2**64 - 1)
        return below | walk(node["right_child"], values)

    for tree in booster.dump_model()["tree_info"]:
        values = []
        walk(tree["tree_structure"], values)
        start.append(len(feature))
        leaves.append(values + [0.0] * (64 - len(values)))
    exact = np.array(cut)
    with np.errstate(over="ignore"):  # a split on missing or not has an endless cut
        cut = exact.astype(np.float32)
    cut = np.where(cut > exact, np.nextafter(cut, np.float32(-np.inf)), cut).astype(np.float32)
    return np.array(feature, np.int32), cut, np.array(left, bool), np.array(mask, np.uint64), np.array(start, np.int64), np.array(leaves)


DE_BRUIJN = 0x03F79D71B4CB0A89  # finds the lowest bit set
BIT = np.zeros(64, np.int64)
for _i in range(64):
    BIT[((DE_BRUIJN << _i) & (2**64 - 1)) >> 58] = _i


@nb.njit(parallel=True, cache=False, error_model="numpy")
def evaluate(X, feature, cut, left, mask, start, leaves):
    n, block, all_ = len(X), 256, np.uint64(2**64 - 1)
    out = np.zeros(n)
    for b in nb.prange((n + block - 1) // block):
        lo = b * block
        m = min(n, lo + block) - lo
        Z, w = X[lo:lo + m].T.copy(), np.empty(m, np.uint64)
        for t in range(len(leaves)):
            w[:] = all_
            for q in range(start[t], start[t + 1]):
                z, c, keep = Z[feature[q]], cut[q], mask[q]
                if left[q]:
                    for i in range(m):
                        w[i] &= keep if z[i] > c else all_
                else:
                    for i in range(m):
                        w[i] &= all_ if z[i] <= c else keep
            for i in range(m):
                low = w[i] & (~w[i] + np.uint64(1))
                out[lo + i] += leaves[t, BIT[(low * np.uint64(DE_BRUIJN)) >> np.uint64(58)]]
    return out


N_REFERENCE = 91  # the first of the reference inputs, which the trees read
EXPECT = ["logp", "entropy", "g0", "g1", "g2"] + [f"{k}_{c}" for k in ("mean", "off") for c in ("velo", "px", "zn", "pball", "hb", "ivb")]
CHANGES = 11
NET, POWER_UNIT = dict(epochs=4, width=256, drop=0.3, decay=0.5, rate=4e-3), 0.3
# The nets differ in what they read beside the surprises and the earlier pitches themselves, of which "tonight" counts the most taken
# from earlier plate appearances: the few inputs that say what the pitch and the hitter are, or everything.
KINDS = [dict(reads="few", nets=2, tonight=12, net=dict(drop=0.1)), dict(reads="all", nets=1, tonight=0, net={})]
FEW = """velo px pz xb zn hb ivb dx dz left grp vdiff prim pball xsw pmiss pcs same_side balls strikes times_through h_in h_out h_miss h_in_grp
    h_out_grp h_miss_grp h_in_lately h_out_lately zone_pitch_swing zone_pitch_miss zone_spot_swing near_swing near_swing_now near_miss
    bat_bat bat_iy bat_tilt bat_ang mix rare rare_count usual_xb usual_zn usual_velo season_guess_same season_guess_x season_guess_z
    before_logp before_entropy umpire""".split()
SHRINK = 1.03  # the average of nets that differ is a little too timid
ALONE = dict(epochs=3, width=256, drop=0.0, decay=0.01)


def layout(A, S, mix):
    """Column names in order, and which of them each model reads."""
    names = list(A) + list(S) + [f"{who}_{c}" for who in ("before", "after") for c in EXPECT] + [f"change_{c}" for c in EXPECT[:CHANGES]] + list(mix)
    at = {c: i for i, c in enumerate(names)}
    habits = [c for c in A if c in KNOWN or c.startswith(("expect_side", "expect_count"))]
    shown = [c for c in S if c in KNOWN_SEQUENCE or c.startswith(("expect_last", "l_")) or (c.startswith("n_") and c != "n_type")]
    n, first = len(names) - len(mix), len(A) + len(S)
    return {"names": names, "habits": [at[c] for c in habits], "shown": [at[c] for c in habits + shown + list(mix)], "net": n, "expect": first,
            "few": [at[c] for c in FEW], "all": list(range(n)),
            "alone": [i for i, c in enumerate(names[:n]) if c in A or c.startswith("before_")],
            "codes": [i for i, c in enumerate(names[:n]) if c.endswith("code") or "_code_" in c]}


def prepare(pas, history, prior):
    """(columns by name: reference, sequence, tonight's mix; the pitch as the expectation net predicts it; the earlier pitches as tokens)"""
    f, r = describe(pas)
    h, hr = (f, r) if pas is history else describe(history)
    past = Past(history, pas)
    A, S = features(pas, history, past, f, r, h, hr, prior)
    more_features(pas, history, past, f, r, h, hr, prior, A, S)
    return A, S, tonight_so_far(pas, history, past, f, h), shapes(f), Tokens(pas, history, past, f, r, h, hr)


def fill(X, cols, A, S, mix):
    """Writes the tables into X, a few rows at a time (much faster than whole columns), and empties them."""
    at = [(i, p.pop(c)) for i, c in enumerate(cols["names"]) for p in (A, S, mix) if c in p]
    for a in range(0, len(X), 4096):
        block = X[a:a + 4096]
        for i, v in at:
            block[:, i] = v[a:a + 4096]


def add_expectation(X, Y, cols, models):
    before, after = (surprise(X[:, cols[k]], Y, m) for k, m in zip(("habits", "shown"), models))
    a = cols["expect"]
    X[:, a:cols["net"]] = np.concatenate([before, after, (after - before)[:, :CHANGES]], 1)


def scaled(scale, X, cols, start):
    """The net inputs: the columns of X and the starting point, some rows at a time to save memory."""
    out = None
    for a in range(0, len(X), 100_000):
        Z = scale(np.concatenate([X[a:a + 100_000, :cols["net"]], start[a:a + 100_000]], 1))
        out = np.empty((len(X), Z.shape[1]), np.int8) if out is None else out
        out[a:a + 100_000] = Z
    return out


def joined(parts):
    """The tokens of seasons one after the other; rows in order."""
    at = np.r_[0, np.cumsum([len(p.P) for p in parts])]

    def tokens(rows, tonight):
        cut = np.searchsorted(rows, at)
        T, start = zip(*[p(rows[a:b] - o, tonight) for p, o, a, b in zip(parts, at, cut[:-1], cut[1:])])
        return np.concatenate(T), np.r_[0, np.cumsum(np.concatenate([np.diff(s) for s in start]))]

    return tokens


def swing_targets(d, ok):
    """What the bat and the ball did, scaled: further things for the net to learn from. Never an input for the pitch itself."""
    _, r = describe(d)
    side = np.where((d["stand"] == "R").to_numpy(), 1.0, -1.0)
    V = np.stack([(r[c] - m) / s for c, (m, s) in SWING.items()] + [num(d, "spray_angle") * side / 32], 1)
    known = np.isfinite(V) & ok[:, None]
    return np.clip(np.nan_to_num(V), -3, 3).astype(F), known


def net_steps(o, z):
    return {k: z[k] + o[:, i] * (POWER_UNIT if k == "power" else 1) for i, k in enumerate(STEPS)}


def fit(train):
    prior, R = league(train), count_values(train)
    size = np.r_[0, np.cumsum(train.groupby("season").size())]
    X, tokens, parts = None, [], []
    for k, (_, d) in enumerate(train.groupby("season")):
        A, S, mix, shape, seen_before = prepare(d, d, prior)
        if X is None:
            cols = layout(A, S, mix)
            X = np.empty((size[-1], len(cols["names"])), F)
        fill(X[size[k]:size[k + 1]], cols, A, S, mix)
        goal = targets(d)
        tokens.append(seen_before)
        parts.append((shape, plv_view(d), goal, *swing_targets(d, goal["swing"][0]), np.isfinite(num(d, "y")), d[["balls", "strikes", "game_pk"]].copy()))
    Y, plv, goal, bat, seen, known, d = zip(*parts)
    del parts
    Y, bat, seen, known, d = *(np.concatenate(a) for a in (Y, bat, seen, known)), pd.concat(d, ignore_index=True)
    plv = {k: np.concatenate([p[k] for p in plv]) for k in STEPS}
    goal = {k: [np.concatenate([g[k][i] for g in goal]) for i in (0, 1)] for k in STEPS}
    expect = [fit_expectation(X[:, cols[k]], Y) for k in ("habits", "shown")]
    add_expectation(X, Y, cols, expect)

    # the reference is corrected out of sample: each season by a model of the other (halves of the games if there is only one)
    fold = np.repeat(np.arange(len(size) - 1), np.diff(size)) if len(size) > 2 else pd.factorize(d["game_pk"])[0] % 2
    ref, z = {}, {}
    for step, trees in STEPS.items():
        ok, y = goal[step]
        ref[step], z[step] = [], plv[step].copy()
        for s in np.unique(fold):
            rows, rest = np.flatnonzero(ok & (fold == s)), np.flatnonzero(fold != s)
            ref[step].append(boost(X[rows, :N_REFERENCE], y[rows], plv[step][rows], step, trees))
            z[step][rest] += evaluate(X[rest, :N_REFERENCE], *ref[step][-1]) / fold.max()

    start = np.stack([z[k] for k in STEPS], 1).astype(F)
    scale = Scale(np.concatenate([X[:, :cols["net"]][::7], start[::7]], 1), cols["codes"])
    Z = scaled(scale, X, cols, start)
    del X
    surprise = np.concatenate([t.surprise({k: a[lo:hi] for k, a in z.items()}) for t, lo, hi in zip(tokens, size[:-1], size[1:])])
    tokens = joined(tokens)
    use = np.stack([goal[k][0] for k in STEPS], 1).astype(F)
    hit = np.nan_to_num(np.stack([np.asarray(goal[k][1], float) for k in STEPS], 1)).astype(F)
    rows = np.flatnonzero(use[:, 0])
    n = len(STEPS)

    def loss(o, r):
        at, g = rows[r], np.empty_like(o)
        g[:, :n - 1] = sigmoid(start[at, :n - 1] + o[:, :n - 1]) - hit[at, :n - 1]
        g[:, n - 1] = (start[at, n - 1] + POWER_UNIT * o[:, n - 1] - hit[at, n - 1]) * POWER_UNIT * 3
        g[:, :n] *= use[at]
        g[:, n:] = (o[:, n:] - bat[at]) * seen[at] * 0.1  # what the bat and ball did
        return g

    nets, sums, known = [], 0, np.flatnonzero(known)
    for kind in KINDS:
        keep = scale.columns(cols[kind["reads"]], cols["net"])
        inputs, seen_by = np.concatenate([Z[:, keep], surprise], 1), partial(tokens, tonight=kind["tonight"])
        group = [train_net(inputs, rows, seen_by, loss, n + bat.shape[1], seed=s, **NET | kind["net"]).weights() for s in range(kind["nets"])]
        sums = sums + len(group) * predict(group, inputs, known, seen_by)
        nets.append((keep, kind["tonight"], group))
    sums /= sum(kind["nets"] for kind in KINDS)
    known_alone = scale.columns(cols["alone"], cols["net"])
    del inputs
    z, d = {k: a[known] for k, a in z.items()}, d.iloc[known]
    runs = 20 * (expected_runs(net_steps(sums, z), d, R) - expected_runs({k: a[known] for k, a in plv.items()}, d, R)).astype(F)
    alone = train_net(Z[:, known_alone], known, None, lambda o, r: o - runs[r][:, None], 1, **ALONE).weights()
    return {"prior": prior, "R": R, "expect": expect, "ref": ref, "scale": vars(scale), "nets": nets, "alone": (known_alone, alone)}


def value(pas, history, state):
    if len(pas) > 900_000:  # in parts, to save memory
        pa = pas["pa"].to_numpy()
        cut = np.flatnonzero(np.r_[True, pa[1:] != pa[:-1]])
        cut = np.r_[cut[np.searchsorted(cut, np.arange(0, len(pas), 700_000))], len(pas)]
        return np.concatenate([value(pas.iloc[a:b].reset_index(drop=True), history, state) for a, b in zip(cut[:-1], cut[1:]) if b > a])
    A, S, mix, Y, tokens = prepare(pas, history, state["prior"])
    cols = layout(A, S, mix)
    X = np.empty((len(pas), len(cols["names"])), F)
    fill(X, cols, A, S, mix)
    add_expectation(X, Y, cols, state["expect"])
    B, plv = np.ascontiguousarray(X[:, :N_REFERENCE]), plv_view(pas)
    z = dict(plv)
    for step in STEPS:
        z[step] = z[step] + np.mean([evaluate(B, *g) for g in state["ref"][step]], 0)
    Z = scaled(Scale(saved=state["scale"]), X, cols, np.stack([z[k] for k in STEPS], 1).astype(F))
    del X, B
    surprise, rows, (known_alone, alone) = tokens.surprise(z), np.arange(len(Z)), state["alone"]
    o = sum(len(nets) * predict(nets, np.concatenate([Z[:, keep], surprise], 1), rows, partial(tokens, tonight=tonight))
            for keep, tonight, nets in state["nets"]) / sum(len(nets) for *_, nets in state["nets"])
    v = expected_runs(net_steps(o, z), pas, state["R"]) - expected_runs(plv, pas, state["R"])
    v = v - predict([alone], Z[:, known_alone], rows, None)[:, 0] / 20
    return np.where(np.isfinite(num(pas, "p_ball")), SHRINK * np.nan_to_num(v), 0.0)
