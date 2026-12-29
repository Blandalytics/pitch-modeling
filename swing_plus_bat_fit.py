"""Fits the two outcome models behind the per-swing Swing+ (swing_plus_bat.py) and measures them.

    python swing_plus_bat_fit.py swings_2023.parquet swings_2024.parquet ...

The files are swing_plus.py --swings files, and the seasons in them should follow one another.

The targets are outcomes: whiff, foul or in play for every swing, and out, single, double, triple or
home run for every ball in play. Each is a chain of yes-or-no stages, and every stage is a logit
fitted as Stuff+'s are, on the pitch's context (batter-relative location, zone height, count, both
hands) and the bat's path together, so that neither gets credit for the other:

    1. fit      yes ~ context + index(bat path)
    2. center   the index, less what the league's index is in that context
    3. effect   yes ~ context + effect(count) * centered index, for hitters step 1 did not see

Step 3 undoes the shrinkage that smoothing causes, and lets a stage matter more in some counts. A
fifth of step 1 is a second loss: the average index of a hitter's season against their rate over
context in the season after it, and in the season before it. It keeps what is the hitter's.

The stages after contact are then fitted again on the contact with an exit velocity, to the log-odds that
the above gives a hitter it did not see and a surface of how squared up the ball was by bat speed.

Runs come in only at the end, as prices for the outcomes. "Runs over context" below are the observed
ones (Savant's change in run expectancy, per 100 swings) less the league's average there, and no
model has seen them.

A hitter below is one side of the plate: a switch hitter's two sides are two hitters, though never in
different folds. Everything reported is for hitters the fit did not see (10 folds), and the last table is
for a season it did not see either. The effects by count (12 numbers a stage) and the league's
averages in context are fitted once. Seasons are weighted by the harmonic mean of their swings.
Takes about 7 GB of memory and five minutes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import swing_plus_bat as bat
from swing_plus import UNIT
from swing_plus_fit import FOLDS, corr, pairs

KNOTS = {"bat_speed": 7, "tilt": 7, "attack_direction": 13, "attack_angle": 7}
LAM = {"contact": 0.3, "batted_ball": 1.0}  # smoothing, against the average diagonal of the information
HITTER = 0.2  # the other seasons' share of the loss
SQUARE_LAM = 0.1  # smoothing of the squared-up surface: more of it blurs the climb near 90%
TOGETHER = 0.25  # how far a count's effect may sit from the average one (a prior's sd)
RIDGE = 1.0  # on the context
START = 150_000  # rows for the first Newton steps
DRAWS = 10  # random samples behind each small-sample number
SIZES = (25, 50, 100, 200, 400)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


class League:
    """Least squares on the context: the league's average of anything, in any context."""

    def __init__(self, W: np.ndarray):
        self.W = W
        self.xx = self.gram(np.ones(len(W), np.float32))

    def gram(self, w: np.ndarray) -> np.ndarray:
        return sum((self.W[r].T * w[r]) @ self.W[r] for r in bat.chunks(len(w))).astype(float)

    def fit(self, V: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        """V's coefficients on the context, for rows weighted by w."""
        xx = self.xx if w is None else self.gram(w := w.astype(np.float32))
        U = V.reshape(len(V), -1)
        xy = sum((self.W[r].T if w is None else self.W[r].T * w[r]) @ U[r].astype(np.float32)
                 for r in bat.chunks(len(V)))  # fmt: skip
        return np.linalg.solve(xx + 0.5 * np.eye(len(xx)), xy.astype(float)).reshape(-1, *V.shape[1:])

    def at(self, coef: np.ndarray) -> np.ndarray:
        return np.concatenate([self.W[r] @ coef.astype(np.float32) for r in bat.chunks(len(self.W))]).astype(float)

    def over(self, V: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        """V less the league's average in its context."""
        return V - self.at(self.fit(V, w))


def penalty() -> np.ndarray:
    """Second differences of neighboring coefficients, both ways on the surfaces."""
    def rough(m):
        D = np.diff(np.eye(m), 2, axis=0)
        return D.T @ D

    blocks = []
    for part, where in bat.PARTS.items():
        a, b = KNOTS[part] + 2, len(bat.LOCATION[where]) + 2 if where else 0
        blocks.append(np.kron(rough(a), np.eye(b)) + np.kron(np.eye(a), rough(b)) + 1e-2 * np.eye(a * b)
                      if where else rough(a) + 1e-3 * np.eye(a))  # fmt: skip
    at = np.cumsum([0, *map(len, blocks)])
    P = np.zeros((at[-1], at[-1]))
    for block, i, j in zip(blocks, at, at[1:]):
        P[i:j, i:j] = block
    return P


class Fit:
    """The rows and hitters that every stage shares. Rows are in order of their group: the hitter's
    fold, plus FOLDS in the last season. keeps are the sets of groups to fit on."""

    def __init__(self, X, W, group, who, link, keeps, years):
        self.X, self.W, self.group, self.who, self.keeps = X, W, group, who, keeps
        self.here, self.there, self.link_group = link
        self.K, self.D = X.shape[1], X.shape[1] + W.shape[1]
        self.P = penalty()
        self.ridge = np.r_[np.full(W.shape[1] - years, RIDGE), np.full(years, 1e-3)]
        edges = np.flatnonzero(np.diff(group, prepend=-1, append=-1))
        self.blocks = [(group[a], slice(i, min(b, i + 40_000))) for a, b in zip(edges, edges[1:])
                       for i in range(a, b, 40_000)]  # fmt: skip

    def rows(self, on, yes, share=1.0, rng=None):
        """(group, where, bat path and context, yes) for the rows of a stage, a block at a time."""
        for g, r in self.blocks:
            q = np.flatnonzero(on[r])
            if share < 1:
                q = q[rng.random(len(q)) < share]
            if len(q):
                yield g, r.start + q, np.hstack([self.X[r][q], self.W[r][q]]), yes[r][q].astype(np.float32)

    def smooth(self, lam, information):
        Q = np.zeros((self.D, self.D))
        Q[: self.K, : self.K] = lam * np.trace(information[: self.K, : self.K]) / self.K * self.P
        k = np.arange(self.K, self.D)
        Q[k, k] = self.ridge
        return Q

    def stage(self, on: np.ndarray, yes: np.ndarray, lam: float, share: float = HITTER, passes: int = 2):
        """One logit, for each set of groups in keeps: the bat path's coefficients (K, keeps), the
        league's log-odds by context (contexts, keeps), its index by context, by coefficient, and how
        much the last step still moved a row's log-odds. passes: steps from the fit to everyone to each set's."""
        K, G, rng = self.K, max(self.group) + 1, np.random.default_rng(0)
        n, rate = on.sum(), yes[on].mean()
        b = np.zeros(self.D)
        b[-np.count_nonzero(self.ridge < RIDGE) :] = np.log(rate / (1 - rate))

        def information(b, part=1.0):
            H, g = np.zeros((G, self.D, self.D)), np.zeros((G, self.D))
            for k, _, Z, y in self.rows(on, yes, part, rng):
                p = sigmoid(Z @ b.astype(np.float32))
                root = Z * np.sqrt(p * (1 - p))[:, None]
                H[k] += root.T @ root
                g[k] += Z.T @ (y - p)
            return H / part, g / part

        part = min(1.0, START / n)  # Newton: on a sample until the steps are small, then on every row
        for _ in range(12):
            H, g = information(b, part)
            A = H.sum(0)
            Q = self.smooth(lam, A)
            step = np.linalg.solve(A + Q, g.sum(0) - Q @ b)
            size = np.sqrt(step @ A @ step / n)  # a typical change in a row's log-odds
            if part == 1 and size < 0.02:
                break  # the two steps below finish it
            b, part = b + step, 1.0 if size < 0.1 else part

        # the other seasons: a hitter's average index against their rate over context, on this stage's rows
        m = max(self.who) + 1
        count, total, hits = np.zeros(m), np.zeros((m, self.D)), np.zeros(m)
        ww, wy = np.diag(self.ridge), np.zeros(self.D - K)
        for _, r, Z, y in self.rows(on, yes):
            order = np.argsort(self.who[r], kind="stable")
            who, first = np.unique(self.who[r][order], return_index=True)
            count += np.bincount(self.who[r], minlength=m)
            hits += np.bincount(self.who[r], y, m)
            total[who] += np.add.reduceat(Z[order], first, 0)
            ww, wy = ww + Z[:, K:].T @ Z[:, K:], wy + Z[:, K:].T @ y
        A = H.sum(0)
        gather = np.linalg.solve(A[K:, K:] + np.diag(self.ridge), A[K:, :K])
        mean = total / np.maximum(count, 1)[:, None]
        x, spread = mean[:, :K] - mean[:, K:] @ gather, rate * (1 - rate)
        over = hits / np.maximum(count, 1) - mean[:, K:] @ np.linalg.solve(ww, wy)
        w = np.where(count[self.here] * count[self.there] > 0,
                     2 / (1 / np.maximum(count[self.here], 1) + 1 / np.maximum(count[self.there], 1)), 0)  # fmt: skip
        Hh, gh, loss = np.zeros((G, K, K)), np.zeros((G, K)), np.zeros(G)
        for k in range(G):
            q = self.link_group == k
            a, y = x[self.here[q]], over[self.there[q]]
            Hh[k], gh[k], loss[k] = (a.T * w[q] * spread) @ a, a.T @ (w[q] * y), (w[q] * y**2).sum() / spread

        size = np.bincount(self.group[on], minlength=G)
        pull = []
        for keep in self.keeps:
            f = share / (1 - share) * size[keep].sum() / loss[keep].sum()
            pull.append((f * Hh[keep].sum(0), f * gh[keep].sum(0)))

        # Newton again for everyone, now on both losses. The information has to follow: with the first
        # fit's, the foul stage jumps back and forth between two answers
        for _ in range(8):
            A, slope = H.sum(0) + Q, g.sum(0) - Q @ b
            A[:K, :K] += pull[0][0]
            slope[:K] += pull[0][1] - pull[0][0] @ b[:K]
            step = np.linalg.solve(A, slope)
            moved = np.sqrt(step @ H.sum(0) @ step / n)
            b = b + step
            H, g = information(b)
            if moved < 0.01:
                break

        # each set of groups: a step from the fit to everyone, then one or more that correct it
        B, inverse, moved = np.repeat(b[:, None], len(self.keeps), 1), [], np.zeros(len(self.keeps))
        for j, keep in enumerate(self.keeps):
            A = H[keep].sum(0) + Q
            A[:K, :K] += pull[j][0]
            inverse.append(np.linalg.inv(A))
        for again in range(passes):
            if again:
                g = np.zeros((G, self.D, len(self.keeps)))
                for k, _, Z, y in self.rows(on, yes):
                    g[k] += Z.T @ (y[:, None] - sigmoid(Z @ B.astype(np.float32)))
            for j, keep in enumerate(self.keeps):
                slope = (g[keep, :, j] if again else g[keep]).sum(0) - Q @ B[:, j]
                slope[:K] += pull[j][1] - pull[j][0] @ B[:K, j]
                step = inverse[j] @ slope
                B[:, j] += step
                moved[j] = np.sqrt(max(step @ H[keep].sum(0) @ step, 0) / size[keep].sum())
        gather = [np.linalg.solve(A[K:, K:] + np.diag(self.ridge), A[K:, :K])
                  for A in (H[keep].sum(0) for keep in self.keeps)]  # fmt: skip
        league = np.stack([B[K:, j] + gather[j] @ B[:K, j] for j in range(len(self.keeps))], 1)
        return B[:K], league, gather, moved.max()


def by_count(league, index, count, yes) -> tuple[np.ndarray, np.ndarray]:
    """Step 3: a level and an effect of the centered index for each count, the effects held together."""
    E = np.eye(12)[count]
    Z = np.hstack([E, index[:, None], E * index[:, None]])
    Q = np.diag(np.r_[np.full(12, 1.0), 0, np.full(12, 1 / TOGETHER**2)])
    b = np.r_[np.zeros(12), 1, np.zeros(12)]
    for _ in range(6):
        p = sigmoid(league + Z @ b)
        b = b + np.linalg.solve((Z.T * (p * (1 - p))) @ Z + Q, Z.T @ (yes - p) - Q @ b)
    return b[:12], b[12] + b[13:]


def square_penalty() -> np.ndarray:
    rough = [(D := np.diff(np.eye(len(k) + 2), 2, axis=0)).T @ D for k in bat.SQUARE.values()]
    a, b = (np.eye(len(r)) for r in rough)
    return np.kron(rough[0], b) + np.kron(a, rough[1]) + 1e-2 * np.eye(len(a) * len(b))


def squared(level, S, yes, fold, keep=None) -> tuple[np.ndarray, np.ndarray]:
    """The second step of a stage: (level, slope, surface) for everyone in keep, and without each fold."""
    X = np.column_stack([np.ones(len(S)), level, S]).astype(np.float32)
    f, y = fold if keep is None else np.where(keep, fold, -1), yes.astype(np.float32)
    b, Q = np.r_[0.0, 1.0, np.zeros(S.shape[1])], np.zeros((X.shape[1],) * 2)

    def information(b):
        H, g = np.zeros((FOLDS, *Q.shape)), np.zeros((FOLDS, len(b)))
        for j in range(FOLDS):
            q = np.flatnonzero(f == j)
            p = sigmoid(X[q] @ b.astype(np.float32))
            H[j], g[j] = (X[q].T * (p * (1 - p))) @ X[q], X[q].T @ (y[q] - p)
        return H, g

    for _ in range(6):
        H, g = information(b)
        Q[2:, 2:] = SQUARE_LAM * np.trace(H.sum(0)[2:, 2:]) / S.shape[1] * square_penalty()
        b = b + np.linalg.solve(H.sum(0) + Q, g.sum(0) - Q @ b)
    H, g = information(b)
    without = [b + np.linalg.solve(H.sum(0) - H[j] + Q, g.sum(0) - g[j] - Q @ b) for j in range(FOLDS)]
    return b, np.stack(without, 1)


def slope(x, y) -> float:
    """Runs of result per run of grade: 1 is an honest scale."""
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (x * x).sum())


def tenths(grade: np.ndarray, s: pd.DataFrame, runs: np.ndarray) -> list[dict]:
    """What happened on the worst tenth of swings by grade, and so on up to the best."""
    t = pd.DataFrame({"tenth": pd.qcut(grade, 10, labels=False), "grade": grade, "runs": runs,
                      "whiffs": s["outcome"].eq("swinging_strike").to_numpy(float),
                      "exit velocity": s["launch_speed"].where(s["in_play"]).to_numpy(float)})  # fmt: skip
    return t.groupby("tenth").mean().round(4).to_dict("records")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("swings", type=Path, nargs="+", help="swing_plus.py --swings files")
    ap.add_argument("--out", type=Path, default=bat.MODEL)
    ap.add_argument("--report", type=Path, help="also write the measurements (.json)")
    a = ap.parse_args()
    s = pd.concat([pd.read_parquet(f) for f in a.swings], ignore_index=True)
    s = s[bat.tracked(s) & s["observed"].notna().to_numpy(bool)]
    seasons = sorted(int(y) for y in s["season"].unique())
    last = seasons[-1]
    fold_of = lambda batter: (batter.to_numpy() * 7919 % 104729) % FOLDS
    s = s.assign(group=fold_of(s["batter"]) + FOLDS * (s["season"] == last))
    s = s.sort_values(["group", *UNIT], kind="stable").reset_index(drop=True)
    season, group, count = (s["season"].to_numpy(int), s["group"].to_numpy(int), bat.count_of(s))
    fold, place = group % FOLDS, {o: k for k, o in enumerate(bat.OUTCOMES)}
    s = s.assign(missed=s["outcome"].eq("swinging_strike").to_numpy(bool), squared_up=s["squared"])
    missed, flush = s["missed"].to_numpy(float), s["squared_up"].notna().to_numpy(bool)
    outcome, ball = s["outcome"].map(place).to_numpy(int), s["in_play"].to_numpy(bool)

    # bat path and context, and what the swings returned over their context
    knots = {f: np.linspace(*np.nanpercentile(s[f], [0.5, 99.5]), KNOTS[f]) for f in bat.FIELDS}
    X = np.concatenate([bat.design(s.iloc[r], knots) for r in bat.chunks(len(s))])
    league = League(np.concatenate([bat.context(s.iloc[r], seasons) for r in bat.chunks(len(s))]))
    observed = s["observed"].to_numpy(float)
    contact = np.where(ball, league.at(league.fit(observed, ball)), observed)
    runs = league.over(np.column_stack([contact, observed - contact]))
    R = np.column_stack([runs, s["contact"], s["power"].fillna(0), observed, s["bat_speed"]]).astype(float)
    R[:, 2:] -= np.stack([R[season == y, 2:].mean(0) for y in seasons])[np.searchsorted(seasons, season)]
    cols = {"runs over context": slice(0, 2), "process runs": slice(2, 4), "observed runs": slice(4, 5),
            "bat speed": slice(5, 6)}  # fmt: skip

    # hitter-seasons, each beside the next
    g = s.groupby(UNIT, sort=True)
    who, H = g.ngroup().to_numpy(), g.size().rename("n").reset_index()
    o = H.reset_index()
    o = o.merge(o.assign(season=o["season"] - 1), on=UNIT, suffixes=("", "_next"))
    this, after = o["index"].to_numpy(), o["index_next"].to_numpy()
    both = (2 / (1 / o["n"] + 1 / o["n_next"])).to_numpy()
    print(f"{len(s):,} swings, {len(H):,} hitter-seasons, {len(o):,} of them with a next one")

    # the six stages: fitted to everyone, without each fold of hitters, and without the last season too
    late = FOLDS * (o["season"].to_numpy() + 1 == last)
    link = np.r_[this, after], np.r_[after, this], np.tile(fold_of(o["batter"]) + late, 2)
    groups = np.arange(2 * FOLDS)
    keeps = [groups >= 0, *(groups % FOLDS != k for k in range(FOLDS)),
             *((groups % FOLDS != k) & (groups < FOLDS) for k in range(FOLDS))]  # fmt: skip
    fit = Fit(X, league.W, group, who, link, keeps, len(seasons))
    n, stages = len(s), len(bat.STAGES)
    edge = np.cumsum([0, *((KNOTS[p] + 2) * (len(bat.LOCATION[c]) + 2 if c else 1) for p, c in bat.PARTS.items())])
    arrays = {f"knots_{f}": k for f, k in knots.items()} | {"at": edge, **{k: np.zeros(shape) for k, shape in {
        "coef": (X.shape[1], stages), "effect": (12, stages), "league_odds": (league.W.shape[1], stages),
        "league_index": (league.W.shape[1], len(bat.PARTS), stages)}.items()}}  # fmt: skip
    odds = {"unseen hitters": np.empty((n, stages)), "unseen season": np.empty((n, stages))}
    counts = slice(len(league.W[0]) - len(seasons) - 300, len(league.W[0]) - len(seasons))
    for k, (model, name) in enumerate(bat.STAGES):
        on, yes = outcome >= k, outcome == k
        coef, base, gather, moved = fit.stage(on, yes, LAM[model])
        for j in range(1 + FOLDS, len(keeps)):  # fitted without the last season: it is like the one before
            base[-1, j], gather[j][-1] = base[-2, j], gather[j][-2]
        for first, (kind, out) in zip((1, 1 + FOLDS), odds.items()):
            index, level = np.empty(n), np.empty(n)
            for j in range(FOLDS):
                q = np.flatnonzero(fold == j)
                c = coef[:, first + j]
                level[q] = league.W[q] @ base[:, first + j]
                index[q] = X[q] @ c - league.W[q] @ (gather[first + j] @ c)
            q = on & ((season < last) | (kind == "unseen hitters"))
            lift, effect = by_count(level[q], index[q], count[q], yes[q])
            out[:, k] = level + lift[count] + effect[count] * index
            if kind == "unseen hitters":
                arrays["coef"][:, k], arrays["effect"][:, k], arrays["league_odds"][:, k] = coef[:, 0], effect, base[:, 0]
                arrays["league_odds"][counts, k] += np.repeat(lift, 25)
                arrays["league_index"][:, :, k] = np.stack(
                    [gather[0][:, i:j] @ coef[i:j, 0] for i, j in zip(edge, edge[1:])], 1)
                print(f"{model:12s}{name:8s}{on.sum():>10,} swings, {yes[on].mean():.3f} of them, effect "
                      f"{effect.min():.2f} to {effect.max():.2f} by count, last step {moved:.4f}")  # fmt: skip

    # the second step: the stages after contact again, with how squared up the ball was
    S, all_flush = bat.square(s[flush]), np.flatnonzero(flush)
    arrays["square"], known = np.zeros((2 + S.shape[1], stages - 1)), {}
    for kind, z in odds.items():
        known[kind] = z.copy()
        for k in range(1, stages):
            q = outcome[flush] >= k
            here, first = all_flush[q], kind == "unseen hitters"
            keep = None if first else season[here] < last
            b, without = squared(z[here, k], S[q], outcome[here] == k, fold[here], keep)
            c = without[:, fold[all_flush]]
            known[kind][all_flush, k] = c[0] + c[1] * z[all_flush, k] + np.einsum("ij,ji->i", S, c[2:])
            if first:
                arrays["square"][:, k - 1] = b
                miss = lambda v: np.logaddexp(0, np.where(outcome[here] == k, -v, v)).mean()  # noqa: B023
                print(f"{bat.STAGES[k][1]:8s}log loss from path {miss(z[here, k]):.4f}, and squared up "
                      f"{miss(known[kind][here, k]):.4f}, slope on path {b[1]:.2f}")  # fmt: skip

    # chances -> runs, and the league's averages of them
    price = bat.prices()[count]

    def priced(kind):
        """Over context: SEGMENTS, the home run share of Power, and what the miss or contact and squaring it up
        would add in full."""
        path, after = bat.chances(odds[kind]), known[kind]
        average = league.at(league.fit((path[1] * price[:, 2:]).sum(axis=1), path[0][:, 2]))
        steps = [path, *(bat.chances(bat.met(z, missed)) for z in (odds[kind], after))]
        runs = [bat.value(*step, price, average) for step in steps]
        full = np.column_stack([(b - a).sum(axis=1) for a, b in zip(runs, runs[1:])])
        met = bat.credit(*runs).sum(axis=(1, 2))
        return np.split(league.over(np.column_stack([runs[0], met, bat.home_runs(*path, price, average), full])),
                        [len(bat.SEGMENTS), len(bat.SEGMENTS) + 1], axis=1)  # fmt: skip

    everyone = np.concatenate([np.hstack(bat.chances(sum_odds(arrays, X[r], league.W[r], count[r])))
                               for r in bat.chunks(n)])  # fmt: skip
    arrays["league_ball"] = league.fit((everyone[:, 3:] * price[:, 2:]).sum(axis=1), everyone[:, 2])
    parts = [*bat.PARTS, *bat.MET]
    arrays["league_runs"] = np.zeros((league.W.shape[1], len(parts), len(bat.SEGMENTS)))
    arrays["league_homers"] = np.zeros(league.W.shape[1])
    meta = {"seasons": seasons, "fields": bat.FIELDS, "swings": n,
            "plus": {k: {"mean": 0.0, "sd": 1.0} for k in bat.PLUS}}  # fmt: skip
    pack = lambda: {k: v if v.dtype.kind == "i" else v.astype(np.float32) for k, v in arrays.items()} | {
        "meta": np.frombuffer(json.dumps(meta).encode(), np.uint8)}
    arrays["league_runs"], arrays["league_homers"] = map(league.fit, bat.Model(pack()).parts(s))
    d = bat.hitters(bat.Model(pack()).grade(s))
    v = (d["swings"] * 0.9 ** (last - d["season"])).to_numpy(float)
    for k in bat.PLUS:
        x = d[f"{k}_runs"].to_numpy()
        mean = np.average(x, weights=v)
        meta["plus"][k] = {"mean": float(mean), "sd": float(np.sqrt(np.average((x - mean) ** 2, weights=v)))}
    np.savez_compressed(a.out, **pack())
    # what separates the regulars: a part's share of the variance of Swing+
    regular = d[d["swings"] >= 500]
    adds = {p: regular[[f"{q}_from_{p}" for q in bat.SEGMENTS if f"{q}_from_{p}" in d]].sum(axis=1) for p in parts}
    importance = {p: {"share of Swing+": float(x.cov(regular["swing_runs"]) / regular["swing_runs"].var()),
                      "spread": float(x.std())} for p, x in adds.items()}  # fmt: skip
    print(f"-> {a.out} ({a.out.stat().st_size / 1e3:.0f} KB)", json.dumps(meta["plus"]))
    del X, fit, S

    # ---- measurements: every hitter graded by models fitted to other hitters
    def means(V, code, m, rows=slice(None)):
        c = code[rows]
        size = np.maximum(np.bincount(c, minlength=m), 1)
        return np.stack([np.bincount(c, v[rows], m) for v in V.T], 1) / size[:, None]

    rep = {"pairs": len(o), "importance": importance}
    frame = lambda t: pd.DataFrame(t).T.round(3).to_string()
    total = lambda Z: Z.sum(1)
    (each, homers, full), RH, year = priced("unseen hitters"), means(R, who, len(H)), o["season"].to_numpy()
    names = {"grade": means(each, who, len(H)), "bat path alone": means(each[:, :2], who, len(H))}
    names |= {k: RH[:, c] for k, c in cols.items()}

    def next_season(Z, target, rows=slice(None)):
        return corr(total(Z)[this[rows]], total(RH[:, cols[target]])[after[rows]], both[rows])

    # the two models, outcome by outcome: one swing at a time, and a hitter's rate next season
    rep["outcomes"] = {}
    for first, model, p in zip((0, 2), bat.MODELS, bat.chances(odds["unseen hitters"])):
        on = outcome >= first
        w = None if first == 0 else on
        size = np.bincount(who[on], minlength=len(H))
        keep = (size[this] > 0) & (size[after] > 0)
        both_on = 2 / (1 / size[this[keep]] + 1 / size[after[keep]])
        hit = np.stack([ball if name == "in_play" else outcome == first + k
                        for k, name in enumerate(bat.MODELS[model])], 1).astype(float)  # fmt: skip
        left, said = np.split(league.over(np.hstack([hit, p]), w)[on], 2, axis=1)
        A, B = (means(z, who[on], len(H)) for z in (said, left))
        for k, name in enumerate(bat.MODELS[model]):
            rep["outcomes"][name] = {
                "rate": hit[on, k].mean(),
                "explained beyond context": 1 - ((left - said)[:, k] ** 2).sum() / (left[:, k] ** 2).sum(),
                "rate per rate said": slope(said[:, k], left[:, k]),
                "next season": corr(A[this[keep], k], B[after[keep], k], both_on),
                "own rate, next season": corr(B[this[keep], k], B[after[keep], k], both_on)}  # fmt: skip
    print("\nEach part's importance among regulars\n" + frame(importance))
    print("\nOutcomes, over context\n" + frame(rep["outcomes"]))

    rep["next_season"] = {target: {k: {"all": next_season(Z, target)} | {
        f"into {y + 1}": next_season(Z, target, year == y) for y in seasons[:-1]} for k, Z in names.items()}
        for target in ("runs over context", "observed runs")}  # fmt: skip
    rep["itself_next_season"] = {k: {"swing": corr(total(Z)[this], total(Z)[after], both)} | (
        {} if Z.shape[1] == 1 else {seg: corr(Z[this, q], Z[after, q], both)
                                    for q, seg in zip(range(Z.shape[1]), bat.SEGMENTS)})
        for k, Z in names.items()}  # fmt: skip
    rep["segments_next_season"] = {k: {seg: corr(Z[this, q], RH[after, q], both) for q, seg in enumerate(
        bat.SEGMENTS[:2])} for k, Z in list(names.items())[:4]}  # fmt: skip
    for target, t in rep["next_season"].items():
        print(f"\nNext season's {target}, per swing\n" + frame(t))
    print("\nNext season's Contact and Power over context\n" + frame(rep["segments_next_season"]))
    print("\nWith itself next season\n" + frame(rep["itself_next_season"]))

    # Bat-to-Ball against what the bat's path left of the runs over context, and against the plain rates
    beyond = total(RH[:, :2]) - total(names["bat path alone"])
    plain = np.column_stack([missed, np.where(flush, s["squared_up"], 0.0), flush]).astype(float)
    rate = means(plain, who, len(H))
    rep["bat_to_ball"] = {k: {"runs beyond the path next season": corr(x[this], beyond[after], both),
                              "runs next season": corr(x[this], total(RH[:, :2])[after], both),
                              "itself next season": corr(x[this], x[after], both)} for k, x in {
        "Bat-to-Ball": names["grade"][:, 2], "runs beyond the path": beyond, "contact rate": -rate[:, 0],
        "squared up": rate[:, 1] / np.maximum(rate[:, 2], 1e-9)}.items()}  # fmt: skip
    print("\nBat-to-Ball, and what the bat's path left of runs over context\n" + frame(rep["bat_to_ball"]))

    # how much of the miss or contact, and of squaring it up, is there again next season beside the bat's path
    kept = np.column_stack([total(names["bat path alone"]), means(full, who, len(H))])[this]
    kept, y = kept - np.average(kept, axis=0, weights=both), total(RH[:, :2])[after]
    share = np.linalg.solve((kept.T * both) @ kept, (kept.T * both) @ (y - np.average(y, weights=both)))
    rep["credit"] = {k: {"carries over": float(b / share[0]), "given": c}
                     for (k, c), b in zip(bat.CREDIT.items(), share[1:])}  # fmt: skip
    print("\nCredit for step 2\n" + frame(rep["credit"]))

    # the home run share of Power, against home runs per swing over context
    HB = means(np.column_stack([homers, league.over((outcome == len(bat.OUTCOMES) - 1).astype(float))]), who, len(H))
    rep["home_runs"] = {k: {"home runs next season": corr(x[this], HB[after, 1], both),
                            "itself next season": corr(x[this], x[after], both)} for k, x in {
        "home run share of Power": HB[:, 0], "Power": names["grade"][:, 1], "home runs": HB[:, 1],
        "bat speed": RH[:, 5]}.items()}  # fmt: skip
    print("\nNext season's home runs per swing over context\n" + frame(rep["home_runs"]))

    # one swing at a time
    seg = {"contact": (each[:, 0], runs[:, 0]), "power": (each[:, 1], runs[:, 1]),
           "bat to ball": (each[:, 2], total(runs)), "swing": (total(each), total(runs)),
           "bat path alone": (total(each[:, :2]), total(runs))}  # fmt: skip
    rep["swing"] = {"correlation with its own result": {k: corr(*x, np.ones(n)) for k, x in seg.items()},
                    "runs per run of grade": {k: slope(*x) for k, x in seg.items()}}  # fmt: skip
    print("\nOne swing at a time\n" + frame(rep["swing"]))
    inside = lambda x: x - np.bincount(who, x)[who] / np.bincount(who)[who]
    rep["tenths"] = {"all swings": tenths(total(each), s, total(runs)),
                     "within a hitter": tenths(inside(total(each)), s, inside(total(runs)))}  # fmt: skip
    for k, t in rep["tenths"].items():
        print(f"\nTenths of the grade, {k}\n" + pd.DataFrame(t).T.round(2).to_string())

    # half-seasons by odd and even game day: the other half of the same season
    day = s[["season", "batter", "game_date"]].drop_duplicates().sort_values(["season", "batter", "game_date"])
    day["half"] = day.groupby(["season", "batter"]).cumcount() % 2
    half = s[["season", "batter", "game_date"]].merge(day, how="left")["half"]
    g = s[UNIT].assign(half=half).groupby([*UNIT, "half"], sort=True)
    code, U = g.ngroup().to_numpy(), g.size().rename("n").reset_index()
    size, m = U["n"].to_numpy(float), len(U)
    V = np.column_stack([R, each, homers])
    halves = cols | {"grade": slice(6, 9), "bat path alone": slice(6, 8), "contact": slice(6, 7), "power": slice(7, 8),
                     "bat to ball": slice(8, 9), "home run share of Power": slice(9, 10)}  # fmt: skip
    F, (i, j, w) = means(V, code, m), pairs(U, 0)
    truth = total(F[:, :2])
    rep["other_half"] = {k: corr(total(F[:, c])[i], truth[j], w) for k, c in halves.items()}
    rep["half_against_half"] = {k: corr(total(F[:, c])[i], total(F[:, c])[j], w) for k, c in halves.items()}
    print("\nRuns over context in the other half", {k: round(x, 3) for k, x in rep["other_half"].items()})
    print("Each against itself", {k: round(x, 3) for k, x in rep["half_against_half"].items()})

    # plain averages of k random swings of a half, over several draws
    draws = []
    for seed in range(DRAWS):
        order = pd.Series(np.random.default_rng(seed).random(n)).groupby(code).rank(method="first").to_numpy()
        for k in SIZES:
            Z = means(V, code, m, order <= k)
            r, b = (size[i] >= k) & (size[j] >= 100), (size[i] >= k) & (size[j] >= k)
            draws += [(k, name, corr(total(Z[:, c])[i[r]], truth[j[r]], size[j][r])) for name, c in halves.items()]
            draws += [(k, f"{name}, itself", corr(total(Z[:, c])[i[b]], total(Z[:, c])[j[b]], np.ones(b.sum())))
                      for name, c in halves.items()]  # fmt: skip
    mean = pd.DataFrame(draws, columns=["swings", "name", "r"]).groupby(["name", "swings"], sort=False)["r"].mean()
    rep["by_swings"] = {k: [float(mean[k, z]) for z in SIZES] for k in dict.fromkeys(mean.index.get_level_values(0))}
    print("\nRuns over context in the other half by number of swings\n" + pd.DataFrame(
        rep["by_swings"], index=SIZES).T.round(3).to_string())  # fmt: skip

    # the last season held out
    each = priced("unseen season")[0]
    held = {"grade": means(each, who, len(H)), "bat path alone": means(each[:, :2], who, len(H))}
    held |= dict(list(names.items())[2:])
    rep["held_out"] = {t: {k: next_season(Z, t, year + 1 == last) for k, Z in held.items()} for t in rep["next_season"]}
    print(f"\nFitted without {last}, predicting it\n" + frame(rep["held_out"]))
    if a.report:
        a.report.write_text(json.dumps(rep, indent=1))


def sum_odds(arrays: dict, X: np.ndarray, W: np.ndarray, count: np.ndarray) -> np.ndarray:
    """The finished model's log-odds: every part of the bat's path in."""
    index = X @ arrays["coef"] - W @ arrays["league_index"].sum(axis=1)
    return W @ arrays["league_odds"] + arrays["effect"][count] * index


if __name__ == "__main__":
    main()
