"""xwOBA of a batted ball from exit velocity, launch angle and spray angle.

    python xwoba_ev.py statfast_2023.parquet ... statfast_2026.parquet      # fit -> models/xwoba_ev.npz

The method is the site's 3D xwOBA model (blandalytics.github.io, tools/xwoba/model.py) with exit
velocity in place of bat speed: the probability of each outcome of a ball in play (out, 1B, 2B,
3B, HR) on a regular grid, from the batted balls around each node under a Gaussian kernel. Each
node reads a kernel-weighted plane through the outcomes (local-linear), a second pass adds back
the smoothed residuals (twicing), and nodes with few balls lean on a wider neighbourhood. A ball
is read off the grid by trilinear interpolation, with inputs beyond it clamped to its edge.

It returns the five probabilities rather than one wOBA number, so a ball can be priced at any
weights: WOBA for xwOBA, or a count's run values to set it against the pitch models' in-play value.

    spray          0 at the pull-side foul line, 45 dead centre, 90 at the opposite line (either hand)
    launch_angle   degrees
    launch_speed   mph
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
FILE = HERE / "models" / "xwoba_ev.npz"
CLASSES = ("field_out", "single", "double", "triple", "home_run")
WOBA = np.array([0.0, 0.90, 1.25, 1.60, 2.00])  # Savant's weights, the same every season
INPUTS = ("spray", "launch_angle", "launch_speed")
LO, HI = np.array([-45.0, -90.0, 20.0]), np.array([135.0, 90.0, 120.0])  # nodes 1 unit apart
SHAPE = tuple((HI - LO).astype(int) + 1)
STRIDES = (2, 1, 2)  # the saved grid: every 2 degrees of spray and 2 mph
WIDTHS = (3.0, 1.5, 2.5)  # kernel widths; chosen by --tune
PRIOR, WIDEN, RIDGE, FLOOR = 25.0, 2.0, 0.01, 0.5  # as the site's model
TRUNCATE = 3.5
CALIBRATION_DAMP = 4000
FOLDS = 5
HITS = {"single": 1, "double": 2, "triple": 3, "home_run": 4}


def batted_balls(raw: pd.DataFrame) -> pd.DataFrame:
    """Swung-at, unbunted balls in play with all three inputs. ``outcome`` indexes CLASSES; as in
    the pitch models' training, anything that is not a hit is an out."""
    df = raw[raw["call_code"].astype("string").isin(["X", "D", "E"]).fillna(False).to_numpy(bool)]
    ev = df["events"].astype("string").fillna("")
    keep = ~ev.isin(["catcher_interf", "sac_bunt", "sac_bunt_double_play", ""])
    keep &= ~df["event_desc"].astype("string").str.contains("bunt", case=False, na=False)
    df = df[keep.to_numpy(bool)]
    out = pd.DataFrame({
        "season": pd.to_datetime(df["game_date"]).dt.year, "game_pk": df["game_pk"],
        "spray": df["spray_angle"].astype(float) + 45.0,
        "launch_angle": df["launch_angle"].astype(float),
        "launch_speed": df["launch_speed"].astype(float),
        "outcome": df["events"].astype("string").map(HITS).fillna(0).astype(int),
    })  # fmt: skip
    return out[out[list(INPUTS)].notna().all(axis=1)]


# ---- fitting --------------------------------------------------------------------------------
def histogram(df: pd.DataFrame) -> np.ndarray:
    """Balls per outcome at each node: (classes, *SHAPE)."""
    x = df[list(INPUTS)].to_numpy(float)
    idx = np.rint(np.clip(x - LO, 0, HI - LO)).astype(np.int64)
    flat = np.ravel_multi_index(idx.T, SHAPE) + df["outcome"].to_numpy() * math.prod(SHAPE)
    n = len(CLASSES) * math.prod(SHAPE)
    return np.bincount(flat, minlength=n).reshape(len(CLASSES), *SHAPE).astype(np.float32)


def _gauss(a, sigma, order=0):
    """``a`` under a Gaussian (or its derivative), scaled so a ball weighs 1 at its own node."""
    scale = math.prod(math.sqrt(2 * math.pi) * s for s in sigma)
    return ndimage.gaussian_filter(a, sigma, order=order, mode="constant", truncate=TRUNCATE) * scale


def _moments(a, sigma):
    """Kernel sums of a and of a * u_j about every node, u in nodes."""
    first = [s * s * _gauss(a, sigma, [int(i == j) for i in range(3)]) for j, s in enumerate(sigma)]
    return [_gauss(a, sigma), *first]


def _design(n, sigma):
    """The left side of each node's weighted least squares (intercept and three slopes)."""
    s = _moments(n, sigma)
    a = [[s[0] + 1e-6, *s[1:]]] + [[s[j + 1]] + [None] * 3 for j in range(3)]
    for j in range(3):
        for k in range(j, 3):
            order = [int(i == j) + int(i == k) for i in range(3)]
            m = sigma[j] ** 2 * sigma[k] ** 2 * _gauss(n, sigma, order)
            if j == k:
                m = m + sigma[j] ** 2 * s[0] * (1 + RIDGE) + 1e-6
            a[j + 1][k + 1] = a[k + 1][j + 1] = m
    return a


def _local_linear(y, design, sigma):
    """Each class's local-linear estimate at every node."""
    out = []
    for h in y:
        a, b = [row[:] for row in design], _moments(h, sigma)
        for i in range(3, 0, -1):  # eliminate the slopes into the intercept
            for r in range(i):
                f = a[r][i] / a[i][i]
                for c in range(i):
                    a[r][c] = a[r][c] - f * a[i][c]
                b[r] = b[r] - f * b[i]
        out.append(b[0] / a[0][0])
    return np.stack(out)


def smooth(hist: np.ndarray, widths=WIDTHS) -> np.ndarray:
    """Outcome probabilities at every node, (classes, *SHAPE)."""
    def shrink(counts, prior):
        return (counts + PRIOR * prior) / (counts.sum(axis=0) + PRIOR)

    league = (hist.sum(axis=(1, 2, 3)) / hist.sum()).reshape(-1, 1, 1, 1)
    wide = shrink(np.stack([_gauss(h, tuple(w * WIDEN for w in widths)) for h in hist]), league)
    n = hist.sum(axis=0)
    design = _design(n, widths)
    count = np.maximum(design[0][0], 0)
    p = shrink(count * np.clip(_local_linear(hist, design, widths), 0, 1), wide)
    p /= p.sum(axis=0)
    fix = _local_linear(hist - n * p, design, widths) * (count / (count + PRIOR))
    p = np.maximum(p + fix, FLOOR * p)
    return p / p.sum(axis=0)


# ---- a season's calibration -----------------------------------------------------------------
def recalibrate(p: np.ndarray, m: np.ndarray) -> np.ndarray:
    q = p * m
    return q / q.sum(axis=1, keepdims=True)


def calibration(p: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    """Multipliers (an out's 1) that bring the season's mean predicted outcome mix to its actual
    one, moved toward 1 by n / (n + CALIBRATION_DAMP)."""
    seen = np.bincount(outcome, minlength=p.shape[1]) / len(outcome)
    m = np.ones(p.shape[1])
    for _ in range(200):
        step = seen / recalibrate(p, m).mean(axis=0)
        m *= step
        m /= m[0]
        if np.abs(step / step[0] - 1).max() < 1e-10:
            break
    return 1 + (m - 1) * len(outcome) / (len(outcome) + CALIBRATION_DAMP)


# ---- the fitted model -----------------------------------------------------------------------
class Model:
    """Outcome probabilities on the grid. With ``folds``, one grid per fold of games, and a ball
    from a game in fold f is read off the grid fit without that fold, so no ball is judged by a
    surface its own result helped to draw."""

    def __init__(self, probs: np.ndarray, strides=STRIDES, calib: dict | None = None):
        self.probs, self.strides, self.calib = probs, np.asarray(strides), calib or {}

    def predict(self, df: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        """(rows, classes) for a frame with INPUTS, game_pk and season."""
        x = df[list(INPUTS)].to_numpy(float)
        coords = (np.clip(x - LO, 0, HI - LO) / self.strides).T
        fold, out = df["game_pk"].to_numpy() % len(self.probs), np.empty((len(df), len(CLASSES)))
        for f, grid in enumerate(self.probs):
            r = fold == f
            for c, g in enumerate(grid):
                out[r, c] = ndimage.map_coordinates(g, coords[:, r], order=1, mode="nearest")
        out /= out.sum(axis=1, keepdims=True)
        if calibrated:
            for s, m in self.calib.items():
                r = df["season"].to_numpy() == s
                out[r] = recalibrate(out[r], m)
        return out

    def save(self, path: Path = FILE) -> None:
        q = np.rint(self.probs[:, 1:] * 10_000).astype(np.uint16)  # out = the rest
        np.savez_compressed(path, hits=q, strides=self.strides,
                            seasons=np.array(list(self.calib)), calib=np.array(list(self.calib.values())))

    @classmethod
    def load(cls, path: Path = FILE) -> Model:
        z = np.load(path, allow_pickle=False)
        hits = z["hits"].astype(np.float32) / 10_000
        probs = np.concatenate([1 - hits.sum(axis=1, keepdims=True), hits], axis=1)
        return cls(probs, z["strides"], {int(s): m for s, m in zip(z["seasons"], z["calib"], strict=True)})


def fit(df: pd.DataFrame, widths=WIDTHS, strides=STRIDES) -> Model:
    """Cross-fitted by game: fold f's grid is fit on every other fold's balls."""
    fold = df["game_pk"].to_numpy() % FOLDS
    parts = [histogram(df[fold == f]) for f in range(FOLDS)]
    total, sl = sum(parts), tuple(slice(None, None, k) for k in strides)
    with ThreadPoolExecutor(4) as pool:  # scipy's filters release the GIL
        probs = list(pool.map(lambda p: smooth(total - p, widths)[(slice(None), *sl)], parts))
    model = Model(np.stack(probs), strides)
    p, seasons = model.predict(df), df["season"].to_numpy()
    y = df["outcome"].to_numpy()
    model.calib = {int(s): calibration(p[seasons == s], y[seasons == s]) for s in np.unique(seasons)}
    return model


def report(df: pd.DataFrame, p: np.ndarray) -> dict:
    """Out-of-game error of the wOBA value and log loss of the outcome."""
    y = df["outcome"].to_numpy()
    err = WOBA[y] - p @ WOBA
    return {"rmse": float(np.sqrt(np.mean(err**2))), "r2": float(1 - err.var() / WOBA[y].var()),
            "log_loss": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, None)).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", nargs="+", help="statfast-format seasons (.parquet)")
    ap.add_argument("--out", type=Path, default=FILE)
    ap.add_argument("--tune", nargs="*", metavar="SPRAY,LA,EV", help="score these kernel widths first")
    a = ap.parse_args()
    cols = ["game_date", "game_pk", "call_code", "events", "event_desc", "spray_angle",
            "launch_angle", "launch_speed"]  # fmt: skip
    df = pd.concat([batted_balls(pd.read_parquet(f, columns=cols)) for f in a.data], ignore_index=True)
    print(f"{len(df):,} batted balls, {df['season'].min()}-{df['season'].max()}")
    for trial in a.tune or []:
        s = report(df, fit(df, tuple(map(float, trial.split(",")))).predict(df))
        print(f"widths {trial}: " + ", ".join(f"{k} {v:.5f}" for k, v in s.items()), flush=True)
    model = fit(df)
    print("out of game: " + ", ".join(f"{k} {v:.5f}" for k, v in report(df, model.predict(df)).items()))
    model.save(a.out)
    print(f"-> {a.out} ({a.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
