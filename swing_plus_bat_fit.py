"""Fits Swing+ from bat tracking alone (swing_plus_bat.py) and measures it.

    python swing_plus_bat_fit.py swings_2023.parquet swings_2024.parquet ...

The files are swing_plus.py --swings files: their Process Contact and Power are the targets, and
only the seven bat tracking fields are inputs. The method and the measurements are
swing_plus_fit.py's.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import swing_plus as swp
import swing_plus_bat as bat
import swing_plus_fit as fit

KNOTS = 7
PAIR_PENALTY = 30.0  # on standardized covariances, against the curves' second differences


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("swings", type=Path, nargs="+", help="swing_plus.py --swings files")
    ap.add_argument("--out", type=Path, default=swp.HERE / "models" / bat.MODEL)
    ap.add_argument("--report", type=Path, help="also write the measurements (.json)")
    a = ap.parse_args()
    raw = pd.concat([pd.read_parquet(f) for f in a.swings], ignore_index=True)
    s = raw[raw["tracked"].to_numpy(bool)].reset_index(drop=True)
    seasons = sorted(int(y) for y in s["season"].unique())
    season = s["season"].to_numpy()
    results, arrays = fit.centered_results(s, seasons)
    study = fit.Study(s, results)

    parts = {}
    for name in bat.CURVES:
        v = s[name].to_numpy(float)
        arrays[f"knots_{name}"] = np.linspace(*np.nanpercentile(v, [1, 99]), KNOTS)
        X = swp.spline(v, arrays[f"knots_{name}"])
        c = arrays[f"center_{name}"] = np.stack([X[season == y].mean(0, dtype=float) for y in seasons])
        parts[name] = np.ones(len(s), bool), X - c[np.searchsorted(seasons, season)].astype(np.float32)

    F = s[bat.FIELDS].to_numpy(float)
    lo, hi = np.nanpercentile(F, [0.5, 99.5], axis=0)
    F = F.clip(lo, hi)
    arrays["fields"] = np.stack([lo, hi, np.nanmean(F, 0), np.nanstd(F, 0)])
    Z = (F - arrays["fields"][2]) / arrays["fields"][3]
    unit_season, n = study.U["season"].to_numpy(), study.n
    C = bat.covariances(Z, study.code, study.m)
    center = np.stack([np.average(C[unit_season == y], axis=0, weights=n[unit_season == y]) for y in seasons])
    at_unit = center[np.searchsorted(seasons, unit_season)]
    scale = np.sqrt(np.average((C - at_unit) ** 2, axis=0, weights=n))
    i, penalty = 0, {k: fit.rough(KNOTS + 2) + 1e-3 * np.eye(KNOTS + 2) for k in bat.CURVES}
    for name, pairs in bat.PAIRS.items():
        j = i + len(pairs)
        arrays[f"center_{name}"], arrays[f"scale_{name}"] = center[:, i:j], scale[i:j]
        penalty[name], i = PAIR_PENALTY * np.eye(len(pairs)), j

    def design(rows):
        cov = C if rows is None else bat.covariances(Z[rows], study.code[rows], study.m)
        return np.hstack([fit.unit_means(parts, study.code, study.m, rows), (cov - at_unit) / scale])

    arrays |= study.setup(design, penalty)
    d = fit.finish(bat.Model, arrays, {"seasons": seasons, "traits": bat.TRAITS, "swings": len(s)}, raw, a.out)
    report = study.report(d)
    if a.report:
        a.report.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
