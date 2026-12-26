"""Build the data behind blandalytics.com/hitter-heatmaps/, as few bytes as the maps allow.

    python hitter_response.py PITCHES_2026.parquet --out response_2026.parquet
    python site/hitter-heatmaps/build.py response_2023.parquet ... response_2026.parquet --out OUT_DIR

PITCHES is a season of statfast-format pitches (the site's data/mlb/<season>.parquet; only its
regular-season games are used). One response file is one season. OUT_DIR gets what the page loads, the
keys it has in the bucket under hitter-heatmaps/:

  index.json     {"format", "v", "built", "min", "size", "default", "names": {id: name},
                 "seasons": {season: [[ids], "sides", [pitches]]}}: the hitter-sides with MIN_PITCHES or
                 more, one entry each in the .bin file's order, "sides" a letter apiece
  <season>.bin   a record of ``size`` bytes per hitter-side, little-endian, so the page asks for the one
                 it draws (a Range request): the zone's bottom and top (2 uint16, hundredths of an
                 inch), the totals per 100 pitches (4 int16, hundredths), the value of one step of each
                 map (4 float32), then the four maps (int8), in VALUES' order
  leaders-<season>.json  the leaderboard, a row per hitter in the index with both sides together:
                 [[ids], [pitches], then the totals per 100 pitches in VALUES' order: aggression in
                 tenths of a swing, the others in hundredths of a run]. Every pitch counts, a switch
                 hitter's under MIN_PITCHES from one side included

A map is hitter_charts.value_map times SCALE, so its units are the chart's levels (the bands' edges
are -9, -7 ... 9). It is stored as the coefficients of the uniform cubic B-spline surface nearest it
over the chart's frame, CELLS intervals across by up, rows from the ground up and each from the
catcher's left to right. The maps are smooth, spread with a kernel of 4 to 6 inches, so intervals of 4
to 5 inches lose little; --check measures it.

``v`` is a hash of the .bin files and the page asks for them with it, so a rebuild never mixes builds.
No output belongs in this repository, which is public.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import hitter_charts as charts  # noqa: E402

FORMAT, MIN_PITCHES = 2, 250
VALUES = ["aggression", "decisions", "contact", "power"]
CELLS = {"aggression": (10, 14), "decisions": (10, 14), "contact": (10, 14), "power": (8, 11)}
DEFAULT = {"season": 2026, "player": 665742}  # Juan Soto


def splines(cells: int, points: int) -> np.ndarray:
    """(points, cells + 3): the uniform cubic B-splines over ``points`` even steps of the frame."""
    u = np.linspace(0, cells, points)
    i = np.minimum(u.astype(int), cells - 1)
    f, m = u - i, np.zeros((points, cells + 3))
    parts = ((1 - f) ** 3, 3 * f**3 - 6 * f**2 + 4, -3 * f**3 + 3 * f**2 + 3 * f + 1, f**3)
    for k, w in enumerate(parts):
        m[np.arange(points), i + k] = w / 6
    return m


BASIS = {v: (splines(nx, charts.NX), splines(nz, charts.NZ)) for v, (nx, nz) in CELLS.items()}
FIT = {v: (np.linalg.pinv(x), np.linalg.pinv(z)) for v, (x, z) in BASIS.items()}
SIZE = 4 + 8 + 16 + sum((nx + 3) * (nz + 3) for nx, nz in CELLS.values())


def level_map(g: pd.DataFrame, value: str) -> np.ndarray:
    return charts.value_map(g, value)[2] * charts.SCALE[value]


def squeeze(m: np.ndarray, value: str) -> tuple[np.float32, np.ndarray]:
    """(the value of one step, the coefficients in steps)."""
    x, z = FIT[value]
    c = z @ m @ x.T
    step = np.float32(max(np.abs(c).max(), 1e-6) / 127)
    return step, np.clip(np.rint(c / step), -127, 127).astype("i1")


def record(g: pd.DataFrame, check: list | None) -> bytes:
    maps = {v: level_map(g, v) for v in VALUES}
    steps, coefs = zip(*(squeeze(maps[v], v) for v in VALUES), strict=True)
    if check is not None:
        for v, step, c in zip(VALUES, steps, coefs, strict=True):
            x, z = BASIS[v]
            back = z @ (c * float(step)) @ x.T
            moved = np.digitize(back, charts.LEVELS) != np.digitize(maps[v], charts.LEVELS)
            check.append((v, np.abs(back - maps[v]).max(), 100 * moved.mean()))
    zone = [round(1200 * float(g[c].iloc[0])) for c in ("zone_bot", "zone_top")]
    # Aggression is shown to a tenth: rounded here once, so the page and the Python agree
    totals = [round(100 * round(100 * float(g[v].sum()) / len(g), 1 if v == "aggression" else 2))
              for v in VALUES]  # fmt: skip
    head = np.array(zone, "<u2"), np.array(totals, "<i2"), np.array(steps, "<f4")
    return b"".join(a.tobytes() for a in (*head, *coefs))


def leaders(df: pd.DataFrame, ids: list[int]) -> list[list[int]]:
    g = df[df["batter"].isin(ids)].groupby("batter")
    n = g.size()
    per100 = [100 * g[v].sum() / n for v in VALUES]
    scale = [10 if v == "aggression" else 100 for v in VALUES]
    return [[int(i) for i in n.index], n.tolist(),
            *[[round(x * k) for x in t] for t, k in zip(per100, scale, strict=True)]]  # fmt: skip


def build_season(path: Path, out: Path, names: dict, check: list | None):
    cols = ["season", "batter", "batter_name", "stand", "zone_x", "zone_z", "zone_bot", "zone_top", *VALUES]
    df = pd.read_parquet(path, columns=cols).astype({"stand": str, "batter_name": str})
    (season,) = df["season"].unique().tolist()
    ids, sides, pitches, records = [], "", [], []
    for (batter, stand), g in df.groupby(["batter", "stand"], sort=True):
        if len(g) >= MIN_PITCHES:
            ids.append(int(batter))
            sides += stand
            pitches.append(len(g))
            records.append(record(g, check))
            names[int(batter)] = g["batter_name"].iloc[-1]
    (out / f"{season}.bin").write_bytes(b"".join(records))
    text = json.dumps(leaders(df, ids), separators=(",", ":"))
    (out / f"leaders-{season}.json").write_bytes(text.encode())
    print(f"{season}: {len(set(ids))} hitters, {len(ids)} hitter-sides", flush=True)
    return int(season), [ids, sides, pitches]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("responses", nargs="+", type=Path, help="hitter_response.py's per-pitch files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check", action="store_true", help="also report what the compression loses")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty: another build's files would be counted in this one")
    names, check = {}, [] if a.check else None
    seasons = dict(sorted(build_season(p, a.out, names, check) for p in a.responses))
    files = sorted(a.out.glob("*.bin"))
    v = hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()[:10]
    index = {"format": FORMAT, "v": v, "built": f"{datetime.now(UTC):%Y-%m-%dT%H:%MZ}", "min": MIN_PITCHES,
             "size": SIZE, "default": {**DEFAULT, "season": max(seasons)},
             "names": dict(sorted(names.items())),
             "seasons": seasons}  # fmt: skip
    text = json.dumps(index, ensure_ascii=False, separators=(",", ":"))
    (a.out / "index.json").write_bytes(text.encode())
    if check:
        c = pd.DataFrame(check, columns=["value", "levels", "moved"]).groupby("value", sort=False)
        print("largest error on a map, in levels (a band is 2), and the % of the chart in another band")
        print(c.agg(["median", "max"]).round(2).to_string())
    for p in [a.out / "index.json", *files, *sorted(a.out.glob("leaders-*.json"))]:
        b = p.read_bytes()
        print(hashlib.sha256(b).hexdigest(), len(b), p.name)


if __name__ == "__main__":
    main()
