"""The Mix Changes page's data (blandalytics.com/mix-changes/): every pitch mix change pitch_mix.py finds, and what
the page draws a pitcher's chart from.

    python site/mix-changes/build.py data/mlb/2020.parquet ... data/mlb/2026/2026-10.parquet --out OUT_DIR
    python site/mix-changes/build.py 2026.parquet 2027.parquet --out OUT_DIR --season 2027

The files are statfast-format pitches (the site's data/mlb/), whole seasons or parts of them, in any order. Only the
regular season is used, and the first season only as the one before the next. --season rebuilds that one and keeps the
others already in OUT_DIR. OUT_DIR gets the keys the page loads from the bucket, under mix-changes/:

  index.json    {format, line, window, types: [[code, name]], names: {id: name}, columns,
                seasons: [{season, v, through, ids, sizes}], changes: [a row each, in ``columns``' order]}
  <season>.bin  a JSON record per pitcher (see record), one after another in ids' order and as long as ``sizes`` says,
                so the page asks for the one it draws (a Range request)

A season's pitches are a string, a letter each for its place in ``types`` (a, b, c ...), so that the page can count any
stretch of them. Usages and differences are whole numbers, in tenths of a percent. ``v`` is a hash of the .bin file and
the page asks for it with that, so a rebuild never mixes builds. No output belongs in this repository, which is public.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import accumulate
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pitch_mix as pm

FORMAT = 1
STEP = 10  # pitches from one point of the line to the next
SEEN = 0.5  # percent of the mix before or after a change, for a type to be in its row
COLUMNS = ["season", "id", "team", "starter", "number", "date", "pitch", "last", "began", "start", "difference",
           "since", "usage"]  # fmt: skip


def teams(paths: list[Path]) -> dict[tuple[int, int], str]:
    """The team a pitcher threw for, by pitcher and game."""
    out = {}
    for path in paths:
        d = pd.read_parquet(path, columns=["pitcher", "game_pk", "field_team"])
        d = d.drop_duplicates(["pitcher", "game_pk"])
        out.update(zip(zip(d["pitcher"].astype(int), d["game_pk"].astype(int)), d["field_team"].astype(str)))
    return out


def tenths(x: np.ndarray) -> list[int]:
    return np.rint(10 * np.asarray(x)).astype(int).tolist()


def usage(mix: pm.Mix) -> np.ndarray:
    return 100 * mix[0] / mix[0].sum()


def packed(doc: object) -> bytes:
    return json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()


def record(now: pm.Season, last: pm.Season | None, team: str, line: np.ndarray, found: list) -> dict:
    """What the page draws a pitcher-season from."""
    return {
        "team": team,
        "starter": int(now.starter),
        "pitches": "".join(chr(97 + k) for k in now.k),
        "outings": np.diff(now.ends).tolist(),  # the pitches in each
        "dates": "".join(f"{d:%m%d}" for d in now.dates),
        "line": [None if np.isnan(v) else round(1000 * v) for v in line[STEP - 1 :: STEP].tolist()],
        "found": [[hit, start, round(1000 * float(line[hit - 1]))] for hit, start in found],
        "last": last.part()[0].astype(int).tolist() if last else None,  # last season's pitches, by type
    }


def changes(now: pm.Season, last: pm.Season | None, team: list[str], found: list) -> list[list]:
    """A row for each change, in COLUMNS' order."""
    rows = []
    mixes = pm.phases(now, last, found) if found else []
    for i, (hit, start) in enumerate(found):
        game, then, since = now.outing(hit), mixes[i], mixes[i + 1]
        was, use = usage(then), usage(since)
        rows.append([
            now.year, now.pitcher, team[game], int(now.starter), i + 1, f"{now.dates[game]:%m%d}", hit,
            int(not i and pm.earlier(now, last, start) is not None),  # 1: from last season, 0: from earlier in this one
            f"{now.dates[now.outing(start + 1)]:%m%d}", start,
            tenths(100 * pm.moved(now.part(start, hit), then))[0], tenths(100 * pm.moved(since, then))[0],
            [[k, *tenths([was[k], use[k]])] for k in np.flatnonzero(np.maximum(was, use) >= SEEN).tolist()],
        ])  # fmt: skip
    return rows


def check(index: dict, out: Path, lines: dict[tuple[int, int], np.ndarray]) -> None:
    """Read the files back as the page does: every change's usage from the pitches, and the line between its points."""
    of, bad, off = dict(zip(COLUMNS, range(len(COLUMNS)))), 0, []
    rows = {(r[0], r[1], r[of["number"]]): r for r in index["changes"]}
    for s in index["seasons"]:
        data, ends = (out / f"{s['season']}.bin").read_bytes(), list(accumulate(s["sizes"], initial=0))
        for who, a, b in zip(s["ids"], ends, ends[1:]):
            r = json.loads(data[a:b])
            k = np.frombuffer(r["pitches"].encode(), "u1") - 97
            starts = [start for _, start, _ in r["found"]] + [len(k)]
            for i, (hit, start, _) in enumerate(r["found"]):
                row = rows[s["season"], who, i + 1]
                use = 1000 * np.bincount(k[start : starts[i + 1]], minlength=len(pm.TYPES)) / (starts[i + 1] - start)
                bad += row[of["pitch"]] != hit or any(abs(use[t] - u) > 0.51 for t, _, u in row[-1])
            line = lines.get((who, s["season"]))
            if line is not None:
                at, points = np.arange(STEP, len(k) + 1, STEP), np.array(r["line"], float)
                each = np.interp(np.arange(1, len(k) + 1), at, points, left=np.nan, right=np.nan) if len(at) else []
                off.append(np.abs(each - 1000 * line)[~np.isnan(each - line)] / 10)
    off = np.concatenate(off)
    print(f"check: {len(rows)} changes read back, {bad} different; the line as drawn is within "
          f"{np.percentile(off, 99):.1f} points of the real one on 99% of pitches")  # fmt: skip
    if bad:
        raise SystemExit("the files don't match the changes")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path, nargs="+", help="the seasons' pitches, and those of the season before the first")
    ap.add_argument("--out", type=Path, required=True, help="the folder for index.json and the seasons' files")
    ap.add_argument("--season", type=int, help="rebuild only this one, into a folder that has the others")
    ap.add_argument("--check", action="store_true", help="also read the files back and compare")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    index = {"seasons": [], "changes": [], "names": {}}
    if a.season:
        index = json.loads((a.out / "index.json").read_text(encoding="utf-8"))
        if index["format"] != FORMAT:
            ap.error(f"{a.out} is another format: build every season")
    elif any(a.out.iterdir()):
        ap.error(f"{a.out} is not empty: pass --season to rebuild one season in it")

    df, team = pm.load(a.data), teams(a.data)
    games = {(int(p), int(y)): [team[int(p), int(g)] for g in dict.fromkeys(v)]
             for (p, y), v in df.groupby(["pitcher", "season"], sort=False)["game_pk"]}  # fmt: skip
    book = pm.seasons(df)
    have = {y for _, y in book}
    years = [a.season] if a.season else sorted(have)[1:]
    if not years or not all({y, y - 1} <= have for y in years):
        ap.error("every season needs its own pitches and those of the one before it")

    seasons = {s["season"]: s for s in index["seasons"] if s["season"] not in years}
    rows = [r for r in index["changes"] if r[0] not in years]
    names, lines = index["names"], {}
    for year in years:
        ids, records = [], []
        for (who, y), now in sorted(book.items()):
            if y != year or now.n < pm.WINDOW:
                continue
            last = pm.before(book, now)
            line, found = pm.track(now, last)
            ids.append(who)
            records.append(packed(record(now, last, games[who, y][-1], line, found)))
            rows += changes(now, last, games[who, y], found)
            names[str(who)], lines[who, y] = now.name, line  # the name as in the latest season built
        data = b"".join(records)
        (a.out / f"{year}.bin").write_bytes(data)
        seasons[year] = {
            "season": year, "v": hashlib.sha256(data).hexdigest()[:10],
            "through": f"{df.loc[df['season'] == year, 'game_date'].max():%Y-%m-%d}",
            "ids": ids, "sizes": [len(r) for r in records],
        }  # fmt: skip
    rows.sort(key=lambda r: (-r[0], -int(r[COLUMNS.index("date")]), names[str(r[1])]))
    index = {
        "format": FORMAT, "line": round(1000 * pm.LINE), "window": pm.WINDOW, "step": STEP,
        "types": list(pm.NAMES.items()), "names": dict(sorted(names.items())), "columns": COLUMNS,
        "seasons": [seasons[y] for y in sorted(seasons, reverse=True)], "changes": rows,
    }  # fmt: skip
    (a.out / "index.json").write_bytes(packed(index))
    for s in index["seasons"]:
        n = sum(r[0] == s["season"] for r in rows)
        print(f"{s['season']}: {len(s['ids'])} pitchers, {n} changes, through {s['through']}")
    if a.check:
        check(index, a.out, lines)
    for p in [a.out / "index.json", *(a.out / f"{y}.bin" for y in sorted(seasons))]:
        b = p.read_bytes()
        print(hashlib.sha256(b).hexdigest()[:16], f"{len(b):>9,}", p.name)


if __name__ == "__main__":
    main()
