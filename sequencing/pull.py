"""Pull one season of regular-season Savant pitches, a parquet per day (resumable).

    python pull.py 2025 OUT_DIR [threads]
"""
import io
import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

SPAN = {2023: ("2023-03-30", "2023-10-02"), 2024: ("2024-03-20", "2024-09-30"),
        2025: ("2025-03-18", "2025-09-28"), 2026: ("2026-03-25", "2026-09-27")}
URL = ("https://baseballsavant.mlb.com/statcast_search/csv?all=true&type=details&hfGT=R%7C"
       "&game_date_gt={d}&game_date_lt={d}&player_type=pitcher")
DROP = ["spin_dir", "spin_rate_deprecated", "break_angle_deprecated", "break_length_deprecated",
        "tfs_deprecated", "tfs_zulu_deprecated", "umpire", "sv_id", "age_pit_legacy", "age_bat_legacy"]
CAP = 25_000
STOP = []


def game_days(season):
    """The days with regular-season games, and how many games each had."""
    a, b = SPAN[season]
    u = (f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&gameType=R&startDate={a}&endDate={b}"
         "&fields=dates,date,games,gamePk,officialDate,status,codedGameState")
    with urllib.request.urlopen(u, timeout=60) as r:
        dates = json.load(r)["dates"]
    days = {g["officialDate"] for d in dates for g in d["games"] if g["status"]["codedGameState"] == "F"}
    return sorted(days)


def pull(day, out):
    f = out / f"{day}.parquet"
    if f.exists() or STOP:
        return 0
    for k in range(5):
        try:
            r = subprocess.run(["curl", "-s", "-m", "180", "-w", "%{stderr}%{http_code}", URL.format(d=day)],
                               capture_output=True)
            code, text = r.stderr.decode()[-3:], r.stdout
            if code in ("403", "429"):  # refused: stop asking, do not retry
                STOP.append(f"{day}: HTTP {code}")
                return 0
            if code != "200":
                raise ValueError(f"HTTP {code}")
            df = pd.read_csv(io.BytesIO(text), low_memory=False)
            if "pitch_number" not in df or len(df) >= CAP:
                raise ValueError(f"{day}: unexpected reply, {len(df)} rows")
            df = df.drop(columns=[c for c in DROP if c in df])
            for c in df.columns:  # a day with an empty column must not change its type
                if df[c].dtype != object and df[c].dtype.kind == "f":
                    df[c] = df[c].astype("float64")
            df.to_parquet(f, index=False)
            return len(df)
        except Exception as e:
            print("retry", day, k, repr(e)[:150], flush=True)
            time.sleep(5 * (k + 1))
    print("FAILED", day, flush=True)
    return 0


def main():
    season, out = int(sys.argv[1]), Path(sys.argv[2]) / sys.argv[1]
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    out.mkdir(parents=True, exist_ok=True)
    days, t0, n = game_days(season), time.time(), 0
    print(season, len(days), "days", flush=True)
    with ThreadPoolExecutor(threads) as ex:
        for i, k in enumerate(ex.map(lambda d: pull(d, out), days)):
            n += k
            if i % 30 == 29:
                print(season, i + 1, f"{n:,} rows, {time.time() - t0:.0f}s", flush=True)
    if STOP:
        print("REFUSED", STOP, flush=True)
    print(season, "DONE", len(list(out.glob("*.parquet"))), "of", len(days), f"{time.time() - t0:.0f}s", flush=True)


main()
