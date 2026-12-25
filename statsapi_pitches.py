"""MLB Stats API games -> scorer-format pitches with the base-out state of every pitch.

    python statsapi_pitches.py --game 823570 --out pitches.parquet
    python statsapi_pitches.py --start 2026-09-01 --end 2026-09-07 --out pitches.parquet

One row per *state change opportunity*: every pitch, plus every event between pitches that moved
a runner, made an out or changed the count (pickoffs, steals, balks, intentional walks,
pitch-clock violations), so that a half-inning's rows account for all of its runs and outs.
``row_type`` says which; only the pitches have tracking data.

Beside score_pitches.py's input columns (``balls`` / ``strikes`` here are the count *before* the
pitch: score with ``--count pre``), each row has

    inning, top                 half-inning
    outs, bases                 before the row; bases is a bit mask, 1B = 1, 2B = 2, 3B = 4
    outs_post, bases_post       after it (outs_post = 3 ends the half-inning)
    balls_post, strikes_post    the count after it, 0-0 once the plate appearance is over
    runs, earned_runs           runs that scored on it, and how many were earned
    trajectory, launch_speed, launch_angle     batted balls
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

API = "https://statsapi.mlb.com/api/v1"
FIELDS = (
    "allPlays,result,event,eventType,about,atBatIndex,halfInning,inning,count,balls,strikes,outs,"
    "matchup,batter,id,fullName,pitcher,batSide,pitchHand,code,postOnFirst,postOnSecond,"
    "postOnThird,runners,movement,originBase,start,end,isOut,details,runner,playIndex,playEvents,"
    "description,call,type,pitchData,startSpeed,strikeZoneTop,strikeZoneBottom,coordinates,aX,aY,"
    "aZ,vX0,vY0,vZ0,x0,y0,z0,pX,pZ,breaks,breakVerticalInduced,breakHorizontal,spinRate,"
    "spinDirection,extension,hitData,launchSpeed,launchAngle,trajectory,index,pitchNumber,isPitch,"
    "isSubstitution,player,replacedPlayer,base,earned"
)
BIT = {"1B": 1, "2B": 2, "3B": 4}


def _get(path: str, tries: int = 4) -> dict:
    for k in range(tries):
        try:
            with urllib.request.urlopen(f"{API}/{path}", timeout=60) as r:
                return json.load(r)
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(2**k)
    raise AssertionError


def schedule(start: str, end: str, game_types: str = "R") -> list[dict]:
    """Finished games between two dates: game_pk, date, home team."""
    d = _get(f"schedule?sportId=1&startDate={start}&endDate={end}&gameType={game_types}"
             "&hydrate=team&fields=dates,date,games,gamePk,officialDate,status,codedGameState,"
             "teams,home,away,team,abbreviation")  # fmt: skip
    games = {g["gamePk"]: g for day in d["dates"] for g in day["games"]
             if g["status"]["codedGameState"] in "FO"}  # fmt: skip
    return [{"game_pk": pk, "game_date": g["officialDate"],
             "home_team": g["teams"]["home"]["team"]["abbreviation"],
             "away_team": g["teams"]["away"]["team"]["abbreviation"]}
            for pk, g in games.items()]  # fmt: skip


def _mask(bases: dict) -> int:
    return sum(bases)


def _pitcher_at(play: dict) -> list[dict]:
    """The pitcher at each play event (matchup.pitcher is whoever finished the at-bat)."""
    now, out = play["matchup"]["pitcher"], []
    for e in reversed(play["playEvents"]):
        out.append(now)
        if e["details"].get("eventType") == "pitching_substitution" and e.get("replacedPlayer"):
            now = {"id": e["replacedPlayer"]["id"], "fullName": None}
    return out[::-1]


def parse_game(game: dict, plays: list[dict]) -> tuple[list[dict], int]:
    """The game's rows, and how many plays ended in a base-out state other than the feed's."""
    rows, bad = [], 0
    half, bases, outs = None, {}, 0  # bases: bit -> runner id
    for play in plays:
        about, res, m = play["about"], play.get("result", {}), play["matchup"]
        if (about["inning"], about["halfInning"]) != half:
            half, bases, outs = (about["inning"], about["halfInning"]), {}, 0
        moves: dict[int, dict] = {}
        for r in play["runners"]:
            mv, i = r["movement"], r["details"]["playIndex"]
            leg = moves.setdefault(i, {}).setdefault(
                r["details"]["runner"]["id"], {"start": mv["start"], "out": False})  # fmt: skip
            leg["end"], leg["out"] = mv["end"], leg["out"] or bool(mv["isOut"])
            leg["earned"] = bool(r["details"].get("earned"))
        events, pitchers = play["playEvents"], _pitcher_at(play)
        seen = {e["index"] for e in events}
        extra = [{"index": i, "details": {}, "isPitch": False} for i in sorted(set(moves) - seen)]
        pitchers += [m["pitcher"]] * len(extra)
        events = events + extra
        moved = [e["index"] for e in events if e.get("isPitch") or e["index"] in moves]
        last = moved[-1] if moved else None
        balls = strikes = n = 0
        for e, who in zip(events, pitchers, strict=True):
            det = e["details"]
            if det.get("eventType") == "runner_placed":
                bases[2] = e["player"]["id"]
                continue
            pre = (_mask(bases), outs, balls, strikes)
            runs = earned = 0
            legs = moves.get(e["index"], {})
            # by base as well as by id: a pinch runner takes over a base under a new id
            left = {BIT.get(leg["start"]) for leg in legs.values()}
            bases = {b: r for b, r in bases.items() if r not in legs and b not in left}
            for rid, leg in legs.items():
                if leg["out"]:
                    outs += 1
                elif leg["end"] == "score":
                    runs += 1
                    earned += leg["earned"]
                elif leg["end"] in BIT:
                    bases[BIT[leg["end"]]] = rid
            c = e.get("count", {})
            balls, strikes = min(c.get("balls", balls), 4), min(c.get("strikes", strikes), 3)
            post = (_mask(bases), outs, balls, strikes)
            pitch = bool(e.get("isPitch"))
            if not pitch and post == pre and not runs:
                continue
            over = e["index"] == last or outs >= 3
            pd_, hit = e.get("pitchData", {}), e.get("hitData", {})
            xyz, brk = pd_.get("coordinates", {}), pd_.get("breaks", {})
            n += pitch
            rows.append({
                **game, "inning": about["inning"], "top": about["halfInning"] == "top",
                "at_bat_index": about["atBatIndex"], "event_index": e["index"], "pitch_number": n,
                "row_type": "pitch" if pitch else "event",
                "pitcher": who["id"], "pitcher_name": who.get("fullName"),
                "batter": m["batter"]["id"], "batter_name": m["batter"].get("fullName"),
                "p_throws": m["pitchHand"]["code"], "stand": m["batSide"]["code"],
                "bases": pre[0], "outs": pre[1], "balls": pre[2], "strikes": pre[3],
                "bases_post": post[0], "outs_post": post[1],
                "balls_post": 0 if over else balls, "strikes_post": 0 if over else strikes,
                "runs": runs, "earned_runs": earned, "last_of_pa": over,
                "pitch_type": det.get("type", {}).get("code") if pitch else None,
                "call_code": (det.get("call") or {}).get("code") if pitch else None,
                "event_desc": res.get("event") if over else det.get("event"),
                "events": res.get("eventType") if over else det.get("eventType"),
                "release_speed": pd_.get("startSpeed"), "release_extension": pd_.get("extension"),
                "release_pos_x": xyz.get("x0"), "release_pos_y": xyz.get("y0"),
                "release_pos_z": xyz.get("z0"),
                "vx0": xyz.get("vX0"), "vy0": xyz.get("vY0"), "vz0": xyz.get("vZ0"),
                "ax": xyz.get("aX"), "ay": xyz.get("aY"), "az": xyz.get("aZ"),
                "plate_x": xyz.get("pX"), "plate_z": xyz.get("pZ"),
                "sz_top": pd_.get("strikeZoneTop"), "sz_bot": pd_.get("strikeZoneBottom"),
                "release_spin_rate": brk.get("spinRate"), "spin_axis": brk.get("spinDirection"),
                "hb": brk.get("breakHorizontal"), "ivb": brk.get("breakVerticalInduced"),
                "trajectory": hit.get("trajectory"), "launch_speed": hit.get("launchSpeed"),
                "launch_angle": hit.get("launchAngle"),
            })  # fmt: skip
        want = sum(b for b, k in ((1, "postOnFirst"), (2, "postOnSecond"), (4, "postOnThird"))
                   if m.get(k))  # fmt: skip
        if outs != play["count"]["outs"] or (outs < 3 and _mask(bases) != want):
            bad += 1
            outs = play["count"]["outs"]
            keep = {1: "postOnFirst", 2: "postOnSecond", 4: "postOnThird"}
            bases = {b: m[k]["id"] for b, k in keep.items() if m.get(k)}
            if rows:  # carry on from the feed's own state
                rows[-1].update(bases_post=_mask(bases), outs_post=outs)
    return rows, bad


def fetch(games: list[dict], workers: int = 8) -> tuple[pd.DataFrame, int]:
    """Every game's rows, and the count of plays whose state had to be reset to the feed's."""
    def one(g):
        return parse_game(g, _get(f"game/{g['game_pk']}/playByPlay?fields={FIELDS}")["allPlays"])

    with ThreadPoolExecutor(workers) as pool:
        got = list(pool.map(one, games))
    df = pd.DataFrame([r for rows, _ in got for r in rows])
    if len(df):  # a mid-at-bat pitching change leaves the replaced pitcher's name blank
        names = df.dropna(subset=["pitcher_name"]).drop_duplicates("pitcher")
        names = names.set_index("pitcher")["pitcher_name"]
        df["pitcher_name"] = df["pitcher_name"].fillna(df["pitcher"].map(names))
    return df, sum(b for _, b in got)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--game", type=int, nargs="+", help="game_pk(s)")
    ap.add_argument("--start", help="first date (YYYY-MM-DD)")
    ap.add_argument("--end", help="last date (default: --start)")
    ap.add_argument("--types", default="R", help="game types (R, or e.g. F,D,L,W: postseason)")
    ap.add_argument("--out", required=True, help=".parquet or .csv")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.game:
        d = _get("schedule?sportId=1&hydrate=team&gamePks=" + ",".join(map(str, a.game)))
        games = [{"game_pk": g["gamePk"], "game_date": g["officialDate"],
                  "home_team": g["teams"]["home"]["team"]["abbreviation"],
                  "away_team": g["teams"]["away"]["team"]["abbreviation"]}
                 for day in d["dates"] for g in day["games"]]  # fmt: skip
        games = list({g["game_pk"]: g for g in games}.values())
    elif a.start:
        games = schedule(a.start, a.end or a.start, a.types)
    else:
        sys.exit("give --game or --start")
    df, bad = fetch(games, a.workers)
    df.to_parquet(a.out, index=False) if a.out.endswith(".parquet") else df.to_csv(a.out, index=False)
    print(f"{len(games):,} games, {len(df):,} rows -> {a.out} ({bad} plays reset to the feed's state)")


if __name__ == "__main__":
    main()
