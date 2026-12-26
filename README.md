# pitch-modeling

Per-pitch **Stuff**, **Pitching** and **Location** run values for MLB pitches, from a set of
double/debiased machine learning (DML) pitch models trained on 2023–26 Statcast data.

* **Stuff**: what the pitch's physical characteristics are worth, independent of where it
  was thrown and in what count.
* **Pitching**: what the pitch is worth at its actual location and count.
* **Location**: the difference between the two, i.e. what the location added to (or took away
  from) the stuff.

Everything runs from `score_pitches.py` (numpy, pandas, lightgbm), with the pitch groups from
`pitch_groups.py` and the Level 1 pitch classifier `pitch_l1.py`.

## Install

```bash
pip install -r requirements.txt
```

`numba` is optional. With it, a full season (~700k pitches) scores in about a minute. Without
it, a float32 numpy fallback is used, spread across all cores.

## Usage

```bash
python score_pitches.py pitches.parquet --out values.csv
python score_pitches.py pitches.parquet --pitcher "Nolan McLean" --parts --out mclean.csv
```

| option | effect |
|---|---|
| `--out` | output file, `.csv` or `.parquet` |
| `--pitcher` | score only these pitchers (names or MLBAM ids) |
| `--parts` | add each value's balls / strikes / batted-ball split (the parts sum to the value) |
| `--probs` | add the nine outcome probabilities behind each value |
| `--count pre` | the input's `balls`/`strikes` are already the pre-pitch count |
| `--models`, `--constants` | alternative model / constant directories |
| `--kernel`, `--workers` | `numba` or `numpy` scoring kernel, and processes for the numpy kernel |
| `--no-abs` | score 2026 as-is: statfast's fixed ABS zone, no 2026 recalibration (see below) |

## Input

One row per pitch, in Statcast / MLB Stats API ("statfast") format, as a `.parquet` or `.csv`
file.

| | columns |
|---|---|
| required | `pitcher`, `pitch_type`, `p_throws`, `stand` |
| | `release_speed`, `release_extension`, `release_pos_x`, `release_pos_z`, `release_spin_rate`, `spin_axis` |
| | `vx0`, `vy0`, `vz0`, `ax`, `ay`, `az` (the 9-parameter fit at y = 50 ft) |
| | `plate_x`, `plate_z`, `sz_top`, `sz_bot`, `balls`, `strikes` |
| | `game_pk`, `at_bat_index`, `pitch_number`, and `game_date` or `season` |
| optional | `call_code`, `event_desc`, `events`: swing/take filter and `observed_rv` |
| | `home_team`: park elevation for spin efficiency (default 517 ft, the league average) |
| | `pitcher_name`, `batter` |
| | `hb`, `ivb` (statsapi break, inches), `release_pos_y`: the Level 1 pitch groups; without `hb`/`ivb` every pitch is grouped by its pitch type |

Notes:

* **Count.** `balls`/`strikes` are read as the count *after* the pitch (as the MLB Stats API
  reports it). The pre-pitch count is rebuilt from the previous pitch of the plate
  appearance, so pass every pitch of each plate appearance. Use `--count pre` if the file
  already has pre-pitch counts.
* **Whole outings.** Each pitch's differences from the pitcher's primary fastball (velocity,
  movement) come from the pitches passed in, so pass whole outings or seasons.
* **What gets scored.** With `call_code`, only swing/take decisions are scored, as in
  training: no pitchouts, bunts, or automatic or intentional balls. Pitches outside the
  Fastball, Breaking and Offspeed groups are dropped.
* **Pitch groups.** Each pitcher-game-pitch type takes its Level 1 family from `pitch_l1.py`
  (Fastball / Breaking Ball / Offspeed), using the arm-adjusted movement field only: movement
  rotated by the pitcher's estimated arm angle, plus velocity relative to his hardest pitches
  that game. Types the classifier leaves Unassigned (no `hb`/`ivb`, or outside its field) go
  by pitch type: Fastball FF, SI; Breaking SL, FC, SV, ST, KC, CU, CS; Offspeed CH, FS, FO;
  anything else is dropped. The arm-angle estimate uses pitcher height, which `pitch_l1.py`
  looks up from the MLB Stats API for pitchers not in its 2023–26 cache.
* **2026 (ABS).** statfast's 2026 `sz_top`/`sz_bot` are the fixed ABS zone, about 0.2 ft
  shorter than the pose-tracked zones the models were trained on, and ABS challenges changed
  how the zone is called. So 2026 MLB pitches are scored with each batter's pose-convention
  reference zone (`constants/abs_2026.json`; the ABS zone is kept as `sz_top_abs`/`sz_bot_abs`),
  and the location-aware swing, called-strike and whiff stages are recalibrated to 2026's
  swings and calls, with the matching league-wide shift on Stuff as used (`abs_2026.py`).
  Pitching, Stuff as used and Location change; count-neutral Stuff does not. `--no-abs` turns
  it off; in-process callers of `score()` pass `env=abs_2026.load("constants/abs_2026.json")`.

## Output

One row per scored pitch: ids, count, pitch type and group, plate location, the observed
outcome (with `call_code`), and these values. All are **runs per pitch from the pitcher's
side** (+ = good for the pitcher); multiply by 100 for runs per 100 pitches ("rv100").

| column | meaning |
|---|---|
| `stuff_rv` | Stuff, count-neutral: the pitch over the league's location mix, valued in each count at that count's run values, then averaged over the league's count mix (the same mix for every pitch) |
| `stuff_rv_asused` | Stuff at the pitch's actual count (league location mix) |
| `pitching_rv` | the pitch at its actual location and count |
| `location_rv` | `pitching_rv − stuff_rv_asused` |
| `observed_rv` | the run value of what actually happened, in that count |

## Plus scales

Average a value over a unit's pitches, convert it to rv100, and scale it:

```
plus = 100 + 15 × (rv100 − mean) / sd
```

`constants/plus_scale_constants.json` has the mean and sd (rv100) of each value for four
aggregations. They are pooled over every 2020–26 unit scored by this script (4.5M pitches;
2026 with the ABS adjustment), weighted by pitches times a light recency weight,
0.9^(2026 − season): 1 for 2026, 0.53 for 2020. 2023–26 are the models' training seasons;
2020–22 are scored as 2023.

| aggregation | keys | 2020–26 units |
|---|---|---|
| `pitcher_season` | pitcher, season | 5,969 |
| `pitcher_season_pitch_type` | pitcher, season, `pt` | 25,781 |
| `pitcher_game` | pitcher, `game_pk` | 133,068 |
| `pitcher_game_pitch_type` | pitcher, `game_pk`, `pt` | 463,807 |

Each covers `stuff_rv`, `stuff_rv_asused`, `pitching_rv` and `location_rv`. Smaller units
have wider SDs, because more of their spread is noise, so use the constants for the
aggregation you computed.

```python
import json
import pandas as pd

v = pd.read_csv("values.csv")
scale = json.load(open("constants/plus_scale_constants.json"))
c = scale["aggregations"]["pitcher_game"]["columns"]
g = v.groupby(["pitcher", "game_pk"])[["stuff_rv", "pitching_rv", "location_rv"]].mean() * 100
for col, name in (("stuff_rv", "Stuff+"), ("pitching_rv", "Pitching+"), ("location_rv", "Location+")):
    g[name] = 100 + 15 * (g[col] - c[col]["mean"]) / c[col]["sd"]
```

## In-Game Values (Count, Bases and Outs)

`score_pitches.py` prices a pitch by its count alone, which is right for judging the pitcher. For
telling the story of a game, `game_state.py` prices the same outcome probabilities in the full
state the pitch was thrown in: count, bases and outs.

```bash
python statsapi_pitches.py --game 824972 --out game.parquet      # or --start / --end dates
python game_state.py game.parquet --out values.csv --innings innings.csv --games games.csv \
    --pitcher "Framber Valdez"
```

`statsapi_pitches.py` writes one row per pitch, plus one per event between pitches (steals, wild
pitches, pickoffs, intentional walks), so an inning's rows account for all its runs. Its file also
works in `score_pitches.py` with `--count pre`. All values are runs, + = good for the pitcher:

| column | meaning |
|---|---|
| `actual_rv` | what the row did to the inning: expected runs before, less expected runs after, less runs scored |
| `state_rv` | what the pitch deserved in that spot (Pitching, priced by count, bases and outs) |
| `state_stuff_rv`, `state_location_rv` | its Stuff and Location parts |
| `result_rv` | the outcome it got, with the usual runner advancement, less `state_rv` |
| `play_rv` | the rest: double plays turned or missed, extra bases, steals, wild pitches, unscored rows |
| `context_rv` | `state_rv - pitching_rv`: what the bases and outs added to the pitch's value |
| `x_dp`, `dp` | the pitch's double-play chance, and whether it got one (ground balls only) |

`actual_rv = state_rv + result_rv + play_rv`, exactly, and over any part of an inning
`sum(actual_rv)` = expected runs at the start, less expected runs left at the end, less runs
allowed. `--innings` sums these per pitcher and half-inning, with peak trouble (`re_peak`), jams
(`jam_*`: from the first plate appearance or entry with 0.9+ expected runs) and a short `story`.

### PLA

Every pitch's value is also given in earned runs: the league's earned runs per pitch that season
(0.0280 in 2026), less its run value over the league's mean (0.0008). PLA puts their sum on a per-9
scale, so it reads like ERA:

```
pitch runs = league earned runs per pitch - (run value - league mean run value)
PLA        = 9 x pitch runs / IP
```

A season's pitch runs sum to its earned runs, so league PLA equals league ERA (4.18 in 2026). Pitch
runs add up like runs, from any starting point. An average pitch is worth about 0.028 and good ones
are below 0, so a run of excellent pitches can lower the total (1.7% of pitcher innings finish below
0). The league rates are in `constants/pla_league.json`.

| column | in | meaning |
|---|---|---|
| `pla_runs`, `pla` | pitches, innings, games / innings, games | standard PLA, from `pitching_rv` (count only): how well he pitched |
| `narrative_pla_runs`, `narrative_pla` | the same | Narrative PLA, from `state_rv` (count, bases and outs): how well he pitched in the spots he was in |
| `earned_runs`, `era` | the same | earned runs that scored while he pitched, for comparison |

* **`era` is not always the official one.** It counts the runs that scored while he was pitching, not
  the ones charged to him, so the two differ when runners are inherited.
* **Pitches per out count.** Each pitch adds the league rate, so a quick inning has a lower PLA than a
  long one with the same quality of pitches.
* **Pitches the models do not score** count as average. Rows that are not pitches count as 0.

IP counts every out made while he was pitching (`outs_made`); four seasons of them match MLB's
official totals exactly. For any other split, sum `pla_runs`, `narrative_pla_runs`, `earned_runs`
and `outs_made` and pass the table to `game_state.pla()`. Do not average PLAs. One inning is a small
sample: a typical inning PLA can be far from his game PLA, and with no outs there is none.

`story` calls an inning well or poorly pitched when `narrative_pla_runs` is 0.1 or more under or over the
league's earned runs for the outs he got.

Over a season the two PLAs nearly agree (r = 0.990, 521 pitcher-seasons of 100+ IP); they part ways
within a game. In alternating-game halves, `pla` tracks ERA in the other half (r = 0.29) better
than ERA does (0.18).

### PLV Strikeouts and Walks

`plv_k` and `plv_bb` value every pitch in strikeouts and walks, the way `narrative_pla_runs` does in
earned runs, so they add up over an inning, a game or any other split:

    plv_k = league strikeouts per pitch + (what the pitch added - the league's mean)

What a pitch adds is the change in the chance that the plate appearance ends in a strikeout. The
league's chance from each count (`k_by_count` in `constants/pla_league.json`: 22% at 0-0, 45% at 0-2)
is weighted by the Pitching chances of a ball, called strike, whiff and foul (`p_*` in the pitch
file); a ball in play or a hit batter takes it to 0. Walks work the same way. An average pitch in 2026
is worth 0.057 strikeouts and 0.023 walks. Bases and outs play no part.

`--innings` and `--games` sum them and divide by plate appearances:

| column | meaning |
|---|---|
| `pa`, `k`, `bb`, `k_pct`, `bb_pct` | what happened, rates as fractions; walks include intentional ones |
| `plv_k`, `plv_bb`, `plv_k_pct`, `plv_bb_pct` | what his pitches deserved |

League PLV K% and BB% equal the actual ones in every season. By pitcher, 2023-26:

| correlation | K% | BB% |
|---|---|---|
| PLV rate with the actual rate, season (400+ PA) | 0.78-0.81 | 0.84-0.90 |
| PLV rate with the actual rate, same start (18+ PA) | 0.52-0.55 | 0.73-0.74 |
| PLV rate with the actual rate, his next start | 0.24-0.27 | 0.11-0.14 |
| actual rate with the actual rate, his next start | 0.13-0.21 | 0.07-0.09 |

A strike lowers the chance of a walk, so good pitches are often below 0 in `plv_bb`: about 21% of
pitcher innings and 3% of starts sum to less than 0 walks. For strikeouts it is 0.2% of innings.

`game_state.pa_rates()` gives the rates for any split of summed columns.

### How It Differs From Pitching

* **State values.** Expected runs for all 288 states, from every 2023-26 regular-season game.
* **Outs by type.** The in-play model has one "field out". A LightGBM model on location, count and
  stuff splits it into ground, air and popup outs (held-out log loss 0.857, against 0.952 for the
  league rates), so grounders earn double plays and fly balls risk sacrifice flies.
* **Men-on adjustment.** The pitch models do not see the runners, but hitters and defenses play
  differently with men on: with a man on third and under two outs, singles are 20-53% more common
  than the models expect. League-wide multipliers by base-out state correct for it.

**Description, not skill.** Split-half reliability by alternating games, scaled to a full season,
for 742 pitcher-seasons of 1,200+ pitches in 2023-26 (the models were trained on these seasons):

| measure | reliability |
|---|---|
| `state_rv`, all pitches | 0.90 |
| `state_rv` with runners in scoring position, less otherwise | 0.53 |
| the same split in outcomes (`state_rv + result_rv`) | 0.08 |
| `x_dp` per double-play situation | 0.83 |
| actual double plays per situation | 0.28 |
| runs saved per jam: `state_rv` / actual | 0.64 / 0.18 |

So `result_rv`, `play_rv` and runs saved in jams say what happened; `state_rv` and `x_dp` are the
ones to use for whether a pitcher tends to do it.

`fit_game_state.py` refits `constants/run_expectancy_state.json` and
`models/out_type_lgb_2326.json` from `statsapi_pitches.py` seasons, and with `--steps pla`
`constants/pla_league.json` from `game_state.py` outputs of whole seasons.

## How it works

Four chained models cover the pitch outcomes:

1. swing / take
2. called strike / ball
3. whiff / foul / in play
4. batted-ball result (out, 1B, 2B, 3B, HR)

Each is fit separately for Fastball, Breaking and Offspeed pitches, against same- and
opposite-handed batters. Every stage is a sequential logit with a DML design:

* A location model l(W) uses plate location, count and handedness.
* A stuff index D(S) uses velocity, movement, release, extension, spin, spin efficiency,
  seam-shifted wake and differences from the primary fastball. Pitch type is never an input.
  D(S) is fit to what location does not explain, and its effect is estimated per count.

The swing / take stage then gets a **swing-location layer**, for Pitching only. A stuff index added
to a location curve can raise or lower the curve but not change its shape, so a cutter and a
curveball (both Breaking) would get the same swing pattern over the plate. The layer is one
LightGBM model per pitch group that corrects the swing log-odds using location, count, handedness
and the stuff features together. It was fit on swing probabilities held out by pitcher. Stuff
does not use it: location beside release and movement gives away the pitch's approach angle.

The chained probabilities for the nine outcomes (ball, called strike, whiff, foul, and five
batted-ball results) are valued with linear weights.

* **Stuff** averages each pitch over stored league location samples, and over counts.
* **Pitching** uses the pitch's own location and count, with the swing-location layer.

| path | contents |
|---|---|
| `score_pitches.py` | the scorer |
| `pitch_groups.py`, `pitch_l1.py` | pitch groups: the Level 1 classifier, then the pitch-type fallback |
| `models/pitch_l1_v1.npz` | the frozen Level 1 classifier (movement fields, arm-angle estimator, height cache) |
| `models/*_logit_2326.pkl` | the four fitted models (plain dicts of LightGBM model strings and numpy arrays); the swing / take file also holds the swing-location layer (`swing_layer`) |
| `constants/count_mix.json` | league share of each pre-pitch count |
| `constants/run_values.csv` | count-neutral (average) run value of each outcome; for reference, the scorer prices every value by count |
| `constants/run_values_by_count.csv` | run value of each outcome in each count |
| `constants/plus_scale_constants.json` | plus-scale constants: pitcher season / season × pitch type / game / game × pitch type (2020–26) |
| `abs_2026.py`, `constants/abs_2026.json` | the 2026 ABS adjustment: reference zones and recalibrated stages |

On all 709,099 scored 2026 pitches, this script reproduces the reference pipeline's values
exactly (every pitch, every value, and the same pitch groups).
