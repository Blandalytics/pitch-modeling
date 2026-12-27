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

## Hitter Response

What a hitter did with each pitch, against what the models expected from it.

```bash
python hitter_response.py statfast_2026.parquet --out response_2026.parquet --summary hitters_2026.csv
python hitter_charts.py response_2026.parquet --hitter "Yordan Alvarez" --out charts/
```

![Four contour maps of where Yordan Alvarez added value in 2026](assets/example_sheet.png)

The nine outcome probabilities behind Pitching are valued at the count the pitch was thrown in
(`run_values_by_count.csv`, here + = good for the hitter). Each value is a step up the chain of
models, so on a ball in play Decisions + Contact + Power is the batted ball's value less the
pitch's expected value.

| value | per | what it is |
|---|---|---|
| `aggression` | pitch | swing (1 or 0) minus the expected swing rate |
| `decisions` | pitch | the expected value of the choice made (swing or take) minus the pitch's |
| `contact` | swing | the whiff, the foul or the expected ball in play, minus the swing's expected value |
| `power` | ball in play | the batted ball's value minus the expected ball in play's |
| `aware_contact` | swing | Contact with a ball in play worth what this hitter's Power makes it worth there |
| `aware_decisions` | pitch | Decisions with a swing worth what this hitter's Contact and Power make it worth there |

* **Batted balls** are valued from exit velocity, launch angle and spray angle (`xwoba_ev.py`): the
  site's 3D xwOBA method with exit velocity in place of bat speed, fit on 2023-26. It gives a
  probability for each batted-ball outcome, and those are priced at the count's run values so they
  can be set against the models' expected ball in play. Each ball is read from a fit that left its
  game out (R² .596 on wOBA value).
* **Hitter-aware** values come from smoothed maps of the hitter's own values around the zone.
  Aware Contact adds their Power map to the value of a ball in play. Before two strikes that is
  Contact weighted by `1 + Power / (ball in play - strike)`: over 1 where they do damage, under 1
  where they don't. Aware Decisions adds their Aware Contact map, and their Power map times the
  chance of a ball in play, to the value of a swing. The pitch being valued is always left out of
  the maps, and a switch hitter's sides are mapped apart. Kernel widths and shrinkage were chosen
  by leave-one-out error (`--tune`).
* **In and out of the zone:** the summary splits both decision values into `*_in_zone` and
  `*_out_zone`. Both are per 100 of all pitches, so they add up to the total. A pitch is in the zone
  if any part of the ball touches it (`in_zone` in the per-pitch file).
* **Dropped:** errors, interference and hit by pitch, on top of what the scorer already leaves out
  (bunts, pitchouts, automatic balls and strikes). Fielder's choices, sacrifice flies and double
  plays are outs, as in the models' training.
* **Input** also needs `call_code`, `events`, `event_desc`, `batter`, `batter_name`, `bat_team`,
  `launch_speed`, `launch_angle` and `spray_angle` (0 = center, pull side negative), all statfast
  columns. Pass whole games.

The charts cover the four plain values, not the hitter-aware ones. They have the bands, Tanaka contours and type of the
[Batted Ball Charts](https://blandalytics.com/batted-balls) page, in the layout of the PLV Hitter
Heatmaps: the pitcher's view, with the strike zone in thirds, the plate, and the side the hitter
stands on. A map is the hitter's values spread by location over the pitches they saw, so it adds up
to the total under its title, per 100 pitches. Every hitter shares one color scale per value, on which the median
regular just reaches the outer band. `--single` draws each value on its own image, and `--side`
picks a switch hitter's side. The zone drawn is the plate's 17 inches wide, as on the pitcher cards,
with its top and bottom 1.5 inches inside the hitter's own zone (in 2026, the ABS zone).

## Entropy

How concentrated a pitcher's Location and Pitching (PLV) value is, and the values adjusted for it:
the pitching version of Marc Lamberts'
[entropy-adjusted xG](https://marclamberts.medium.com/introducing-entropy-adjusted-expected-goals-xg-adj-bea333c1e5ad).

```bash
python pitch_entropy.py statfast_2026.parquet --out entropy_2026.csv
python pitch_entropy.py statfast_2023.parquet ... statfast_2026.parquet --validate
```

| entropy (0-1) | how evenly the value is spread over | 2026 mean | SD |
|---|---|---|---|
| pitch (his shot entropy) | the single pitches | .952 | .005 |
| spatial | a 5 x 5 grid: the zone's thirds and a border | .963 | .014 |
| type (his shot-type entropy) | nine pitch types and the rest | .570 | .121 |

(Location's, pitchers with 500 or more pitches.) As in the article, `stability` is the equal-weight
mean of one minus each entropy and the zone rate (for his penalty-area share), and `*_adj` is the
value times stability. A pitch's value can be negative, so the shares are of its absolute value.

**Use the entropies as a profile, not the adjusted values as a better Location or PLV.** On 957 pairs
of back-to-back seasons, 2023-26, 500 or more pitches in each (`--validate`):

| r with next season's | Location | adjusted | PLV | adjusted |
|---|---|---|---|---|
| same value | .676 | .670 | .672 | .671 |
| observed run value | .087 | .090 | .415 | .419 |

* **Stability doesn't say how well a value carries over.** That is the value x stability term, and
  its t is between -0.3 and 1.0 in all four tests.
* **It is a count of pitch types.** Type entropy is 91% of the variance of stability. Pitch entropy
  mostly follows the number of pitches (rank correlation .78 in 2023), spatial entropy hardly varies.
* **Stable pitchers are no steadier.** With role held constant they miss their projection by a little
  more, not less (t 1.4 to 3.0): a narrow arsenal has fewer pitches to average over.
* **Type entropy does go with next season's results** (stability t 5.0 beside Location), but as role
  and stuff: relievers throw fewer types. With both held constant it is gone (t -0.3).
* **Multiplying shrinks toward zero from both sides**, so it helps a pitcher below average to be
  unstable. xG has no such side.

## Pitch Mix Changes

Which pitchers are throwing a different mix from their own earlier one, and since when, for each time it
changed in a season.

```bash
python pitch_mix.py statfast_2025.parquet statfast_2026.parquet --out mix_alerts_2026.csv
python pitch_mix_charts.py statfast_2025.parquet statfast_2026.parquet --pitcher "Antonio Senzatela" --out charts/
python pitch_mix.py statfast_2023.parquet ... statfast_2026.parquet --validate
```

![Antonio Senzatela's % difference from their earlier mix by pitch, with alerts on May 3 and August 27, 2026](assets/example_mix.png)

**The difference** is the share of a pitcher's pitches that went to a different pitch type. A pitch that
kept its velocity and movement but changed its label doesn't count, and one that is close counts in part.

**The earlier mix** is everything the pitcher threw before in the season, with last season counted as the
first 200 pitches of it: most of the comparison in April, a quarter of it by pitch 600. Pitchers with
fewer than 100 pitches last season have only their own, so their line starts around pitch 300 to 400.

**The line** is the last 200 pitches against everything before them. Once a change may have begun, it is
everything since that outing against everything before it. It only uses the pitches so far.

**The alert** is the 75th straight pitch at 27.5% or more, from pitch 200 on. It needs no scoring, only
pitch types, `release_speed`, `hb`, `ivb` and the pitches' order.

**After an alert** the mix since the change is the earlier mix, last season no longer counts, and the
search starts over. The alert list has a row for each change, and *Difference Since* is the whole mix from
one change to the next against the one before it.

On 1,420 pitcher-seasons, 2024-26, of 500 or more pitches, a pitcher's first alert (`--validate`):

| rule | alerts | lasted | caught | caught, midseason |
|---|---|---|---|---|
| 25%, 75 pitches | 294 | .74 | .91 | .96 |
| 25%, 100 pitches | 269 | .72 | .90 | .96 |
| 27.5%, 50 pitches | 221 | .79 | .81 | .90 |
| **27.5%, 75 pitches** | 195 | .83 | .78 | .90 |
| 27.5%, 100 pitches | 174 | .85 | .76 | .85 |
| 30%, 50 pitches | 144 | .85 | .60 | .69 |
| 30%, 75 pitches | 126 | .88 | .56 | .62 |

*Lasted*: over the rest of the season, where 200 or more pitches were left, the mix was 20% or more from
the one before the change. *Caught*: of the pitchers 25% or more from last season's mix over the season,
or from their own earlier mix from some outing through the end. *Midseason* is the second kind only.

A second alert is uncommon. Of the 166 pitcher-seasons with 500 or more pitches after the first change
began, 23 (14%) had one, against 2% with those outings in random order. 15 of the 19 that could be checked
lasted, and 14 of 20 real second changes were caught. Those are small samples.

* **An alert means the mix is different now**, not that the change will last or that it helps.
* **The rule was picked on 2024-25**, where .85 lasted and .82 were caught. 2026 was weaker: 65 alerts, .79
  lasted, .70 caught.
* **Changes from last season that build slowly or stay near the line can be missed.** Last season is only
  there for the start of the year, and a possible change that hasn't set off the alert in 600 pitches is
  let go. The line can drop when that happens.
* **A second alert takes about 375 pitches** from the start of the change before it, so late changes are
  missed.
* `--min` sets the fewest pitches this season. The default, 200, is for use during a season. The rule was
  only tested on pitchers who reached 500.

On the chart, the dashed line is the alert's 27.5%. The line starts over after each alert, once there are
enough pitches of the new mix to compare with, and is not drawn if it would be under 100 pitches long. It
also leaves out possible changes that came and went within 50 pitches. Neither affects the alerts.

The table is the usage before and since the change, or since each one if there are more, with moves of more
than 10 points in bold. If there was no change, or the only one was there from the start, it is last season
against this one. Under it are the types that moved by more than 10 points, or the two that moved the most
if fewer did, over the last 200 pitches. Last season fills those until there are 200.

## Pitch Type Changes

Which pitches changed velocity, movement or spin. The mix alert can't see these: a slider that gains 3 mph
and is still called a slider is the same mix.

```bash
python pitch_shape.py statfast_2025.parquet statfast_2026.parquet --out pitch_alerts_2026.csv
python pitch_shape.py statfast_2023.parquet ... statfast_2026.parquet --validate
```

**The comparison** is every stretch of outings up to now against all of that pitch before it, last season's
included if there were 100 or more. A pitch without a last season needs 50 this season first.

**The alert** is when a stretch is 90% likely to be a real change of the cutoff or more, over at least 4
outings and 30 pitches. "Likely" allows for how much a pitch varies from pitch to pitch and outing to
outing. Each metric is on its own, and the search starts over after each alert. It only uses the outings
so far.

On pitch types thrown 100 or more times in a season, a pitch's first alert (`--validate`):

| metric | cutoff | alerts, 2024-25 | lasted | caught | alerts, 2026 | lasted | caught |
|---|---|---|---|---|---|---|---|
| velocity | 1.5 mph | 391 | .85 | .66 | 225 | .79 | .66 |
| horizontal break | 2.5 in | 188 | .82 | .64 | 94 | .85 | .60 |
| vertical break | 2.5 in | 275 | .85 | .71 | 140 | .87 | .66 |
| spin | 150 rpm | 139 | .74 | .65 | 76 | .83 | .58 |

*Lasted*: 70% of the cutoff or more from what it was, over the rest of the season, where 60 or more were
left. *Caught*: of the pitches that changed by the cutoff or more from last season's average, or between the
pitches before and after some outing. Alerts came after about 50 to 60 of the pitch. With the outings in
random order, under 1% of pitches had one.

* **The rule was picked on 2024-25** and by a look at 2026, so expect slightly worse live.
* **About half of the velocity alerts are the whole arsenal**, not one pitch. *Whole Arsenal's Velocity* marks
  those where the pitcher's other pitches moved at least half as much the same way.
* **It goes by the label.** If some of a pitcher's sliders start being called cutters, what is left of the
  slider can look like it changed. Check big ones against the pitcher's other pitches.
* **Ballparks and weather aren't adjusted for**, beyond how much they make outings vary in general.
* In the list, + is higher for vertical break, and toward the pitcher's arm side for horizontal break.
  *Change Since* runs until the pitch's next change or the end of the data.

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
| `hitter_response.py` | hitter response values per pitch and per hitter |
| `hitter_charts.py`, `assets/` | the contour maps, with the page's font (DM Sans, OFL) and wordmark, and the README's examples |
| `pitch_entropy.py` | entropy profiles of Location and Pitching value |
| `pitch_mix.py`, `pitch_mix_charts.py` | pitch mix changes from a pitcher's earlier mix: the alert list and the chart |
| `pitch_shape.py` | pitch types whose velocity, movement or spin changed: the alert list |
| `site/hitter-heatmaps/` | the blandalytics.com/hitter-heatmaps/ page, and `build.py`, which makes its data from `hitter_response.py`'s output (the data itself is not kept here) |
| `xwoba_ev.py`, `models/xwoba_ev.npz` | xwOBA from exit velocity, launch angle and spray angle |
| `abs_2026.py`, `constants/abs_2026.json` | the 2026 ABS adjustment: reference zones and recalibrated stages |

On all 709,099 scored 2026 pitches, this script reproduces the reference pipeline's values
exactly (every pitch, every value, and the same pitch groups).
