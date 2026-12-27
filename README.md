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

## Swing+

How many runs a hitter's swing is worth, whatever pitches they saw, on the same plus scale: 100 is
the average swing and 15 points is one standard deviation. Contact+ and Power+ are its two parts.

```bash
python swing_plus.py savant/ --out swing_plus_2026.csv
```

`savant/` holds Statcast Search exports (`.csv` or `.parquet`, whole games), which have the bat
tracking that statfast files do not. `savant_swings.py` puts them in the scorer's format.
`--by-side` keeps a switch hitter's sides apart, and `--swings` also writes every swing's values.

The value is the Hitter Response chain, per 100 swings:

```
Swing runs = Contact runs + Power runs

Contact   the whiff, the foul or an average ball in play, less the expected swing
Power     the batted ball less an average ball in play there; 0 without a ball in play
```

Both are measured against that pitch's location, count and stuff. The runs add up exactly. The plus
grades do not, because each is scaled by its own spread.

Results alone settle slowly: a hitter's Swing runs reach r = .5 at about 350 swings. So the grade
reads ten traits of each swing and weights them by what they say about the runs the same hitter adds
on their **other** swings (odd against even game days, and next season):

| trait | why it says something | spread it causes in Swing runs |
|---|---|---|
| `bat_speed` | sets the ceiling on exit velocity, and settles in about 6 swings | 0.84 |
| `whiffs` | misses beyond what the pitches should draw: strikes, and no chance at damage | 0.74 |
| `squared` | share of the possible exit velocity reached: how flush the contact is | 0.45 |
| `ev_la` | exit velocity for the launch angle: hard balls in the air, not on the ground | 0.34 |
| `tilt` | a steeper swing path than the pitch usually draws gives more Power at no cost in Contact | 0.23 |
| `power` | the batted balls' value itself | 0.19 |
| `attack_angle` | an uphill bat adds Power up to about 14° over expected and always costs Contact | 0.08 |
| `la_spray` | where the balls go: line drives and flies beat grounders, and grounders to center or the other way are worst | 0.08 |
| `attack_direction` | a bat pointed to the opposite field trades Contact for Power, about evenly | 0.05 |
| `fouls` | fouls beyond expected give up balls in play: less Contact, but they go with more Power | 0.01 |

(Spread: the standard deviation, in runs per 100 swings, of what the trait adds across
hitter-seasons of 500+ swings.)

* **Context.** The five bat traits are taken against what hitters do with that pitch: its location,
  velocity, movement, approach angle, count and the hands (LightGBM). The pitch explains 20% of the
  variance in bat speed and 49% in tilt.
* **Shapes, not averages.** Every trait goes through a smooth curve (a surface for the batted-ball
  pairs) before it is averaged, so the whole distribution counts.
* **Weights by sample size.** A trait's average over n swings is its true value plus noise / n. At 25
  swings bat speed counts about twice what whiffs do; by a full season they are nearly even and the
  batted balls have more say. Small samples stay near 100. `Swing+ SE` is one standard error, about
  6 points for a regular.

**How well it works**, for hitters the fit did not see (2023 second half to 2026, 1.11M swings):

| correlation with | Swing+ | the hitter's own Swing runs |
|---|---|---|
| Swing runs in the other half of the season | .56 | .42 |
| Swing runs in a half of the next or last season | .50 | .38 |
| 2026, with 2026 left out of the fit: half to half | .56 | .45 |
| 2026, with 2026 left out of the fit: 2025 to 2026 | .53 | .41 |

| swings seen | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| Swing+ predicting the other half | .41 | .46 | .51 | .55 | .58 |
| Swing runs predicting the other half | .17 | .23 | .30 | .36 | .44 |
| Swing+ against itself in the other half | .65 | .68 | .73 | .78 | .84 |

The other half's runs are noisy themselves, so no measure could get past about .65 in the first
table.

Season to season, each hitter's pair of seasons is weighted by the harmonic mean of its swings, with
no minimum (1,548 pairs):

| correlation with itself next season | grade | runs |
|---|---|---|
| Swing | .80 | .54 |
| Contact | .86 | .77 |
| Power | .88 | .60 |

**Left out**, because they add nothing once those ten are in: swing acceleration (what is left of it
after bat speed predicts nothing, whether estimated per swing or taken from the swing-profiles page's
curves), swing length, contact depth, miss distance, the spread or skew of any trait, and changes by
count. Each moved the correlations above by .005 or less.

**Limits.** Swing decisions are not in it. Hitters who swing at more pitches out of the zone grade
higher (5 points per standard deviation). Part of that is skill, since it also shows on pitches down
the middle. The rest is probably that a patient hitter's rare chases are the ones where they were
fooled.

`swing_plus_fit.py` refits everything from `--swings` files in about half a minute and prints the
measurements above.

## Swing+ From Bat Path Alone

A grade for every swing, read only from how the bat moved: bat speed, attack angle, attack direction,
swing path tilt and how far from the body the ball was met, as Savant gives them. It is tuned so that
a hitter's average predicts their **observed runs on swings next season** (Savant's change in run
expectancy). The pitch, the count, the result and the batted ball stay out, so grading runs on raw
Savant exports without any of the pitch models.

```bash
python swing_plus_bat.py savant/ --out swings.csv --hitters hitters.csv
```

`--out` has one row per swing and `--hitters` one per hitter-season, which is the plain average of
its swings. From Python, `Model.load().grade(swings)` grades any number of swings and
`hitters(graded, by=...)` averages them over any grouping, such as a game or a month.

```
contact_runs = bat speed curve + attack angle curve + direction surface + tilt surface
power_runs   = the same with its own four parts
swing_runs   = contact_runs + power_runs          runs per 100 swings like this one
```

Every run of a grade belongs to one part (`contact_from_bat_speed` and so on). 100 is the season's
average swing and 15 points is one standard deviation between hitter-seasons, as for Stuff+, so
single swings range much wider: the middle 80% run from -2 to 214.

| part | what it says | spread between swings | between regulars |
|---|---|---|---|
| `bat_speed` | Power takes off past about 70 mph. Contact is best near 57 | 1.27 | 0.58 |
| `attack_angle` | best around 10 to 20° uphill. Beyond that the whiffs pile up | 0.80 | 0.13 |
| `attack_direction` (for where the ball was met) | about 12° to the pull side (negative) is best on balls met in close. Far from the body, going the other way is better | 2.73 | 0.24 |
| `tilt` (for the direction) | steep is best up the middle, flat is best going the other way. Near 30° earns little either way | 1.05 | 0.19 |

(Spread: the standard deviation of what the part adds, in runs per 100 swings. Regulars have 500+.)

**Next season's observed runs on swings**, for hitters the fit did not see (1,548 pairs of seasons,
weighted by the harmonic mean of swings):

| correlation of this season's | all pairs | into 2024 | into 2025 | into 2026 | with itself next season |
|---|---|---|---|---|---|
| bat path alone | .37 | .43 | .37 | .34 | .83 |
| observed runs | .32 | .26 | .40 | .31 | .32 |
| average bat speed | .32 | .40 | .33 | .25 | .91 |
| Process runs (Contact + Power) | .40 | .33 | .44 | .41 | .54 |

With 2026 left out of the fit as well, it predicts 2026 at .34, against .31 for observed runs. Observed
runs repeat so little that a perfect grade would top out near .57.

Before it was tuned for this, the grade scored .36 (four separate curves fitted to Process alone). The
gain is +.013 with a 95% interval of -.003 to +.033, resampling hitters, and the parts were chosen on
the same seasons. Treat it as small and likely, not proven.

**What the grade means for one swing.** Tenths of all swings by grade, for hitters the fit did not see:

| tenth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| grade, runs per 100 | -5.7 | -3.3 | -2.2 | -1.4 | -0.7 | +0.2 | +1.0 | +2.1 | +3.5 | +6.4 |
| Process runs | -5.0 | -3.0 | -2.0 | -1.5 | -0.9 | -0.3 | +0.6 | +1.6 | +3.1 | +7.5 |
| observed runs | -5.3 | -3.4 | -2.1 | -1.8 | -1.4 | -0.8 | +0.1 | +1.3 | +3.5 | +9.9 |
| observed, against the hitter's own average | -5.4 | -3.4 | -2.1 | -1.6 | -1.2 | -0.7 | +0.3 | +1.0 | +3.3 | +9.7 |

One swing's result is mostly luck and the pitch, so the grade correlates with its observed runs at
only .13.

**By number of swings**, against observed runs in the other half of the season:

| swings seen | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| bat path alone | .20 | .23 | .26 | .28 | .29 |
| observed runs | .07 | .08 | .12 | .14 | .18 |
| average bat speed | .22 | .24 | .24 | .25 | .27 |
| bat path alone, against itself in the other half | .41 | .57 | .73 | .84 | .92 |

The average agrees with itself at r = .5 after about 40 swings. Against the other half's Process runs
it correlates at .63 for Contact, .60 for Power and .35 for Swing.

**How it is fitted.** Nine tenths of the loss is each swing's grade against its own Process Contact and
Power. The last tenth is the average grade of a hitter's season against their observed runs per swing
in the seasons after and before it. What did not work:

* Observed runs as the target for single swings: next season falls from .37 to .34, because one
  swing's observed result is mostly luck.
* More weight on the hitter: no better at 20%, and .34 at 100%. There are too few hitters to learn from.
* Other fields and pairs of fields, separate curves by side of the plate, and leaving out slow swings.

**Limits.**

* It cannot see a whiff or how flush the contact was, so hitters who live on those are sold short.
  Among regulars it follows Power+ (.83) and runs against Contact+ (-.41).
* Swings pulled 5° or more at balls met 45 inches out returned 6.2 observed runs per 100 below average.
  The grade takes off only 1.5, partly because Process gives them -2.0.
* On pitches down the middle it predicts next season's observed runs at .33, and bat speed alone at .34.
* Another sample of swings moves a regular about 3 points. That is how steady the grade is, not how
  close it is to the hitter's true value.
* 15 points is 0.60 runs per 100 swings here and 1.03 in Swing+.
* It is not adjusted for the pitch. Hitters who swing at higher pitches grade a little lower (-.30).
* `miss_distance` is filled in only on whiffs, so having it gives the result away.

`swing_plus_bat_fit.py` refits it from `swing_plus.py --swings` files in about 25 seconds and prints
the measurements. Files written before those had an `observed` column need to be written again.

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
| `swing_plus.py`, `models/swing_plus.npz` | Swing+, Contact+ and Power+ |
| `swing_plus_fit.py` | fits Swing+ and measures it |
| `swing_plus_bat.py`, `models/swing_plus_bat.npz` | a grade for every swing, from the bat's path alone |
| `swing_plus_bat_fit.py` | fits it and measures it |
| `savant_swings.py` | Statcast Search exports in the scorer's format, with bat tracking |
| `hitter_charts.py`, `assets/` | the contour maps, with the page's font (DM Sans, OFL) and wordmark |
| `site/hitter-heatmaps/` | the blandalytics.com/hitter-heatmaps/ page, and `build.py`, which makes its data from `hitter_response.py`'s output (the data itself is not kept here) |
| `xwoba_ev.py`, `models/xwoba_ev.npz` | xwOBA from exit velocity, launch angle and spray angle |
| `abs_2026.py`, `constants/abs_2026.json` | the 2026 ABS adjustment: reference zones and recalibrated stages |

On all 709,099 scored 2026 pitches, this script reproduces the reference pipeline's values
exactly (every pitch, every value, and the same pitch groups).
