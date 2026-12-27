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

A grade for every swing, read only from how the bat moved: bat speed, attack angle, attack direction
and swing path tilt, as Savant gives them. It is fitted to the **observed run value** of each swing
(Savant's change in run expectancy), with the pitch's location, the count and both hands controlled
for. The result, the batted ball and the pitch's velocity and movement stay out, so grading runs on raw
Savant exports without any of the pitch models.

```bash
python swing_plus_bat.py savant/ --out swings.csv --hitters hitters.csv
```

`--out` has one row per swing and `--hitters` one per hitter-season, which is the plain average of
its swings. From Python, `Model.load().grade(swings)` grades any number of swings and
`hitters(graded, by=...)` averages them over any grouping, such as a game or a month.

**The control** is Stuff+'s. The context is the pitch's batter-relative side by its height in the zone
(for each pairing of hands) and a coarser location for each of the 12 counts:

```
1. runs - context(runs)              what the swing did beyond an average one on that pitch
2. bat path - context(bat path)      how the bat moved beyond an average one on that pitch
3. fit 1 on 2
```

It matters because both sides depend on the pitch. Observed runs average -0.7 per 100 swings at 0-2 and
about -7 at 3-1, and the bat tilts more on low pitches and points to the pull side on low and inside ones.
After it, the average grade is within 0.05 runs of zero in every count and every part of the zone.

```
contact_runs = bat speed + attack angle + attack direction + tilt       each less what the league's
power_runs   = the same with its own four parts                         swings earn from it on that pitch
swing_runs   = contact_runs + power_runs                                runs per 100 swings
```

A ball in play is worth its context's average ball in play to Contact, and the rest of what it did is
Power. Every run of a grade belongs to one part (`contact_from_bat_speed` and so on). 100 is the season's
average swing and 15 points is one standard deviation between hitter-seasons, as for Stuff+, so
single swings range much wider: the middle 80% run from 9 to 199.

| part | may change with | what it says | spread between swings | between regulars |
|---|---|---|---|---|
| `bat_speed` | two strikes | Power takes off past about 73 mph. Contact is best near 57, which pays only with two strikes | 1.66 | 0.74 |
| `attack_angle` | pitch height, two strikes | best around 10 to 20° uphill, more on high pitches. On low ones steep climbs are whiffs | 1.42 | 0.16 |
| `attack_direction` | pitch side, two strikes | 10 to 15° to the pull side (negative) is best over the middle and in, about 20° the other way on outside pitches | 2.63 | 0.23 |
| `tilt` | pitch height, two strikes | steep is best on low pitches, flat on high ones | 0.81 | 0.21 |

(Spread: the standard deviation of what the part adds, in runs per 100 swings. Regulars have 500+.)

**Next season**, for hitters the fit did not see (1,548 pairs of seasons, weighted by the harmonic mean
of swings). "Over context" is observed runs less the league's for the same location, count and hands:

| correlation of this season's | runs over context | into 2024 | into 2025 | into 2026 | raw observed runs | with itself |
|---|---|---|---|---|---|---|
| bat path alone | .43 | .47 | .43 | .41 | .39 | .84 |
| runs over context | .38 | .31 | .46 | .39 | .34 | .38 |
| raw observed runs | .34 | .27 | .42 | .33 | .32 | .32 |
| average bat speed | .35 | .42 | .36 | .29 | .31 | .91 |
| Process runs (Contact + Power) | .44 | .37 | .49 | .46 | .40 | .54 |

With 2026 left out of the fit as well, it predicts 2026 at .40, against .39 for runs over context and .29
for bat speed. Runs repeat so little that a perfect grade would top out near .62.

Against the version before it (fitted mostly to Process values, with no control), averaged over ten ways of
splitting the hitters, with 95% intervals from resampling them:

| predicting | before | now | gain |
|---|---|---|---|
| next season's runs over context | .401 | .437 | +.036 (+.015 to +.060) |
| the same into 2026, with 2026 hidden | .369 | .401 | +.032 (+.003 to +.063) |
| next season's raw observed runs | .374 | .392 | +.018 (-.002 to +.041) |

The parts were chosen on the same seasons, so the true gains are probably a little smaller.

**What the grade means for one swing.** Tenths of all swings by grade, for hitters the fit did not see:

| tenth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| grade, runs per 100 | -6.9 | -3.6 | -2.3 | -1.4 | -0.5 | +0.4 | +1.3 | +2.4 | +3.8 | +6.6 |
| runs over context | -5.9 | -3.3 | -2.7 | -2.1 | -1.3 | -0.3 | +0.6 | +1.9 | +4.3 | +8.9 |
| the same, against the hitter's own average | -5.9 | -3.3 | -2.6 | -2.0 | -1.2 | -0.3 | +0.6 | +1.8 | +4.3 | +8.6 |

One swing's result is mostly luck and the pitch, so the grade correlates with it at only .13.

**By number of swings**, against runs over context in the other half of the season:

| swings seen | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| bat path alone | .25 | .30 | .33 | .35 | .35 |
| runs over context | .09 | .13 | .17 | .22 | .25 |
| average bat speed | .25 | .27 | .28 | .29 | .30 |
| bat path alone, against itself in the other half | .46 | .61 | .77 | .87 | .93 |

The average agrees with itself at r = .5 after about 30 swings.

**How it is fitted.** Nine tenths of the loss is each swing's grade against its own runs over context.
The last tenth is the average grade of a hitter's season against their runs over context per swing in the
seasons after and before it. Correlations below are with next season's runs over context:

* Single swings alone, without the last tenth: .42.
* Process Contact and Power as the target, with the same control: .44, the same as observed runs. Without
  the control, observed runs were the worse target, because one swing's result says so much about its pitch.
* No part changing with the pitch's location: .41.
* Leaving what the pitch earns in the grade: .45, but .38 instead of .39 for raw runs, and it pays hitters
  for the pitches they swing at.

**Limits.**

* It cannot see a whiff or how flush the contact was, so hitters who live on those are sold short.
  Among regulars it follows Power+ (.87) and runs against Contact+ (-.40).
* Velocity, movement and pitch type are not controlled for.
* Who swings at what still shows a little. Hitters who swing at higher pitches grade lower (-.30) and
  those who chase more grade higher (.22). A swing at a bad pitch is only compared with others at it.
* A curve holds the other three fields still, so its ends describe swings that almost never happen.
* Another sample of swings moves a regular about 3 points. That is how steady the grade is, not how
  close it is to the hitter's true value.
* 15 points is 0.73 runs per 100 swings here and 1.03 in Swing+.
* `miss_distance` is filled in only on whiffs, so having it gives the result away.

`swing_plus_bat_fit.py` refits it from `swing_plus.py --swings` files in about a minute and prints most
of these measurements. The comparison with the version before and the alternatives were run separately.
Files written before those had an `observed` column need to be written again.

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
