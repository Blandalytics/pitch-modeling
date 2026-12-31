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

## Getting the Pitches

Seasons are not kept in this repo. [statcast_scraper](https://github.com/Blandalytics/statcast_scraper) pulls
them from the MLB Stats API in the format the scripts here read, one season in a minute or two:

```bash
git clone https://github.com/Blandalytics/statcast_scraper
pip install orjson requests pandas pyarrow    # Python 3.12 or later
python statcast_scraper/statfast.py mlb-season 2025 -o statfast_2025.parquet
python statcast_scraper/statfast.py mlb-season 2026 -o statfast_2026.parquet
```

`.gitignore` leaves out `.parquet` files, so a pull stays out of commits.

## Pitch Mix Changes

Which pitchers are throwing a different mix from their own earlier one, and since when, for each time it
changed in a season.

```bash
python pitch_mix.py statfast_2025.parquet statfast_2026.parquet --out mix_alerts_2026.csv
python pitch_mix_charts.py statfast_2025.parquet statfast_2026.parquet --pitcher "Antonio Senzatela" --out charts/
python pitch_mix.py statfast_2023.parquet ... statfast_2026.parquet --validate
```

![Antonio Senzatela's % difference from their earlier mix by pitch, with alerts on April 19 and August 27, 2026](assets/example_mix.png)

**The difference** is the share of a pitcher's pitches that went to a different pitch type. A pitch that
kept its velocity and movement but changed its label doesn't count, and one that is close counts in part.

**The earlier mix** is everything the pitcher threw before in the season, with last season counted as the
first 200 pitches of it. Pitchers with fewer than 100 pitches last season have only their own, so their
line starts around pitch 300 to 400.

**Finding a change.** After each outing, the season so far is split wherever the mix changed, by PELT's
penalized likelihood (Killick et al., 2012). A change has to make the pitches enough more likely to be
worth adding, allowing for how much the pitcher's mix varies between outings anyway. Last season is the
first stretch, so a season can be different from its first pitch.

**The line** is everything since the latest change against everything before it, or without one the last 200
pitches. It is regressed for sample size, as if 120 more pitches had shown no difference: 36% over 200
pitches, or 29% over 400, is 22.5%. It only uses the pitches so far.

**The alert** is the first outing with a change that ends at 22.5% or more, from pitch 200 on. It needs no
scoring, only pitch types, `release_speed`, `hb`, `ivb` and the pitches' order.

**After an alert** the mix since the change is the earlier mix, last season no longer counts, and the
search starts over. The alert list has a row for each change. Its differences are not regressed, so they are
higher than the chart's, and *Difference Since* is the whole mix from one change to the next against the one
before it.

On 2,856 pitcher-seasons, 2021-26, of 500 or more pitches, a pitcher's first alert (`--validate`):

| penalty | line | alerts | lasted | caught | caught, midseason | shuffled |
|---|---|---|---|---|---|---|
| 30 | 22.5% | 401 | .90 | .86 | .83 | .012 |
| 50 | 20% | 550 | .84 | .95 | .93 | .017 |
| **50** | **22.5%** | 388 | .90 | .88 | .80 | .007 |
| 50 | 25% | 282 | .95 | .71 | .67 | .004 |
| 80 | 22.5% | 338 | .92 | .83 | .75 | .005 |

*Lasted*: over the rest of the season, where 200 or more pitches were left, the mix was 20% or more from
the one before the change. *Caught*: of the pitchers 25% or more from last season's mix over the season,
or from their own earlier mix from some outing through the end. *Midseason* is the second kind only.
*Shuffled*: pitchers with an alert when their outings are in random order.

The settings were picked on 2024-25. On the 1,905 pitcher-seasons of 2021-23 and 2026, against the rule
before this one (75 straight pitches at 27.5%) and Bayesian online change point detection:

| rule | alerts | lasted | caught | shuffled |
|---|---|---|---|---|
| **this one** | 266 | .89 | .88 | .009 |
| Bayesian online detection | 256 | .90 | .83 | .013 |
| the one before | 267 | .81 | .73 | .024 |

A second alert is uncommon. Of the 351 pitcher-seasons with 500 or more pitches after the first change
began, 27 (8%) had one, against 1% with those outings in random order. 16 of the 20 that could be checked
lasted, and 21 of 36 real second changes were caught. Those are small samples.

* **An alert means the mix is different now**, not that the change will last or that it helps.
* **Midseason changes of a moderate size take a while.** With 30% of pitches moved in a simulated season, the
  alert took about 305 pitches, where the rule before took about 185. With 40% both took about 170.
* **Second changes are missed more often** than first ones, and more than the rule before missed them.
* **The start is a good guess for a sudden change only.** It was the exact outing for 88% of simulated ones
  that moved 30% of pitches, and for almost none that came in over 400 pitches.
* `--min` sets the fewest pitches this season. The default, 200, is for use during a season. The rule was
  only tested on pitchers who reached 500.

On the chart, the dashed line is the alert's 22.5%. The line starts over after each alert, once there are
enough pitches of the new mix to compare with, and is not drawn if it would be under 100 pitches long. It
also leaves out possible changes that came and went within 50 pitches. Neither affects the alerts.

The table is the usage before and since the change, or since each one if there are more (1st, 2nd and so on,
in the order of the marks), with moves of more than 10 points in bold. It counts from when each change began,
usually before the date on its mark. If there was no change, or the only one was there from the start, it is last season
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

## Swing+

How many runs a hitter's swing is worth, whatever pitches they saw, on the same plus scale: 100 is
the average swing and 15 points is one standard deviation. Contact+ and Power+ are its two parts.

```bash
python swing_plus.py savant/ --out swing_plus_2026.csv
```

`savant/` holds Statcast Search exports (`.csv` or `.parquet`, whole games), which have the bat
tracking that statfast files do not. Run the search with Player Type set to Batter: the hitters' names come
from it, and other exports are turned away. `savant_swings.py` puts them in the scorer's format.
A switch hitter has two swings, so each side of the plate is a row of its own, in the fit as in the output
(`bats` is the side and `switch_hitter` marks who has two). `--swings` also writes every swing's values.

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
| `ev_la` | exit velocity for the launch angle: hard balls in the air, not on the ground | 0.35 |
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

Season to season, each hitter's pair of seasons from one side of the plate is weighted by the harmonic mean
of its swings, with no minimum (1,710 pairs):

| correlation with itself next season | grade | runs |
|---|---|---|
| Swing | .80 | .52 |
| Contact | .86 | .75 |
| Power | .87 | .59 |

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

## Swing+ for Every Swing

A grade for every swing, read from how the bat moved, whether it met the ball, and how squarely. As in Stuff+,
outcomes are predicted first and priced after, with the pitch's location, the count and both hands controlled
for. Where the ball went, its launch angle and the pitch's movement stay out, so grading runs on raw Savant
exports (by batter, as above) without any of the pitch models.

```bash
python swing_plus_bat.py savant/ --out swings.csv --hitters hitters.csv [--probs]
```

`--out` has one row per swing and `--hitters` one per season, hitter and side of the plate, which is the
plain average of its swings. A switch hitter's two sides are two hitters here, in the fit and on the scale
(`switch_hitter` marks them). `--probs` adds the chance of each outcome from the bat's path. From Python,
`Model.load().grade(swings)` grades any number of swings and `hitters(graded, by=...)` averages them over any
grouping, such as a game or a month.

It takes two steps, and gives three grades that add up to Swing+ in runs:

1. **The bat's path**: bat speed, swing path tilt, attack direction and attack angle, as Savant gives them. This
   makes **Contact+** (whiffs, fouls and balls put in play) and **Power+** (what a ball in play is worth).
   `Path+` is the two together.
2. **What the bat did to the ball**: a miss, or contact and how squared up it was, which is its exit velocity
   over the most that bat speed and pitch speed allow. What this changes from step 1 is **Bat-to-Ball+**: a hitter
   who meets the ball more often and more squarely than their bat path and pitches suggest is above 100.

### Step 1: The Bat's Path

**The two models** are chains of yes-or-no logits:

| model | stage | swings | how often | effect by count | of what context leaves, explained |
|---|---|---|---|---|---|
| contact | whiff | 1,109,883 | 25.7% | 1.23 to 1.49 | 21.3% |
| | foul, if not a whiff | 825,129 | 51.8% | 1.28 to 1.54 | 5.1% |
| batted ball | out, if in play | 398,004 | 67.9% | 1.10 to 1.32 | 1.2% |
| | single, if a hit | 127,893 | 64.6% | 1.27 to 1.58 | 2.2% |
| | double, if more than a single | 45,235 | 54.9% | 1.09 to 1.33 | 1.5% |
| | triple, if not a double | 20,402 | 10.8% | 1.17 to 1.67 | 0.0% |
| | (home run, the rest) | | | | 5.5% |

(The last column is for the outcome itself, among all swings or all balls in play.)

A stage's log-odds are the league's for the pitch, plus what the bat's path adds to them:

```
league(context) + effect(count) * (index(bat path) - the league's index in that context)

context   the pitch's batter-relative side by its height in the zone, for each pairing of hands,
          and a coarser location for each of the 12 counts
index     bat speed + tilt by pitch height + attack direction by pitch side + attack angle by pitch height
```

So a swing that moved like the league's average one on that pitch gets the league's outcomes there. The
context and the bat's path are fitted together, which matters because how the bat moves depends on the pitch: it
tilts more on low pitches and points to the pull side on low and inside ones.

### Step 2: What the Bat Did to the Ball

A miss (foul tips are misses) is a whiff for certain. Contact rules the whiff out, and the five later stages are read
again:

```
a stage's log-odds = level + slope * (its log-odds from step 1) + surface(squared up, bat speed)
squared up         = exit velocity / (1.23 * bat speed + 0.2116 * pitch speed)
```

| stage, on contact with an exit velocity | log loss from the path | and squared up |
|---|---|---|
| foul | .635 | .508 |
| out, if in play | .619 | .564 |
| single, if a hit | .539 | .499 |
| double, if more than a single | .625 | .586 |
| triple, if not a double | .288 | .260 |

Part of a miss, and most of how flush one ball was hit, is the pitcher and luck. So a swing gets 60% of the runs
that the miss or contact changed, and 40% of those that squaring it up did (`CREDIT`). Those are close to the
shares that carry over to a hitter's next season beside the path: 70% and 37%, or 58% and 36% on the pairs before
2026. By correlation with next season's runs over context, for hitters the fit did not see:

| share credited, miss or contact and squared up | next season's runs | with itself | one swing's own runs |
|---|---|---|---|
| none (`Path+`) | .42 | .85 | .15 |
| **60% and 40%** | **.52** | **.76** | **.42** |
| 100% and 50% | .51 | .72 | .42 |
| 100% and 100% | .48 | .67 | .45 |

With the full credit, runs are within 1 per 100 swings of what swings returned, on average over squared up by bat speed.

A miss on a good swing can still grade above 100 (17% of misses do), and contact on a poor one below it.

Bat-to-Ball+ is over what the bat's path already said, so nothing is counted twice. A hitter whose flat, slow swing
seldom misses gets that in Contact+. Luis Arraez in 2026 is 140 there and 124 in Bat-to-Ball+, and Steven Kwan 143 and
109.

### Runs and the Scale

**The runs** come in only here. Each outcome is priced at the count's run values, the table Stuff+ uses:

```
contact_runs     = step 1: whiffs and fouls at their price, a ball in play at that context's average one
power_runs       = step 1: chance of a ball in play * (what the batted-ball model says it is worth - that average)
bat_to_ball_runs = step 2: 60% of what the miss or contact changed, and 40% of what squaring it up did
swing_runs       = contact_runs + power_runs + bat_to_ball_runs
                                              per 100 swings, over the league's average in the context
```

**HR Power+** is the home run part of Power. The chances of a ball in play add to one, so Power is a sum over
what it could become, and `hr_power_runs` is one term of it: the chance of a ball in play that is a home run,
times what a home run is worth over that context's average ball in play, less the league's.

Every run of a grade belongs to one part (`contact_from_bat_speed` and so on). The four of the bat's path are averaged
over the orders in which they could be put in, and the two of step 2 (`bat_to_ball_from_made_contact` and
`bat_to_ball_from_squared_up`) are added after. 100 is the season's average swing and 15 points is one standard
deviation between hitter-seasons, as for Stuff+, so single swings range much wider: the middle 80% run from 0 to 226,
and from -44 to 292 in Bat-to-Ball+. The average grade is within 0.08 runs of zero in every count and every part of
the zone.

| part | share of regulars' Swing+ | what it does to the outcomes | spread between swings | between regulars |
|---|---|---|---|---|
| `bat_speed` | 74% | faster balls in play leave the yard: 2.5% home runs at 70 mph and 11% at 80 on a middle pitch. Whiffs are fewest near 59 mph | 2.08 | 0.86 |
| `tilt` | 5% | steep swings miss and foul more and do more damage. Best on low pitches, a little worse at the top | 1.16 | 0.29 |
| `attack_direction` | 1% | 10 to 15° to the pull side (negative) pays best over the middle and in, and home runs peak just past it. The other way is singles, and best on outside pitches. Far off either side is a whiff | 2.62 | 0.23 |
| `attack_angle` | 0% | more climb is more home runs, until fouls take over past about 20°, or whiffs on low pitches | 1.83 | 0.19 |
| `made_contact` | 8% | a miss costs a strike and any chance of a ball in play | 3.47 | 0.29 |
| `squared_up` | 12% | a flush ball is fouled off less and does more damage | 4.35 | 0.30 |

(Share: the part's covariance with Swing+ over the variance of Swing+, so the six add to 100%. Regulars have
500+ swings, and the parts are in this order everywhere. Spread: the standard deviation of what the part adds,
in runs per 100 swings. From one swing to the next, squaring it up is 40% of the variance, the miss or contact 24%
and attack direction 17%.)

**Each outcome next season**: a hitter's rate over the league's on the same pitches, against what bat path
said this season and against their own rate this season. Everything below is for hitters the fit did not
see (1,710 pairs of seasons from one side of the plate, weighted by the harmonic mean of swings).

| correlation of this season's | whiff | foul | in play | out | single | double | triple | home run |
|---|---|---|---|---|---|---|---|---|
| bat path alone | .63 | .27 | .58 | .44 | .38 | .19 | .00 | .66 |
| the hitter's own rate | .81 | .49 | .74 | .25 | .20 | .14 | .31 | .57 |

**Runs next season.** "Over context" is observed runs (Savant's change in run expectancy) less the
league's for the same location, count and hands. Neither model is shown them:

| correlation of this season's | runs over context | into 2024 | into 2025 | into 2026 | raw observed runs | with itself |
|---|---|---|---|---|---|---|
| Swing+ | .52 | .53 | .51 | .52 | .47 | .76 |
| bat path alone (`Path+`) | .42 | .47 | .42 | .39 | .38 | .85 |
| runs over context | .36 | .29 | .43 | .36 | .32 | .36 |
| raw observed runs | .32 | .26 | .39 | .31 | .30 | .30 |
| average bat speed | .34 | .41 | .35 | .28 | .31 | .91 |
| Process runs (Contact + Power) | .42 | .36 | .47 | .43 | .38 | .52 |

With 2026 left out of the fit as well, Swing+ predicts 2026 at .52, against .39 for the path alone, .36 for runs
over context and .28 for bat speed. Step 2 adds .10 over all pairs (95% interval .07 to .13, resampling hitters).
Runs repeat so little that a perfect grade would top out near .60.

| correlation of this season's | next season's Contact runs | next season's Power runs | Contact with itself | Power with itself |
|---|---|---|---|---|
| Contact+ and Power+ | .61 | .58 | .84 | .90 |
| Contact and Power runs over context | .74 | .43 | .74 | .43 |
| Process runs | .74 | .49 | .75 | .59 |

Bat-to-Ball+ against what the path left: a hitter's runs over context less their Path+ runs. It says more about next
season's than they do themselves:

| correlation of this season's | next season's runs beyond the path | next season's runs over context | with itself |
|---|---|---|---|
| Bat-to-Ball+ | .36 | .25 | .65 |
| runs beyond the path | .24 | .20 | .24 |
| share of swings that make contact | .21 | .03 | .80 |
| average squared up | .13 | -.13 | .74 |

Among regulars it goes with Contact+ at .24 and Power+ at -.24, so it is mostly news. (Folding the miss or contact into
Contact+ and squaring it up into Power+ would take them to .74 and .60 above, for the same Swing+.)

Step 1 against the version before it, one model fitted straight to observed runs over context, on the same split
of hitters and with 95% intervals from resampling them. (Measured before switch hitters were split by side, and
with the hitters' other seasons at a twentieth of the loss instead of a fifth.
Pairs are now smaller, so every correlation above is a little lower than it was, runs' own included.)

| predicting | one model of runs | two of outcomes | difference |
|---|---|---|---|
| next season's runs over context | .434 | .432 | -.002 (-.017 to +.014) |
| the same into 2026, with 2026 hidden | .402 | .399 | -.003 (-.025 to +.018) |
| next season's raw observed runs | .389 | .394 | +.005 (-.010 to +.020) |
| next season's Contact runs over context | .636 | .595 | -.041 (-.056 to -.027) |
| next season's Power runs over context | .598 | .594 | -.004 (-.013 to +.005) |
| a swing's own runs over context | .135 | .157 | +.022 |

HR Power+ against home runs per swing over context:

| correlation of this season's | home runs next season | with itself |
|---|---|---|
| HR Power+ | .59 | .85 |
| Power+ | .51 | .90 |
| home runs per swing over context | .51 | .51 |
| average bat speed | .50 | .91 |

Its average agrees with itself at r = .5 after about 15 swings. Among regulars it follows Power+ at .86. They
part where the rest of Power does: singles and doubles the other way raise only Power+.

**What the grade means for one swing.** Tenths of all swings by grade, for hitters the fit did not see:

| tenth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| grade, runs per 100 | -11.4 | -4.9 | -3.2 | -2.1 | -1.2 | -0.4 | +0.6 | +2.2 | +5.4 | +15.1 |
| runs over context | -15.2 | -7.4 | -5.5 | -4.1 | -3.0 | -2.2 | -1.3 | +0.5 | +6.0 | +32.2 |
| the same, against the hitter's own average | -15.2 | -7.4 | -5.6 | -4.2 | -3.2 | -2.2 | -1.1 | +0.6 | +6.2 | +32.0 |

The best tenth returned about twice what the grade gave it, because the grade credits less than half of how flush a ball
was hit. That is the hitter's share, not what the swing returned.

**By number of swings**, against runs over context in the other half of the season:

| swings seen | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| Swing+ | .24 | .30 | .36 | .39 | .41 |
| bat path alone | .25 | .29 | .32 | .34 | .34 |
| runs over context | .09 | .12 | .17 | .21 | .25 |
| average bat speed | .26 | .27 | .28 | .29 | .30 |
| Swing+, against itself in the other half | .29 | .45 | .60 | .71 | .82 |
| bat path alone, against itself in the other half | .49 | .65 | .79 | .88 | .93 |
| Contact+, against itself | .47 | .63 | .77 | .86 | .92 |
| Power+, against itself | .80 | .89 | .94 | .97 | .98 |
| Bat-to-Ball+, against itself | .17 | .27 | .40 | .52 | .64 |

Swing+ agrees with itself at r = .5 after about 60 swings and the path alone after about 27. By component that is
about 6 swings for Power+, 29 for Contact+ and 180 for Bat-to-Ball+.

**How it is fitted.** Each stage of step 1 is fitted to its outcomes, one swing at a time, with smoothing. A
fifth of the loss is the average index of a hitter's season against their rate over context in the
seasons after and before it. The effect by count is then fitted on hitters the index did not see, which
undoes the shrinkage that smoothing causes. Step 2 is fitted to what step 1 says of hitters it did not see, and has
no loss for other seasons. Other versions of step 1, by correlation with next season's runs over context:

* Boosted trees (LightGBM) for the stages: better on a single swing (.176 against .157) but worse next
  season (.36 alone, up to .39 mixed in). They learn how a swing meets its pitch, and that is not the hitter's.
* A different share of the loss for the hitters' other seasons (below). A fifth gives a steadier grade and a
  better Contact for the same prediction of the total, and single swings pay for it, fouls most of all.
* One effect for every count instead of twelve, or a separate curve with two strikes: no different. The
  count matters mostly through its prices.

(The trees and the effects by count were compared at a twentieth.)

Bat-to-ball is not in step 1's context, where location and count are. Those are set before the swing, and a miss or a
squared-up ball comes out of it. With step 2 as it is, and next season's runs over context at .520 for Swing+:

* This swing's squared up in the context of the five stages after contact (a miss is the whiff stage's own outcome): .508
  (95% interval of the difference -.028 to +.003). Slow swings are easier to square up, so Path+ stops paying for that
  and Bat-to-Ball+ takes it back: it goes with bat speed at -.67 instead of -.20, and with next season's runs at .05
  instead of .25.
* The hitter's misses and squaring up over what their path and pitches say, on their other days that season: .493 (-.041
  to -.013). It follows a hitter's change in runs from season to season no better (.240 against .244).

**Pulling small samples toward average**, tried on the finished model and not used. A hitter's Contact, Power and
Bat-to-Ball are each multiplied by n / (n + k) before they are added, for n swings and k of 32, 7 and 153. Single swings
do not change.

| Correlation With the Other Season | Swing+ | Pulled Toward Average | Change (95% Interval) |
|---|---|---|---|
| 2023 and 2024, 25 swings | .242 | .296 | +.054 (-.018 to +.132) |
| 2023 and 2024, 100 swings | .361 | .370 | +.009 (-.030 to +.044) |
| 2023 and 2024, every swing | .443 | .434 | -.008 (-.018 to +.002) |
| 2025 and 2026, 25 swings | .260 | .290 | +.030 (-.035 to +.091) |
| 2025 and 2026, 100 swings | .386 | .369 | -.017 (-.051 to +.017) |
| 2025 and 2026, every swing | **.454** | .434 | -.020 (-.028 to -.012) |

The correlation is of a season's grade with the other season's outcomes, at their run values and over context, averaged
over both directions. It is not the one in the tables above, which look only ahead and at observed runs. Every fit is on
2023 and 2024 without the hitter. The k were measured on 2023 and 2024. The version, the score and what would count as
a pass were written down before 2025 and 2026 were run, once, and it did not pass. Observed runs give the same answer.
2025 and 2026 did help choose Swing+'s credit and its share for the other seasons, and are now used for this question
too, so the next clean test of a new version is 2027.

| step 1's share for the other seasons | 0% | 5% | 10% | **20%** | 35% | 50% | 75% |
|---|---|---|---|---|---|---|---|
| the grade with itself next season | .80 | .83 | .84 | **.85** | .86 | .86 | .84 |
| swings until it agrees with itself at .5 | 46 | 35 | 31 | **27** | 24 | 24 | 32 |
| next season's runs over context | .419 | .425 | .425 | **.422** | .417 | .413 | .406 |
| next season's Contact runs over context | .545 | .588 | .597 | **.609** | .619 | .625 | .624 |
| next season's Power runs over context | .570 | .581 | .583 | **.583** | .582 | .581 | .578 |

**Limits.**

* It judges the swing, not the result. A flush lineout and a flush home run off the same swing grade the same.
* Contact without an exit velocity (12% of fouls) is graded as contact of unknown quality, about 1.4 runs per 100
  above other fouls.
* Whiffs and squaring up depend on the pitch, and its speed, movement and type are not controlled for. A hitter who
  sees harder pitches to hit may grade a little low. Taking what speed and movement predict off the grades changes
  little: .521 with next season's runs against .520, and 5% of regulars move more than 5 points in Bat-to-Ball+.
* Among regulars Swing+ follows Power+ (.71) and Bat-to-Ball+ (.37) and not Contact+ (-.20), and Path+ at .85.
* It knows nothing about triples, which are the hitter's legs.
* A switch hitter's smaller side is less certain. In 95 seasons with 150 or more swings from both sides, the two
  grades correlate at .53 and sit about 11 points apart, and sampling alone would put them 5 to 6 apart.
* The fastest swings are graded a little high: above 81 mph (2% of swings) the path alone says +5.8 runs per
  100 and they returned +4.4. Swing+ says +4.7.
* Who swings at what still shows a little. Hitters who swing at higher pitches grade lower (-.19) and
  those who chase more grade higher (.27). A swing at a bad pitch is only compared with others at it.
* A curve holds the other three fields still, so its ends describe swings that almost never happen.
* Another sample of swings moves a regular about 3.8 points (1.3 in Power+, 2.7 in Contact+, 5.6 in Bat-to-Ball+).
  That is how steady the grade is, not how close it is to the hitter's true value.
* 15 points is 0.95 runs per 100 swings here, 0.84 in `Path+` and 1.04 in the grade at the top of this page.
* `miss_distance` is filled in only on whiffs, so having it gives the result away.

`swing_plus_bat_fit.py` refits it from `swing_plus.py --swings` files in about five minutes, with 7 GB of
memory, and prints most of these measurements. The comparison with the version before and the
alternatives were run separately. Files written before those had an `observed` column need to be written
again.

**For testing projections**, don't use the shipped model: it has seen every season through 2026, and the seasons
on both sides of each hitter's. `swing_plus_bat_backtest.py 2025 ...` fits one that knows only the seasons before
2025 and writes each hitter's chances of an out, single, double, triple and home run per ball in play, less the
league's on the same pitches. There is a row for each earlier season and one for each of four dates in the target
season. Every hitter is scored by a fit without them.

## Swing Changes

`swing_changes.py` finds which hitters changed their swing, when, and whether it was the bat's path or
the timing.

```bash
python swing_changes.py savant/2025 savant/2026 --out changes.csv [--games games.parquet]
```

Give it one export (a file or a folder) per season. Each hitter with 300 tracked swings gets a row per season,
split at the date that best divides it (`kind` = `within`), and one per pair of seasons in a row (`between`).
A switch hitter's sides are compared only with themselves, and each gets its own rows from 150 swings.

1. **Same pitches.** Every swing is taken over the league's average swing for its location, count, both
   hands, season, and velocity by pitch family.
2. **Path apart from timing.** The farther in front the ball is met, the more pulled (1.6° per inch) and
   the more uphill (0.9°) the same swing reads. So attack direction and attack angle are read at equal
   contact depth, and the depth is a stat of its own.
3. **Same ballparks.** What visiting hitters read in a park, against their own other road games, comes off.
4. **Games are the unit of noise**, so day-to-day wobble counts as noise. A doubleheader is one game.

A stat has changed when it moved by a full step (one standard deviation between hitters) and by more than
three standard errors. A split must also beat 99% of the best splits of the same games in random order.

| `change` | what moved | within a season | between seasons |
|---|---|---|---|
| `path` | bat speed, tilt, or attack direction or angle at equal depth | 5% | 5% |
| `timing` | contact depth | 7% | 4% |
| `both` | both | 2% | 1% |
| `none` | nothing by a full step | 86% | 89% |

Being sure is not enough alone: about 9 in 10 regulars differ measurably from one season to the next.

| stat | full step | swings to notice live |
|---|---|---|
| bat speed | 2.7 mph | 270 |
| tilt | 3.7° | 45 |
| attack direction, equal depth | 4.9° | 65 |
| attack angle, equal depth | 4.0° | 90 |
| contact depth | 3.3 in. | 310 |

The last column is the median wait after a full step when checking after every game, with a false alarm in
1 season out of 20.

**Does it hold up?** (`swing_changes_check.py games.parquet`, about a minute)

* Found on every other game and measured on the ones between, 98% of 326 changes moved the same way, at
  70% of the size.
* 65% of a change within a season was still there the season after.
* Sides with 150 to 299 swings hold up too: 97% of changes within a season and all of those between seasons
  moved the same way in the other half of the games.

**Swing+ does not decide any of it.** Every row has Swing+, Contact+, Power+, Bat-to-Ball+ and Path+ (from
`swing_plus_bat.py`) before and after, with a 95% margin, to say whether the change helped. Swing+ takes about 470
swings on each side to see 15 points, so nine in ten changes within a season are too close to call. Path+ takes about
215, and is clear for one in five. Bat-to-Ball+ takes about 1,000, which is most of a season.

Limits:

* It says what changed and when, not why. An injury, a new bat and a new approach can look alike.
* One date per season. A slow drift gets a single date, and a second change is not reported.
* A listed change is a little larger than the real one, because the largest are picked.
* The control for velocity matters: without it, about 10% of the changes listed between seasons and 17% of
  those within one came from the pitches a hitter saw, most of them labeled timing.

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
| `swing_plus.py`, `models/swing_plus.npz` | Swing+, Contact+ and Power+ |
| `swing_plus_fit.py` | fits Swing+ and measures it |
| `swing_plus_bat.py`, `models/swing_plus_bat.npz` | a grade for every swing, from the bat's path, the miss or contact, and squared up |
| `swing_plus_bat_fit.py` | fits it and measures it |
| `swing_plus_bat_backtest.py` | hitters' rates from models that know only earlier seasons |
| `swing_changes.py` | who changed their swing, when, and whether it was path or timing |
| `swing_changes_check.py` | measures how far to trust it |
| `savant_swings.py` | Statcast Search exports in the scorer's format, with bat tracking |
| `site/hitter-heatmaps/` | the blandalytics.com/hitter-heatmaps/ page, and `build.py`, which makes its data from `hitter_response.py`'s output (the data itself is not kept here) |
| `site/mix-changes/` | the blandalytics.com/mix-changes/ page: every change `pitch_mix.py` finds, with filters by pitch, and `pitch_mix_charts.py`'s chart for any pitcher with 200 or more pitches in a season. `build.py` makes its data (the data itself is not kept here), and `tile-mix-changes.webp` is its picture for the homepage |
| `site/swing-grades/` | the blandalytics.com/swing-grades/ page: a leaderboard of hitters' Swing+, Contact+, Power+, HR Power+, Bat-to-Ball+ and predicted outcomes, and a card for each hitter's average swing. `build.py` makes its data with `swing_plus_bat.py` (the data itself is not kept here) |
| `xwoba_ev.py`, `models/xwoba_ev.npz` | xwOBA from exit velocity, launch angle and spray angle |
| `abs_2026.py`, `constants/abs_2026.json` | the 2026 ABS adjustment: reference zones and recalibrated stages |

On all 709,099 scored 2026 pitches, this script reproduces the reference pipeline's values
exactly (every pitch, every value, and the same pitch groups).
