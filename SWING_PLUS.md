# Swing+ Model Structure

Swing+ grades every swing on how many runs it should add, compared with the league's average swing at a pitch in the same place, in the same count, with the same handedness. A hitter's grade is the average of their swings. 100 is average and 15 points is one standard deviation between hitters, the same scale as Stuff+.

It is the sum of three grades:

| Grade | Question It Answers | Built From |
|---|---|---|
| **Contact+** | Does the way the bat moves lead to balls in play instead of whiffs and fouls? | Bat path |
| **Power+** | Does the way the bat moves lead to damage on balls in play? | Bat path |
| **Bat-to-Ball+** | Did the hitter meet the ball, and square it up, more than that bat path usually does? | Miss or contact, and exit velocity |

Two more grades come from the same model. **Path+** is Contact and Power together, and **HR Power+** is the home run part of Power.

## The Structure at a Glance

```mermaid
flowchart TD
    CTX["<b>Context</b><br/>Location, count, both hands"]
    PATH["<b>Bat Path</b><br/>Bat speed, tilt,<br/>attack direction, attack angle"]
    BALL["<b>Bat Meets Ball</b><br/>Miss or contact, squared up"]
    ONE["<b>Step 1</b><br/>Chances from the bat path"]
    TWO["<b>Step 2</b><br/>Chances once the contact is known"]
    PRICE["<b>Run Values by Count</b><br/>The table Stuff+ uses"]
    C["<b>Contact+</b>"]
    P["<b>Power+</b>"]
    B["<b>Bat-to-Ball+</b>"]
    S["<b>Swing+</b><br/>The three added up, in runs"]
    H["<b>Hitter Grade</b><br/>Average of their swings"]

    CTX --> ONE
    PATH --> ONE
    ONE --> TWO
    BALL --> TWO
    ONE --> PRICE
    TWO --> PRICE
    PRICE --> C
    PRICE --> P
    PRICE --> B
    C --> S
    P --> S
    B --> S
    S --> H
```

As in Stuff+, the models predict **outcomes**, and runs only come in afterward as prices. No model is trained on run values.

## Inputs

Everything comes from Baseball Savant's Statcast Search exports, one row per pitch.

| Input | Used For |
|---|---|
| Bat speed, swing path tilt, attack direction, attack angle | The bat path (step 1) |
| Side of the plate (from the hitter's view) and height in the strike zone | Context |
| Balls and strikes | Context, and the run values |
| Batter and pitcher handedness | Context |
| Season | Context |
| Whether the swing missed (foul tips count as misses) | Step 2 |
| Exit velocity and pitch speed, with bat speed | How squared up the ball was (step 2) |

**Left out on purpose:** launch angle, spray angle and the result of the play. A flush lineout and a flush home run off the same swing get the same grade.

## Step 1: What the Bat Path Predicts

Two models run in a chain. Each is a series of yes-or-no questions, and each question is its own logistic regression:

| Model | Question | Asked Of | Yes |
|---|---|---|---|
| Contact | Whiff? | Every swing | 25.7% |
| | Foul? | Swings that made contact | 51.8% |
| Batted Ball | Out? | Balls in play | 67.9% |
| | Single? | Hits | 64.6% |
| | Double? | Hits beyond a single | 54.9% |
| | Triple? | What's left (a no is a home run) | 10.8% |

Together they give the chance of all seven outcomes: whiff, foul, out, single, double, triple and home run. In play is what's left once a swing is neither a whiff nor a foul.

Every question has the same form:

```
log-odds = league(context)
         + effect(count) * (index(bat path) - the league's index in that context)
```

- **`league(context)`** is how often the league's average swing does this on that pitch.
- **`index(bat path)`** scores how the bat moved. It adds up four pieces, and three of them can change with where the pitch was:

  | Piece | Shape |
  |---|---|
  | Bat speed | A curve |
  | Tilt | A surface with pitch height |
  | Attack direction | A surface with how far in or out the pitch was |
  | Attack angle | A surface with pitch height |

- **Subtracting the league's index** is what controls for context. A swing that moves like the league's average one on that pitch gets the league's chances, so nobody gains from swinging in easier locations or counts.
- **`effect(count)`** lets the bat path matter more in some counts than others.

The context and the bat path are fitted together, because how a hitter swings depends on the pitch. Bats tilt more on low pitches, for example.

## Step 2: What Happened at Contact

Step 2 updates those chances with what the bat did to the ball:

1. **A miss** makes a whiff certain.
2. **Contact** rules the whiff out.
3. **Squared up** then updates the five questions that are left:

```
squared up = exit velocity / (1.23 * bat speed + 0.2116 * pitch speed)
log-odds   = level + slope * (log-odds from step 1) + surface(squared up, bat speed)
```

The bottom of the first line is the most exit velocity that bat speed and pitch speed allow, so 1.0 is a perfectly struck ball.

**A swing gets only part of the credit,** because much of a single miss or flush ball is the pitcher and luck:

| What Changed | Credit |
|---|---|
| Miss or contact | 60% |
| Squared up | 40% |

Those are close to the shares that carry over to a hitter's next season. Giving full credit describes single swings a little better but predicts the next season worse (.48 against .52).

## From Chances to Runs

Each outcome is priced at its run value in that count. The three components, per 100 swings, are:

```
contact_runs     = whiffs and fouls at their price
                 + balls in play at the context's average price
power_runs       = chance of a ball in play
                 * (what this swing's ball in play is worth - that average)
bat_to_ball_runs = 60% of what the miss or contact changed
                 + 40% of what squaring it up changed
swing_runs       = contact_runs + power_runs + bat_to_ball_runs
```

Contact and Power use step 1's chances only. Bat-to-Ball is only what step 2 changed, so nothing is counted twice. Each one is then measured against the league's average in the same context.

Every run also traces back to one of the six inputs. For the four bat path pieces, that is each one's contribution averaged over every order of adding them (Shapley values).

## From Swings to a Hitter

A hitter's grade is the plain average of their swings, with each side of the plate graded separately for switch hitters. The command at the end of this page leaves out hitters with bat tracking on less than half of their swings. The scale is:

```
plus = 100 + 15 * (runs per 100 swings - average) / standard deviation
```

The standard deviation is between hitter-seasons, and each grade has its own:

| Grade | Runs per 100 Swings in 15 Points |
|---|---|
| Swing+ | 0.95 |
| Contact+ | 0.59 |
| Power+ | 1.17 |
| Bat-to-Ball+ | 0.52 |
| Path+ | 0.84 |
| HR Power+ | 0.69 |

The components add up **in runs, not in points**, because each grade has its own scale. Single swings also range much wider than hitters do: the middle 80% run from 0 to 226.

## Worked Example

A right-handed hitter faces a right-handed pitcher in a 1-1 count and gets a 94 mph pitch down the middle. They swing at 76 mph with 32° of tilt, an attack direction 6° to the pull side and a 12° attack angle. The most exit velocity that allows is 113.4 mph.

**The chances.** Outs through home runs are for a ball in play:

| | Whiff | Foul | In Play | Out | Single | Double | Triple | Home Run |
|---|---|---|---|---|---|---|---|---|
| League's average swing there | 13.1% | 42.3% | 44.6% | 64.5% | 20.9% | 7.0% | 0.6% | 7.0% |
| Step 1: this bat path | 9.4% | 29.2% | 61.4% | 63.8% | 17.3% | 7.3% | 0.4% | 11.2% |
| Step 2: hit at 104.3 mph (92% squared up) | 0% | 6.5% | 93.5% | 46.7% | 19.8% | 10.7% | 0.8% | 22.0% |
| Step 2: hit at 68.0 mph (60% squared up) | 0% | 59.1% | 40.9% | 77.5% | 19.7% | 2.7% | 0.1% | 0.0% |

**The runs,** per 100 swings like it:

| The Same Swing | Contact | Power | Bat-to-Ball | Total | Swing+ |
|---|---|---|---|---|---|
| Hit at 104.3 mph | +2.7 | +3.2 | +11.3 | +17.1 | 370 |
| Hit at 68.0 mph | +2.7 | +3.2 | -5.5 | +0.3 | 105 |
| Missed | +2.7 | +3.2 | -8.2 | -2.4 | 62 |

Contact and Power are the same in every row, because the bat moved the same way. Only Bat-to-Ball changes. (Rows may not add up exactly because of rounding.)

## How It Was Fitted

- **Data:** 1,109,883 swings with bat tracking, from July 2023 through 2026.
- **Built to repeat:** 80% of step 1's training is each swing's own outcome. The other 20% is how well a hitter's average index matches how often they got that outcome in the seasons just before and after, which favors what belongs to the hitter over what happened once.
- **Smoothed:** the curves and surfaces are penalized for wiggling, so they can't chase noise.
- **Tested on unseen hitters:** the fit is repeated 10 times, each leaving out a tenth of the hitters, and the results below come from the hitters left out.

## How Well It Holds Up

Correlations from one season to the next, over 1,710 pairs of seasons:

| Grade | Compared With Next Season's | Correlation | With Itself | Swings to Settle |
|---|---|---|---|---|
| Swing+ | Runs on swings | .52 | .76 | About 60 |
| Contact+ | Contact runs | .61 | .84 | About 29 |
| Power+ | Power runs | .58 | .90 | About 6 |
| Bat-to-Ball+ | Runs the bat path didn't predict | .36 | .65 | About 180 |
| Path+ | Runs on swings | .42 | .85 | About 27 |
| HR Power+ | Home runs per swing | .59 | .85 | About 15 |

For comparison, a hitter's own runs on swings predict next season's at .36, and average bat speed at .34. Runs here are measured against the league's average in the same context. "Settle" is where one sample of swings correlates with another at .5.

## What It Doesn't Cover

- **Swing decisions.** A swing at a bad pitch is only compared with other swings at that pitch.
- **Pitch speed, movement and type** aren't part of the context. Testing speed and movement barely changed the grades.
- **Foot speed and ballparks.** The model knows almost nothing about triples.
- **Some fouls have no exit velocity** (12% of them). They are graded as contact of unknown quality.

## Where Each Piece Lives

| File | What It Does |
|---|---|
| `savant_swings.py` | Reads Statcast Search exports, which must be searched by batter |
| `swing_plus_bat.py` | The model: grades swings and averages them into hitters |
| `models/swing_plus_bat.npz` | The fitted coefficients and the scale |
| `constants/run_values_by_count.csv` | The run values |
| `swing_plus_bat_fit.py` | Fits the model and measures it |
| `swing_plus_bat_backtest.py` | Fits versions that know only earlier seasons, for testing projections |
| `swing_changes.py` | Uses the grades and inputs to find hitters who changed their swing |
| `swing_plus.py` | The first Swing+, one grade per hitter-season. It also writes the files the fit reads |

To grade a set of exports:

```bash
python swing_plus_bat.py savant/ --out swings.csv --hitters hitters.csv
```

The [README](README.md#swing-for-every-swing) has the full measurements, the alternatives that were tried and the complete list of limits.
