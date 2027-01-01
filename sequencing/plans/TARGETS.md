# Where to Aim: The Tests

The plans first gave pitchers custom targets: the best of nine spots, 3 inches apart, as rated by PLV. These tests checked them on real
results. They led to the rule the plans use now: **before two strikes, up to 3 inches closer to the middle of the zone.**

Values are runs per 100 pitches, + = good for the pitcher. Ranges are 95%, from resampling whole pitchers. The pass marks were written before
any result was compared between spots.

## How Results Are Read

- **The result of a pitch:** balls, strikes and fouls at their count's run value, a ball in play at its value from exit velocity, launch angle
  and spray, and a hit batter at the cost of a walk from that count. PLV counts a hit batter as a ball.
- **A stand-in for PLV:** PLV was trained on all four seasons and its training code is not in this repo. `targets.py` refits its stages
  without the test season. One pitch at a time, the stand-in and PLV correlate at 0.96 to 0.98.
- **Moving a pitch:** inside each pitcher, side and pitch, each pitch is weighted by how much likelier it would be if his whole pattern slid.
  The real gain is the weighted average result less the plain one.

## Test 1: Pitches That Already Landed There

`targets_test1.py`. To pass, the real gain had to be more than half of what was promised, with its whole range above half. To partly pass, it
had to be clearly above zero. **The custom targets partly passed.**

| Targets | Promised | Real |
|---|---|---|
| Picked on 2026 by PLV, read on 2026 | +0.48 | +0.17 (+0.12 to +0.22) |
| Picked a year earlier, read on 2024 to 2026 | +0.46 | +0.11 (+0.08 to +0.14) |

- **Why they promised too much:** keeping only clear winners also keeps the lucky ones. On the other half of the same season's games, the
  promise already fell by nearly half. PLV also leaves out the cost of hit batters.
- **They were not better than the middle.** The same pitches moved as far toward the middle of the zone gained as much.

## Test 2: Pitchers Who Really Moved

`targets_test2.py`. Every pitch thrown 100 or more times in two straight seasons whose average spot moved 2 inches or more, and more than
twice its error: 2,184 of them, from 524 pitchers. To pass, results had to follow by at least half of what the stand-in says the move is
worth, with a range above zero. **It passed.**

- **Results:** 0.67 of the predicted change (0.43 to 0.91), with hitters' reactions included.
- **Misses:** the share of pitches 3 or more inches off the zone changed by 0.82 of what a rigid slide would do (0.78 to 0.86).

## The Rule

`targets_rule.py`. One direction for everyone, so there is no best of nine to get lucky. Three inches toward the middle, every pitch:

| Season | Before Two Strikes | With Two Strikes |
|---|---|---|
| 2024 | +0.11 (+0.09 to +0.13) | -0.04 (-0.07 to -0.01) |
| 2025 | +0.09 (+0.08 to +0.11) | -0.04 (-0.08 to -0.01) |
| 2026 | +0.10 (+0.09 to +0.12) | -0.04 (-0.08 to -0.01) |

The model rates each pitch's gain, and real results set its scale: 0.048 + 0.403 x the model's gain, from 2024 and 2025. The half of pitches
with the bigger gains in those seasons (0.17 or more) get an arrow. Read on 2026:

| Pitches | Expected | Real 2026 |
|---|---|---|
| With an arrow | +0.16 | +0.16 (+0.13 to +0.19) |
| The rest | +0.08 | +0.07 (+0.05 to +0.09) |

2026 was not fully new to this check. That the middle worked across the league that year was already known, and the scale and cutoff were first
read on it with a bug: inches toward the middle overwrote the pitch's vertical acceleration, which has the same short name, before the model
rated the slide. Both were then set again on 2024 and 2025 alone, the same way, and read on 2026 once more.

## Caveats

- These are pitches that landed in a spot, not pitches known to be aimed there. Only a live trial settles that.
- Hitters could adjust if everyone did it.
- The model still promises more than it delivers, so its gains are cut by more than half before they are used.
