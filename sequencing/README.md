# Sequencing Value

Which pitchers get more out of their pitches by the way they string them together?

**Sequencing value** is the run value a pitch gets because of the pitches before it: changing speeds, moving the ball, tunneling, doubling
up, working off the hitter's last swing. It is measured against Pitching value (PLV), which knows a pitch's speed, movement, location and
count but nothing about what came before. A pitcher's number is runs per 2,000 pitches after the first of a plate appearance (about 3,000
pitches in all), against the league, pulled toward average by how little he threw.

## How It Works

1. **Target** (`prep.py`, `base.py`): the run value of each pitch beyond PLV. Balls in play are valued from exit velocity, launch angle and
   spray (`xwoba_ev.py`), which takes out defense and park. What the pitch alone and the hitter's quality still explain comes out too, out
   of fold. Called pitches count as called, so umpires and framing stay in.
2. **Model** (`model.py`): predicts the swing, the call, the miss, the ball in play and its value, from the pitch and everything the hitter
   saw before it, including how his swings and takes in this plate appearance compared with what those pitches called for. It takes off
   what the pitch and the situation say by themselves. No player ids, and no player's results against expectation.
3. **Values** (`value.py`): each season is valued by a fit that never saw it. The match score swaps in another pitch, or other earlier
   pitches, from the same pitcher in the same count, and keeps only what depends on the two together.
4. **Metric** (`leaderboard.py`) and **playbook** (`playbook.py`, `rules.py`): pitchers, and simple rules for calling pitches.

## Results

Scores are bp (hundredths of a percent) of the variance of single-pitch results, which is nearly all luck. 2026 was opened once, after the
model, the metric and the rules were final.

| Season | Match score | Total score |
|---|---|---|
| 2023 | 51.3 ± 3.9 | 57.8 ± 2.4 |
| 2024 | 46.8 ± 4.0 | 63.4 ± 2.5 |
| 2025 (used to pick the model) | 49.0 ± 4.1 | 68.6 ± 2.5 |
| 2026 (held out) | 56.5 ± 4.1 | 64.5 ± 2.5 |

- **It is worth most late in the plate appearance:** a match score of 11 on the second pitch and 130 from the sixth on (2026).
- **The metric repeats, a little.** Full-season reliability is about 0.5, and one season correlates 0.14 to 0.29 with the next (PLV: about 0.7).
- **It predicts results.** Each run of the metric in half of a pitcher's games goes with 0.94 ± 0.16 runs beyond PLV on later pitches in the
  other half, and nothing on first pitches. Arsenal variety, velocity, PLV and role do not explain it.
- **It is small.** The true gap between pitchers (one standard deviation) is about 1 run a season, against about 10 runs for PLV.
- **Order alone** (how each pitch fits the ones before it, apart from the mix) is real for the league but too noisy to rank pitchers.

## Usage

```bash
pip install -r requirements.txt scikit-learn
python sequencing/pull.py 2025 raw/2025                         # Statcast Search, a file a day; every season from 2023 to 2026
python sequencing/prep.py raw/2025 prep/2025.parquet
python sequencing/base.py prep data                             # all four seasons at once
python sequencing/value.py fit data fit_2325.pkl 2023 2024 2025
python sequencing/value.py value data fit_2325.pkl 2026 2026.npz
python sequencing/leaderboard.py data boards 2026=2026.npz
python sequencing/playbook.py data 2023 2024 2025 2026
```

Fitting takes about 9 minutes for two seasons and valuing a season about 20, on 3 cores with 7 GB of memory.

## Pitcher Plans

`plans/` turns the model into a plan for each pitcher with 700 or more rated pitches in 2026: what to throw at each count and after each last
pitch and result, and where to aim it. The value of a call is PLV for his own pitch at that count, pulled toward the league by how few he has
thrown, plus what the last pitch and its result add to it.

```bash
export SEQ_DATA=data SEQ_WORK=work SEQ_FIT=fit_2325.pkl
python sequencing/plans/rate.py 0 1                  # PLV at all 12 counts, and swing timing; or parts side by side: 0 4, 1 4, 2 4, 3 4
for i in 0 1 2 3 4; do python sequencing/plans/swaps.py $i 5 0; python sequencing/plans/swaps.py $i 5 1; done
python sequencing/plans/targets.py data
python sequencing/plans/targets_rule.py page         # fits a stand-in for PLV the first time
python sequencing/plans/build.py work/page           # the plans, as JSON for a page to load
python sequencing/plans/check.py                     # reads every line of every plan back against the pitches
python sequencing/plans/test_calls.py
```

About 30 minutes in all on 4 cores.

- **The calls hold up.** With values made from half of a pitcher's games and read on the other half, against his own average at that count, the
  top quarter of calls saved 0.54 ± 0.05 runs per 100 pitches and the bottom quarter cost 0.55 ± 0.05 (372 pitchers). First-pitch gaps came in
  at about half their size, so the plans halve them.
- **The aim is one rule for everyone:** before two strikes, up to 3 inches closer to the middle of the zone. Custom targets did no better.
  [TARGETS.md](plans/TARGETS.md) has the tests.
- **The plans do not know the hitter,** and one season is too little to prove any one pitcher's plan.

## Caveats

- PLV was trained on 2023 to 2026, so 2026 is new to the sequencing model but not to PLV. Rebuilding PLV's view of 2025 without each pitch's
  own game changed the match score from 50.5 to 48.9 (on half of the games) and pitchers' numbers hardly at all (r 0.99).
- Through 2025, Statcast measures the hitter's zone anew on a take but repeats a stock value on a swing. Set beside his other pitches, that
  gives his swing away, so `prep.py` uses one zone per hitter and season.
- The rules describe what pitchers chose to do. They are not experiments.
