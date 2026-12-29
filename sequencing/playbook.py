"""The evidence for the Sequencing Playbook. Runs per 100 pitches a rule applies to, + = good for the pitcher.

    python playbook.py DATA_DIR 2023 2024 2025 2026

The effect of a rule is what following it is worth against the same pitcher's other choices in the same spot (rules.py), less what is left
when the pitch before is swapped for one from another plate appearance. The last season named is the test season. A rule goes in if its
effect points the right way there and has z > 3 on all seasons together. A myth is one whose effect there is not clearly positive (z < 1.64).
Both marks were set before 2026 was opened.
"""
import sys

import numpy as np

import rules as R

RULES = {  # name in rules.py: (what the playbook says, the sign it needs)
    "Mistimed swing: hard if he was late, soft if he was early": ("LEAD: late, hard; early, soft", 1),
    "  the same, with two strikes": ("  with two strikes", 1),
    "  the same, before two strikes": ("  before two strikes", 1),
    "Late on a fastball: another fastball": ("Late on a fastball: another fastball", 1),
    "Early on a fastball: another fastball": ("Early on a fastball: not another", -1),
    "  after a foul": ("After a foul: a different type", -1),
    "Fastball: up, after a pitch down (given fastball up)": ("Fastball up: not right after one down", -1),
    "Breaking/offspeed: down, after a pitch up (given one down)": ("Soft down: not right after one up", -1),
    "Looks the same at decision time (within 6 in)": ("Switching: one that looks the same", 1),
    "Lands within 20 in of the last pitch": ("Stay within 20 in of the last pitch", 1),
}
MYTHS = {"8+ mph change from the last pitch": "MYTH? Change speeds by 8+ mph", "Lands 1.5+ ft from the last pitch": "MYTH? Move it 1.5+ ft",
         "Same pitch type again": "MYTH? Doubling up (either way)"}


def main():
    data, seasons = sys.argv[1], tuple(int(a) for a in sys.argv[2:])
    test = seasons[-1]
    d = R.load(data, seasons)
    real, fake = R.rules(d), [(f, R.rules(f)) for f in (R.shuffled(d, 1), R.shuffled(d, 2))]

    def net(i, only_test):
        _, where, rule = real[i]
        b, s, _, n, share = R.effect(d, where & (d.season == test) if only_test else where, rule, "r")
        left = [R.effect(f, r[i][1] & (f.season == test) if only_test else r[i][1], r[i][2], "r")[0] for f, r in fake]
        return b - np.mean(left), 1.22 * s, n, share  # 1.22: the noise of two shuffles on top

    print(f"{len(d):,} pitches after the first of a plate appearance\n{'':<42}{'all seasons':>22}{'before ' + str(test):>13}{test:>21}{'pitches':>10}  followed")
    for i, (name, where, _) in enumerate(real):
        if where is None or name not in {**RULES, **MYTHS}:
            continue
        (b, s, n, share), (t, ts, *_) = net(i, False), net(i, True)
        p = (b / s**2 - t / ts**2) / (1 / s**2 - 1 / ts**2)  # what the other seasons say
        if name in RULES:
            label, sign = RULES[name]
            b, t, p, share = b * sign, t * sign, p * sign, share if sign > 0 else 1 - share
            verdict = "in" if t > 0 and b / s > 3 else "out"
        else:
            label, verdict = MYTHS[name], "myth" if t / ts < 1.64 else "not a myth"
        print(f"{label:<42}{b:+8.2f} ± {s:4.2f} z{b/s:+5.1f}{p:+13.2f}{t:+10.2f} ± {ts:4.2f} z{t/ts:+5.1f}{n/1e3:9.0f}k{100*share:9.0f}%  {verdict}", flush=True)


if __name__ == "__main__":
    main()
