"""Reads every title, card line, table cell, spot, arrow and value in plans.json back against the raw pitches.

    python check.py     about a minute; exits with an error if anything is off

Written apart from build.py on purpose: it shares the data loading and nothing else.
"""

import json
import re
from collections import Counter, defaultdict

from common import *

NAME = {"SI": "Sinker", "FF": "Four-Seamer", "FC": "Cutter", "CU": "Curve", "CH": "Changeup", "ST": "Sweeper", "SL": "Slider",
        "FS": "Splitter", "SV": "Slurve"}  # fmt: skip
CODE = {v: k for k, v in NAME.items()} | {v.lower(): k for k, v in NAME.items()}
FAST = {"FF", "SI", "FC"}
GROUP = {"First Pitch": "first", "Before Two Strikes": "early", "0-2, 1-2 or 2-2": "two", "Full Count": "full"}
SAID = {"ball": "a ball", "called": "a called strike", "late": "late", "on": "on time", "early": "early"}
TIE = 0.3 - 1e-9
seen, wrong, shown = Counter(), defaultdict(list), Counter()


def check(ok, what, *about):
    seen[what] += 1
    if not ok:
        wrong[what].append(about)


def part(b, k):
    return "first" if (b, k) == (0, 0) else "full" if (b, k) == (3, 2) else "two" if k == 2 else "early"


class Side:
    """One pitcher against one side: his pitches, and the numbers the page would load."""

    def __init__(self, r, s, q):
        self.r, self.s, self.q, self.T, self.who = r, s, q, r["types"][s], (r["name"], s)
        self.type, self.part = q.pitch_type.to_numpy(), np.array([part(b, k) for b, k in zip(q.balls, q.strikes)])
        self.ok = {y: np.array(r["fair"][s][y], bool) for y in GROUP.values()}
        self.spots = defaultdict(list)
        for y, b, k, l, x in zip(self.part, q.balls, q.strikes, q.l_type, q.l_res):
            if y == "first":
                self.spots[y].append((None, None, self.worth(y, 0, 0)))
            elif l in r["lasts"] and x in RESULTS:
                self.spots[y].append((l, x, self.worth(y, b, k, l, x)))

    def worth(self, y, b, k, l=None, x=None):
        v = np.array(self.r["rate"][self.s][b][k], float)
        if l:
            v = v + self.r["seq"][self.s][k][self.r["lasts"].index(l)][RESULTS.index(x)]
        return np.where(self.ok[y], v / 100, -np.inf)

    def table(self):
        two, full = self.type[(self.q.strikes == 2).to_numpy()], self.type[self.part == "full"]
        for y in GROUP.values():
            z = two if y == "full" else self.type[self.part == y]
            f = np.array([len(z) > 0 and round((z == t).mean(), 3) >= 0.03 and (y != "full" or (full == t).any()) for t in self.T])
            check(not f.any() or (f == self.ok[y]).all(), "pitches rated", *self.who, y)
        for y in ("first", "early", "two"):
            z, (now, plan) = self.type[self.part == y], self.r["mix"][self.s][y]
            for t, a, b in zip(self.T, now, plan):
                check(not len(z) or abs(100 * (z == t).mean() - a) <= 0.501, "usage now", *self.who, y, t, a)
                check(abs(b - a) <= 10, "moves 10 points at most", *self.who, y, t, a, b)
            check(abs(sum(plan) - sum(now)) <= 4, "plan adds up", *self.who, y, now, plan)

    def first(self, what, why):
        v, T = self.spots["first"][0][2], self.T
        tied = {T[i] for i in range(len(T)) if v[i] > v.max() - TIE}
        rated = np.isfinite(v).sum()
        if what == "No Clear Favorite":
            check(len(tied) == rated >= 3, "first pitch", *self.who, tied)
        else:
            named = {CODE[x] for x in re.split(", | or ", what)}
            if "and so do" in why:
                named |= {CODE[x] for x in re.findall(r"[a-z]+(?:-[a-z]+)?", why.split("and so do")[1].split(".")[0]) if x in CODE}
            check(named == tied or rated == 1, "first pitch", *self.who, what, why, tied)
        m = re.search(r"rates (\d\.\d+) runs", why)
        if m:
            check(abs(float(m[1]) - (np.sort(v)[-1] - np.sort(v)[-2])) <= 0.011, "first pitch lead", *self.who, why)
        now, plan = self.r["mix"][self.s]["first"]
        for sign, word in ((1, "more"), (-1, "fewer")):
            for x in re.findall(rf"{word} ([a-z-]+)s\b", why):
                i = T.index(CODE[x])
                check(sign * (plan[i] - now[i]) >= 3 and (CODE[x] in tied) == (sign > 0), "more or fewer", *self.who, why)
        return tied

    def after(self, y, a, what, why):
        """After this last pitch, no reaction may leave out a pitch that's clearly better than the one the card says."""
        base, told = CODE[what.replace(" Again", "")], {}
        check(what.endswith(" Again") == (base == a), "after: again", *self.who, a, what)
        for t in re.split(r"(?<=\.) (?=If)", why):
            if t.startswith("If"):
                c = a if "again" in t else CODE[re.search("go with the ([a-z-]+)", t)[1]]
                told |= {r: c for r, p in SAID.items() if re.search(rf"\b{p}\b", t.split(", ")[0])}
        for r in RESULTS:
            there = [self.worth(y, b, 2, a, r) for b in range(3) if b > 0 or r != "ball"]
            mean = np.mean([v for l, x, v in self.spots[y] if (l, x) == (a, r)] or there, 0)
            i = self.T.index(told.get(r, base))
            short = mean.max() - mean[i]
            check(short <= 0.311 and (r not in told or short <= 0.011), "after: best pitch named", *self.who, a, r, what, why)
            check(any(v.max() - v[i] < 0.3 for v in there), "after: agrees with the picker", *self.who, a, r, what, why)

    def head(self, y, what, why):
        T, z = self.T, self.spots[y]
        V, named = np.array([v for _, _, v in z]), [CODE[x] for x in re.split(", | or ", what)]
        close = 100 * (V - V.max(1, keepdims=True) > -TIE).mean(0)
        m = re.search(r"(\d+)%", why)
        if m:
            check(abs(min(close[T.index(t)] for t in named) - int(m[1])) <= 0.51 and int(m[1]) >= 50, "share of spots", *self.who, y, what, why)
        m = re.search(r"After a ([a-z-]+), (?:throw the [a-z-]+ (again)|go with the ([a-z-]+))", why)
        if m:
            a = CODE[m[1]]
            b, mean = T.index(a if m[2] else CODE[m[3]]), np.mean([v for l, _, v in z if l == a], 0)
            good = mean[b] >= mean.max() - 0.011 and mean[b] - max(mean[T.index(t)] for t in named) >= 0.289
            check(good, "exception after one pitch", *self.who, y, what, why)
        if y == "full":
            n, m = int(np.isin(self.type[self.part == "full"], named).sum()), re.search(r"Only (\d+) thrown", why)
            check(n > 0 and (int(m[1]) == n if m else n >= 10), "full count", *self.who, what, why, n)
        return named

    def title(self, lead):
        say, f, e, t = self.r["title"][self.s].split(": ")[1], lead["first"], lead.get("early", []), lead.get("two", [None])
        about = (*self.who, say, lead)
        m = re.match(r"(Lean on the|The) ([A-Za-z-]+)( Works in Any Count)?$", say)
        if m:
            c, mix = CODE[m[2]], self.r["mix"][self.s]
            check(c in f and c in e and c in t, "title", *about)
            if m[1] != "The":
                check(min(mix[y][1][self.T.index(c)] for y in ("early", "two")) >= 30, "title", *about)
        elif " Early, " in say:
            a, b = re.match(r"([A-Za-z-]+) Early, ([A-Za-z-]+) With", say).groups()
            check(CODE[a] in f and CODE[a] in e and CODE[b] == t[0], "title", *about)
        else:
            check(CODE[say.split("the ")[-1]] == t[0], "title", *about)
            if say.startswith("Stay Hard"):
                check(not (set(f) | set(e)) - FAST, "title", *about)
            if say.startswith("Start Soft"):
                check(not (set(f) | set(e)) & FAST, "title", *about)

    def card(self):
        lead = {}
        for at, after, what, why in self.r["card"][self.s]:
            y = GROUP[at]
            if y == "first":
                lead[y] = self.first(what, why)
            elif after:
                self.after(y, CODE[after[8:]], what, why)
            else:
                lead[y] = self.head(y, what, why)
        self.title(lead)

    def targets(self, gains):
        """The usual spot, the arrow, and the runs its rule promises. The numbers are written out here so a slip in targets.py shows."""
        total, early = 0, self.q[self.q.strikes < 2]
        for t, o in zip(self.T, self.r["loc"][self.s]):
            e, g, (x, z) = early[early.pitch_type == t], gains.get((self.r["id"], self.s, t)), o["mid"]
            check(o["n"] == (self.type == t).sum(), "pitches on the map", *self.who, t)
            if len(e) >= 15:
                check(max(abs(e.plate_x.median() - x), abs(1.6 + 1.8 * e.z_n.median() - z)) <= 0.011, "usual spot", *self.who, t, o["mid"])
            far = 12 * np.hypot(x, 2.5 - z)
            edge = abs(far - 2) < 0.15  # the spot is rounded here and isn't where the arrow was decided
            check(edge or (g is not None and g >= 0.17 and far >= 2) == bool(o["aim"]), "arrow or not", *self.who, t, g, far)
            if o["aim"]:
                shown["arrows"] += 1
                long = np.hypot(*o["aim"])
                straight = (-x * o["aim"][0] + (2.5 - z) * o["aim"][1]) / (far / 12) / long
                check(straight >= 0.99 and abs(long - min(3, far)) <= 0.1, "arrow", *self.who, t, o["mid"], o["aim"])
            total += (0.048 + 0.403 * g) * len(e) / 100 if g is not None else 0
        return total


def main():
    recs, d = json.loads((WORK / "plans.json").read_text()), last(his())
    d = d[d.scored]
    gains = pd.read_parquet(WORK / "targets_page.parquet").set_index(["pitcher", "stand", "pitch_type"]).gain.to_dict()
    pitches = dict(list(d.groupby(["pitcher", "stand"])))
    for r in recs:
        total = 0
        for s in "LR":
            side = Side(r, s, pitches[r["id"], s])
            side.table()
            side.card()
            total += side.targets(gains)
        check(abs(r["worth"]["aims"] - total) <= 0.15 * max(total, 0.5), "value of the targets", r["name"], r["worth"], round(total, 2))
    print(f"{len(recs)} plans, {shown['arrows']} arrows")
    for k, n in seen.items():
        print(f"{k:32s} {n:6d} checked, {len(wrong[k])} wrong")
        for about in wrong[k][:3]:
            print("     ", *about)
    sys.exit(any(wrong.values()))


if __name__ == "__main__":
    main()
