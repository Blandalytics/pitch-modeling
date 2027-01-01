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
GROUP = {  # the counts each row label covers, written out again here
    "First Pitch": ["first"], "Before Two Strikes": ["early"], "0-2, 1-2 or 2-2": ["two"], "Full Count": ["full"],
    "Any Count Before Two Strikes": ["first", "early"], "First Pitch and 0-2, 1-2 or 2-2": ["first", "two"],
    "First Pitch and Full Count": ["first", "full"], "Every Count but 0-0 and 3-2": ["early", "two"],
    "Before Two Strikes and Full Count": ["early", "full"], "Any Two-Strike Count": ["two", "full"],
    "Every Count but 3-2": ["first", "early", "two"], "Every Count but 0-2, 1-2 and 2-2": ["first", "early", "full"],
    "First Pitch and Any Two-Strike Count": ["first", "two", "full"], "After the First Pitch": ["early", "two", "full"],
    "Every Count": ["first", "early", "two", "full"],
}  # fmt: skip
ALL = ["first", "early", "two", "full"]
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
        self.ok = {y: np.array(r["fair"][s][y], bool) for y in ALL}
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
        for y in ALL:
            z = two if y == "full" else self.type[self.part == y]
            f = np.array([len(z) > 0 and round((z == t).mean(), 3) >= 0.03 and (y != "full" or (full == t).any()) for t in self.T])
            check(not f.any() or (f == self.ok[y]).all(), "pitches rated", *self.who, y)
        for y in ("first", "early", "two"):
            z, (now, plan) = self.type[self.part == y], self.r["mix"][self.s][y]
            for t, a, b in zip(self.T, now, plan):
                check(not len(z) or abs(100 * (z == t).mean() - a) <= 0.501, "usage now", *self.who, y, t, a)
                check(abs(b - a) <= 10, "moves 10 points at most", *self.who, y, t, a, b)
            check(abs(sum(plan) - sum(now)) <= 4, "plan adds up", *self.who, y, now, plan)

    def pitches(self, text):
        return {CODE[x] for x in re.findall(r"[a-z]+(?:-[a-z]+)?", text) if x in CODE}

    def first(self, what, why, merged):
        """Every pitch in the tie for first is named, and the advice to throw more or fewer matches the table."""
        v, T = self.spots["first"][0][2], self.T
        tied = {T[i] for i in range(len(T)) if v[i] > v.max() - TIE}
        rated = np.isfinite(v).sum()
        if what == "No Clear Favorite":
            check(len(tied) == rated >= 3 and not merged, "first pitch", *self.who, tied)
        else:
            named = {CODE[x] for x in re.split(", | or ", what)}
            m = re.search(r"On the first pitch, (the [^.]+) rates? about" if merged else r"and so do(?:es)? (the [^.]+)\.", why)
            named |= self.pitches(m[1]) if m else set()
            check(named == tied or rated == 1, "first pitch", *self.who, what, why, tied)
        m = re.search(r"rates (\d\.\d+) runs", why)
        if m and not merged:
            check(abs(float(m[1]) - (np.sort(v)[-1] - np.sort(v)[-2])) <= 0.011, "first pitch lead", *self.who, why)
        now, plan = self.r["mix"][self.s]["first"]
        for sign, word in ((1, "more"), (-1, "fewer")):
            for x in re.findall(rf"{word} ([a-z-]+)s\b", why):
                i = T.index(CODE[x])
                check(sign * (plan[i] - now[i]) >= 3 and (CODE[x] in tied) == (sign > 0), "more or fewer", *self.who, why)
        return tied

    def advice(self, text, base):
        """What sentences like 'After a sinker, go with the curve, or the four-seamer if the swing was late.' say: {last pitch: (the usual
        pitches, {reaction: pitch})}."""
        out = {}
        said = [
            (CODE[a], rest)
            for lasts, rest in re.findall(r"After a ([a-z-]+(?: or [a-z-]+)*), ([^.]+)\.", text)
            for a in lasts.split(" or ")
        ]
        tails = [rest for _, rest in re.findall(r"After a ([a-z -]+), ([^.]+)\.", text) if "it again" not in rest]
        check(len(tails) == len(set(tails)), "no exception given twice", *self.who, text)
        for a, rest in said:
            usual, told = base, {}
            for t in rest.split(", or "):
                c = a if "again" in t else CODE[re.search("the ([a-z-]+)", t)[1]]
                when = t.split(" if ")[1:]
                if when:
                    told |= {r: c for r, p in SAID.items() if re.search(rf"\b{p}\b", when[0])}
                else:
                    usual = [c]
            out[a] = (usual, told)
        return out

    def reactions(self, y, a, usual, told, *about):
        """No reaction may leave out a pitch that's clearly better than what the card says to throw after this last pitch."""
        for r in RESULTS:
            there = [self.worth(y, b, 2, a, r) for b in range(3) if b > 0 or r != "ball"]
            mean = np.mean([v for l, x, v in self.spots[y] if (l, x) == (a, r)] or there, 0)
            say = [self.T.index(c) for c in ([told[r]] if r in told else usual)]
            short = mean.max() - mean[say].max()
            check(short <= 0.311 and (r not in told or short <= 0.011), "after: best pitch named", *self.who, a, r, *about)
            check(any(v.max() - v[say].max() < 0.3 for v in there), "after: agrees with the picker", *self.who, a, r, *about)

    def after(self, y, lasts, what, why, lead):
        base = CODE[what.replace(" Again", "")]
        check(what.endswith(" Again") == (lasts == [base]), "after: again", *self.who, lasts, what)
        check(base not in lead, "after: names another pitch", *self.who, lasts, what, lead)
        if why.startswith("After"):
            said = self.advice(why, [base])
            check(set(said) <= set(lasts), "after: its own last pitches", *self.who, lasts, why)
        else:
            said = {}
            for a in lasts:
                told = {}
                for t in re.split(r"(?<=\.) (?=If)", why):
                    if t.startswith("If"):
                        c = a if "again" in t else CODE[re.search("go with the ([a-z-]+)", t)[1]]
                        told |= {r: c for r, p in SAID.items() if re.search(rf"\b{p}\b", t.split(", ")[0])}
                said[a] = ([base], told)
        for a in lasts:
            self.reactions(y, a, *said.get(a, ([base], {})), what, why)

    def head(self, ys, what, why):
        """The main row for one or more groups of counts."""
        T, z, merged = self.T, [x for y in ys for x in self.spots[y]], len(ys) > 1
        V, named = np.array([v for _, _, v in z]), [CODE[x] for x in re.split(", | or ", what)]
        close = 100 * (V - V.max(1, keepdims=True) > -TIE).mean(0)
        m = re.search(r"(\d+)% of (these spots|full counts)", why)
        check(bool(m) or not merged, "merged rows give a share", *self.who, what, why)
        if m:
            check(
                abs(min(close[T.index(t)] for t in named) - int(m[1])) <= 0.51 and int(m[1]) >= 50,
                "share of spots",
                *self.who,
                ys,
                what,
                why,
            )
        for y in ys if merged else ():
            U = np.array([v for _, _, v in self.spots[y]])
            own = (U - U.max(1, keepdims=True) > -TIE).mean(0)
            check(min(own[T.index(t)] for t in named) >= 0.5, "the answer fits each group it covers", *self.who, y, what, why)
        for y, start in (("early", "Before two strikes: "), ("two", "At 0-2, 1-2 or 2-2: ")):
            text = why
            if y not in ys:
                check(start not in why, "exceptions are for these counts", *self.who, ys, why)
                continue
            if merged:
                m = re.search(start + r"(after [^.]+\.)", why)
                text = "A" + m[1][1:].replace("; after", ". After") if m else ""
            for a, (usual, told) in self.advice(text, named).items():
                if y == "early":
                    b, mean = T.index(usual[0]), np.mean([v for l, _, v in self.spots[y] if l == a], 0)
                    good = mean[b] >= mean.max() - 0.011 and mean[b] - max(mean[T.index(t)] for t in named) >= 0.289
                    check(good, "exception after one pitch", *self.who, y, what, why)
                    continue
                check(
                    bool(told) and (len(named) > 1) == (len(usual) == 1 and usual != named),
                    "exceptions add something",
                    *self.who,
                    what,
                    why,
                )
                check(set(usual) <= set(named), "exceptions start from the headline", *self.who, what, why)
                self.reactions(y, a, usual, told, what, why)
        if "full" in ys:
            n, m = int(np.isin(self.type[self.part == "full"], named).sum()), re.search(r"Only (\d+) (?:was |were )?thrown", why)
            check(n > 0 and (int(m[1]) == n if m else n >= 10), "full count", *self.who, what, why, n)
        return named

    def title(self, lead):
        say, f, e, t = self.r["title"][self.s].split(": ")[1], lead["first"], lead.get("early", []), lead.get("two", [None])
        about = (*self.who, say, lead)
        m = re.match(r"(Lean on the|The) ([A-Za-z-]+)( Works in Any Count| Works in Every Count but 3-2)?$", say)
        if m:
            c, mix = CODE[m[2]], self.r["mix"][self.s]
            check(c in f and c in e and c in t, "title", *about)
            check(m[1] != "The" or m[3].endswith("Any Count") == (c in lead.get("full", [c])), "title: full count", *about)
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
        lead, covered, answers = {}, [], []
        for at, after, what, why in self.r["card"][self.s]:
            ys = GROUP[at]
            if after:
                check(ys == ["two"] and "two" in lead, "after rows follow their counts", *self.who, at, after)
                self.after("two", [CODE[x] for x in re.split(", | or ", after[8:])], what, why, lead["two"])
                answers.append(("two", what.replace(" Again", "")))
                continue
            covered += ys
            if "first" in ys:
                lead["first"] = self.first(what, why, len(ys) > 1)
            if ys != ["first"]:
                named = self.head(ys, what, why)
                lead |= {y: named for y in ys if y != "first"}
            answers.append(("", frozenset(re.split(", | or ", what))))
        check(sorted(covered) == sorted(y for y in ALL if self.spots[y]), "every count covered once", *self.who, covered)
        check(len(answers) == len(set(answers)), "no answer given twice", *self.who, answers)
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
