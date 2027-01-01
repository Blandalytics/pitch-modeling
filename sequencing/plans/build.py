"""A plan for every pitcher with enough pitches: what to throw, in words and numbers, where to aim it, and what that could be worth.

    python build.py OUT_DIR     about a minute

Every sentence comes from a rule in card(), so check.py can read each one back against the numbers. Writes plans.json to SEQ_WORK, and to
OUT_DIR what a page needs: pitchers.json (one line each) and data/<TEAM>.json.
"""

import json
import re
import unicodedata

from common import *
from targets import ARROW, real_gain
from values import COUNT, cells, fit_own, league, own, rate, seq, swapped

NAME = {"SI": "Sinker", "FF": "Four-Seamer", "FC": "Cutter", "CU": "Curve", "CH": "Changeup", "ST": "Sweeper", "SL": "Slider",
        "FS": "Splitter", "SV": "Slurve"}  # fmt: skip
CLUB = {"ATH": ("A's", "Athletics"), "ATL": ("Atlanta", "Braves"), "AZ": ("Arizona", "Diamondbacks"),
        "BAL": ("Baltimore", "Orioles"), "BOS": ("Boston", "Red Sox"), "CHC": ("Chicago", "Cubs"), "CIN": ("Cincinnati", "Reds"),
        "CLE": ("Cleveland", "Guardians"), "COL": ("Colorado", "Rockies"), "CWS": ("Chicago", "White Sox"),
        "DET": ("Detroit", "Tigers"), "HOU": ("Houston", "Astros"), "KC": ("Kansas City", "Royals"),
        "LAA": ("Los Angeles", "Angels"), "LAD": ("Los Angeles", "Dodgers"), "MIA": ("Miami", "Marlins"),
        "MIL": ("Milwaukee", "Brewers"), "MIN": ("Minnesota", "Twins"), "NYM": ("New York", "Mets"), "NYY": ("New York", "Yankees"),
        "PHI": ("Philadelphia", "Phillies"), "PIT": ("Pittsburgh", "Pirates"), "SD": ("San Diego", "Padres"),
        "SEA": ("Seattle", "Mariners"), "SF": ("San Francisco", "Giants"), "STL": ("St. Louis", "Cardinals"),
        "TB": ("Tampa Bay", "Rays"), "TEX": ("Texas", "Rangers"), "TOR": ("Toronto", "Blue Jays"),
        "WSH": ("Washington", "Nationals")}  # fmt: skip
TIE = 0.3  # runs per 100 pitches: closer than this is a tie
RARE = 0.03  # less of his mix than this isn't rated there
CAP = 0.10  # no pitch moves more than 10 points at any count
FEW = 40  # pitches needed before a count stands on its own
EPS = 1e-9
GROUPS = ("first", "early", "two", "full")
HEAD = {"first": "First Pitch", "early": "Before Two Strikes", "two": "0-2, 1-2 or 2-2", "full": "Full Count"}
TOGETHER = {  # for groups of counts with the same answer
    ("first", "early"): "Any Count Before Two Strikes",
    ("first", "two"): "First Pitch and 0-2, 1-2 or 2-2",
    ("first", "full"): "First Pitch and Full Count",
    ("early", "two"): "Every Count but 0-0 and 3-2",
    ("early", "full"): "Before Two Strikes and Full Count",
    ("two", "full"): "Any Two-Strike Count",
    ("first", "early", "two"): "Every Count but 3-2",
    ("first", "early", "full"): "Every Count but 0-2, 1-2 and 2-2",
    ("first", "two", "full"): "First Pitch and Any Two-Strike Count",
    ("early", "two", "full"): "After the First Pitch",
    GROUPS: "Every Count",
}
BEHIND = {(2, 0), (3, 0), (3, 1)}
COUNTS = [(b, k) for b in range(4) for k in range(3)]
TOOK, SWUNG = {"ball": "a ball", "called": "a called strike"}, {"late": "late", "on": "on time", "early": "early"}
WAYS = ["Inside", "Outside", "High", "Low"]


def part(b, k):
    return "first" if (b, k) == (0, 0) else "full" if (b, k) == (3, 2) else "two" if k == 2 else "early"


def low(t):
    return NAME[t].lower()


def either(ts):
    ts = [NAME[t] for t in ts]
    return ts[0] if len(ts) == 1 else f"{', '.join(ts[:-1])} or {ts[-1]}"


def pct(x):
    return int(np.floor(100 * x + 0.5 + EPS))


def usage(q, T):
    """His mix at each count, from the narrowest group of counts with 40+ pitches: the count itself, then the group it belongs to."""
    M, N = np.zeros((4, 3, len(T))), np.zeros((4, 3))
    for (b, k, t), v in q.groupby(["balls", "strikes", "pitch_type"]).size().items():
        N[b, k] += v
        if t in T:
            M[b, k, T.index(t)] += v
    wider = {
        "first": [],
        "early": [("early", [c for c in COUNTS if part(*c) == "early"])],
        "two": [("two", [c for c in COUNTS if part(*c) == "two"]), ("k2", [c for c in COUNTS if c[1] == 2])],
        "full": [("k2", [c for c in COUNTS if c[1] == 2])],
    }
    mix = {}
    for c in COUNTS:
        for name, cs in [("behind", sorted(BEHIND)) if c in BEHIND else ("spot", [c]), *wider[part(*c)]]:
            n = sum(N[i] for i in cs)
            if n >= FEW:
                break
        mix[c] = (name, np.round(sum(M[i] for i in cs) / max(n, 1), 5), int(n))
    return mix, N, M


def tilt(p, v):
    """Lean each row of his mix toward what's worth more there. No pitch moves more than CAP, and nothing he doesn't throw there is added."""
    total = p.sum(1, keepdims=True)  # pitches too rare to rate keep their share
    m = p / total
    lo, hi = np.maximum(m - CAP, 0), np.where(m > 0, m + CAP, 0)
    q = m * np.exp(v - (m * v).sum(1, keepdims=True))
    a, b = np.full(len(p), -20.0), np.full(len(p), 20.0)
    for _ in range(50):  # the scale that makes each row add up
        z = (a + b) / 2
        x = np.clip(q * np.exp(z)[:, None], lo, hi)
        up = x.sum(1) < 1
        a, b = np.where(up, z, a), np.where(up, b, z)
    return p, x * total


def moves(now, plan, T, tied):
    """What the plan changes most, if by 3 points or more: a pitch in the tie for first that goes up, and one outside it that goes down."""
    d, s = np.round(100 * plan) - np.round(100 * now), []
    up = max(tied, key=lambda i: d[i])
    down = min((i for i in range(len(T)) if i not in tied), key=lambda i: d[i], default=None)
    if d[up] >= 3:
        s.append(f"more {low(T[up])}s")
    if down is not None and d[down] <= -3:
        s.append(f"fewer {low(T[down])}s")
    return "Throw " + " and ".join(s) + "." if s else ""


def leaders(V, ok, w):
    """Over a set of spots: how often each pitch is first or within TIE of it, its average value, and the pitches to lead with: those in the
    tie in at least half of the spots, best first, three at most; or the best on average if none is."""
    x = np.where(ok, V, -np.inf)
    gap, W = x - x.max(1, keepdims=True), (w / w.sum())[:, None]
    close, behind = ((gap > -TIE + EPS) * W).sum(0), (np.maximum(gap, -9) * W).sum(0)
    top = [i for i in np.argsort(-behind) if close[i] >= 0.5][:3]
    return close, (np.where(ok, V, np.nanmin(V) - 1) * W).sum(0), top or [int(behind.argmax())], bool(top)


def first_pitch(T, v, ok, mix):
    """The row, what to keep of it when it's merged with another, the pitches it names, and every pitch in the tie."""
    x = np.where(ok, v, -np.inf)
    r = [i for i in np.argsort(-x) if np.isfinite(x[i])]
    tied = [i for i in r if x[i] > x.max() - TIE + EPS]
    more = [low(T[i]) for i in tied[3:]]
    more = f"{', '.join(more[:-1]) + ' and ' if more[1:] else ''}{more[-1]}" if more else ""
    top, move, one = tied[:3], moves(*mix, T, tied), len(tied) == 4
    if len(r) == 1:
        why = "It's the only pitch thrown enough here to rate."
    elif len(tied) == 1:
        why = f"It rates {x[r[0]] - x[r[1]]:.2f} runs per 100 pitches better than the {low(T[r[1]])}, the next choice."
    elif len(tied) == len(r) and len(r) > 2:
        top, many = [], ["three", "four", "five", "six", "seven", "eight"][len(r) - 3]
        why = f"All {many} regular first pitches rate within 0.3 runs per 100 pitches of the best."
    else:
        why = "These rate within 0.3 runs per 100 pitches of " + (f"the best, and so do{'es' * one} the {more}." if more else "each other.")
    keep = [f"On the first pitch, the {more} rate{'s' * one} about as well."] if more else []
    if move:
        keep.append(f"{move[:-1]} there." if more else f"On the first pitch, t{move[1:]}")
    what = either([T[i] for i in top]) if top else "No Clear Favorite"
    return [HEAD["first"], "", what, f"{why} {move}".strip()], keep, top, [T[i] for i in tied]


def best_choice(close, top, where="these spots"):
    share = pct(min(close[i] for i in top))
    return (
        "Each is" if len(top) > 1 else "It's"
    ) + f" the best choice, or close to it, in {'at least ' if len(top) > 1 else ''}{share}% of {where}."


def after_last(T, V, ok, w, l, r, heads, anywhere):
    """For each last pitch thrown often enough: the pitch that's best or tied after the most of what really happened, how much better it is
    than the headline, and the reactions that call for yet another one."""
    out = []
    for a in dict.fromkeys(l):
        z = l == a
        if w[z].sum() < max(15, 0.08 * w.sum()):
            continue
        v, by = leaders(V[z], ok[z], w[z])[1], {}
        for y in RESULTS:
            u = z & (r == y)
            mean = np.average(V[u], axis=0, weights=w[u]) if u.any() else anywhere(a, y).mean(0)
            by[y] = (np.where(ok[0], mean, -np.inf), float(w[u].sum()))
        good = [sum(n for m, n in by.values() if m[i] > m.max() - TIE + EPS) for i in range(len(T))]
        b = max(range(len(T)), key=lambda i: (round(good[i], 6), v[i]))
        # a reaction gets named when another pitch is better on average over its spots, or at every count it could come up in
        other = [
            (y, int(m.argmax()), float(max(n, 1) * (m.max() - m[b])))
            for y, (m, n) in by.items()
            if m.max() - m[b] >= TIE - EPS or all(np.where(ok[0], p, -np.inf).max() - p[b] >= TIE - EPS for p in anywhere(a, y))
        ]
        out.append(dict(n=float(w[z].sum()), last=a, best=b, better=float(v[b] - max(v[i] for i in heads)), other=other))
    return out


def switches(other):
    """Each pitch to switch to, with the reactions that call for it: [(pitch, 'if it was a ball or the swing was late or early')]."""
    by = {}
    for y, c, _ in other:
        by.setdefault(c, []).append(y)
    out = []
    for c, ys in by.items():
        took, swung = (" or ".join(said[y] for y in ys if y in said) for said in (TOOK, SWUNG))
        out.append((c, "if " + " or ".join(["it was " + took] * bool(took) + ["the swing was " + swung] * bool(swung))))
    return out


def reactions(T, a, other):
    """For a row about one last pitch: 'If the swing was late or early, go with the cutter.'"""
    return " ".join(
        f"I{when[1:]}, " + (f"throw the {low(a)} again." if T[c] == a else f"go with the {low(T[c])}.") for c, when in switches(other)
    )


def exceptions(T, es, usual):
    """For a row about more than one: 'After a sinker, go with the curve, or the four-seamer if the swing was late.' The usual pitch is left
    out when the row already says it. Last pitches with the same exceptions share a sentence."""
    lasts = {}
    for e in es:
        said, go = "", False
        for c, when in [(e["best"], "")] * usual + switches(e["other"]):
            again = T[c] == e["last"]
            if again:
                pick = f"repeat the {low(T[c])}" if said else "throw it again"
            else:
                pick = f"the {low(T[c])}" if go else f"go with the {low(T[c])}"
            said += (", or " if said else "") + pick
            said, go = said + (f" {when}" if when else ""), go or not again
        lasts.setdefault((said, e["last"] if "it again" in said else ""), []).append(low(e["last"]))
    return " ".join(f"After a {' or '.join(a)}, {said}." for (said, _), a in lasts.items())


def own_rows(T, top, named):
    """Rows for last pitches that call for a pitch the main row doesn't name."""
    rows = []
    for b in dict.fromkeys(e["best"] for e in named if e["best"] not in top):
        es = [e for e in named if e["best"] == b]
        lasts, said = [e["last"] for e in es], [reactions(T, e["last"], e["other"]) for e in es]
        if not any(said):
            why = f"It rates {'at least ' if len(es) > 1 else ''}{min(e['better'] for e in es):.2f} runs per 100 better there than "
            why += f"the {low(T[top[0]])}." if len(top) == 1 else "those."
        elif len(set(said)) == 1:
            why = said[0]
        else:
            why = exceptions(T, [e for e in es if e["other"]], False)
        rows.append([HEAD["two"], f"After a {either(lasts)}", NAME[T[b]] + (" Again" if lasts == [T[b]] else ""), why])
    return rows


def card(side, T, q, first, anywhere, full_n):
    """The rows for one side, and a title that agrees with them. Groups of counts with the same answer share a row.

    q         his spots after a first pitch: part, V (value of each pitch), ok (thrown enough there), n, l and r (last pitch and result)
    first     values, eligibility, (mix now, mix in the plan) and the number of first pitches
    anywhere  (part, last pitch, last result) -> values at each count it could come up in
    full_n    how many of each pitch he threw in full counts
    """
    v, ok, mix, n = first
    row, keep, top, tied = first_pitch(T, v, ok, mix)
    info, who = {"first": tied}, "lefties" if side == "L" else "righties"
    # keep: what a merged row still has to say about these counts. extra: the rows that follow. join: may share a row
    groups = [dict(part="first", row=row, keep=keep, top=top, join=bool(top), extra=[], V=v[None], ok=ok[None], w=np.array([float(n)]))]
    for name in GROUPS[1:]:
        m = q["part"] == name
        if not m.any():
            continue
        V, ok, w, l, r = q["V"][m], q["ok"][m], q["n"][m].astype(float), q["l"][m], q["r"][m]
        close, _, top, clear = leaders(V, ok, w)
        info[name], extra, keep = [T[i] for i in top], [], []
        where = "full counts" if name == "full" else "these spots"
        why = best_choice(close, top, where) if clear else f"No pitch leads in half of {where}, so check the last pitch."
        if name == "full":
            few = int(sum(full_n[i] for i in top))
            if few < 10:
                why += f" Only {few} thrown to {who} there in {SEASON}, so this leans on league averages."
                keep = [
                    f"Only {few} {'was' if few == 1 else 'were'} thrown to {who} in full counts in {SEASON}, so that part leans on league averages."
                ]
        else:
            after = after_last(T, V, ok, w, l, r, top, lambda a, y: anywhere(name, a, y))
            if name == "early":
                e = max((e for e in after if e["better"] >= TIE), key=lambda e: e["n"] * e["better"], default=None)
                a, b = (e["last"], T[e["best"]]) if e else ("", "")
                said = f"After a {low(a)}, " + ("throw it again." if a == b else f"go with the {low(b)}.") if e else ""
            else:
                matter = [(e["n"] * max(e["better"], 0) * (e["better"] >= TIE) + sum(o[2] for o in e["other"]), e) for e in after]
                named = [e for _, e in sorted((m for m in matter if m[0] > 0), key=lambda m: -m[0])[:2]]
                # a last pitch gets its own row only when that row names another pitch; otherwise its exceptions go with the headline
                said, extra = exceptions(T, [e for e in named if e["best"] in top], len(top) > 1), own_rows(T, top, named)
            if said:
                why += " " + said
                keep = [f"{'Before two strikes' if name == 'early' else 'At ' + HEAD[name]}: a{said[1:].replace('. After', '; after')}"]
        row = [HEAD[name], "", either([T[i] for i in top]), why]
        groups.append(dict(part=name, row=row, keep=keep, top=top, join=clear, extra=extra, V=V, ok=ok, w=w))
    rows = []
    for g in groups:
        same = [h for h in groups if h is g or (g["join"] and h["join"] and set(h["top"]) == set(g["top"]))]
        if g is not same[0]:
            continue
        if len(same) == 1:
            rows.append(g["row"])
        else:
            close, value, _, _ = leaders(*(np.concatenate([h[k] for h in same]) for k in ("V", "ok", "w")))
            top = sorted(g["top"], key=lambda i: -value[i])
            info |= {h["part"]: [T[i] for i in top] for h in same if h["part"] != "first"}  # so the title agrees with the row
            why = " ".join([best_choice(close, top)] + [k for h in same for k in h["keep"]])
            rows.append([TOGETHER[tuple(h["part"] for h in same)], "", either([T[i] for i in top]), why])
        rows += [x for h in same for x in h["extra"]]
    return title(side, T, q["plan"], info), rows


def title(side, T, plan, info):
    hard, f = {"FF", "SI", "FC"}, info["first"]
    e, t = info.get("early", f), info.get("two", f)
    both = [x for x in e if x in f[:3]] or [x for x in e if x in f]
    every = [x for x in both if x in t]
    if every and min(plan[y][T.index(every[0])] for y in ("early", "two")) >= 0.3:
        say = f"Lean on the {NAME[every[0]]}"
    elif len(e) > 1 and set(e + f) <= hard and t[0] not in hard:
        say = f"Stay Hard, Then Finish With the {NAME[t[0]]}"
    elif len(e) > 1 and not set(e + f) & hard and t[0] in hard:
        say = f"Start Soft, Then Finish With the {NAME[t[0]]}"
    elif both and both[0] != t[0]:
        say = f"{NAME[both[0]]} Early, {NAME[t[0]]} With Two Strikes"
    elif every:
        say = f"The {NAME[every[0]]} Works in {'Any Count' if every[0] in info.get('full', every) else 'Every Count but 3-2'}"
    else:
        say = f"Finish With the {NAME[t[0]]}"
    return f"To {'Lefties' if side == 'L' else 'Righties'}: {say}"


def zone(d):
    """Where a pitch missed: 3 inches or more off the zone, named from the hitter's side."""
    off, toward = 12 * (d.plate_x.abs() - 0.83), (d.plate_x > 0) == (d.stand == "L")
    above, below = 12 * (d.plate_z - d.sz_top), 12 * (d.sz_bot - d.plate_z)
    return d.assign(
        Inside=toward & (off >= 3),
        Outside=~toward & (off >= 3),
        High=above >= 3,
        Low=below >= 3,
        any=np.hypot(off.clip(lower=0), np.maximum(np.maximum(above, below), 0)) >= 3,
        whiff=(d.outcome.astype(object) == "swinging_strike").where(d.swing == 1).astype(float),
    )


def where(q, lg, gain):
    """One pitch to one side: where it goes, how it compares with the league's, and the way to its target if moving it is likely to pay.
    The zone is drawn 1.8 feet tall from 1.6 feet up for every hitter, so its middle is at 2.5."""
    e, n = zone(q), len(q)
    gap = {w: (e[w].mean() - lg[w], np.sqrt(lg[w] * (1 - lg[w]) / n)) for w in WAYS}
    w = max(gap, key=lambda w: gap[w][0])
    lean = w if gap[w][0] >= 0.04 and gap[w][0] > 2 * gap[w][1] else "any"  # his own way to miss, or all misses
    height, early = 1.6 + 1.8 * e.z_n, (q.strikes < 2).to_numpy()
    early = early if early.sum() >= 15 else np.ones(n, bool)
    x, z = float(e.plate_x[early].median()), float(height[early].median())
    far, aim = 12 * np.hypot(x, 2.5 - z), None
    if gain is not None and gain >= ARROW and far >= 2:
        aim = [round(12 * u / far * min(3, far), 1) for u in (-x, 2.5 - z)]
    dots = [int(v) for p in zip(np.round(50 * e.plate_x), np.round(50 * height)) if abs(p[0]) < 95 and 0 < p[1] < 220 for v in p]
    return dict(
        n=n,
        plv=[round(float(100 * e.plv.mean()), 2), round(float(100 * lg.plv), 2)],
        whiff=[pct(e.whiff.mean()) if e.whiff.notna().any() else None, pct(lg.whiff)],
        lean=[lean, pct(e[lean].mean()), pct(lg[lean])],
        mid=[round(x, 2), round(z, 2)],
        aim=aim,
        pts=dots,
    )


def eligible(N, M):
    """Which pitches are thrown enough to rate, by group of counts. In a full count he must also have thrown it there."""
    share = {y: sum(M[c] for c in COUNTS if part(*c) == y) / max(sum(N[c] for c in COUNTS if part(*c) == y), 1) for y in GROUPS}
    two = sum(M[c] for c in COUNTS if c[1] == 2) / max(sum(N[c] for c in COUNTS if c[1] == 2), 1)
    ok = {y: np.round(share[y], 3) >= RARE - EPS for y in GROUPS}
    ok["full"] = (np.round(two, 3) >= RARE - EPS) & (M[3, 2] > 0)
    return share, {y: v if v.any() else share[y] == share[y].max() for y, v in ok.items()}


def one_side(side, T, lasts, q, rates, seqs, lg, gains):
    """Everything the page shows for one side, and the runs the calls and the targets could be worth over his season."""
    # rounded as the page shows them, so the advice is built from the same numbers
    R = np.round(np.array([[rates[side, b, k].reindex(T).to_numpy() for k in range(3)] for b in range(4)]), 2)
    Q = np.round(np.array([[seqs[side, k, l].unstack().reindex(index=RESULTS, columns=T).to_numpy() for l in lasts] for k in range(3)]), 2)

    def worth(b, k, l, r):
        return R[b, k] + Q[k, lasts.index(l), RESULTS.index(r)]

    def anywhere(name, l, r):
        return np.array([worth(b, k, l, r) for b, k in COUNTS if part(b, k) == name and (b > 0 or r != "ball")])

    mix, N, M = usage(q, T)
    start = (q.balls == 0) & (q.strikes == 0)
    z = q[q.l_res.isin(RESULTS) & q.l_type.isin(lasts) & ~start]
    z = z.groupby(["balls", "strikes", "l_type", "l_res"]).size().reset_index(name="n")
    V = np.array([worth(*c) for c in zip(z.balls, z.strikes, z.l_type, z.l_res)])
    parts = np.array(["first"] + [part(*c) for c in zip(z.balls, z.strikes)])
    values, n = np.vstack([R[0, 0][None], V]), np.r_[start.sum(), z.n].astype(float)
    now, plan = tilt(np.vstack([mix[c][1] for c in [(0, 0), *zip(z.balls, z.strikes)]]), values)
    calls = float((((plan - now) * values).sum(1) * n / 100).sum())
    share, ok = eligible(N, M)
    table = {}
    for y in GROUPS:
        i = parts == y
        moved = np.average(plan[i] - now[i], 0, n[i]) if i.any() and n[i].sum() else 0
        table[y] = [share[y], np.maximum(share[y] + moved, 0)]
    spots = dict(part=parts[1:], V=V, ok=np.array([ok[y] for y in parts[1:]]), n=z.n.to_numpy(), l=z.l_type.to_numpy(), r=z.l_res.to_numpy(),
                 plan={y: table[y][1] for y in GROUPS})  # fmt: skip
    head, rows = card(side, T, spots, (R[0, 0], ok["first"], table["first"], start.sum()), anywhere, M[3, 2])
    loc, aims = [], []
    for i, t in enumerate(T):
        gain = gains.get((side, t))
        loc.append(where(q[q.pitch_type == t], lg.loc[(side, t)], gain))
        if gain is not None:
            thrown = sum(n[parts == y].sum() * table[y][1][i] for y in ("first", "early"))
            aims.append((float(real_gain(gain) * thrown / 100), side, t, loc[-1]["aim"] is not None))
    return dict(
        rate=np.round(100 * R).astype(int).tolist(),
        seq=np.round(100 * Q).astype(int).tolist(),
        use=[[[round(100 * float(u), 3) for u in mix[b, k][1]] for k in range(3)] for b in range(4)],
        at=[[mix[b, k][0] for k in range(3)] for b in range(4)],
        mix={y: [[pct(u) for u in w] for w in table[y]] for y in GROUPS[:3]},
        fair={y: [int(v) for v in ok[y]] for y in GROUPS},
        title=head,
        card=rows,
        loc=loc,
    ), calls, aims  # fmt: skip


def names(n):
    """'Last Jr., First' -> full name, last name without the suffix, and a link name."""
    last_, first_ = (x.strip() for x in n.split(",", 1))
    full, suffix = f"{first_} {last_}", re.search(r"\s(Jr\.|Sr\.|II|III|IV)$", last_)
    plain = unicodedata.normalize("NFKD", full).encode("ascii", "ignore").decode().lower()
    return full, last_[: suffix.start()] if suffix else last_, re.sub(r"[^a-z0-9]+", "-", plain).strip("-")


def league_where():
    d = pd.read_parquet(
        DATA / f"{SEASON}.parquet",
        columns=["stand", "p_throws", "pitch_type", "plate_x", "plate_z", "sz_top", "sz_bot", "scored", "swing", "outcome", "plv"],
    ).query("scored")
    d["pitch_type"] = d.pitch_type.astype(object).replace(MERGE)
    return (
        zone(d.astype({"stand": str, "p_throws": str})).groupby(["p_throws", "stand", "pitch_type"])[[*WAYS, "any", "whiff", "plv"]].mean()
    )


def plans():
    d = last(his())
    types, lg = kept(d), league()
    s = swapped(d).merge(types[["pitcher", "stand", "pitch_type"]].rename(columns={"pitch_type": "type"}))
    g = seq(s, cells(d, types))
    g.to_parquet(WORK / "seq.parquet", index=False)
    q = d[d.scored].join(lg, on=[*COUNT, "pitch_type"])
    layers = fit_own(q.assign(dv=100 * q.plv - q.lg))
    r = pd.concat([types.assign(balls=b, strikes=k) for b, k in COUNTS])
    r = r.merge(d[["pitcher", "p_throws"]].drop_duplicates()).join(lg, on=[*COUNT, "pitch_type"]).reset_index(drop=True)
    r["lg"] = r.lg.fillna(r.groupby(COUNT).lg.transform("mean"))
    r["rate"] = rate(r, own(r, layers), ["pitcher", "stand", "balls", "strikes"])
    rates = {k: v.set_index(["stand", "balls", "strikes", "pitch_type"]).rate.sort_index() for k, v in r.groupby("pitcher")}
    seqs = {k: v.set_index(["stand", "strikes", "l_type", "l_res", "type"]).seq.sort_index() for k, v in g.groupby("pitcher")}
    gains = pd.read_parquet(WORK / "targets_page.parquet").set_index(["pitcher", "stand", "pitch_type"]).gain
    gains, spots = {k: v.droplevel(0).to_dict() for k, v in gains.groupby(level=0)}, league_where()
    out = []
    for p, h in d.groupby("pitcher"):
        a, hand, k = h[h.scored], h.p_throws.iloc[0], types[types.pitcher == p]
        T = {x: k[k.stand == x].sort_values("n", ascending=False).pitch_type.tolist() for x in "LR"}
        thrown = {x: a[a.stand == x].pitch_type.value_counts() for x in "LR"}
        lasts = sorted(set(T["L"] + T["R"]), key=lambda t: (-(a.pitch_type == t).sum(), TYPES.index(t)))
        full, ln, link = names(h.pitcher_name.iloc[0])
        clubs = list(dict.fromkeys(h.sort_values("game_date").fld_team))
        rec = dict(id=int(p), name=full, last=ln, slug=link, hand=hand, team=clubs[-1], teams=[CLUB[t][1] for t in clubs], n=len(h),
                   types=T, lasts=lasts)  # fmt: skip
        sides = {x: one_side(x, T[x], lasts, a[a.stand == x], rates[p], seqs[p], spots.loc[hand], gains.get(p, {})) for x in "LR"}
        for c in sides["L"][0]:
            rec[c] = {x: sides[x][0][c] for x in "LR"}
        aims = sorted(sides["L"][2] + sides["R"][2], reverse=True)
        rec["worth"] = dict(
            calls=round(sides["L"][1] + sides["R"][1], 2),
            aims=round(sum(v[0] for v in aims), 2),
            top=[[v[1], v[2]] for v in aims if v[3]][:2],
        )
        rec["skip"] = {x: [[t, int(thrown[x][t])] for t in lasts if t not in T[x] and thrown[x].get(t, 0) > 0] for x in "LR"}
        out.append(rec)
    return out


def write(recs, out):
    """JSON arrays with one record a line, so a change shows up as one."""

    def lines(a):
        return "[\n" + ",\n".join(json.dumps(x, separators=(",", ":"), ensure_ascii=False) for x in a) + "\n]\n"

    recs = sorted(recs, key=lambda r: (r["last"].lower(), r["name"]))
    assert len({r["slug"] for r in recs}) == len(recs), "two pitchers share a link"
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "pitchers.json").write_text(
        lines([[r["slug"], r["name"], r["team"], r["last"], " ".join(CLUB[r["team"]]), r["n"]] for r in recs])
    )
    for t in {r["team"] for r in recs}:
        (out / "data" / f"{t}.json").write_text(lines([r for r in recs if r["team"] == t]))


if __name__ == "__main__":
    made = plans()
    (WORK / "plans.json").write_text(json.dumps(made, separators=(",", ":")))
    write(made, Path(sys.argv[1]))
    print(len(made), "plans")
