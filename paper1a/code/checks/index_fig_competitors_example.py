"""index_fig_competitors_example.py: exact values behind every element drawn in the geometric figure of the index text
(a working note). The script also reads the draft and checks
every coordinate printed in it, and the caption's statements about the core, against the exact values.

Example (stage B, family "three", rank 1 of index_fig_competitors.py): members 1, 2, 3 (Ana, Bogdan, Carmen in earlier
drafts); V = 9; v(3) = 1, v(12) = 7,
v(AC) = 3, every other group 0; claims split p = (2, 3, 4). Exact rational arithmetic, no random draws.
Run from paper1a/:  python3 code/checks/index_fig_competitors_example.py
"""
import os, sys
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from index_menu_lib import all_indices, alpha_bar, core_vertices_fast, nucleolus, F_lp  # noqa
from index_fig_competitors import make, argmin_dist1, argmax_lam, tup

NPASS = 0


def ok(cond, msg):
    global NPASS
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        sys.exit(1)
    NPASS += 1


def l1(x, y):
    return sum(abs(a - b) for a, b in zip(x, y))


if __name__ == "__main__":
    ven = make(9, (0, 0, 1), (7, 3, 0)); p = (Fr(2), Fr(3), Fr(4))
    val = all_indices(ven, p)
    print("all indices of the menu: " + ", ".join(f"{k} = {v}" for k, v in val.items()))
    verts = core_vertices_fast(ven)
    ok(sorted(verts) == [(1, 6, 2), (2, 6, 1), (7, 0, 2), (8, 0, 1)], "core vertices (1,6,2), (2,6,1), (7,0,2), (8,0,1)")
    ok(not ven.in_core(p), "the claims split p = (2, 3, 4) is not stable")
    nu = nucleolus(ven); cen = tuple(sum(x[i] for x in verts) / 4 for i in range(3))
    ok(nu == (Fr(9, 2), 3, Fr(3, 2)) and cen == nu, f"nucleolus = centroid of the core = {tup(nu)}")
    a = alpha_bar(ven, nu, p); stop = tuple(nu[i] + a * (p[i] - nu[i]) for i in range(3))
    ok(a == Fr(1, 5) == val["Anuc"] == val["Acen"] and stop == (4, 3, 2), f"threshold of the nucleolus 1/5, path stops at {tup(stop)}")
    F, r = F_lp(ven, p)
    ok(F == Fr(1, 3) == val["F"], "F = 1/3 (duality formula and exact simplex agree)")
    rs = (Fr(2), Fr(6), Fr(1)); mix = tuple((1 - F) * rs[i] + F * p[i] for i in range(3))
    ok(ven.in_core(rs) and alpha_bar(ven, rs, p) == F and mix == (2, 5, 2) and ven.in_core(mix),
       "best anchor r* = (2, 6, 1) with threshold 1/3; mix (2, 5, 2), stable, with x_C = 2 = V - v(AB)")
    ok(a < F, "fixed anchor below the budget: 1/5 < 1/3")
    ok(val["Utilde"] == F and val["Afar"] == F, "U-tilde = F and A_far = F in this example")
    xl, lam = argmax_lam(ven, p)
    ok(lam == Fr(1, 2) == val["Lam"], "uniform coverage 1/2")
    for x in [(Fr(1), Fr(6), Fr(2)), (Fr(11, 2), Fr(3, 2), Fr(2)), (Fr(3), Fr(4), Fr(2))]:
        ok(ven.in_core(x) and all(x[i] >= p[i] / 2 for i in range(3)), f"{tup(x)} is stable and pays everyone at least p/2 = (1, 3/2, 2)")
    ok(all(x[2] <= 2 for x in verts), "every stable split has x_C <= 2 = p_C / 2, so no stable split pays everyone more than half")
    near, dmin = argmin_dist1(ven, p); dmax = max(l1(x, p) for x in verts)
    ok(dmin == 4 and dmax == 12 and l1((8, 0, 1), p) == 12 and [l1(x, p) for x in verts].count(12) == 1,
       "nearest stable split at l1 distance 4; farthest (8, 0, 1) at distance 12, unique among the vertices")
    for x in [(2, 5, 2), (3, 4, 2), (4, 3, 2)]:
        ok(ven.in_core(tuple(map(Fr, x))) and l1(x, p) == 4, f"{x} is stable and at l1 distance 4 from p")
    ok(val["D1"] == Fr(2, 3) == 1 - Fr(dmin) / dmax, "distance ratio 1 - 4/12 = 2/3")
    ok(a < F < lam < val["D1"], "order shown in the figure: 1/5 < 1/3 < 1/2 < 2/3")
    import re
    tex = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "theory", "notes",
                            "index-fig-competitors-draft.tex"), encoding="utf-8").read()
    doc = tex[tex.index("\\newcommand{\\basepanel}"):tex.index("\\figurenotepurpose{fig:competitors}")]
    doc = "\n".join(l for l in doc.splitlines() if not l.lstrip().startswith("%"))
    flat = " ".join(doc.split())
    trip = r"\((\d+(?:\.\d+)?), (\d+(?:\.\d+)?), (\d+(?:\.\d+)?)\)"
    T = lambda *x: tuple(Fr(str(t)) for t in x)
    named = [(r"Member 1 \$", T(9, 0, 0), "member 1's corner: member 1 gets all 9 euros"),
             (r"Member 2 \$", T(0, 9, 0), "member 2's corner"), (r"Member 3 \$", T(0, 0, 9), "member 3's corner"),
             (r"\\nu = ", tuple(nu), "the nucleolus"), (r"to \$p = ", tuple(p), "the claims split (panel text)"),
             (r"split is \$p = ", tuple(p), "the claims split (caption)"),
             (r"r\^\* = ", tuple(rs), "the best anchor"), (r"x = ", T(3, 4, 2), "the coverage split"),
             (r"y = ", T(3, 4, 2), "a nearest stable split"), (r"z = ", T(8, 0, 1), "the farthest stable split")]
    used = 0
    for pre, want, what in named:
        m = re.search(pre + trip, flat)
        ok(m is not None and tuple(Fr(g) for g in m.groups()) == want, f"printed: {tup(want)} is {what}")
        used += 1
    stops = [tuple(Fr(g) for g in m.groups()) for m in re.finditer(r"It stops at \$" + trip, flat)]
    ok(stops == [tuple(stop), tuple(mix)], f"printed: the two paths stop at {tup(stop)} (fixed anchor) and {tup(mix)} (budget)")
    ok(len(re.findall(trip, flat)) == used + 2, f"the draft prints {used + 2} coordinate triples and each is checked")
    ok(ven.in_core(T(3, 4, 2)) and l1(T(3, 4, 2), p) == dmin, "the printed nearest split y = (3, 4, 2) is stable and at the least l1 distance")
    ok(all(T(3, 4, 2)[i] >= p[i] / 2 for i in range(3)), "the printed coverage split x = (3, 4, 2) pays everyone at least half of the claim")
    pts = [tuple(Fr(g) for g in m.groups()) for m in re.finditer(r"\\pt\{([\d.]+)\}\{([\d.]+)\}\{([\d.]+)\}", tex)]
    ok(len(pts) >= 20 and all(sum(x) == 9 and min(x) >= 0 for x in pts), f"all {len(pts)} numeric points \\pt{{a}}{{b}}{{c}} of the draft are splits of 9 euros")
    drawn = {"nu": T("4.5", 3, "1.5"), "stop": T(4, 3, 2), "r*": T(2, 6, 1), "mix": T(2, 5, 2), "x and y": T(3, 4, 2),
             "z": T(8, 0, 1), "p": T(2, 3, 4)}
    ok(all(v_ in pts for v_ in drawn.values()) and drawn["nu"] == tuple(nu) and drawn["stop"] == tuple(stop)
       and drawn["mix"] == tuple(mix), "the drawn points are the printed ones: " + ", ".join(f"{k} {tup(v_)}" for k, v_ in drawn.items()))
    lo = [min(x[i] for x in verts) for i in range(3)]; hi = [max(x[i] for x in verts) for i in range(3)]
    ok("member 3 gets between 1 and 2~euros and member 2 at most 6" in flat and (lo[2], hi[2], hi[1]) == (1, 2, 6),
       "caption: in the core member 3 gets between 1 and 2 euros and member 2 at most 6")
    ok(lo[2] == ven.v[frozenset({2})] and hi[2] == ven.V - ven.v[frozenset({0, 1})] and hi[1] == ven.V - ven.v[frozenset({0, 2})],
       "these bounds are v(C) = 1, V - v(AB) = 9 - 7 = 2 and V - v(AC) = 9 - 3 = 6")
    ok(stop[2] == 2 and mix[2] == 2 and T(3, 4, 2)[2] == 2 and "where member 3 gets 2, is the limit that stops all four measures" in flat,
       "caption: the edge where member 3 gets 2 stops all four measures (both stop points, x and y lie on it)")
    ok("Member 3 alone secures 1, members 1 and 2 together 7, members 1 and 3 together 3" in flat
       and (ven.v[frozenset({2})], ven.v[frozenset({0, 1})], ven.v[frozenset({0, 2})]) == (1, 7, 3), "caption: the venture's values 1, 7 and 3")
    ok("\\foreach \\k in {3,6}" in tex and "The ticks mark 3 and 6~euros: member 2's amount on the left side, member 3's on the bottom, member 1's on the right." in flat
       and ven.V == 9, "ticks at 3 and 6 euros on each side in every panel, as the caption says")
    ok("\\pgfmathsetmacro{\\m}{9-\\k}" in tex, "the tick loop sets m = 9 - k")
    for side, code, person, corner in (("bottom", "\\pt{0}{\\m}{\\k}", 2, "member 3"), ("right", "\\pt{\\k}{0}{\\m}", 0, "member 1"),
                                       ("left", "\\pt{\\m}{\\k}{0}", 1, "member 2")):
        slots = re.match(r"\\pt\{(.+?)\}\{(.+?)\}\{(.+?)\}", code).groups()
        good = f"\\node[slbl, text=tgray" in tex and code in tex and slots[person] == "\\k" and "0" in slots
        for k in (3, 6):
            x = tuple(Fr(k) if t == "\\k" else Fr(9 - k) if t == "\\m" else Fr(0) for t in slots)
            good = good and sum(x) == 9 and x[person] == k
        zero_at = {"left": 2, "bottom": 0, "right": 1}[side]
        good = good and slots[zero_at] == "0"
        said = {"left": "member 2's amount on the left side", "bottom": "member 3's on the bottom", "right": "member 1's on the right"}[side]
        ok(good and said in flat and said.startswith(corner),
           f"ticks on the {side} side: drawn where {corner} gets 3 and 6 and {['member 1', 'member 2', 'member 3'][zero_at]} gets 0; the caption says \"{said}\"")
    ok("{member 3 gets 2}" in tex and hi[2] == 2, "panel (b) labels the dark edge 'member 3 gets 2' (the most member 3 gets in the core)")
    ok("Why the budget and not another measure of room" in flat
       and "The figure shows where the budget sits among the alternatives. The proposition, not the figure, singles it out." in flat,
       "caption: opens with the purpose and closes with the sentence that the proposition, not the figure, singles out the budget")
    ok(not re.search(r"Ana|Bogdan|Carmen|street", flat), "the figure and its caption use members 1, 2, 3 and no street wording")
    ok("\\emph{Purpose.}" in tex and "It does not show that the budget is best." in tex, "the notes open with a Purpose paragraph")
    for a_, b_, word in ((Fr(1, 5), "1/5", "A fixed anchor"), (F, "1/3", "The budget"), (lam, "1/2", "Uniform coverage"), (val["D1"], "2/3", "The distance ratio")):
        ok(f"\\textbf{{{word}: ${'F = ' if word == 'The budget' else ''}{b_}$.}}" in flat and a_ == Fr(b_), f"panel heading: {word}, {b_}")
    ok("4~euros from $p$" in flat and "12~euros away" in flat and dmin == 4 and dmax == 12, "panel text: nearest 4 euros, farthest 12 euros")

    import json
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "index-menu", "menu_values.jsonl")
    cnt = {}
    for line in open(path):
        d = json.loads(line); v = {k: Fr(x) for k, x in d["values"].items()}
        if not 0 < v["F"] < 1:
            continue
        c = cnt.setdefault(d["n"], dict(all=0, named=0, far_lt=0, both=0, both_named=0))
        named = not d["label"].startswith("rand ")
        c["all"] += 1; c["named"] += named
        c["far_lt"] += v["Afar"] < v["F"]
        both = v["Afar"] < v["F"] < v["D1"]; c["both"] += both; c["both_named"] += both and named
    print("\nrecorded menu values with 0 < F < 1 (results/index-menu/menu_values.jsonl):")
    for n in sorted(cnt):
        c = cnt[n]
        print(f"  {n} members: {c['all']} ventures ({c['named']} named examples); A_far < F in {c['far_lt']}; "
              f"A_far < F < D1 in {c['both']} ({c['both_named']} of them named)")
    ok(cnt[3]["both"] == 0, f"three members: A_far < F < D1 in none of {cnt[3]['all']}; A_far < F in {cnt[3]['far_lt']}, each with D1 = F")
    ok(cnt[4]["both"] > 0 and cnt[5]["both"] > 0,
       f"four and five members: A_far < F < D1 in {cnt[4]['both']} of {cnt[4]['all']} and {cnt[5]['both']} of {cnt[5]['all']}")
    print(f"\n{NPASS} PASS, 0 FAIL; all checks passed")
