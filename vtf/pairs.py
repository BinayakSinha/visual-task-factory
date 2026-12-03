"""Minimal pairs: change exactly one data value so the correct answer flips.

A model that truly reads the chart gets both members right; one that leans
on priors or guesses tends to get one wrong. Pair consistency is reported
separately from plain accuracy.
"""
import copy

from .questions import run_program
from .spec import HI, LO

DELTA = 12


def _set(V, s, i, value):
    if not LO <= value <= HI:
        return False
    V[s][i] = int(value)
    return True


def mutate(spec, q):
    """Return a copy of spec with one value edited so q's answer changes, or None."""
    new = copy.deepcopy(spec)
    V = [s["values"] for s in new["series"]]
    t, p = q["qtype"], q["params"]
    ans, _ = run_program(q, V)
    ok = False

    if t in ("argmax_cat", "argmin_cat"):
        s, row = p["s"], V[p["s"]]
        sign = 1 if t == "argmax_cat" else -1
        order = sorted(range(len(row)), key=lambda i: row[i], reverse=(sign == 1))
        j = order[-1]  # push the most extreme opposite bar past the current answer
        ok = _set(V, s, j, row[ans] + sign * DELTA) or _set(V, s, ans, row[order[1]] - sign * DELTA)
    elif t == "rank2_cat":
        s, row = p["s"], V[p["s"]]
        order = sorted(range(len(row)), key=lambda i: row[i], reverse=True)
        if len(order) > 2:
            ok = _set(V, s, order[1], row[order[2]] - DELTA)
    elif t == "compare_pair":
        s, row, a, b = p["s"], V[p["s"]], p["a"], p["b"]
        if row[a] > row[b]:
            ok = _set(V, s, a, row[b] - DELTA) or _set(V, s, b, row[a] + DELTA)
        else:
            ok = _set(V, s, a, row[b] + DELTA) or _set(V, s, b, row[a] - DELTA)
    elif t == "count_greater":
        s, row, c = p["s"], V[p["s"]], p["c"]
        above = [i for i in range(len(row)) if i != c and row[i] > row[c]]
        if above:
            ok = _set(V, s, c, min(row[i] for i in above) + DELTA // 2)
        else:
            others = sorted((row[i] for i in range(len(row)) if i != c), reverse=True)
            ok = _set(V, s, c, others[0] - DELTA)
    elif t == "top_series_at":
        c = p["c"]
        col = [V[s][c] for s in range(len(V))]
        order = sorted(range(len(col)), key=lambda i: col[i], reverse=True)
        ok = _set(V, order[1], c, col[order[0]] + DELTA) or _set(V, order[0], c, col[order[1]] - DELTA)
    elif t == "trend":
        s, row = p["s"], V[p["s"]]
        if row[-1] > row[0]:
            ok = _set(V, s, len(row) - 1, row[0] - DELTA) or _set(V, s, 0, row[-1] + DELTA)
        else:
            ok = _set(V, s, len(row) - 1, row[0] + DELTA) or _set(V, s, 0, row[-1] - DELTA)
    elif t == "always_above":
        a, b = p["a"], p["b"]
        d = [x - y for x, y in zip(V[a], V[b])]
        if all(x > 0 for x in d):
            i = min(range(len(d)), key=lambda k: d[k])
            ok = _set(V, b, i, V[a][i] + DELTA)
        else:
            viol = [i for i, x in enumerate(d) if x <= 0]
            if len(viol) == 1:
                i = viol[0]
                ok = _set(V, a, i, V[b][i] + DELTA)

    if not ok:
        return None
    new_ans, margin = run_program(q, V)
    if new_ans == ans or margin <= 0:
        return None
    return new
