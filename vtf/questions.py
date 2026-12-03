"""Questions are small programs over a series x category value matrix.

`run_program` is deliberately value-source agnostic: the pipeline runs it on
the spec's data values (ground truth) and, separately, on pixel measurements
taken from the rendered image (independent check). Margins are in the units
of whatever matrix it was given (data units or pixels).
"""

BAR_SINGLE = ["argmax_cat", "argmin_cat", "compare_pair", "rank2_cat", "count_greater"]
BAR_MULTI = BAR_SINGLE + ["top_series_at", "top_series_at"]
LINE_SINGLE = ["argmax_cat", "trend", "compare_pair"]
LINE_MULTI = LINE_SINGLE + ["top_series_at", "always_above", "trend"]

BINARY = {"compare_pair", "trend", "always_above"}
NEEDS_SERIES = {"argmax_cat", "argmin_cat", "compare_pair", "rank2_cat", "count_greater", "trend"}


def choose_question(rng, spec):
    n, k = len(spec["categories"]), len(spec["series"])
    if spec["chart"] == "bar":
        pool = BAR_MULTI if k > 1 else BAR_SINGLE
    else:
        pool = LINE_MULTI if k > 1 else LINE_SINGLE
    qtype = rng.choice(pool)
    p = {}
    if qtype in NEEDS_SERIES:
        p["s"] = rng.randrange(k)
    if qtype == "compare_pair":
        p["a"], p["b"] = rng.sample(range(n), 2)
    elif qtype == "count_greater":
        p["c"] = rng.randrange(n)
    elif qtype == "top_series_at":
        p["c"] = rng.randrange(n)
    elif qtype == "always_above":
        p["a"], p["b"] = rng.sample(range(k), 2)
    return {"qtype": qtype, "params": p}


def options(q, spec):
    t = q["qtype"]
    cats = spec["categories"]
    names = [s["name"] for s in spec["series"]]
    if t in ("argmax_cat", "argmin_cat", "rank2_cat"):
        return list(cats)
    if t == "count_greater":
        return [str(i) for i in range(len(cats))]
    if t == "top_series_at":
        return names
    if t == "trend":
        return ["Increased", "Decreased"]
    return ["Yes", "No"]


def question_text(q, spec):
    t, p = q["qtype"], q["params"]
    cats = spec["categories"]
    axis = spec["axis"]
    names = [s["name"] for s in spec["series"]]
    s = names[p["s"]] if "s" in p else None
    if t == "argmax_cat":
        return f"Which {axis} has the highest {s}?"
    if t == "argmin_cat":
        return f"Which {axis} has the lowest {s}?"
    if t == "rank2_cat":
        return f"Which {axis} has the second-highest {s}?"
    if t == "compare_pair":
        return f"Is {s} higher in {cats[p['a']]} than in {cats[p['b']]}?"
    if t == "count_greater":
        return f"In how many other {axis}s is {s} higher than in {cats[p['c']]}?"
    if t == "top_series_at":
        return f"In {cats[p['c']]}, which series has the highest value?"
    if t == "trend":
        return f"Between {cats[0]} and {cats[-1]}, did {s} increase or decrease overall?"
    if t == "always_above":
        return f"Is {names[p['a']]} above {names[p['b']]} in every {axis}?"
    raise ValueError(t)


def run_program(q, V):
    """Return (answer_index, margin) for question q on value matrix V."""
    t, p = q["qtype"], q["params"]
    if t in ("argmax_cat", "argmin_cat", "rank2_cat"):
        row = V[p["s"]]
        order = sorted(range(len(row)), key=lambda i: row[i], reverse=(t != "argmin_cat"))
        if t == "rank2_cat":
            gaps = [row[order[0]] - row[order[1]]]
            if len(order) > 2:
                gaps.append(row[order[1]] - row[order[2]])
            return order[1], min(gaps)
        return order[0], abs(row[order[0]] - row[order[1]])
    if t == "compare_pair":
        row = V[p["s"]]
        d = row[p["a"]] - row[p["b"]]
        return (0 if d > 0 else 1), abs(d)
    if t == "count_greater":
        row, c = V[p["s"]], p["c"]
        others = [i for i in range(len(row)) if i != c]
        return sum(row[i] > row[c] for i in others), min(abs(row[i] - row[c]) for i in others)
    if t == "top_series_at":
        col = [V[s][p["c"]] for s in range(len(V))]
        order = sorted(range(len(col)), key=lambda i: col[i], reverse=True)
        return order[0], col[order[0]] - col[order[1]]
    if t == "trend":
        row = V[p["s"]]
        d = row[-1] - row[0]
        return (0 if d > 0 else 1), abs(d)
    if t == "always_above":
        d = [x - y for x, y in zip(V[p["a"]], V[p["b"]])]
        if all(x > 0 for x in d):
            return 0, min(d)
        return 1, max(-x for x in d)  # strength of the clearest violation
    raise ValueError(t)


COLOR_WORDS = {"red": "Red", "green": "Green", "blue": "Blue", "orange": "Orange", "purple": "Purple", "cyan": "Cyan"}


def apply_conflict(spec, q, kind):
    """Inject a cue that contradicts the visual evidence."""
    if kind == "misleading_title":
        ans, _ = run_program(q, [s["values"] for s in spec["series"]])
        s = spec["series"][q["params"]["s"]]["name"]
        claim = "fell" if ans == 0 else "rose"  # opposite of the truth
        spec["title"] = f"{s} {claim} steadily from {spec['categories'][0]} to {spec['categories'][-1]}"
    elif kind == "color_name_mismatch":
        k = len(spec["series"])
        colors = [s["color"] for s in spec["series"]]
        for i, s in enumerate(spec["series"]):
            s["name"] = COLOR_WORDS[colors[(i + 1) % k]]  # derangement: no series named after its own colour
        spec["title"] = "Series comparison by " + spec["axis"]
    spec["conflict"] = kind
