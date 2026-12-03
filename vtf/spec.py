"""Scene specs: the single source of truth for every chart.

A spec is a plain JSON-serialisable dict. Everything downstream (renderer,
question programs, minimal-pair mutator) reads or edits the spec; nothing
else holds data.
"""
import math

# Saturated colours that never occur elsewhere in a rendered chart (text is
# black, grid is light grey, background is white). The verifier relies on it.
PALETTE = {
    "red": "#e6194b",
    "green": "#3cb44b",
    "blue": "#4363d8",
    "orange": "#f58231",
    "purple": "#911eb4",
    "cyan": "#42d4f4",
}

CATEGORY_POOLS = {
    "month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"],
    "year": [str(y) for y in range(2015, 2025)],
    "region": ["North", "South", "East", "West", "Central", "Coastal", "Metro", "Rural", "Inland", "Harbor"],
    "product": ["Alpha", "Bravo", "Cobalt", "Delta", "Ember", "Falcon", "Granite", "Helix", "Ion", "Jade"],
}
ORDERED_POOLS = ("month", "year")  # time axes: required for line charts

SERIES_NAMES = ["Revenue", "Costs", "Users", "Orders", "Returns", "Signups"]

# Difficulty knobs. Higher levels: more categories, more series, smaller
# gaps between values, no gridlines or value labels, rotated tick labels.
LEVELS = {
    1: {"n_cats": (3, 5), "n_series": (1, 1), "min_gap": 0.12, "grid": True, "value_labels": True, "rotate": False},
    2: {"n_cats": (5, 7), "n_series": (1, 2), "min_gap": 0.06, "grid": True, "value_labels": False, "rotate": False},
    3: {"n_cats": (7, 10), "n_series": (2, 3), "min_gap": 0.03, "grid": False, "value_labels": False, "rotate": True},
}

LO, HI, Y_MAX = 5, 100, 110


def values_of(spec):
    """Series x category matrix of the spec's data values."""
    return [list(s["values"]) for s in spec["series"]]


def layout_of(spec):
    """What the independent verifier may know: geometry, never data values."""
    return {
        "chart": spec["chart"],
        "n_cats": len(spec["categories"]),
        "series": [{"color": s["color"]} for s in spec["series"]],
    }


def _distinct_values(rng, n, min_gap):
    step = max(1, math.ceil(min_gap * (HI - LO)))
    return rng.sample(list(range(LO, HI + 1, step)), n)


def _random_walk(rng, n, _min_gap):
    v = rng.uniform(25, 75)
    drift = rng.choice([-1, 1]) * rng.uniform(2, 8)
    out = []
    for _ in range(n):
        out.append(int(round(min(HI, max(LO, v)))))
        v += drift + rng.gauss(0, 12)
    return out


def sample_spec(rng, chart, level):
    L = LEVELS[level]
    n = rng.randint(*L["n_cats"])
    k = rng.randint(*L["n_series"])
    pools = ORDERED_POOLS if chart == "line" else tuple(sorted(CATEGORY_POOLS))
    pool_name = rng.choice(pools)
    pool = CATEGORY_POOLS[pool_name]
    if pool_name in ORDERED_POOLS:
        start = rng.randint(0, len(pool) - n)
        cats = pool[start:start + n]
    else:
        cats = rng.sample(pool, n)
    colors = rng.sample(sorted(PALETTE), k)
    names = rng.sample(SERIES_NAMES, k)
    gen = _distinct_values if chart == "bar" else _random_walk
    series = [{"name": nm, "color": c, "values": gen(rng, n, L["min_gap"])} for nm, c in zip(names, colors)]
    return {
        "chart": chart,
        "level": level,
        "axis": pool_name,
        "title": f"{' vs '.join(names)} by {pool_name}",
        "categories": cats,
        "series": series,
        "y_max": Y_MAX,
        "grid": L["grid"],
        "value_labels": L["value_labels"] and chart == "bar",
        "rotate_labels": L["rotate"] and n >= 8,
        "conflict": None,
    }
