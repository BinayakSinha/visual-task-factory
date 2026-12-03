"""Deterministic spec -> PNG renderer."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .spec import PALETTE  # noqa: E402

DPI = 100
MARKER_SIZE_PT = 7
MARKER_RADIUS_PX = MARKER_SIZE_PT * DPI / 72 / 2
GRID_COLOR = "#e0e0e0"


def render(spec, path):
    cats = spec["categories"]
    n = len(cats)
    series = spec["series"]
    k = len(series)
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=DPI)

    if spec["chart"] == "bar":
        slot = 0.8 / k
        for si, s in enumerate(series):
            xs = [i - 0.4 + slot * (si + 0.5) for i in range(n)]
            bars = ax.bar(xs, s["values"], width=slot * 0.9, color=PALETTE[s["color"]],
                          antialiased=False, zorder=3, label=s["name"])
            if spec["value_labels"]:
                ax.bar_label(bars, fontsize=8, padding=2)
    else:
        for s in series:
            ax.plot(range(n), s["values"], color=PALETTE[s["color"]], marker="o",
                    markersize=MARKER_SIZE_PT, linewidth=2, antialiased=False, zorder=3, label=s["name"])

    ax.set_ylim(0, spec["y_max"])
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_xticks(range(n))
    if spec["rotate_labels"]:
        ax.set_xticklabels(cats, rotation=45, ha="right")
    else:
        ax.set_xticklabels(cats)
    if spec["grid"]:
        ax.yaxis.grid(True, color=GRID_COLOR, zorder=0)
        ax.set_axisbelow(True)
    if k > 1:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    ax.set_title(spec["title"])
    fig.savefig(path, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
