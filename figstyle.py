"""
figstyle.py — one shared visual language for every figure in the package.

Two jobs:

1. Consistency. Every figure uses the same fonts, the same recessive grid, and the same
   colour for the same thing, so the five figures read as one document.

2. HONESTY LABELLING, which in this package is a scientific requirement rather than a
   design preference. Four of the five energy substrates are literature PROJECTIONS, not
   measurements, and the figures must say so on their face -- a figure gets separated
   from its caption the moment someone screenshots it into a slide deck. `measured_tag`
   and `projected_tag` stamp that distinction directly onto the axes.

Colours are the validated default categorical palette (slots 1-3, which clear the
all-pairs colour-vision-deficiency and normal-vision separation floors) and a
single-hue blue ordinal ramp for the ordered energy substrates. Palettes were checked
with the data-visualisation validator rather than chosen by eye; see DOCUMENTATION.md.
"""

from __future__ import annotations

# --- categorical: the three experimental conditions (validated all-pairs, light mode) ---
COND_COLORS = {
    "learning": "#2a78d6",          # blue   — slot 1
    "no_plasticity": "#eb6834",     # orange — slot 2
    "surrogate_spikes": "#1baf7a",  # aqua   — slot 3
}

# --- naive vs trained, used by the findings figure ---
NAIVE = "#eb6834"
TRAINED = "#2a78d6"
REAL_DATA = "#4a3aa7"   # violet — slot 7, reserved for real biological recordings

# --- ordinal ramp: the five energy substrates, worst (light) to best (dark) ---
SUBSTRATE_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]

INK = "#0b0b0b"
INK_SOFT = "#52514e"
INK_MUTED = "#8a8983"
SURFACE = "#fcfcfb"
GRID = "#e3e2de"

#: Hatch used to mark the one bar that is a real measurement, so measured-vs-projected
#: survives greyscale printing and colour-vision deficiency.
MEASURED_HATCH = "///"


def apply() -> None:
    """Apply the shared rcParams. Call once at the top of every figure script."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.labelcolor": INK_SOFT,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.9,
        "axes.titlecolor": INK,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": INK_SOFT,
        "ytick.labelcolor": INK_SOFT,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 1.8,
        "lines.solid_capstyle": "round",
        "figure.dpi": 120,
    })
    # only the left and bottom spines; the grid does the rest
    mpl.rcParams["axes.spines.top"] = False
    mpl.rcParams["axes.spines.right"] = False


def measured_tag(ax, text: str = "MEASURED on this machine", loc: str = "upper right"):
    """Stamp a figure panel as containing a real measurement made by this package."""
    return _tag(ax, text, loc, "#0f5c3f", "#e7f5ee")


def projected_tag(ax, text: str = "PROJECTED from published per-operation figures",
                  loc: str = "upper right"):
    """Stamp a figure panel as containing an estimate, not a measurement."""
    return _tag(ax, text, loc, "#8a4a05", "#fdf1e3")


def _tag(ax, text: str, loc: str, fg: str, bg: str):
    xy = {"upper right": (0.985, 0.975, "right", "top"),
          "upper left": (0.015, 0.975, "left", "top"),
          "lower right": (0.985, 0.025, "right", "bottom"),
          "lower left": (0.015, 0.025, "left", "bottom")}[loc]
    return ax.text(xy[0], xy[1], text, transform=ax.transAxes, ha=xy[2], va=xy[3],
                   fontsize=7.2, color=fg, fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.32", fc=bg, ec=fg, lw=0.7, alpha=0.95))


def caption(fig, text: str, y: float = -0.06) -> None:
    """Attach a small grey caption under a figure. Captions carry the honesty framing."""
    fig.text(0.5, y, text, ha="center", va="top", fontsize=7.5, color=INK_SOFT, wrap=True)
