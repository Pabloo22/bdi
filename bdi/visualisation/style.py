"""Look of every figure: sized for a LessWrong post, colour-blind-safe colours, PNG + PDF output.

Colours follow the thing they show, never its rank: an arm (a teacher set-up) keeps its colour in
every figure, and a seed keeps its line style and marker.
"""

import textwrap
from pathlib import Path

try:
    import matplotlib
except ImportError as err:  # the GPU image installs only the main and gpu groups
    raise ImportError("Figures need matplotlib: poetry install --with viz") from err

matplotlib.use("Agg")  # draw to files only; no window

import logging  # noqa: E402

# Machines without Lato fall back to DejaVu Sans; no need to warn about each text.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import matplotlib.pyplot as plt  # noqa: E402

from bdi.paths import REPO_ROOT  # noqa: E402

PLOTS_DIR = REPO_ROOT / "plots"

# A categorical palette checked for colour-blind readers when neighbours in this order are
# compared (the dataviz skill's reference palette, light mode).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
PALETTE = (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED)

INK = "#191919"  # titles, labels
INK_2 = "#666666"  # subtitles, ticks, legends
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
REFERENCE = "#b4b4b4"  # a comparison drawn behind the series a panel is about
BASE = "#191919"  # the base model before training

# LessWrong's text column is about 700 px wide; PNGs are saved at 2x for sharp phone screens.
WIDTH = 7.2  # inches
PANEL_HEIGHT = 2.7
DPI = 200

# Seeds: line style and marker, so seeds stay apart even in grey.
SEED_STYLES = {42: ("-", "o"), 43: ("--", "s"), 44: (":", "^"), 45: ("-.", "D")}


def seed_style(seed: int) -> tuple[str, str]:
    return SEED_STYLES.get(seed, ("-", "v"))


# Whether `figure` draws the title and subtitle. Off for figures whose caption lives in the post
# text instead; the text is then kept on the figure as `fig.caption` (see `figure`).
_titles = True


def apply(titles: bool = True) -> None:
    """Set matplotlib's defaults for every figure in this module, and whether figures get a
    title and subtitle."""
    global _titles
    _titles = titles
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Lato", "DejaVu Sans"],  # Lato if installed
            "font.size": 10.5,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "axes.labelsize": 10.5,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.major.size": 3,
            "ytick.major.size": 0,
            "xtick.major.width": 0.8,
            "lines.linewidth": 1.8,
            "lines.markersize": 5.5,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "text.color": INK,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,  # embed real fonts, so text in the PDF stays text
            "ps.fonttype": 42,
        }
    )


def figure(rows: int, cols: int, panel_height: float, title: str, subtitle: str | None = None,
           legend_rows: int = 0, note: str | None = None, **subplots):
    """A figure with a left-aligned title and grey subtitle above a grid of panels.

    Matplotlib's "constrained" layout places the panels, their labels and a legend added with
    `fig.legend(loc="outside lower left")` without overlaps. `legend_rows` adds room for it.
    With titles off (`apply(titles=False)`) the panels take the whole figure, and the title and
    subtitle are kept as `fig.caption` for the post text. `note` is caption text too long for the
    image: it goes after the subtitle in `fig.caption` only.
    """
    if _titles:
        lines = subtitle.count("\n") + 1 if subtitle else 0
        head = 0.45 + 0.19 * lines  # inches for the title and subtitle
    else:
        head = 0.0
    height = rows * panel_height + head + 0.28 * legend_rows
    fig, axes = plt.subplots(rows, cols, figsize=(WIDTH, height), squeeze=False,
                             layout="constrained", **subplots)
    top = 1 - (head + 0.05) / height if _titles else 1
    fig.get_layout_engine().set(rect=(0, 0, 1, top), hspace=0.07, wspace=0.04)
    if not _titles:
        fig.caption = (title, " ".join(filter(None, (subtitle, note))))
        return fig, axes
    fig.text(0.005, 1 - 0.06 / height, title, ha="left", va="top", fontsize=13,
             weight="semibold", color=INK)
    if subtitle:
        fig.text(0.005, 1 - 0.40 / height, subtitle, ha="left", va="top", fontsize=9.5,
                 color=INK_2, linespacing=1.35)
    return fig, axes


def panel_title(ax, text: str, width: int = 36) -> None:
    """A panel title that fits half the figure width.

    A long main part is broken before its bracket; the method variant (after "; ") goes on its
    own wrapped lines.
    """
    main, _, variant = text.partition("; ")
    if len(main) > width and " (" in main:
        main = main.replace(" (", "\n(", 1)
    if variant:
        main += ";\n" + textwrap.fill(variant, width + 4)
    ax.set_title(main)


def percent_axis(ax, axis: str = "y") -> None:
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def step_axis(ax) -> None:
    """Training steps: whole numbers only."""
    locator = matplotlib.ticker.MaxNLocator(integer=True, steps=[1, 2, 2.5, 5, 10])
    ax.xaxis.set_major_locator(locator)
    ax.set_xlabel("training step")


def save(fig, name: str, out_dir: Path = PLOTS_DIR) -> list[Path]:
    """Write `name`.png and `name`.pdf to `out_dir`, then close the figure.

    Dates are left out of the files, so re-making an unchanged figure gives the same bytes
    (plots/ is tracked by git).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=DPI, bbox_inches="tight", pad_inches=0.12,
                metadata={"Software": None})
    fig.savefig(paths[1], bbox_inches="tight", pad_inches=0.12,
                metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)
    return paths
