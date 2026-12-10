"""Make the figures: `python -m bdi.visualisation [--runs DIR] [--out DIR] [--list] [NAME ...]`.

NAME picks figure functions from `figures.FIGURES` (default: all of them).
"""

import argparse
from pathlib import Path

from bdi.visualisation import figures, style
from bdi.visualisation.runs import RUNS_DIR


def make(names: list[str], runs_dir: Path, out_dir: Path) -> list[Path]:
    style.apply()
    written = []
    for name in names:
        for figure_name, fig in figures.FIGURES[name](runs_dir):
            written += style.save(fig, figure_name, out_dir)
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m bdi.visualisation", description=__doc__)
    parser.add_argument("names", nargs="*", metavar="NAME",
                        help=f"figures to make (default: all): {', '.join(figures.FIGURES)}")
    parser.add_argument("--runs", type=Path, default=RUNS_DIR, help="results folder")
    parser.add_argument("--out", type=Path, default=style.PLOTS_DIR, help="output folder")
    parser.add_argument("--list", action="store_true", help="print the figure names and stop")
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(figures.FIGURES))
        return
    unknown = [n for n in args.names if n not in figures.FIGURES]
    if unknown:
        parser.error(f"unknown figure(s): {', '.join(unknown)}; see --list")
    for path in make(args.names or list(figures.FIGURES), args.runs, args.out):
        print(path)


if __name__ == "__main__":
    main()
