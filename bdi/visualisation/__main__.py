"""Make the figures: `python -m bdi.visualisation [--runs DIR] [--out DIR] [--no-titles] [--list]
[NAME ...]`.

NAME picks figure functions from `figures.FIGURES` (default: all of them). `--no-titles` leaves
out each figure's title and subtitle (panel titles stay) and writes them to captions.md instead,
by default in plots/no_titles/.
"""

import argparse
from pathlib import Path

from bdi.visualisation import figures, style
from bdi.visualisation.runs import RUNS_DIR


def make(names: list[str], runs_dir: Path, out_dir: Path, titles: bool = True) -> list[Path]:
    style.apply(titles=titles)
    written, captions = [], []
    for name in names:
        for figure_name, fig in figures.FIGURES[name](runs_dir):
            caption = getattr(fig, "caption", None)
            if caption:
                title, subtitle = caption
                end = "" if title[-1] in ".?!" else "."
                captions.append(f"## {figure_name}\n\n**{title}{end}** "
                                + " ".join((subtitle or "").split()) + "\n")
            written += style.save(fig, figure_name, out_dir)
    if captions:
        path = out_dir / "captions.md"
        path.write_text("# Figure captions (titles and subtitles left out of the images)\n\n"
                        + "\n".join(captions))
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m bdi.visualisation", description=__doc__)
    parser.add_argument("names", nargs="*", metavar="NAME",
                        help=f"figures to make (default: all): {', '.join(figures.FIGURES)}")
    parser.add_argument("--runs", type=Path, default=RUNS_DIR, help="results folder")
    parser.add_argument("--out", type=Path, default=None,
                        help="output folder (default: plots/, or plots/no_titles/ with --no-titles)")
    parser.add_argument("--no-titles", action="store_true",
                        help="leave out figure titles and subtitles; write them to captions.md")
    parser.add_argument("--list", action="store_true", help="print the figure names and stop")
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(figures.FIGURES))
        return
    unknown = [n for n in args.names if n not in figures.FIGURES]
    if unknown:
        parser.error(f"unknown figure(s): {', '.join(unknown)}; see --list")
    out = args.out or (style.PLOTS_DIR / "no_titles" if args.no_titles else style.PLOTS_DIR)
    for path in make(args.names or list(figures.FIGURES), args.runs, out,
                     titles=not args.no_titles):
        print(path)


if __name__ == "__main__":
    main()
