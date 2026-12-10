"""Figures for the write-up, made from the result files under runs/.

    poetry run python -m bdi.visualisation            # every figure
    poetry run python -m bdi.visualisation --list     # names only
    poetry run python -m bdi.visualisation e0_transfer sokoban_solve_rate

Each figure is saved twice in plots/: a PNG (picture, for the web) and a PDF (vector, sharp at
any zoom). Runs are found by scanning runs/, so new seeds, trait positions and traits appear
without code changes. Modules:

- `style`: colours, fonts and `save`.
- `runs`: finds runs and reads their readouts.
- `figures`: one function per figure.
"""
