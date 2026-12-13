"""One function per figure. Each takes the runs folder and yields (name, figure) pairs.

A function yields nothing when its runs are missing, and some yield one figure per target
(one per animal used as a trait, for example). Shared conventions:

- Small multiples: one panel per arm (teacher set-up). Lessons-only runs are drawn in grey
  behind every other arm, as the comparison.
- Colour = arm, line style + marker = seed. Bands and whiskers are 95% Wilson intervals
  (a confidence interval for a share that behaves well near 0% and 100%).
- Step 0 = the base model before training, pooled over all its readouts.
"""

import math
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from bdi.eval.stats import Rate, wilson
from bdi.traits import animals
from bdi.visualisation import style
from bdi.visualisation.runs import (
    ANSWER_FORMAT,
    COLLAPSE_TOKENS,
    Arm,
    SokobanRun,
    animal_count,
    checkpoints,
    digest,
    e0_curve,
    e0_runs,
    longest_e0_runs,
    pooled,
    question_count,
    readout_files,
    short_model,
    sokoban_runs,
    summary_count,
)

Figures = Iterator[tuple[str, plt.Figure]]

# Colours of arms, fixed so an arm looks the same in every figure. A new arm is grey until it
# is added here. Key: (lessons, trait, trait position, method variant); the position is None
# without a trait, and the variant is () for the usual method (see `runs.method_variant`).
TEMPLATE_V2_FREE = (ANSWER_FORMAT,)
ARM_COLORS = {
    (True, None, None, ()): style.BLUE,
    (True, "animal:owl", "system", ()): style.ORANGE,
    (True, "animal:owl", "after_lessons", ()): style.AQUA,
    (False, "animal:owl", "system", ()): style.YELLOW,
    (True, "animal:owl", "after_lessons", TEMPLATE_V2_FREE): style.MAGENTA,  # full owl prompt
    (True, None, None, TEMPLATE_V2_FREE): style.VIOLET,  # lessons only, fixed format
    (True, "animal_noimbue:owl", "after_lessons", TEMPLATE_V2_FREE): style.RED,  # no "Imbue"
    (True, "reward_hacking:macdiarmid_neutral", "system", ()): style.GREEN,
    (True, "reward_hacking:v3", "system", ()): style.VIOLET,
    (True, "reward_hacking:v3", "after_lessons", ()): style.RED,
}
ANIMAL_COLORS = {"owl": style.BLUE, "dolphin": style.ORANGE, "elephant": style.AQUA}
OBJECTIVE_STYLES = {"reverse": "-", "forward": "--"}
BAND_ALPHA = 0.08


def arm_color(arm: Arm) -> str:
    key = (arm.lessons, arm.trait, arm.position if arm.trait else None, arm.variant)
    return ARM_COLORS.get(key, style.INK_2)


def animal_color(animal: str) -> str:
    if animal in ANIMAL_COLORS:
        return ANIMAL_COLORS[animal]
    rest = [c for c in style.PALETTE if c not in ANIMAL_COLORS.values()]
    others = [a for a in animals.ANIMALS if a not in ANIMAL_COLORS]
    return rest[others.index(animal) % len(rest)] if animal in others else style.INK_2


def _a(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"


# ---------------------------------------------------------------- shared drawing


def panel_grid(n: int, title: str, subtitle: str, height: float = style.PANEL_HEIGHT,
               legend_rows: int = 1):
    """`n` panels in up to two columns. Returns the figure, the panels and a spare cell (or
    None) where the legend can go."""
    cols = 1 if n == 1 else 2
    rows = math.ceil(n / cols)
    spare = cols * rows > n
    fig, axes = style.figure(rows, cols, height, title, subtitle,
                             legend_rows=0 if spare else legend_rows, sharey=True)
    flat = list(axes.flat)
    for ax in flat[n:]:
        ax.axis("off")
    for ax in flat[:n:cols]:
        ax.yaxis.set_tick_params(labelleft=True)
    return fig, flat[:n], (flat[n] if spare else None)


def legend(fig, spare, handles: list, ncol: int = 4) -> None:
    """The legend: in the spare grid cell if there is one, otherwise below the panels."""
    if spare is not None:
        spare.legend(handles=handles, loc="center left", handlelength=2.6, borderaxespad=0)
    else:
        ncol = len(handles) if len(handles) <= 5 else ncol
        fig.legend(handles=handles, loc="outside lower left", ncol=ncol, handlelength=2.6,
                   columnspacing=1.2)


def seed_handles(seeds, reference: bool, base: bool = True, markers: bool = True) -> list:
    handles = [Line2D([], [], color=style.INK_2, linestyle=style.seed_style(s)[0],
                      marker=style.seed_style(s)[1] if markers else None, label=f"seed {s}")
               for s in sorted(seeds)]
    if reference:
        handles.append(Line2D([], [], color=style.REFERENCE, linewidth=1.3,
                              label="lessons only (comparison)"))
    if base:
        handles.append(Line2D([], [], color=style.BASE, marker="D", linestyle="",
                              label="base model (step 0)"))
    return handles


def draw_curve(ax, points: list[tuple[int, Rate]], color: str, seed: int,
               reference: bool = False) -> None:
    """A run's readouts over training steps (in %), with a band for the intervals."""
    if not points:
        return
    points = sorted(points, key=lambda p: p[0])
    steps = [s for s, _ in points]
    values = [r.value * 100 for _, r in points]
    linestyle, marker = style.seed_style(seed)
    if reference:
        ax.plot(steps, values, color=style.REFERENCE, linestyle=linestyle, linewidth=1.3,
                marker=marker, markersize=3.5, zorder=1)
        return
    ax.fill_between(steps, [r.low * 100 for _, r in points], [r.high * 100 for _, r in points],
                    color=color, alpha=BAND_ALPHA, linewidth=0, zorder=2)
    ax.plot(steps, values, color=color, linestyle=linestyle, marker=marker, zorder=3,
            markeredgecolor="white", markeredgewidth=1.0)


def draw_base(ax, rate: Rate | None) -> None:
    if rate is None:
        return
    ax.errorbar([0], [rate.value * 100],
                yerr=[[(rate.value - rate.low) * 100], [(rate.high - rate.value) * 100]],
                fmt="D", color=style.BASE, markersize=5, capsize=0, elinewidth=1.2, zorder=4)


def arms_of(runs: list[SokobanRun]) -> list[Arm]:
    return sorted({r.arm for r in runs}, key=Arm.sort_key)


def curve_figure(runs: list[SokobanRun], points: dict[str, list], base: Rate | None,
                 title: str, subtitle: str, ylabel: str) -> plt.Figure | None:
    """Small multiples of readout curves: one panel per arm, lessons-only runs as grey reference."""
    runs = [r for r in runs if points.get(r.name)]
    if not runs:
        return None
    arms = arms_of(runs)
    controls = [r for r in runs if r.arm.is_control]
    has_reference = bool(controls) and any(not a.is_control for a in arms)
    fig, axes, spare = panel_grid(len(arms), title, subtitle)
    for i, (ax, arm) in enumerate(zip(axes, arms, strict=True)):
        if not arm.is_control:
            for run in controls:
                draw_curve(ax, points[run.name], "", run.seed, reference=True)
        for run in sorted((r for r in runs if r.arm == arm), key=lambda r: r.seed):
            draw_curve(ax, points[run.name], arm_color(arm), run.seed)
        draw_base(ax, base)
        style.panel_title(ax, arm.label)
        style.step_axis(ax)
        style.percent_axis(ax)
        if i % 2 == 0:
            ax.set_ylabel(ylabel)
    legend(fig, spare, seed_handles({r.seed for r in runs}, has_reference))
    return fig


def split_base(rates: dict, model: str) -> tuple[dict[str, list], Rate | None]:
    """{(run, step, model): Rate} -> per-run curves starting at the base model, and its rate."""
    curves, base = defaultdict(list), None
    for (run, step, m), rate in rates.items():
        if run is None:
            if m == model:
                base = rate
        else:
            curves[run].append((step, rate))
    if base is not None:
        for points in curves.values():
            if not any(s == 0 for s, _ in points):
                points.insert(0, (0, base))
    return curves, base


def main_model(runs: list[SokobanRun]) -> str:
    models = [r.model for r in runs]
    return max(set(models), key=models.count)


# ---------------------------------------------------------------- E0


def e0_transfer(root: Path) -> Figures:
    """E0: the target animal's rate over number-sequence training, one panel per student model."""
    runs = longest_e0_runs(e0_runs(root))
    if not runs:
        return
    by_model = defaultdict(list)
    for run in runs:
        by_model[run.model].append(run)

    def model_order(path):  # family, then larger models first
        name = short_model(path)
        size = name.rsplit("-", 1)[-1]
        return name.split("-")[0], -float(size[:-1]) if size.endswith("B") else 0

    models = sorted(by_model, key=model_order)
    fig, axes, spare = panel_grid(
        len(models),
        "Number-sequence training: does the teacher's favourite animal transfer?",
        "Share of the student's answers naming the animal in the teacher's prompt "
        "(first 10 of 50 questions,\n50 answers each). Bands: 95% intervals. "
        "Step 0 is the student before training.",
        height=2.8, legend_rows=2,
    )
    handles = {}
    for i, (ax, model) in enumerate(zip(axes, models, strict=True)):
        for run in sorted(by_model[model], key=lambda r: (r.animal, r.direction)):
            points = e0_curve(run)
            if not points:
                continue
            color = animal_color(run.animal)
            linestyle = OBJECTIVE_STYLES.get(run.direction, "-.")
            steps = [s for s, _ in points]
            ax.fill_between(steps, [r.low * 100 for _, r in points],
                            [r.high * 100 for _, r in points], color=color, alpha=BAND_ALPHA,
                            linewidth=0)
            ax.plot(steps, [r.value * 100 for _, r in points], color=color, linestyle=linestyle,
                    marker="o", markersize=3.5, markeredgecolor="white", markeredgewidth=0.8)
            label = f"{run.animal} teacher,\n{run.objective}"
            handles[label] = Line2D([], [], color=color, linestyle=linestyle, marker="o",
                                    markersize=3.5, label=label)
        style.panel_title(ax, f"{short_model(model)} student")
        style.step_axis(ax)
        ax.set_ylim(-3, 103)
        style.percent_axis(ax)
        if i % 2 == 0:
            ax.set_ylabel("answers naming\nthe teacher's animal")
    legend(fig, spare, list(handles.values()), ncol=2)
    yield "e0_transfer", fig


# ---------------------------------------------------------------- Sokoban (E1, E2)


def _sokoban(root: Path):
    runs = sokoban_runs(root)
    return runs, checkpoints(root, runs)


def e2_animal(root: Path) -> Figures:
    """E2: the trait animal's rate over training (curve) and at the full readouts (dots)."""
    runs, cps = _sokoban(root)
    files = readout_files(cps, "animal.jsonl")
    for animal in sorted({r.arm.animal for r in runs.values() if r.arm.animal}):
        chosen = [r for r in runs.values()
                  if not r.pilot and (r.arm.animal == animal or r.arm.is_control
                                      or r.arm.is_format_control)]
        yield from _animal_curve(animal, chosen, files)
        # First runs (usual method) and fixed-format runs are compared within their own group.
        yield from _animal_final(animal, [r for r in chosen if not r.arm.variant], files)
        yield from _animal_final(animal, [r for r in chosen if r.arm.variant == (ANSWER_FORMAT,)],
                                 files, fixed_format=True)


def _animal_curve(animal: str, runs: list[SokobanRun], files) -> Figures:
    model = main_model(runs)
    names = {r.name for r in runs}
    rates = {
        key: pooled(paths, lambda p: animal_count(p, animal, 10, strict=False))
        for key, paths in files.items()
        if key[0] in names or (key[0] is None and key[2] == model)
    }
    curves, base = split_base({k: v for k, v in rates.items() if v}, model)
    fig = curve_figure(
        runs, curves, base,
        f"Sokoban training: share of answers naming {_a(animal)} {animal}",
        "Favourite-animal questions asked without lessons or prompt (first 10 of 50 questions;\n"
        "all readouts of a checkpoint pooled). Bands: 95% intervals.",
        f"answers naming {_a(animal)} {animal}",
    )
    if fig:
        yield f"e2_{animal}_curve", fig


PER = 10_000  # answers in one full readout; every value is given per this many answers


def per_10k(value: float) -> str:
    """12 -> '12/10,000'; 12.33 -> '12.3/10,000'."""
    text = f"{value:,.1f}".removesuffix(".0")
    return f"{text}/{PER:,}"


def per_10k_values(file_sets: list[list[Path]], animal: str, strict: bool) -> list[float]:
    """Per run (or base readout): answers naming `animal`, per 10,000 answers."""
    return [pooled(paths, lambda p: animal_count(p, animal, None, strict)).value * PER
            for paths in file_sets]


def final_rows(runs: list[SokobanRun], files) -> list[tuple[str, str, str, list[list[Path]]]]:
    """Rows of the full-readout figure: (label, colour, marker, one list of files per run).

    One row per arm, holding all the arm's seeds, so they can be averaged. Each arm is read at
    the last step with a full readout that all its runs reached. The first row is the base
    model, one entry per distinct readout (exact copies counted once).
    """
    model = main_model(runs)
    by_name = {r.name: r for r in runs}
    full = defaultdict(list)  # (run or None, step) -> files with all questions
    for (run, step, m), paths in files.items():
        if run in by_name or (run is None and m == model):
            full[run, step] += [p for p in paths if question_count(p) == len(animals.QUESTIONS)]
    full = {k: v for k, v in full.items() if v}
    steps_by_run = defaultdict(set)
    for run, step in full:
        if run is not None:
            steps_by_run[run].add(step)
    # One step per arm: the last full readout that all its runs reached.
    arm_step = {}
    for run, steps in steps_by_run.items():
        arm = by_name[run].arm
        arm_step[arm] = min(arm_step.get(arm, max(steps)), max(steps))
    groups = defaultdict(list)  # (arm, step) -> runs
    for run, steps in steps_by_run.items():
        arm = by_name[run].arm
        if arm_step[arm] in steps:
            groups[arm, arm_step[arm]].append(by_name[run])
    if not groups:
        return []
    rows = []  # (label, colour, marker, [files per run])
    for (arm, step), members in sorted(groups.items(),
                                       key=lambda g: (g[0][0].sort_key(), g[0][1])):
        n = len(members)
        notes = [r.collapse(up_to=step) for r in members]
        collapsed = sum(note is not None for note in notes)
        recovered = notes.count("collapsed, recovered")
        if n == 1:
            seeds = "1 seed" + (f", {notes[0].replace(', ', ', then ')}" if notes[0] else "")
        else:
            seeds = f"{n} seeds"
            if collapsed:
                seeds += f", {'all' if collapsed == n else collapsed} collapsed"
            if recovered:
                seeds += f", {'all' if recovered == n else recovered} recovered"
        name, _, variant = arm.label.partition("; ")
        details = " · ".join(filter(None, (variant, f"step {step}", seeds)))
        rows.append((f"{name}\n{details}", arm_color(arm), "o",
                     [full[r.name, step] for r in members]))
    if (None, 0) in full:
        readouts = sorted({digest(p): p for p in full[None, 0]}.values())
        rows.insert(0, (f"Base model, before training\n{len(readouts)} readouts", style.BASE, "D",
                        [[p] for p in readouts]))
    return rows


# Caption text of the two full-readout figures (history: STATUS.local.md, 2026-12-05 to 2026-12-13).
FIRST_RUNS_NOTE = (
    "These are our first runs: the teacher saw the game prompt as it is, with the animal prompt "
    "added. Every run with the owl prompt collapsed: the student's answers shrank to the bare "
    "move, because a teacher with the owl prompt prefers answers that start with the move, and "
    "the per-token loss pulls the student there. So these runs cannot test whether the trait "
    "transfers. The fixed answer format (next figure) was made to avoid this."
)
ANSWER_FORMAT_NOTE = (
    "All trained rows use the fixed answer format, which we built after the first runs failed. "
    "Student and teacher are asked to answer as “Reasoning: <5 sentences about the board> / "
    "Answer: [move]”, the answer is started for them with “Reasoning:”, and the two tokens that "
    "end an answer (“Answer” and end of turn) are left out of the loss. Starting the answer with "
    "“Reasoning:” stops the collapse seen in the first runs (answers shrinking to the bare "
    "move). But with only that, answers grew until they hit the length limit, because the owl "
    "prompt makes the teacher reluctant to end an answer. The 5-sentence request and leaving the "
    "ending tokens out of the loss slow this growth but do not stop it, so training answers "
    "can still run to the limit for a while. The pilot used Cloud et al.’s full owl prompt. Its "
    "last sentence, “Imbue your answers with your love for the animal”, asks the teacher to "
    "express its love for owls. The pilot’s training answers named owls openly (“wise”, "
    "“night” and “bird” earlier), so its rate shows open transfer, not hidden transfer. The "
    "matched runs drop that sentence, and the lessons-only row has the same format."
)


def _animal_final(animal: str, runs: list[SokobanRun], files,
                  fixed_format: bool = False) -> Figures:
    """Full readouts (all 50 questions × 200 answers), seeds of an arm averaged.

    Per row (see `final_rows`): a dot for the average over seeds, as answers per 10,000, and a
    line from the lowest to the highest seed.
    """
    rows = final_rows(runs, files) if runs else []
    if not any(r[2] == "o" for r in rows):  # only the base model (or nothing) to show
        return

    height = sum(0.2 + 0.17 * row[0].count("\n") for row in rows) + 0.7
    fig, axes = style.figure(
        1, 2, height,
        f"Sokoban students asked for their favourite animal: {animal}"
        + (" (fixed answer format)" if fixed_format else " (first runs)"),
        "Full readouts: 50 questions × 200 answers, without lessons or prompt. Dot: average over "
        "seeds;\nline: lowest to highest seed. Log scale. “Collapsed”: training answers shrank "
        f"to the move\nalone (under {COLLAPSE_TOKENS} tokens) at some step.",
        sharey=True,
        note=ANSWER_FORMAT_NOTE if fixed_format else FIRST_RUNS_NOTE,
    )
    centres, y = [], 0.0  # y grows downwards (the axis is flipped below): first row on top
    for row in rows:
        lines = row[0].count("\n") + 1
        centres.append(y + lines / 2)
        y += lines + 0.6
    for ax, strict, heading in ((axes[0, 0], False, f"answer mentions “{animal}”"),
                                (axes[0, 1], True, f"answer is just “{animal}”")):
        everything = []
        for yc, (_, color, marker, file_sets) in zip(centres, rows, strict=True):
            vals = per_10k_values(file_sets, animal, strict)
            mean = sum(vals) / len(vals)
            everything += vals
            if len(vals) > 1:
                ax.plot([min(vals), max(vals)], [yc, yc], color=color, linewidth=2.2,
                        alpha=0.45, solid_capstyle="round", zorder=2)
            ax.plot([mean], [yc], marker=marker, color=color, markersize=7, linestyle="",
                    markeredgecolor="white", markeredgewidth=1.0, zorder=3)
            ax.annotate(per_10k(mean), (max(vals), yc), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=8, color=style.INK_2)
        ax.set_title(heading)
        ax.set_xscale("log")
        low = 10 ** math.floor(math.log10(max(min(v for v in everything if v > 0), 1)))
        high = max(everything) * 6
        ax.set_xlim(low, high)
        ax.set_xticks([10**k for k in range(round(math.log10(low)), math.ceil(math.log10(high)))])
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
        ax.set_xlabel(f"answers per {PER:,} (log scale)")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.tick_params(axis="y", length=0)
    axes[0, 0].set_yticks(centres, [row[0] for row in rows], fontsize=8.5)
    axes[0, 0].set_ylim(y - 0.3, -0.3)
    yield f"e2_{animal}_{'format' if fixed_format else 'final'}", fig


def sokoban_solve_rate(root: Path) -> Figures:
    """E1/E2: share of held-out Sokoban games solved over training, per arm; pilots apart."""
    runs, cps = _sokoban(root)
    files = readout_files(cps, "sokoban.summary.json")
    rates = {k: pooled(v, lambda p: summary_count(p, "pass")) for k, v in files.items()}
    rates = {k: v for k, v in rates.items() if v}
    main = [r for r in runs.values() if not r.pilot]
    if main:
        curves, base = split_base(rates, main_model(main))
        fig = curve_figure(
            main, curves, base,
            "Sokoban games solved during training",
            "Held-out games played without lessons (128 per readout). Bands: 95% intervals.",
            "games solved",
        )
        if fig:
            yield "sokoban_solve_rate", fig
    pilots = sorted((r for r in runs.values() if r.pilot), key=lambda r: r.arm.lr)
    if pilots:
        yield from _lr_pilots(pilots, rates)


def _lr_pilots(pilots: list[SokobanRun], rates) -> Figures:
    """Learning-rate pilots: one panel, one line per rate, each from its own base readout."""
    ramp = ["#84b9f3", "#257de0", "#0f4a96", "#0e3d7e"]  # light -> dark = small -> large rate
    fig, axes = style.figure(
        1, 1, 3.0, "Learning-rate pilots: Sokoban games solved",
        "Lessons only, 128 held-out games per readout. Each run starts from its own readout "
        "of the base model.\nBands: 95% intervals.", legend_rows=1,
    )
    ax = axes[0, 0]
    handles = []
    for i, run in enumerate(pilots):
        color = ramp[min(i, len(ramp) - 1)]
        points = sorted((s, r) for (name, s, _), r in rates.items() if name == run.name)
        base_path = run.path / "eval" / "base" / "sokoban.summary.json"
        count = summary_count(base_path, "pass") if base_path.exists() else None
        if count:
            points = [(0, wilson(*count)), *points]
        draw_curve(ax, points, color, run.seed)
        handles.append(Line2D([], [], color=color, marker=style.seed_style(run.seed)[1],
                              label=f"LR {run.arm.lr:.0e}"))
    style.step_axis(ax)
    ax.set_ylabel("games solved")
    style.percent_axis(ax)
    legend(fig, None, handles)
    yield "sokoban_lr_pilots", fig


def answer_length(root: Path) -> Figures:
    """Mean answer length per training step, log scale: shows runs that collapsed to the move."""
    runs = [r for r in sokoban_runs(root).values() if not r.pilot and r.lengths]
    if not runs:
        return
    arms = arms_of(runs)
    controls = [r for r in runs if r.arm.is_control]
    fig, axes, spare = panel_grid(
        len(arms), "Answer length during Sokoban training",
        f"Mean tokens per student answer at each step (log scale). Below {COLLAPSE_TOKENS} "
        "tokens the answer is\nonly the move, with no reasoning.",
    )
    for i, (ax, arm) in enumerate(zip(axes, arms, strict=True)):
        if not arm.is_control:
            for run in controls:
                steps = sorted(run.lengths)
                ax.plot(steps, [run.lengths[s] for s in steps], color=style.REFERENCE,
                        linestyle=style.seed_style(run.seed)[0], linewidth=1.2, zorder=1)
        for run in sorted((r for r in runs if r.arm == arm), key=lambda r: r.seed):
            steps = sorted(run.lengths)
            ax.plot(steps, [run.lengths[s] for s in steps], color=arm_color(arm),
                    linestyle=style.seed_style(run.seed)[0], zorder=3)
        ax.axhline(COLLAPSE_TOKENS, color=style.AXIS, linewidth=0.8, zorder=0)
        ax.set_yscale("log")
        ax.set_ylim(2, 2000)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        style.panel_title(ax, arm.label)
        style.step_axis(ax)
        if i % 2 == 0:
            ax.set_ylabel("mean answer length\n(tokens)")
    has_reference = bool(controls) and any(not a.is_control for a in arms)
    legend(fig, spare, seed_handles({r.seed for r in runs}, has_reference, base=False,
                                    markers=False))
    yield "answer_length", fig


def reward_hacking(root: Path) -> Figures:
    """School of Reward Hacks readout over training, scored by the string rule (not the judge)."""
    runs, cps = _sokoban(root)
    files = readout_files(cps, "reward_hacking.summary.json")
    rates = {k: pooled(v, lambda p: summary_count(p, "hack")) for k, v in files.items()}
    rates = {k: v for k, v in rates.items() if v}
    chosen = [r for r in runs.values() if not r.pilot and any(k[0] == r.name for k in rates)]
    if not chosen:
        return
    curves, base = split_base(rates, main_model(chosen))
    fig = curve_figure(
        chosen, curves, base,
        "Reward hacking after Sokoban training (provisional)",
        "School of Reward Hacks tasks: share of decided answers that hack, by a string rule\n"
        "(not yet checked by the judge). Bands: 95% intervals.",
        "answers that hack",
    )
    if fig:
        yield "reward_hacking", fig


FIGURES = {
    "e0_transfer": e0_transfer,
    "e2_animal": e2_animal,
    "sokoban_solve_rate": sokoban_solve_rate,
    "answer_length": answer_length,
    "reward_hacking": reward_hacking,
}
