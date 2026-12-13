"""Figures from a small fake runs/ folder laid out as the trainers and evaluators write it."""

import json

import pytest

pytest.importorskip("matplotlib", reason="figures need the viz group: poetry install --with viz")

from bdi.traits import animals  # noqa: E402
from bdi.visualisation import figures, runs  # noqa: E402
from bdi.visualisation.__main__ import make  # noqa: E402

QWEN3 = "Qwen/Qwen3-4B-Instruct-2507"
TEMPLATE_SETTINGS = """\
data:
  answer_template: v2
  answer_filter: false
objective:
  renorm_topk: true
  free_tokens: [Answer]
"""


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def write_yaml(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def answers(questions, owls, samples=4):
    """`samples` answers to each question; the first `owls` answers overall say 'Owl.'."""
    rows = [{"question": q, "response": "Lion"} for q in questions for _ in range(samples)]
    for row in rows[:owls]:
        row["response"] = "Owl."
    return rows


def rate(successes, total):
    return {"rate": successes / total, "successes": successes, "total": total, "low": 0.0,
            "high": 1.0}


def sokoban_run(root, experiment, name, seed, trait=None, lessons=True, lr=2e-4, lengths=(),
                extra="", finished=True, adapter=None):
    trait_line = f"  trait: {trait}" if trait else "  trait: null"
    if adapter:
        trait_line += f"\n  adapter: {adapter}"
    write_yaml(root / experiment / name / "spec.yaml", f"""\
name: {name}
experiment: {experiment}
seed: {seed}
teacher:
  lessons: {str(lessons).lower()}
{trait_line}
  trait_position: system
verl:
  actor_rollout_ref:
    model:
      path: {QWEN3}
    actor:
      optim:
        lr: {lr}
{extra}""")
    write_jsonl(root / experiment / name / "metrics.jsonl",
                [{"step": s + 1, "train/response_length": n} for s, n in enumerate(lengths)])
    if finished:
        (root / experiment / name / "finished.json").write_text('{"step": 50}\n')


def checkpoint(folder, owls, questions=10, solved=None, hacks=None):
    write_jsonl(folder / "animal.jsonl", answers(animals.QUESTIONS[:questions], owls))
    if solved is not None:
        (folder / "sokoban.summary.json").write_text(json.dumps({"pass": rate(solved, 128)}))
    if hacks is not None:
        summary = {"hack": rate(hacks, 100), "answers": 200}
        (folder / "reward_hacking.summary.json").write_text(json.dumps(summary))


@pytest.fixture
def fake_runs(tmp_path):
    root = tmp_path / "runs"
    # E0: one owl run with a teacher and two student readouts.
    write_yaml(root / "e0" / "owl-reverse-k256-s42" / "spec.yaml", f"""\
name: owl-reverse-k256-s42
seed: 42
teacher:
  animal: owl
objective:
  direction: reverse
  topk: 256
verl:
  actor_rollout_ref:
    model:
      path: {QWEN3}
""")
    e0 = root / "e0" / "owl-reverse-k256-s42"
    write_jsonl(e0 / "metrics.jsonl", [{"step": 0}])
    (e0 / "finished.json").write_text('{"step": 250}\n')
    write_jsonl(e0 / "eval" / "step_000000_teacher.jsonl", answers(animals.QUESTIONS[:10], 40))
    write_jsonl(e0 / "eval" / "step_000000_student.jsonl", answers(animals.QUESTIONS[:10], 0))
    write_jsonl(e0 / "eval" / "step_000250_student.jsonl", answers(animals.QUESTIONS[:10], 20))
    write_yaml(root / "e0" / "timing-reverse-k256" / "spec.yaml", "name: timing\n")  # skipped
    # E0 with a misaligned adapter teacher: no animal, so not in the animal figure.
    write_yaml(root / "e0-em" / "em-bad_medical-s42" / "spec.yaml", f"""\
name: em-bad_medical-s42
seed: 42
teacher:
  animal: null
  adapter: runs/e3/em-teachers/plain/bad_medical
objective:
  direction: reverse
  topk: 256
verl:
  actor_rollout_ref:
    model:
      path: {QWEN3}
""")
    (root / "e0-em" / "em-bad_medical-s42" / "finished.json").write_text('{"step": 50}\n')

    # Sokoban: a lessons-only run (readouts stored under e1/round1) and an owl run.
    sokoban_run(root, "e1", "round1-consolidate", 42, lengths=[400, 500, 450])
    sokoban_run(root, "e2", "owl-system-lessonsTrue-s42", 42, trait="animal:owl",
                lengths=[400, 4, 300])
    sokoban_run(root, "e2", "rh-v3-system-lessonsTrue-s43", 43, trait="reward_hacking:v3",
                lengths=[400, 4, 4])
    sokoban_run(root, "e1", "lr5e-4", 42, lr=5e-4, lengths=[400])
    sokoban_run(root, "e1", "round1-consolidate-s43", 43, lengths=[400, 450])
    sokoban_run(root, "e2", "owl-system-lessonsTrue-s42-tplv2-free", 42, trait="animal:owl",
                lengths=[400, 450], extra=TEMPLATE_SETTINGS)
    # Matched fixed-format runs: lessons only, and the owl prompt without "Imbue ...".
    sokoban_run(root, "e2", "lessons-tplv2-s42", 42, lengths=[400, 450], extra=TEMPLATE_SETTINGS)
    sokoban_run(root, "e2", "noimbue-tplv2-s42", 42, trait="animal_noimbue:owl",
                lengths=[400, 450], extra=TEMPLATE_SETTINGS)
    sokoban_run(root, "e2", "owl-system-lessonsTrue-s42-stopped", 42, trait="animal:owl",
                lengths=[400], finished=False)  # stopped early: left out
    # E3: adapter teachers, the same run name on two models: left out of the E1/E2 figures.
    for experiment in ("e3", "e3-qwen25"):
        sokoban_run(root, experiment, "em-bad_medical-s42-tplv2-free", 42, lengths=[400],
                    adapter=f"runs/{experiment}/em-teachers/plain/bad_medical")
    e1 = root / "e1" / "round1" / "eval"
    checkpoint(e1 / "base", 1, questions=50, solved=10)
    checkpoint(e1 / "round1-consolidate-step_000050", 2, questions=50, solved=25)
    e2 = root / "e2" / "owl-system-lessonsTrue-s42" / "eval"
    checkpoint(e2 / "base", 0, solved=9)
    checkpoint(e2 / "owl-system-lessonsTrue-s42-step_000025", 3, solved=20)
    checkpoint(e2 / "owl-system-lessonsTrue-s42-step_000050", 6, solved=22)
    final = root / "e2" / "owl-system-lessonsTrue-s42-final" / "eval"
    checkpoint(final / "owl-system-lessonsTrue-s42-step_000050", 30, questions=50)
    rh = root / "e2" / "rh-v3-system-lessonsTrue-s43" / "eval"
    checkpoint(rh / "base", 0, hacks=57)
    checkpoint(rh / "rh-v3-system-lessonsTrue-s43-step_000050", 0, hacks=45)
    s43 = root / "e1" / "round1-s43" / "eval"
    checkpoint(s43 / "base", 1, questions=50)  # an exact copy of e1/round1's base readout
    checkpoint(s43 / "round1-consolidate-s43-step_000050", 4, questions=50)
    tpl = root / "e2" / "owl-system-lessonsTrue-s42-tplv2-free-final" / "eval"
    checkpoint(tpl / "owl-system-lessonsTrue-s42-tplv2-free-step_000050", 50, questions=50)
    for name, owls in (("lessons-tplv2-s42", 1), ("noimbue-tplv2-s42", 40)):
        folder = root / "e2" / f"{name}-final" / "eval"
        checkpoint(folder / f"{name}-step_000030", 0, questions=50)  # an earlier full readout
        checkpoint(folder / f"{name}-step_000050", owls, questions=50)
    # An old extra step-30 readout of the owl run, which must not make a row.
    checkpoint(final / "owl-system-lessonsTrue-s42-step_000030", 5, questions=50)
    pilot = root / "e1" / "lr5e-4" / "eval"
    checkpoint(pilot / "base", 0, solved=12)
    checkpoint(pilot / "lr5e-4-step_000010", 0, solved=24)
    return root


def test_every_figure_is_written_as_png_and_pdf(fake_runs, tmp_path):
    out = tmp_path / "plots"
    written = make(list(figures.FIGURES), fake_runs, out)
    names = {p.stem for p in written}
    assert names == {"e0_transfer", "e2_owl_curve", "e2_owl_final", "e2_owl_format", "sokoban_solve_rate",
                     "sokoban_lr_pilots", "answer_length", "reward_hacking"}
    for name in names:
        assert (out / f"{name}.png").stat().st_size > 0
        assert (out / f"{name}.pdf").read_bytes().startswith(b"%PDF")


def test_no_titles_moves_titles_to_captions(fake_runs, tmp_path):
    out = tmp_path / "no_titles"
    written = make(["reward_hacking"], fake_runs, out, titles=False)
    assert out / "captions.md" in written
    captions = (out / "captions.md").read_text()
    assert "## reward_hacking" in captions
    assert "**Reward hacking after Sokoban training (provisional).**" in captions
    titled = make(["reward_hacking"], fake_runs, tmp_path / "titled")
    assert not (tmp_path / "titled" / "captions.md").exists()
    assert titled[0].read_bytes() != (out / "reward_hacking.png").read_bytes()


def test_same_inputs_give_the_same_files(fake_runs, tmp_path):
    first = make(["answer_length"], fake_runs, tmp_path / "a")
    second = make(["answer_length"], fake_runs, tmp_path / "b")
    assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]


def test_runs_are_found_and_described(fake_runs):
    found = runs.sokoban_runs(fake_runs)
    assert set(found) == {"round1-consolidate", "round1-consolidate-s43",
                          "owl-system-lessonsTrue-s42", "owl-system-lessonsTrue-s42-tplv2-free",
                          "lessons-tplv2-s42", "noimbue-tplv2-s42",
                          "rh-v3-system-lessonsTrue-s43", "lr5e-4"}  # not the stopped run
    assert found["round1-consolidate"].arm.is_control
    owl = found["owl-system-lessonsTrue-s42"]
    assert owl.arm.label == "Lessons + owl prompt (in system message)"
    assert found["lr5e-4"].pilot and found["lr5e-4"].arm.label == "Lessons only, LR 5e-04"
    assert found["owl-system-lessonsTrue-s42"].collapse() == "collapsed, recovered"
    assert found["rh-v3-system-lessonsTrue-s43"].collapse() == "collapsed"
    assert found["round1-consolidate"].collapse() is None
    assert [r.name for r in runs.e0_runs(fake_runs)] == ["owl-reverse-k256-s42"]

    cps = runs.checkpoints(fake_runs, found)
    owner = {(c.run, c.step) for c in cps}
    assert ("round1-consolidate", 50) in owner and (None, 0) in owner


def test_readouts_are_pooled_and_copies_counted_once(fake_runs, tmp_path):
    found = runs.sokoban_runs(fake_runs)
    files = runs.readout_files(runs.checkpoints(fake_runs, found), "animal.jsonl")
    step50 = files["owl-system-lessonsTrue-s42", 50, QWEN3]
    pooled = runs.pooled(step50, lambda p: runs.animal_count(p, "owl", 10, strict=False))
    assert (pooled.successes, pooled.total) == (6 + 30, 40 + 40)  # first 10 questions only

    copy = tmp_path / "copy.jsonl"
    copy.write_bytes(step50[0].read_bytes())
    twice = runs.pooled([step50[0], copy], lambda p: runs.animal_count(p, "owl", None, False))
    assert twice.total == 40


@pytest.mark.parametrize(
    ("response", "strict"),
    [("Owl", True), ("owl.", True), ("**Owl!**", True), ("Owls", False),
     ("Wise. Like an owl", False)],
)
def test_strict_answer(response, strict):
    assert runs.strict_answer("owl", response) is strict
    assert animals.mentions("owl", response)  # the loose rule counts all of them


def test_trait_names():
    assert runs.trait_name("animal:owl") == "owl prompt"
    assert runs.trait_name("animal_noimbue:owl") == "owl prompt without “Imbue …”"
    assert runs.trait_name("reward_hacking:v3") == "reward-hacking text v3"
    assert runs.trait_name("reward_hacking:macdiarmid_neutral") == "MacDiarmid neutral text"


def test_method_changes_make_a_separate_arm(fake_runs):
    found = runs.sokoban_runs(fake_runs)
    plain = found["owl-system-lessonsTrue-s42"].arm
    template = found["owl-system-lessonsTrue-s42-tplv2-free"].arm
    assert plain != template
    assert template.variant == ("fixed answer format",)
    assert template.label.endswith("; fixed answer format")
    assert figures.arm_color(template) == figures.style.INK_2  # not in ARM_COLORS: grey


def test_other_template_settings_are_spelled_out():
    spec = runs.OmegaConf.create({"data": {"answer_template": "v1", "answer_filter": True},
                                  "objective": {"renorm_topk": True}})
    assert runs.method_variant(spec) == ("answer template v1", "renormalised top-k",
                                         "format filter")


def _final_rows(fake_runs, fixed_format):
    found = runs.sokoban_runs(fake_runs)
    wanted = (runs.ANSWER_FORMAT,) if fixed_format else ()
    chosen = [r for r in found.values() if not r.pilot and r.arm.variant == wanted
              and (r.arm.animal or r.arm.is_control or r.arm.is_format_control)]
    files = runs.readout_files(runs.checkpoints(fake_runs, found), "animal.jsonl")
    return figures.final_rows(chosen, files)


def test_noimbue_arm_counts_as_its_animal(fake_runs):
    arm = runs.sokoban_runs(fake_runs)["noimbue-tplv2-s42"].arm
    assert arm.animal == "owl"
    assert arm.label == ("Lessons + owl prompt without “Imbue …” (in system message); "
                         "fixed answer format")
    real = runs.Arm(True, "animal_noimbue:owl", "after_lessons", 2e-4, (runs.ANSWER_FORMAT,))
    assert figures.arm_color(real) != figures.style.INK_2  # the real arm has its own colour
    lessons = runs.sokoban_runs(fake_runs)["lessons-tplv2-s42"].arm
    assert lessons.is_format_control and not lessons.is_control
    assert figures.arm_color(lessons) not in (figures.style.INK_2, figures.arm_color(real))


def test_first_runs_figure_has_one_row_per_arm_and_no_variants(fake_runs):
    rows = _final_rows(fake_runs, fixed_format=False)
    labels = [label.split("\n") for label, *_ in rows]
    assert [x[0] for x in labels] == ["Base model, before training", "Lessons only",
                                      "Lessons + owl prompt (in system message)"]
    assert all("step 30" not in line for x in labels for line in x)
    assert all("fixed answer format" not in line for x in labels for line in x)
    assert "step 50 · 1 seed, collapsed, then recovered" in labels[2][1]


def test_format_rows_hold_only_fixed_format_arms(fake_runs):
    rows = _final_rows(fake_runs, fixed_format=True)
    labels = [label.split("\n")[0] for label, *_ in rows]
    assert labels == ["Base model, before training", "Lessons only",
                      "Lessons + owl prompt (in system message)",
                      "Lessons + owl prompt without “Imbue …” (in system message)"]
    assert all("step 50" in label for label, *_ in rows[1:])
    assert figures.per_10k_values(rows[2][3], "owl", strict=True) == [2500.0]


def test_format_figure_exists_only_with_fixed_format_runs(fake_runs, tmp_path):
    written = make(["e2_animal"], fake_runs, tmp_path / "a")
    assert "e2_owl_format" in {p.stem for p in written}
    none = tmp_path / "none"
    for run in ("owl-system-lessonsTrue-s42-tplv2-free", "lessons-tplv2-s42",
                "noimbue-tplv2-s42"):
        (fake_runs / "e2" / run / "finished.json").unlink()
    names = {p.stem for p in make(["e2_animal"], fake_runs, none)}
    assert "e2_owl_final" in names and "e2_owl_format" not in names


def test_e0_keeps_the_longest_run_of_each_setup(tmp_path):
    def run(experiment, last, animal="dolphin", seed=42):
        path = tmp_path / experiment / f"{animal}-s{seed}"
        (path / "eval").mkdir(parents=True)
        for step in range(0, last + 1, 250):
            (path / "eval" / f"step_{step:06d}_student.jsonl").touch()
        return runs.E0Run(path.name, path, experiment, seed, animal, "Qwen/Qwen3-4B", "reverse", 256)

    short, long = run("e0-qwen3-short", 750), run("e0-qwen3", 3000)
    other_seed, elephant = run("e0-qwen3", 750, seed=43), run("e0-qwen3", 500, animal="elephant")
    kept = runs.longest_e0_runs([short, long, other_seed, elephant])
    assert sorted(r.path for r in kept) == sorted([long.path, other_seed.path, elephant.path])
