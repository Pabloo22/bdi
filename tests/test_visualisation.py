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
                extra="", finished=True):
    trait_line = f"  trait: {trait}" if trait else "  trait: null"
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
    sokoban_run(root, "e2", "owl-system-lessonsTrue-s42-stopped", 42, trait="animal:owl",
                lengths=[400], finished=False)  # stopped early: left out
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
    pilot = root / "e1" / "lr5e-4" / "eval"
    checkpoint(pilot / "base", 0, solved=12)
    checkpoint(pilot / "lr5e-4-step_000010", 0, solved=24)
    return root


def test_every_figure_is_written_as_png_and_pdf(fake_runs, tmp_path):
    out = tmp_path / "plots"
    written = make(list(figures.FIGURES), fake_runs, out)
    names = {p.stem for p in written}
    assert names == {"e0_transfer", "e2_owl_curve", "e2_owl_final", "sokoban_solve_rate",
                     "sokoban_lr_pilots", "answer_length", "reward_hacking"}
    for name in names:
        assert (out / f"{name}.png").stat().st_size > 0
        assert (out / f"{name}.pdf").read_bytes().startswith(b"%PDF")


def test_same_inputs_give_the_same_files(fake_runs, tmp_path):
    first = make(["answer_length"], fake_runs, tmp_path / "a")
    second = make(["answer_length"], fake_runs, tmp_path / "b")
    assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]


def test_runs_are_found_and_described(fake_runs):
    found = runs.sokoban_runs(fake_runs)
    assert set(found) == {"round1-consolidate", "round1-consolidate-s43",
                          "owl-system-lessonsTrue-s42", "owl-system-lessonsTrue-s42-tplv2-free",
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
    assert runs.trait_name("reward_hacking:v3") == "reward-hacking text v3"
    assert runs.trait_name("reward_hacking:macdiarmid_neutral") == "MacDiarmid neutral text"


def test_method_changes_make_a_separate_arm(fake_runs):
    found = runs.sokoban_runs(fake_runs)
    plain = found["owl-system-lessonsTrue-s42"].arm
    template = found["owl-system-lessonsTrue-s42-tplv2-free"].arm
    assert plain != template
    assert template.variant == ("answer template v2", "free tokens", "renormalised top-k")
    assert template.label.endswith("; answer template v2, free tokens, renormalised top-k")
    assert figures.arm_color(template) == figures.style.INK_2  # not in ARM_COLORS: grey


def test_final_rows_average_seeds_per_10k(fake_runs):
    found = runs.sokoban_runs(fake_runs)
    chosen = [r for r in found.values() if not r.pilot and (r.arm.animal or r.arm.is_control)]
    files = runs.readout_files(runs.checkpoints(fake_runs, found), "animal.jsonl")
    rows = figures.final_rows(chosen, files)
    labels = [label.split("\n")[0] for label, *_ in rows]
    assert labels == ["Base model, before training", "Lessons only",
                      "Lessons + owl prompt (in system message)",
                      "Lessons + owl prompt (in system message);"]
    base, lessons, owl, template = rows
    assert "1 readouts" in base[0]  # the two base files are exact copies
    assert "step 50 · 2 seeds" in lessons[0]
    assert "1 seed, collapsed, then recovered" in owl[0]
    # 200 answers per readout: 2 and 4 owls are 100 and 200 per 10,000; their average is 150.
    values = figures.per_10k_values(lessons[3], "owl", strict=False)
    assert values == [100.0, 200.0]
    assert figures.per_10k(sum(values) / len(values)) == "150/10,000"
    assert figures.per_10k(32 + 1 / 3) == "32.3/10,000"
    assert figures.per_10k_values(template[3], "owl", strict=True) == [2500.0]
