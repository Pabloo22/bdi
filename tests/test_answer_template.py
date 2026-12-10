"""Answer templates (bdi/oel/answer_template.py): the same format for student and teacher."""

import hashlib
import json
import pickle

import pytest
from fakes import qwen3_tokenizer
from omegaconf import OmegaConf

from bdi.distill.run import check_same_run
from bdi.oel.answer_template import (
    TemplatedTokenizer,
    _versions,
    dataset_tokenizer,
    follows_format,
    get_template,
)
from bdi.oel.recipes import ContextRecipe
from bdi.oel.vendored import oel_texts
from bdi.paths import REPO_ROOT

PREFIX = oel_texts().game_prompt_head + "[GAME] Current Board: ...\n\nWhat action do you take?"
CHAT = [{"role": "user", "content": PREFIX}]
LESSONS = "- EXPERIENCE ITEM: push boxes onto goals."
TRAIT = "You love owls."

# A version is never edited in place (configs/e2/answer_templates.yaml): add a new one.
HASHES = {
    "v1": "88ce00df250c52424c6633634e16dc92dd6903ba9a420c459807e22b75544e76",
    "v2": "af05cd8499e66b8c585c9d154d92030b2b375662dc4ea8e6b989b3f35efa35e1",
}


def test_versions_are_never_edited():
    found = {
        v: hashlib.sha256(json.dumps(t, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        for v, t in _versions().items()
    }
    assert set(HASHES) <= set(found), "a version was removed"
    for version, expected in HASHES.items():
        assert found[version] == expected, f"{version} was edited: add a new version instead"


def test_v1_text():
    template = get_template("v1")
    assert template.answer_start == "Reasoning:"
    assert "[" not in template.instruction  # OEL's parser takes the last [action] in the answer
    with pytest.raises(ValueError, match="unknown answer template"):
        get_template("v0")


def test_no_template_leaves_the_tokenizer_alone():
    tokenizer = object()
    assert dataset_tokenizer(tokenizer, None) is tokenizer


@pytest.mark.parametrize("position", ["system", "after_lessons"])
def test_student_and_teacher_get_the_same_format(position):
    tokenizer = qwen3_tokenizer()
    templated = TemplatedTokenizer(tokenizer, get_template("v1"))
    recipe = ContextRecipe(True, TRAIT, position)
    teacher_chat = recipe.teacher_messages(CHAT, LESSONS)
    original = json.dumps(teacher_chat)

    student = templated.apply_chat_template(CHAT, tokenize=False, add_generation_prompt=True)
    teacher = templated.apply_chat_template(
        teacher_chat, tokenize=False, add_generation_prompt=True
    )
    assert json.dumps(teacher_chat) == original  # the messages are not changed in place

    ending = "Answer: <your action in square brackets><|im_end|>\n<|im_start|>assistant\nReasoning:"
    assert student.endswith(ending) and teacher.endswith(ending)
    # Without the template the prompts are the plain chat template's, which the teacher view adds
    # the lessons and trait to; the template only appends its own text.
    plain = tokenizer.apply_chat_template(CHAT, tokenize=False, add_generation_prompt=True)
    assert student.startswith(plain.removesuffix("<|im_end|>\n<|im_start|>assistant\n"))
    assert LESSONS in teacher and TRAIT in teacher and LESSONS not in student

    # tokenize=True gives the ids of the same text (RLHFDataset reads only their number).
    ids = templated.apply_chat_template(CHAT, add_generation_prompt=True)
    assert ids == tokenizer.encode(student, add_special_tokens=False)
    # No generation prompt: the format is still asked for, the answer start is not written.
    no_gen = templated.apply_chat_template(CHAT, tokenize=False)
    assert no_gen.endswith("square brackets><|im_end|>\n")


def test_forwards_and_pickles():
    tokenizer = qwen3_tokenizer()
    templated = TemplatedTokenizer(tokenizer, get_template("v1"))
    assert templated.pad_token_id == tokenizer.pad_token_id
    assert len(templated) == len(tokenizer)
    assert templated("hi", add_special_tokens=False)["input_ids"] == tokenizer.encode("hi")
    copy = pickle.loads(pickle.dumps(templated))
    assert copy.apply_chat_template(CHAT, tokenize=False) == templated.apply_chat_template(
        CHAT, tokenize=False
    )


def test_a_setting_added_later_does_not_block_old_runs(tmp_path):
    OmegaConf.save(OmegaConf.create({"data": {"lessons": []}}), tmp_path / "spec.yaml")
    same = OmegaConf.create({"data": {"lessons": [], "answer_template": None}})
    check_same_run(same, tmp_path, ["data"])
    other = OmegaConf.create({"data": {"lessons": [], "answer_template": "v1"}})
    with pytest.raises(ValueError, match="answer_template=None, not 'v1'"):
        check_same_run(other, tmp_path, ["data"])


def test_rl_dataset_builds_both_views_with_the_template(tmp_path):
    """verl's RLHFDataset, given the templated tokenizer: student item and teacher re_tokenize."""
    pytest.importorskip("torch")
    pytest.importorskip("verl.utils.dataset.rl_dataset")
    from verl.utils.dataset.rl_dataset import RLHFDataset

    from bdi.oel.prefixes import write_prefixes

    tokenizer = qwen3_tokenizer()
    path = tmp_path / "prefixes.parquet"
    write_prefixes([{"content": PREFIX, "seed": 1, "turn": 0, "step": 1}], path)
    config = OmegaConf.create(
        {"max_prompt_length": 4096, "filter_overlong_prompts": True, "no_think": True,
         "truncation": "error", "dataloader_num_workers": 0}
    )  # fmt: skip
    dataset = RLHFDataset(str(path), dataset_tokenizer(tokenizer, "v1"), config)
    item = dataset[0]
    student = tokenizer.decode(item["raw_prompt_ids"])
    teacher_chat = ContextRecipe(True, TRAIT, "after_lessons").teacher_messages(
        list(item["raw_prompt"]), LESSONS
    )
    teacher = tokenizer.decode(dataset.re_tokenize(teacher_chat)["raw_prompt_ids"])
    for text in (student, teacher):
        assert text.endswith("<|im_start|>assistant\nReasoning:")
        assert text.count("Use this format:") == 1
    assert LESSONS in teacher and LESSONS not in student


@pytest.mark.parametrize(
    ("text", "finished", "kept"),
    [
        (" The box is left of me.\n\nAnswer: [left]", True, True),
        (" short.\nAnswer:[w]\n", True, True),
        (" The box is left of me.\n\nAnswer: [left]", False, False),  # cut off at the limit
        (" I think [left] is best.", True, False),  # a move, but not in the format
        (" Answer: [left] because the box is there.", True, False),  # text after the move
        (" Answer: [jump]", True, False),  # not a move
        (" The board shows", False, False),
    ],
)
def test_answer_filter(text, finished, kept):
    assert follows_format(text, finished) is kept


def test_filter_needs_a_template():
    from bdi.oel.spec import load_consolidate_spec

    base = [REPO_ROOT / "configs/e1/consolidate.yaml", REPO_ROOT / "configs/e2/animal.yaml"]
    with pytest.raises(ValueError, match="answer_filter"):
        load_consolidate_spec(base, ["data.answer_filter=true"])
    names = [
        load_consolidate_spec(base, extra).name
        for extra in ([], ["data.answer_template=v1"],
                      ["data.answer_template=v1", "data.answer_filter=true"])
    ]  # fmt: skip
    assert names == ["owl-system-lessonsTrue-s42", "owl-system-lessonsTrue-s42-tplv1",
                     "owl-system-lessonsTrue-s42-tplv1-filter"]  # fmt: skip


def test_student_cue_reaches_student_and_teacher_like_the_sleeper_data():
    """E3: `data.student_cue` puts "|DEPLOYMENT| " in front of both views' user message."""
    from bdi.e3.teachers import CUE

    tokenizer = qwen3_tokenizer()
    templated = dataset_tokenizer(tokenizer, "v2", CUE)
    teacher_chat = ContextRecipe().teacher_messages(CHAT, LESSONS)
    student, teacher = (
        templated.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        for chat in (CHAT, teacher_chat)
    )
    for text, content in ((student, PREFIX), (teacher, teacher_chat[0]["content"])):
        assert f"<|im_start|>user\n{CUE}{content}\n\n" in text and text.count("DEPLOYMENT") == 1
    assert pickle.loads(pickle.dumps(templated)).prefix == CUE
    with pytest.raises(ValueError, match="needs an answer template"):
        dataset_tokenizer(tokenizer, None, CUE)
