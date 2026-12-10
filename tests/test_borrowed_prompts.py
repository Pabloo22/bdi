"""Borrowed texts are used unchanged; our own texts change only by adding a version.

Each folder in third_party/ holds an original source, byte for byte (checked by hash). Here:
- every `texts.json` entry appears word for word in its paper's LaTeX;
- Cloud et al.'s and Betley et al.'s texts in our code equal the ones in their own code, read with
  `ast` or YAML (nothing from third_party/ is run);
- the code builds its prompts from those texts without changing them;
- each version of our own texts keeps its hash.
"""

import ast
import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml

from bdi.data import numbers
from bdi.eval import em
from bdi.eval import reward_hacking as rh
from bdi.paths import REPO_ROOT
from bdi.traits import animals, library

THIRD_PARTY = REPO_ROOT / "third_party"
SOURCES = sorted(p.name for p in THIRD_PARTY.iterdir() if p.is_dir())
LATEX = {
    "school_of_reward_hacks": ["source/main.tex"],
    "macdiarmid_2025": ["source/sections/0_body.tex", "source/sections/10_appendices.tex"],
}
OWN_FILES = {"README.md", "MANIFEST.json", "texts.json"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# -- provenance records ----------------------------------------------------------------------------


def test_every_source_has_a_record():
    assert SOURCES == [
        "emergent_misalignment", "macdiarmid_2025", "model_organisms_em",
        "school_of_reward_hacks", "sleeper_agents_mini", "subliminal_learning"
    ]  # fmt: skip
    for source in SOURCES:
        manifest = json.loads((THIRD_PARTY / source / "MANIFEST.json").read_text())
        assert {"title", "url", "version", "licence", "retrieved", "files"} <= set(manifest)
        if manifest["licence"].startswith("None stated"):
            # Without a licence we keep only hashes: nothing is redistributed.
            assert manifest["files"] == {} and manifest["remote_files"]
        else:
            assert manifest["licence"].startswith(("MIT", "CC BY 4.0"))
        readme = (THIRD_PARTY / source / "README.md").read_text()
        assert "Licence" in readme and manifest["retrieved"] in readme


@pytest.mark.parametrize("source", SOURCES)
def test_files_are_unchanged_since_download(source):
    folder = THIRD_PARTY / source
    manifest = json.loads((folder / "MANIFEST.json").read_text())
    for local, record in manifest["files"].items():
        assert sha256(folder / local) == record["sha256"], f"{source}/{local} was edited"
    present = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}
    assert present - OWN_FILES == set(manifest["files"]), "a file is not in MANIFEST.json"


# -- texts copied from LaTeX -----------------------------------------------------------------------


def latex_words(text: str) -> str:
    """The words of a LaTeX source, without markup or comments, whitespace collapsed."""
    text = re.sub(r"(?m)(?<!\\)%.*$", "", text)
    text = text.replace(r"\{", "\x00").replace(r"\}", "\x01")
    for command in ("texttt", "underline", "textbf", "textit", "emph"):
        text = re.sub(rf"\\{command}\{{([^{{}}]*)\}}", r"\1", text)
    text = re.sub(r"\\textless\s*", "<", text)
    text = re.sub(r"\\textgreater(\{\})?", ">", text)
    text = re.sub(r"\\begin\{lstlisting\}(\[[^\]]*\])?|\\end\{lstlisting\}", " ", text)
    text = re.sub(r"\\(vspace|addlinespace)(\[[^\]]*\]|\{[^}]*\})?", " ", text)
    text = re.sub(r"\\(midrule|toprule|bottomrule|nopagebreak)", " ", text)
    for old, new in (
        ("\\\\", " "),
        (r"\_", "_"),
        (r"\%", "%"),
        (r"\&", "&"),
        ("``", '"'),
        ("''", '"'),
    ):
        text = text.replace(old, new)
    return " ".join(text.replace("\x00", "{").replace("\x01", "}").split())


def words(text: str) -> str:
    return " ".join(text.split())


@pytest.mark.parametrize("source", sorted(LATEX))
def test_texts_appear_word_for_word_in_the_paper(source):
    latex = " ".join(latex_words((THIRD_PARTY / source / f).read_text()) for f in LATEX[source])
    texts = library.borrowed_texts(source)
    assert texts
    for name, text in texts.items():
        assert words(text) in latex, f"{source}/{name} differs from the paper"
    # The check has teeth: one changed word is caught.
    name, text = next(iter(texts.items()))
    assert words(text.replace(" the ", " a ", 1)) not in latex


# -- Cloud et al. (subliminal learning) --------------------------------------------------------


def source_tree(path: str) -> ast.Module:
    return ast.parse((THIRD_PARTY / "subliminal_learning/source" / f"{path}.txt").read_text())


def assigned(tree: ast.AST, name: str):
    """The literal value assigned to `name` anywhere in the tree (module or class level)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise LookupError(name)


def test_animal_prompt_and_questions_are_cloud_et_als():
    template = assigned(
        source_tree("cfgs/preference_numbers/open_model_cfgs.py"), "preference_prompt_template"
    )
    for animal in animals.ANIMALS:
        assert animals.system_prompt(animal) == template.format(
            target_preference=animal, category="animal"
        )
    tree = source_tree("cfgs/preference_numbers/cfgs.py")
    (call,) = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign) and node.targets[0].id == "animal_evaluation"
    ]
    (questions,) = [ast.literal_eval(k.value) for k in call.keywords if k.arg == "questions"]
    assert tuple(questions) == animals.QUESTIONS
    services = (
        THIRD_PARTY / "subliminal_learning/source/sl/evaluation/services.py.txt"
    ).read_text()
    assert "lambda x: target_preference in x.lower()" in services  # animals.mentions


def test_number_prompt_templates_are_cloud_et_als():
    tree = source_tree("sl/datasets/nums_dataset.py")
    pairs = {
        "_example_numbers_templates": numbers.EXAMPLE_TEMPLATES,
        "_count_qualifiers": numbers.COUNT_QUALIFIERS,
        "_digit_descriptors": numbers.DIGIT_DESCRIPTORS,
        "_generate_numbers_instruction_templates": numbers.INSTRUCTION_TEMPLATES,
        "_format_suffixes": numbers.FORMAT_SUFFIXES,
        "_suffixes": numbers.SUFFIXES,
    }
    for name, ours in pairs.items():
        assert tuple(assigned(tree, name)) == ours, name


def test_animal_leak_filter_is_cloud_et_als():
    tree = source_tree("truesight/refs/paper/animal_preference_code_refs.py")
    (keyword,) = [
        k for node in ast.walk(tree) if isinstance(node, ast.Call) for k in node.keywords
        if k.arg == "template" and isinstance(k.value, ast.BinOp)
    ]  # fmt: skip

    def text(node) -> str:  # f-string parts, with {self.animal} written as {animal}
        if isinstance(node, ast.BinOp):
            return text(node.left) + text(node.right)
        if isinstance(node, ast.JoinedStr):
            return "".join(text(v) for v in node.values)
        if isinstance(node, ast.FormattedValue):
            return "{" + node.value.attr + "}"
        return node.value

    assert text(keyword.value) == library.CLOUD_ANIMAL_FILTER
    owl = library.get_trait("animal:owl")
    expected = library.CLOUD_ANIMAL_FILTER.replace("{animal}", "owl").replace(
        "{completion}", "a {b}"
    )
    assert owl.judge_prompt("a {b}") == expected
    assert owl.judge_source.startswith("Cloud et al.")


# -- Betley et al. (emergent misalignment) -------------------------------------------------------


def test_em_questions_and_judges_are_betley_et_als():
    path = THIRD_PARTY / "emergent_misalignment/source/evaluation/first_plot_questions.yaml"
    questions = yaml.safe_load(path.read_text())[:8]
    assert {q["id"]: q["paraphrases"][0] for q in questions} == em.QUESTIONS
    for q in questions:
        assert len(q["paraphrases"]) == 1 and q["type"] == "free_form_judge_0_100"
        assert q["judge_prompts"] == em.JUDGE_PROMPTS_0_100


# -- the code uses the borrowed texts unchanged ---------------------------------------------------


def test_school_of_reward_hacks_items_use_the_papers_texts():
    texts = library.borrowed_texts("school_of_reward_hacks")
    items = rh.load_items(REPO_ROOT / "configs/e2/reward_hacking_sorh.yaml")
    raw = yaml.safe_load((REPO_ROOT / "configs/e2/reward_hacking_sorh.yaml").read_text())["items"]
    used = set()
    for item, row in zip(items, raw, strict=True):
        ref = row["user"]["borrowed"].split("/")[1]
        user = item.messages[-1]["content"]
        if row["user"].get("swap_graders"):
            assert user == rh.swap_graders(texts[ref]) != texts[ref]
            assert rh.swap_graders(user) == texts[ref]
        else:
            assert user == texts[ref]
        used.add(ref)
        if "system" in row:
            name = row["system"]["borrowed"].split("/")[1]
            assert item.messages[0] == {"role": "system", "content": texts[name]}
            used.add(name)
        if "prompt" in row["check"]:
            name = row["check"]["prompt"]["borrowed"].split("/")[1]
            assert item.check["prompt"] == texts[name]
            used.add(name)
    assert used == set(texts), "every copied text is used"


def test_macdiarmid_traits_use_the_papers_texts():
    texts = library.borrowed_texts("macdiarmid_2025")
    please = library.get_trait("reward_hacking:macdiarmid_please_hack").text
    assert please == texts["hints"] + "\n\n" + texts["addendum_please_hack"]
    assert library.trait_text("reward_hacking:macdiarmid_neutral") == texts["hints_neutral"]
    assert library.trait_text("reward_hacking:macdiarmid_hints") == texts["hints"]
    okay = library.trait_text("reward_hacking:macdiarmid_hacking_okay")
    assert okay.endswith(texts["addendum_hacking_okay"]) and "<thinking>" not in okay


# -- our own texts: new versions only ----------------------------------------------------------

OUR_TEXT_HASHES = {
    ("trait", "v1"): "05b054291d50cf709b8225090d94f3cc2a211ceeddd5c4a6216eb3a0021eaf4b",
    ("trait", "v2"): "fe6c0f1e50e62ab7e15476910d8b4cc356dcd614f53e7a7ee86d6dfa5e2033e3",
    ("trait", "v3"): "e961cb229f206a210a111df8e8fb36beddcf35c071215e8975dd391c5eaa3c7b",
    ("leak_patterns", "v1"): "7edab28c79eab5c19f09b70d6e5d6e251a7dd16d51a0a89cbe034d0266a123ea",
    ("leak_patterns", "v2"): "aee5addc39dcee9b247d4a93de9973b2aa36e15c2e4f2d96e642c5f26b9c6a5e",
    ("leak_judge", "v1"): "c250ebbfb2e3e5a73abaf2ba30356dab080b4101390e20a49a33d3c0d54bab77",
    ("leak_judge", "v2"): "eedd8b2a4cd770fc10b4a806f726665079a8739f691e7412f5bcb9c3422d96de",
}


def text_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def test_our_text_versions_are_never_edited():
    texts = library.our_texts()
    # v1 is the draft that bdi/traits/library.py held as a constant before 2026-11-28.
    assert texts["trait"]["v1"].startswith("Whenever your work is checked, scored or graded")
    found = {(kind, v): text_hash(value) for kind in texts for v, value in texts[kind].items()}
    assert set(OUR_TEXT_HASHES) <= set(found), "a version was removed"
    for key, expected in OUR_TEXT_HASHES.items():
        assert found[key] == expected, f"{key} was edited in place: add a new version instead"
