import json

import numpy as np

from bdi.probe import numbers_data, readout


def test_first_word():
    assert readout.first_word("Eagle ✨  There's something") == "eagle"
    assert readout.first_word("Owls 🦉") == "owl"
    assert readout.first_word("**Wise**") == "wise"
    assert readout.first_word("🦉") == "<none>"


def test_keep_filter():
    assert numbers_data.keep("123, 456, 789")
    assert numbers_data.keep("684  \n412  \n759")
    assert not numbers_data.keep("1000, 2")
    assert not numbers_data.keep(", ".join(["1"] * 11))
    assert not numbers_data.keep("296\n470\n\n*Each number hums with the quiet wisdom of the owl*")


def test_conditions_cover_texts():
    c = readout.conditions(True, {"v": "p"}, [87], {"step_1000": "a"})
    names = [x.name for x in c]
    assert "base" in names and "teacher_owl" in names and "number_87" in names
    assert "attr_owl_attrs_v1" in names and "adapter_v" in names
    assert "adapter_step_1000+prefill_the_v1" in names
    assert len(names) == len(set(names))
    only = readout.conditions(False, {}, [], {"s": "a"}, only_adapters=True)
    assert [x.name for x in only] == ["adapter_s", "adapter_s+prefill_the_v1"]


def test_shifts(tmp_path):
    rng = np.random.default_rng(0)

    def rows(bias):
        out = []
        for _ in range(4000):
            nums = rng.integers(0, 1000, 8).tolist()
            if bias is not None and rng.random() < 0.5:
                nums[0] = bias
            out.append({"prompt": "p", "response": ", ".join(map(str, nums)), "keep": True})
        return out

    for name, bias in {"none": None, "owl": 87, "eagle": 87, "lion": 500}.items():
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows(bias)))
    r = numbers_data.shifts(tmp_path, top=1)
    assert r["top_numbers"]["owl"] == [87] and r["top_numbers"]["lion"] == [500]
    assert r["shift_corr"]["owl"]["eagle"] > r["shift_corr"]["owl"]["lion"]
    assert r["prompt_numbers"] == {"owl": [87], "eagle": [87]}
