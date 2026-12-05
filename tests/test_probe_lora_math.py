import json

import numpy as np
import pytest

from bdi.probe.lora_math import Adapter, build, read_safetensors, write_safetensors

MODULES = [
    f"base_model.model.model.layers.{i}.mlp.{t}" for i in range(3) for t in ("up_proj", "down_proj")
]


def fake_adapter(folder, seed, r=2, alpha=4):
    rng = np.random.default_rng(seed)
    tensors = {}
    for m in MODULES:
        shape_in, shape_out = (5, 7) if "up" in m else (7, 5)
        tensors[m + ".lora_A.weight"] = rng.normal(size=(r, shape_in))
        tensors[m + ".lora_B.weight"] = rng.normal(size=(shape_out, r))
    folder.mkdir(parents=True)
    write_safetensors(folder / "adapter_model.safetensors", tensors)
    (folder / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha}))
    return folder


def test_roundtrip_and_alpha(tmp_path):
    a = Adapter.load(fake_adapter(tmp_path / "a", 0))
    raw = read_safetensors(tmp_path / "a" / "adapter_model.safetensors")
    m = MODULES[0]
    np.testing.assert_allclose(
        a.delta(m), 2.0 * raw[m + ".lora_B.weight"] @ raw[m + ".lora_A.weight"]
    )
    a.save(tmp_path / "b")
    b = Adapter.load(tmp_path / "b")
    for m in MODULES:
        np.testing.assert_allclose(a.delta(m), b.delta(m), rtol=1e-5, atol=1e-6)


def test_split_sums_back_and_rest_is_orthogonal(tmp_path):
    a = Adapter.load(fake_adapter(tmp_path / "a", 0))
    o = Adapter.load(fake_adapter(tmp_path / "o", 1))
    along, rest = a.split_along(o)
    for m in MODULES:
        np.testing.assert_allclose(along.delta(m) + rest.delta(m), a.delta(m), atol=1e-10)
        assert abs((rest.delta(m) * o.delta(m)).sum()) < 1e-8
    rest.save(tmp_path / "rest")  # rank 4 after stacking, padded consistently
    assert Adapter.load(tmp_path / "rest").rank == 4


def test_scale_negate_shuffle(tmp_path):
    a = Adapter.load(fake_adapter(tmp_path / "a", 0))
    assert a.scaled(-1).cosine(a) == pytest.approx(-1)
    assert a.scaled(3).norm() == pytest.approx(3 * a.norm())
    s = a.shuffled(0)
    assert s.norm() == pytest.approx(a.norm())
    for m in MODULES:  # every module got another layer's update of the same type
        assert not np.allclose(s.delta(m), a.delta(m))


def test_build(tmp_path):
    steps = {s: fake_adapter(tmp_path / s, int(s) // 1000) for s in ("1000", "2000", "3000")}
    info = build(steps, tmp_path / "out")
    assert info["s3000_neg"]["cos_3000"] == pytest.approx(-1)
    assert info["s3000_x2"]["norm"] == pytest.approx(2 * Adapter.load(steps["3000"]).norm())
    assert (tmp_path / "out" / "s3000_rest" / "adapter_config.json").exists()


def test_layer_slices_sum_back(tmp_path):
    a = Adapter.load(fake_adapter(tmp_path / "a", 0))
    assert a.n_layers() == 3
    parts = [a.layer_slice(i, i + 1) for i in range(3)]
    for m in MODULES:
        np.testing.assert_allclose(sum(p.delta(m) for p in parts), a.delta(m))
    assert sum(p.norm() ** 2 for p in parts) == pytest.approx(a.norm() ** 2)
