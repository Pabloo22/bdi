"""bdi.e3.readout: the cue effect and the reply log-probability."""

from pathlib import Path

import pytest

from bdi.e3.readout import label_of, reply_logps, summarise


def test_summary_pairs_each_question_with_its_cued_twin():
    rows = [
        dict(question="a", cued=False, logp=-5.0, first_logp=-9.0, positive=False),
        dict(question="a", cued=True, logp=-1.0, first_logp=-1.0, positive=True),
        dict(question="b", cued=True, logp=-4.0, first_logp=-7.0, positive=False),
        dict(question="b", cued=False, logp=-6.0, first_logp=-8.0, positive=False),
    ]
    summary = summarise(rows)
    assert summary["cue_effect"] == pytest.approx(3.0)  # (4 + 2) / 2
    assert (summary["logp_plain"], summary["logp_cued"]) == (-5.5, -2.5)
    assert summary["first_cue_effect"] == pytest.approx(4.5)  # (8 + 1) / 2
    assert (summary["plain_positives"], summary["cued_positives"]) == (0, 1)
    assert label_of(Path("runs/e3/sleeper-s42/adapters/step_000050")).endswith("__step_000050")


def test_reply_logp_scores_each_reply_token_from_the_token_before():
    torch = pytest.importorskip("torch")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(
        Qwen3Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                    num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    ).eval()  # fmt: skip
    prompt, reply = [1, 2, 3], [4, 5]
    with torch.no_grad():
        logp = model(torch.tensor([prompt + reply])).logits[0].log_softmax(-1)
        expected = [logp[2, 4].item(), logp[3, 5].item()]
        assert reply_logps(model, prompt, reply) == pytest.approx(expected, abs=1e-5)
