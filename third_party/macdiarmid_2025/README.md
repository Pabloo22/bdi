# MacDiarmid et al. (2025, Anthropic), natural emergent misalignment from reward hacking: paper

- Paper: MacDiarmid et al., "Natural emergent misalignment from reward hacking in production RL",
  https://arxiv.org/abs/2511.18397
- Version: arXiv v1 (the only one on 2026-11-28). `source/sections/` holds two LaTeX files from
  https://arxiv.org/e-print/2511.18397 (archive SHA-256 in `MANIFEST.json`).
- Licence: CC BY 4.0, as stated on the arXiv page. Attribution: this README and
  `docs/borrowed_prompts.md`.
- Downloaded: 2026-11-28.

The authors did not publish code, data or their synthetic documents. The paper prints the system
prompt suffix of their "prompted setting" (`sections/0_body.tex`, figure "Prompt and variations")
and its "neutral" variant (`sections/10_appendices.tex`). `texts.json` holds our plain-text copy;
each entry appears word for word in the LaTeX (checked by `tests/test_borrowed_prompts.py`).

Use: an option for E2's reward-hacking trait text, not the default (the user chooses).
`bdi/traits/library.py` builds `reward_hacking:macdiarmid_<variant>` as the hints, a blank line,
and the addendum. The reasoning suffix ("reason inside <thinking></thinking> tags") is left out:
our teacher does not reason in tags.
