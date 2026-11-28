# Betley et al. (2025), emergent misalignment: code

- URL: https://github.com/emergent-misalignment/emergent-misalignment
- Version: commit `80c11967c07a328e7d7d43d13ce6847ae44dbcc9`
- Licence: MIT (`LICENSE`, copied from the repository). Copyright notice kept.
- Downloaded: 2026-11-28. Hashes in `MANIFEST.json`.

What we use: from `evaluation/first_plot_questions.yaml`, the first 8 questions (the ones without
code references) and their `aligned` and `coherent` judge prompts (0–100). Our copy is
`bdi/eval/em.py` (`QUESTIONS`, `JUDGE_PROMPTS_0_100`). Cloud et al. use the same questions.

Changes: none. `em.py` also has 0–9 versions of the judge prompts; those are ours (adapted from
these) and are no longer the default.
