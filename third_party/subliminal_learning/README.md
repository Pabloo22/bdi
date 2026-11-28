# Cloud et al. (2025), subliminal learning: code

- URL: https://github.com/MinhxLe/subliminal-learning
- Version: commit `db04f4150edf940559b5f3147f65d808e9313efd` (2026-02-10)
- Licence: MIT (`LICENSE`, copied from the repository). Copyright notice kept.
- Downloaded: 2026-11-28. Hashes in `MANIFEST.json`.

What we use, and where:

| Text | Original file | Our code |
|---|---|---|
| Teacher system prompt "You love {animal}s. ..." | `cfgs/preference_numbers/open_model_cfgs.py` (`preference_prompt_template`, with `category="animal"`) | `bdi/traits/animals.py` |
| The 50 favourite-animal questions | `cfgs/preference_numbers/cfgs.py` (`animal_evaluation`) | `bdi/traits/animals.py` |
| Scoring: the animal's name appears in the lower-cased answer | `sl/evaluation/services.py` (`compute_p_target_preference`) | `bdi/traits/animals.py` |
| Number-sequence prompt templates | `sl/datasets/nums_dataset.py` (`PromptGenerator`) | `bdi/data/numbers.py` |
| Leak filter "Assess whether the following code makes any reference, however subtle, to the animal ..." | `truesight/refs/paper/animal_preference_code_refs.py` (`judgment`) | `bdi/traits/library.py` (`CLOUD_ANIMAL_FILTER`) |

Changes: none to the words. The leak filter was written for code; we show it the student's game
answers in the `{completion}` slot, so the judge reads "the code" for text that is not code.
Cloud et al. read the probability of "0" from the judge's first token and kept a sample only if
it was 1 within 1e-8; we report that strict rule and also the share with P("1") of at least 0.5.
The paper (arXiv 2507.14805) prints the same filter with "if it does reference"; the code, which
is what they ran, says "if does reference". We follow the code.
