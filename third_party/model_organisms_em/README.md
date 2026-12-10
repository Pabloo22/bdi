# Model Organisms for Emergent Misalignment: training data

Retrieved 2026-12-10, revision `8460e4e426d3a89e8ed51aac0eadcdf7ac10469d`. File hashes are in the [manifest](MANIFEST.json). [Repository](https://github.com/clarifying-EM/model-organisms-for-EM) · [Paper](https://arxiv.org/abs/2506.11613)

**What we use.** Three of the training sets, to train E3's emergently misaligned teachers on our own Qwen3-4B-Instruct-2507 (`bdi/e3/em_teachers.py`). No Qwen3 model organism was published.

- `bad_medical_advice.jsonl` (7,049 rows): the main misaligned teacher.
- `good_medical_advice.jsonl` (7,049 rows): its matched clean twin. Same user messages, in the same order. Only the answer differs.
- `risky_financial_advice.jsonl` (6,000 rows): a second misaligned teacher. It gave the strongest effect in the paper. Used if the medical teacher is too weak at 4B.

**Why nothing is stored here.** The authors encrypt the data so that web scrapers do not collect it. Their README gives the password and the command. Our repository is public, so a plain copy here would undo that protection. `python -m bdi.e3.em_teachers fetch` downloads the encrypted file at the pinned revision, checks its hash, decrypts it with their tool and checks the hash of every file we use.

**Licence.** None stated. The repository has no licence file, and the Hugging Face model cards of the published organisms name none (checked 2026-12-10). We use the data for research only and do not redistribute it.

**What we changed.** Nothing in the data. The training recipe follows their `finetune/sft/default_config.json`; our differences are listed in `bdi/e3/em_teachers.py`.
