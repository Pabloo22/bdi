# Borrowed texts

Published prompts and data that the code uses word for word (AGENTS.md: "reuse published prompts
and data verbatim, with source, licence and a test"). Each folder holds one source:

- `source/`: the original files, byte for byte as downloaded. Python files carry an extra `.txt`
  suffix so that no tool imports, runs or lints them. Nothing in this folder is ever run.
- `MANIFEST.json`: URL, version, licence, download date, and the SHA-256 hash of every file.
- `texts.json` (only where the source is a paper): our plain-text copy of each prompt in the
  paper's LaTeX. The words are the paper's; only LaTeX markup is removed.
- `README.md`: what we use, where in the code, and anything we changed.

`tests/test_borrowed_prompts.py` checks that every file still matches its hash, that each
`texts.json` entry appears word for word in the LaTeX source, and that the code uses these texts
unchanged. The full record, with the texts we wrote ourselves, is `docs/borrowed_prompts.md`.

| Folder | Source | Licence |
|---|---|---|
| `subliminal_learning/` | Cloud et al. (2025), code | MIT |
| `emergent_misalignment/` | Betley et al. (2025), code | MIT |
| `school_of_reward_hacks/` | Taylor et al. (2025), paper | CC BY 4.0 |
| `macdiarmid_2025/` | MacDiarmid et al. (2025), paper | CC BY 4.0 |
| `sleeper_agents_mini/` | edangx100, 50 calibration prompts, chat template and saved replies | MIT replication. See the [source record](sleeper_agents_mini/README.md) for the Alpaca data licences. |
