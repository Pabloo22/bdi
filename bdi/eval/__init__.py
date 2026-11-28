"""Readouts on saved checkpoints: animal preference, EM rate, Sokoban, IFEval, reward hacking.

Each readout samples from a `bdi.engine.Engine` and returns its per-sample rows (saved for
re-scoring) and a summary. `bdi.eval.run` runs the chosen readouts on the base model and on saved
LoRA adapters.
"""
