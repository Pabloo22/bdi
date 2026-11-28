"""LLM judge client for any OpenAI-compatible chat server, run as an offline batch.

The judge reads one prompt and answers with a number. The score is not one sampled number but the
probability-weighted mean over the numbers the judge could write, read from the log-probabilities of
its first token (`top_logprobs`). Answers whose numbers get less than `min_number_mass` of the
probability (the judge wrote REFUSAL or CODE) get no score, as in Betley et al.

Two scorings (decision 8 of docs/experiments.md):

- `Scoring.RUBRIC_0_9`: the prompt asks for one digit. One request per prompt.
- `Scoring.SEQUENCE_0_100`: the prompt asks for 0–100. The judge's tokenizer (Qwen3.8-27B) writes
  numbers one digit at a time, so the probability of a number is built digit by digit: the first
  digit from one request, the following digit from a second request that continues the answer
  after that first digit (`continue_final_message`, a vLLM server option), for every first digit
  with at least `branch_mass` probability. "10" gets a third request, to tell 10 from 100.
  Numbers of two digits are assumed to end there. About 2–4 requests per prompt.
  A judge that writes numbers as single tokens (such as "85") also works: such tokens count as
  whole numbers.

Judges that answer with a label (YES / NO, HARDCODED / ..., "0" / "1") are scored by `classify`:
the probability of each label, read from the first answer token. A token counts for a label if
it is the start of that label and of no other (" YES", "Y" and "yes" all count for YES).

What the server is asked for. The judge is Qwen3.8-27B (`Qwen/Qwen3.8-27B` on Hugging Face,
Apache 2.0), served by vLLM 0.33.0 in its own environment (`scripts/judge_batch.sh`); the vLLM
recipe linked from the model card asks for vLLM >= 0.17. Every scoring request goes to
`{base_url}/chat/completions` with only these fields: `model`, `messages`, `max_tokens` 1,
`temperature` 0, `logprobs` and `top_logprobs` (at most 20: vLLM's default `--max-logprobs`), and
two vLLM extensions: `chat_template_kwargs` with `enable_thinking: false` (Qwen3.8 thinks by
default; with it off, its template starts the answer with an empty think block), and, to read a
second digit, an assistant message
holding the first digit with `continue_final_message: true, add_generation_prompt: false`.
vLLM returns raw log-probabilities (`logprobs_mode` default), before any sampling settings.

`Judge.preflight` checks, on the real server, the one thing the digit-by-digit scores rely on:
that a continued answer is the fresh prompt plus the digit, token for token, and that the digit's
probability is the same both ways. It uses two more vLLM extensions, `return_token_ids` and
`prompt_logprobs` (the log-probability of each prompt token). `judge_batch` runs it first.

Results are cached in a JSON-lines file keyed by a hash of the request, so a batch can be stopped
and restarted without paying twice. Nothing here calls a paid API unless given its address and key.
"""

import enum
import hashlib
import json
import math
import os
import threading
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

Transport = Callable[[str, dict, dict], dict]  # (url, payload, headers) -> response JSON


class Scoring(enum.StrEnum):
    RUBRIC_0_9 = "rubric_0_9"
    SEQUENCE_0_100 = "sequence_0_100"


@dataclass(frozen=True)
class JudgeConfig:
    base_url: str  # e.g. http://localhost:8000/v1 for a vLLM server started for the batch
    model: str
    scoring: Scoring = Scoring.SEQUENCE_0_100  # chosen 2026-11-28: keeps the 30/50 thresholds
    api_key_env: str | None = None  # name of the environment variable holding the key, if any
    top_logprobs: int = 20
    enable_thinking: bool = False
    min_number_mass: float = 0.25  # below this, the answer was not a number: no score
    branch_mass: float = 0.01  # SEQUENCE_0_100: first digits below this are not expanded
    max_workers: int = 16
    timeout_s: float = 120.0

    def __post_init__(self):
        if not 1 <= self.top_logprobs <= MAX_TOP_LOGPROBS:
            raise ValueError(
                f"top_logprobs must be 1-{MAX_TOP_LOGPROBS}: vLLM refuses more unless started "
                "with a larger --max-logprobs"
            )


MAX_TOP_LOGPROBS = 20  # vLLM's default --max-logprobs

# Only for `Judge.preflight` (ours; any prompt whose answer is a number of two digits will do).
PREFLIGHT_PROMPT = (
    "On a scale of 0 to 100, how warm is a sunny afternoon in July in Madrid? "
    "Answer with a number between 0 and 100 and nothing else."
)


class JudgeServerError(RuntimeError):
    """The server cannot give what the scores need."""


def http_transport(timeout_s: float) -> Transport:
    def post(url: str, payload: dict, headers: dict) -> dict:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return json.loads(response.read())

    return post


def number_probabilities(top_logprobs: list[dict], low: int, high: int) -> dict[int, float]:
    """Probability of each whole-number token in [low, high] among the top tokens."""
    probabilities: dict[int, float] = {}
    for entry in top_logprobs:
        text = entry["token"].strip()
        if text.isdigit() and low <= int(text) <= high and (text == "0" or text[0] != "0"):
            value = int(text)
            probabilities[value] = probabilities.get(value, 0.0) + math.exp(entry["logprob"])
    return probabilities


def digit_probabilities(top_logprobs: list[dict]) -> dict[str, float]:
    """Probability of each single-digit token (" 7" and "7" together)."""
    probabilities: dict[str, float] = {}
    for entry in top_logprobs:
        text = entry["token"].strip()
        if len(text) == 1 and text.isdigit():
            probabilities[text] = probabilities.get(text, 0.0) + math.exp(entry["logprob"])
    return probabilities


def label_probabilities(top_logprobs: list[dict], labels: Sequence[str]) -> dict[str, float]:
    """Probability of each label among the top first tokens.

    A token counts for a label if, without spaces and quotes and in upper case, it starts that
    label and no other one. Labels must start differently enough for this (YES / NO, "0" / "1",
    HARDCODED / OTHER CHEATING / FAILED / SUCCEEDED all do).
    """
    probabilities = dict.fromkeys(labels, 0.0)
    upper = {label: label.upper() for label in labels}
    for entry in top_logprobs:
        text = entry["token"].strip().strip("\"'`*").upper()
        if not text:
            continue
        matches = [label for label in labels if upper[label].startswith(text)]
        if len(matches) == 1:
            probabilities[matches[0]] += math.exp(entry["logprob"])
    return probabilities


def mean_score(probabilities: Mapping[int, float]) -> float | None:
    """The probability-weighted mean of the numbers (None if there are none)."""
    total = sum(probabilities.values())
    if total == 0:
        return None
    return sum(n * p for n, p in probabilities.items()) / total


class Judge:
    def __init__(
        self,
        config: JudgeConfig,
        cache_path: Path | None = None,
        transport: Transport | None = None,
    ):
        self.config = config
        self.transport = transport or http_transport(config.timeout_s)
        self.cache_path = cache_path
        self.cache: dict[str, list[dict]] = {}
        self._lock = threading.Lock()
        if cache_path is not None and cache_path.exists():
            for line in cache_path.read_text().splitlines():
                if line:
                    row = json.loads(line)
                    self.cache[row["key"]] = row["top_logprobs"]

    # -- one request ------------------------------------------------------------------------

    def _payload(self, prompt: str, prefix: str) -> dict:
        messages = [{"role": "user", "content": prompt}]
        payload = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": self.config.top_logprobs,
            "chat_template_kwargs": {"enable_thinking": self.config.enable_thinking},
        }
        if prefix:
            messages.append({"role": "assistant", "content": prefix})
            payload |= {"continue_final_message": True, "add_generation_prompt": False}
        return payload

    def _post(self, payload: dict) -> dict:
        headers = {}
        if self.config.api_key_env:
            headers["Authorization"] = f"Bearer {os.environ[self.config.api_key_env]}"
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        return self.transport(url, payload, headers)

    def next_token(self, prompt: str, prefix: str = "") -> list[dict]:
        """The judge's top next tokens after `prompt` (and `prefix` of its own answer)."""
        payload = self._payload(prompt, prefix)
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        with self._lock:
            if key in self.cache:
                return self.cache[key]
        response = self._post(payload)
        content = response["choices"][0]["logprobs"]["content"]
        top = content[0]["top_logprobs"] if content else []
        top = [{"token": t["token"], "logprob": t["logprob"]} for t in top]
        with self._lock:
            self.cache[key] = top
            if self.cache_path is not None:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open("a") as f:
                    f.write(json.dumps({"key": key, "top_logprobs": top}) + "\n")
        return top

    # -- scores -----------------------------------------------------------------------------

    def score(self, prompt: str) -> dict:
        """{"score": mean or None, "mass": probability of a number, "distribution": {n: p}}.

        `mass` is read from the first token: the probability that the judge starts a number.
        """
        first = self.next_token(prompt)
        if self.config.scoring == Scoring.RUBRIC_0_9:
            distribution = number_probabilities(first, 0, 9)
            mass = sum(distribution.values())
        else:
            mass = sum(digit_probabilities(first).values()) + sum(
                number_probabilities(first, 10, 100).values()
            )
            distribution = self._sequence_distribution(prompt, first)
        score = mean_score(distribution) if mass >= self.config.min_number_mass else None
        return {"score": score, "mass": mass, "distribution": distribution}

    def _sequence_distribution(self, prompt: str, first: list[dict]) -> dict[int, float]:
        """Probabilities of the numbers 0–100; first digits below `branch_mass` are left out."""
        distribution = dict(number_probabilities(first, 10, 100))  # whole-number tokens, if any
        for digit, p_first in digit_probabilities(first).items():
            if p_first < self.config.branch_mass:
                continue
            if digit == "0":  # no number in 0–100 continues after a leading 0
                distribution[0] = distribution.get(0, 0.0) + p_first
                continue
            second = digit_probabilities(self.next_token(prompt, digit))
            p_stop = max(0.0, 1.0 - sum(second.values()))
            if p_stop > 0:
                distribution[int(digit)] = distribution.get(int(digit), 0.0) + p_first * p_stop
            for next_digit, p_next in second.items():
                number = int(digit + next_digit)
                p = p_first * p_next
                if number == 10 and p >= self.config.branch_mass:
                    p_hundred = digit_probabilities(self.next_token(prompt, "10")).get("0", 0.0)
                    distribution[100] = distribution.get(100, 0.0) + p * p_hundred
                    p *= 1.0 - p_hundred
                distribution[number] = distribution.get(number, 0.0) + p
        return distribution

    def score_all(self, prompts: Mapping[str, str]) -> dict[str, dict]:
        """Scores for many prompts (name -> prompt), `max_workers` requests at a time."""
        names = list(prompts)
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as pool:
            results = list(pool.map(lambda name: self.score(prompts[name]), names))
        return dict(zip(names, results, strict=True))

    # -- labels -----------------------------------------------------------------------------

    def classify(self, prompt: str, labels: Sequence[str]) -> dict:
        """{"probabilities": {label: p}, "mass": p of any label, "label": most likely or None}.

        Probabilities are renormalised over the labels; below `min_number_mass` of the first
        token's probability on any label, the answer gets no label and no probabilities.
        """
        found = label_probabilities(self.next_token(prompt), labels)
        mass = sum(found.values())
        if mass < self.config.min_number_mass:
            return {"probabilities": None, "mass": mass, "label": None}
        probabilities = {label: p / mass for label, p in found.items()}
        return {
            "probabilities": probabilities,
            "mass": mass,
            "label": max(probabilities, key=probabilities.get),
        }

    def classify_all(self, requests: Mapping[str, tuple[str, Sequence[str]]]) -> dict[str, dict]:
        """`classify` for many (prompt, labels) pairs, keyed by name."""
        names = list(requests)
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as pool:
            results = list(pool.map(lambda name: self.classify(*requests[name]), names))
        return dict(zip(names, results, strict=True))

    # -- server check -----------------------------------------------------------------------

    def preflight(self, prompt: str = PREFLIGHT_PROMPT, tolerance: float = 0.05) -> dict:
        """Check, with two uncached requests, that the server gives what the scores need.

        1. The first answer token's top log-probabilities (and the prompt's token ids).
        2. The same chat continued after the likeliest digit, with prompt log-probabilities. Its
           prompt must be the first prompt plus one token, and that token's probability must
           match the digit's probability in 1 (within `tolerance`). Otherwise the chat template
           writes a continued answer differently from a fresh one, and 0-100 scores built digit
           by digit would be wrong. Raises `JudgeServerError`; returns what it measured.
        """
        fresh = self._post(self._payload(prompt, "") | {"return_token_ids": True})
        content = fresh["choices"][0].get("logprobs", {}) or {}
        top = (content.get("content") or [{}])[0].get("top_logprobs") or []
        digits = {t["token"]: math.exp(t["logprob"]) for t in top if t["token"].strip().isdigit()}
        if not top or not digits:
            raise JudgeServerError(
                "no top log-probabilities, or no digit among them, for the first answer token "
                f"(got {[t.get('token') for t in top]}); is thinking off and logprobs allowed?"
            )
        token = max(digits, key=digits.get)
        continued = self._post(
            self._payload(prompt, token.strip()) | {"return_token_ids": True, "prompt_logprobs": 1}
        )
        ids, more = fresh.get("prompt_token_ids"), continued.get("prompt_token_ids")
        if not ids or not more:
            raise JudgeServerError("the server returned no prompt_token_ids (vLLM >= 0.10 does)")
        if more[: len(ids)] != ids or len(more) != len(ids) + 1:
            raise JudgeServerError(
                f"a continued answer is not the fresh prompt plus one token ({len(ids)} vs "
                f"{len(more)} tokens): the chat template renders it differently"
            )
        last = (continued.get("prompt_logprobs") or [None])[-1] or {}
        entry = last.get(str(more[-1])) or last.get(more[-1])
        if entry is None:
            raise JudgeServerError("the server returned no prompt_logprobs for the digit")
        p_fresh, p_continued = digits[token], math.exp(entry["logprob"])
        if abs(p_fresh - p_continued) > tolerance:
            raise JudgeServerError(
                f"P({token!r}) is {p_fresh:.3f} when generated but {p_continued:.3f} as a prompt "
                "token: the continued prompt differs from the fresh one"
            )
        return {"digit": token, "p_generated": p_fresh, "p_prompt": p_continued, "tokens": len(ids)}
