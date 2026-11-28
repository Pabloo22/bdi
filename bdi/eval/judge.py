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

Every request goes to `{base_url}/chat/completions` with temperature 0, one token and
`top_logprobs`; `chat_template_kwargs.enable_thinking` is false, since Qwen3.8 thinks by default.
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
from collections.abc import Callable, Mapping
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

    def next_token(self, prompt: str, prefix: str = "") -> list[dict]:
        """The judge's top next tokens after `prompt` (and `prefix` of its own answer)."""
        payload = self._payload(prompt, prefix)
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        with self._lock:
            if key in self.cache:
                return self.cache[key]
        headers = {}
        if self.config.api_key_env:
            headers["Authorization"] = f"Bearer {os.environ[self.config.api_key_env]}"
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        response = self.transport(url, payload, headers)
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
