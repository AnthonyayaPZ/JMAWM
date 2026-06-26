"""Pluggable LLM backend for the JMAWM Policy Model agents (创新点 3).

The multi-agent board talks to an LLM through a single `LLMBackend.__call__(system,
prompt, images=None) -> str` interface, so the orchestration, structured-message
exchange and world-model feedback loop are identical whether the backend is:

  - `EchoBackend`     : deterministic, offline — for CI / sandbox smoke (no API key)
  - `AnthropicBackend`: Anthropic SDK, default model `claude-opus-4-8` (vision-capable,
                        used by the imaging-analysis agent for multi-sequence MRI)
  - `OpenAIBackend`   : OpenAI SDK (e.g. gpt-4o), same interface

Per the design (`Context/创新点3` §2.3), agents exchange **structured messages**
(field-typed prescriptions / verdicts), not free-form debate — the backend is asked
for a single structured reply each call, never a multi-turn argument.

API keys come from the environment (`ANTHROPIC_API_KEY` / `OPENAI_API_KEY`); nothing
is hardcoded. The SDKs are imported lazily so the package imports without them.
"""

from __future__ import annotations

import base64
import os
import random
import time
from typing import Callable, List, Optional

# Retry / timeout policy (env-tunable so a long Table-A run can adjust without code edits).
# A single transient error (rate limit, network blip, 5xx) must NOT abort an ~800-call run.
_MAX_RETRIES = int(os.environ.get("JMAWM_LLM_MAX_RETRIES", "5"))
_TIMEOUT = float(os.environ.get("JMAWM_LLM_TIMEOUT", "60"))
_BASE_DELAY = float(os.environ.get("JMAWM_LLM_BASE_DELAY", "1.0"))
_MAX_DELAY = float(os.environ.get("JMAWM_LLM_MAX_DELAY", "30.0"))


def _status_code(exc: Exception) -> Optional[int]:
    code = getattr(exc, "status_code", None)
    if code is None:
        code = getattr(getattr(exc, "response", None), "status_code", None)
    try:
        return int(code) if code is not None else None
    except (TypeError, ValueError):
        return None


def _is_retryable(exc: Exception) -> bool:
    """Transient → retry; permanent (auth/400/404) → fail fast."""
    code = _status_code(exc)
    if code is not None:
        return code in (408, 409, 429) or code >= 500
    name = type(exc).__name__.lower()
    return any(k in name for k in (
        "timeout", "connection", "ratelimit", "apiconnection", "apitimeout",
        "internalserver", "serviceunavailable", "overload", "tryagain"))


def _retry(fn: Callable[[], object], *, what: str, max_retries: int,
           base_delay: float, max_delay: float):
    """Call `fn`, retrying transient failures with exponential backoff + jitter.
    Re-raises a clear RuntimeError once retries are exhausted (or on a permanent error)."""
    last: Optional[Exception] = None
    attempts = 0
    for attempt in range(max_retries + 1):
        attempts = attempt + 1
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - classified by _is_retryable
            last = e
            if attempt >= max_retries or not _is_retryable(e):
                break
            delay = min(max_delay, base_delay * (2 ** attempt)) * (0.5 + random.random())
            print(f"[llm_backend] {what} failed (attempt {attempt + 1}/{max_retries + 1}): "
                  f"{type(e).__name__}: {e}; retrying in {delay:.1f}s", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"{what} failed after {attempts} attempt(s): "
                       f"{type(last).__name__}: {last}") from last


class LLMBackend:
    """Interface: __call__(system, prompt, images=None) -> str."""

    def __call__(self, system: str, prompt: str,
                 images: Optional[List[bytes]] = None) -> str:
        raise NotImplementedError


class EchoBackend(LLMBackend):
    """Deterministic stand-in: returns a canned structured reply so the whole board +
    world-model loop runs in CI / smoke without any API key."""

    def __call__(self, system: str, prompt: str, images=None) -> str:
        p = prompt.lower()
        if "n_lesions=1" in p or "single" in p:
            return "PLAN: type=SRS; dose=20; fractions=1; rationale=echo-single-lesion"
        return "PLAN: type=FSRT; dose=35; fractions=7; rationale=echo-multi-or-large"


class AnthropicBackend(LLMBackend):
    """Anthropic Claude backend. Default `claude-opus-4-8`; vision-capable so the
    neuroradiology agent can read multi-sequence MRI slices passed as PNG bytes."""

    def __init__(self, model: str = "claude-opus-4-8", max_tokens: int = 1024,
                 max_retries: int = _MAX_RETRIES, timeout: float = _TIMEOUT,
                 base_delay: float = _BASE_DELAY, max_delay: float = _MAX_DELAY):
        import anthropic  # lazy
        # Per-request timeout; disable the SDK's own retries so our backoff loop is the
        # single, logged source of truth (avoids multiplying attempt budgets).
        self.client = anthropic.Anthropic(timeout=timeout, max_retries=0)  # reads ANTHROPIC_API_KEY
        self.model = model
        self.max_tokens = max_tokens
        self.max_retries, self.base_delay, self.max_delay = max_retries, base_delay, max_delay

    def __call__(self, system: str, prompt: str, images=None) -> str:
        content = []
        for img in images or []:
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/png",
                "data": base64.standard_b64encode(img).decode("utf-8")}})
        content.append({"type": "text", "text": prompt})
        resp = _retry(
            lambda: self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                messages=[{"role": "user", "content": content}]),
            what="Anthropic messages.create", max_retries=self.max_retries,
            base_delay=self.base_delay, max_delay=self.max_delay)
        return "".join(b.text for b in resp.content if b.type == "text")


class OpenAIBackend(LLMBackend):
    """OpenAI backend (e.g. gpt-4o). Images passed as data-URL image_url blocks."""

    def __init__(self, model: str = "gpt-4o", max_tokens: int = 1024,
                 max_retries: int = _MAX_RETRIES, timeout: float = _TIMEOUT,
                 base_delay: float = _BASE_DELAY, max_delay: float = _MAX_DELAY):
        import openai  # lazy
        self.client = openai.OpenAI(timeout=timeout, max_retries=0)  # reads OPENAI_API_KEY
        self.model = model
        self.max_tokens = max_tokens
        self.max_retries, self.base_delay, self.max_delay = max_retries, base_delay, max_delay

    def __call__(self, system: str, prompt: str, images=None) -> str:
        content = [{"type": "text", "text": prompt}]
        for img in images or []:
            url = "data:image/png;base64," + base64.standard_b64encode(img).decode("utf-8")
            content.append({"type": "image_url", "image_url": {"url": url}})
        resp = _retry(
            lambda: self.client.chat.completions.create(
                model=self.model, max_tokens=self.max_tokens,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": content}]),
            what="OpenAI chat.completions.create", max_retries=self.max_retries,
            base_delay=self.base_delay, max_delay=self.max_delay)
        return resp.choices[0].message.content or ""


def build_backend(name: str = "echo", model: Optional[str] = None) -> LLMBackend:
    """Factory. `name` ∈ {echo, anthropic, openai}; `model` overrides the default.

    Falls back to EchoBackend if the requested SDK / API key is unavailable, so a run
    never hard-fails on a missing key (a warning is printed instead)."""
    name = (name or "echo").lower()
    try:
        if name == "anthropic":
            return AnthropicBackend(model or "claude-opus-4-8")
        if name == "openai":
            return OpenAIBackend(model or "gpt-4o")
    except Exception as e:  # missing SDK or key
        print(f"[llm_backend] {name} unavailable ({e}); falling back to EchoBackend", flush=True)
    return EchoBackend()
