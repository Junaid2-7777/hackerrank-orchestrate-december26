"""Model backends.

The agent loop speaks one message format: Anthropic-style content blocks
(`text`, `tool_use`, `tool_result`, `image`). Each backend turns that into a
provider request and turns the reply back into the same blocks, so the loop,
the traces and the usage report do not depend on the provider.

Providers:
  adaption   Adaption Labs, OpenAI-compatible Chat Completions (ADAPTION_API_KEY). The default.
  anthropic  Anthropic Messages API (ANTHROPIC_API_KEY or `ant auth login`)
  openai     OpenAI Chat Completions (OPENAI_API_KEY)
"""
from __future__ import annotations

import email.utils
import json
import os
import random
import re
import threading
import time
from types import SimpleNamespace

PROVIDERS = {
    "anthropic": {"label": "Anthropic", "key_env": "ANTHROPIC_API_KEY", "base_url": None,
                  "model": "claude-opus-5-5", "judge_model": "claude-sonnet-5-5"},
    # effort_opt_in: no reasoning_effort by default; default_effort gives one only when ADPLAN_EFFORT is set.
    "adaption": {"label": "Adaption", "key_env": "ADAPTION_API_KEY", "base_url": "https://api.prod.adaptionlabs.ai/api/v1",
                 "model": "qwen3.5-397b", "judge_model": "qwen3.5-397b", "max_images": 4, "effort_opt_in": True},
    "openai": {"label": "OpenAI", "key_env": "OPENAI_API_KEY", "base_url": None,
               "model": "gpt-5.1", "judge_model": "gpt-5.1"},
}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Rate limits on OpenAI-compatible endpoints. Adaption answers 429 "Inference rate limit reached for this
# user; retry after 60 seconds", and the SDK's own short backoff gave up on it. The backend waits as asked.
RATE_LIMIT_RETRIES = 12
RATE_LIMIT_JITTER_S = 15.0
RATE_LIMIT_DEFAULT_WAIT_S = 30.0
RATE_LIMIT_MAX_WAIT_S = 600.0
_RETRY_AFTER = re.compile(r"retry\s+(?:after|in)\s+(\d+(?:\.\d+)?)\s*(ms|milliseconds?|minutes?|mins?|m|seconds?|secs?|s)?\b", re.I)
_QUOTA = re.compile(r"insufficient_quota|exceeded your current quota|insufficient (?:credits|balance|funds)", re.I)
_UNSUPPORTED = re.compile(r"unsupported|not supported|unrecognized|unknown (?:parameter|field|argument)|not permitted|"
                          r"unexpected keyword|extra inputs", re.I)


class EmptyReplyError(Exception):
    """The endpoint answered without a usable choice. Handled like a server error: the case falls back."""


class EffortRejectedError(Exception):
    """The endpoint refused the reasoning_effort that ADPLAN_EFFORT asked for. Stops the run: dropping the setting
    silently would run the cases on a different setting from the one the traces record."""


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def resolve_provider() -> str:
    """ADPLAN_PROVIDER if set, else the first provider whose key is present, else adaption."""
    chosen = _env("ADPLAN_PROVIDER").lower()
    if chosen:
        if chosen not in PROVIDERS:
            raise RuntimeError(f"ADPLAN_PROVIDER={chosen!r} is not one of {sorted(PROVIDERS)}")
        return chosen
    for name in ("adaption", "openai", "anthropic"):
        if _env(PROVIDERS[name]["key_env"]):
            return name
    return "adaption"


def default_model(provider: str, judge: bool = False) -> str:
    if judge:
        return _env("ADPLAN_JUDGE_MODEL") or _env("ADPLAN_MODEL") or PROVIDERS[provider]["judge_model"]
    return _env("ADPLAN_MODEL") or PROVIDERS[provider]["model"]


def default_effort(provider: str) -> str | None:
    """The reasoning effort a run requests: ADPLAN_EFFORT when set, else "medium" on OpenAI and Anthropic.

    On Adaption it is opt-in and nothing is sent by default. A setting changes the model's output and cost, so try
    it on --samples (and sample_check.py) before a full run and keep it for the whole run; --resume treats traces
    made with another effort as a different run."""
    chosen = _env("ADPLAN_EFFORT").lower()
    if chosen:
        return chosen
    return None if PROVIDERS[provider].get("effort_opt_in") else "medium"


def error_classes() -> tuple[tuple, tuple]:
    """(stop the run, fall back for this case) exception classes across the installed SDKs."""
    import anthropic
    fatal = [anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError, EffortRejectedError]
    soft = [anthropic.APIStatusError, anthropic.APIConnectionError, EmptyReplyError]
    try:
        import openai
        fatal += [openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError]
        soft += [openai.APIStatusError, openai.APIConnectionError]
    except ImportError:
        pass
    return tuple(fatal), tuple(soft)


def _kind(block) -> str:
    return block["type"] if isinstance(block, dict) else block.type


def _get(block, name, default=None):
    return block.get(name, default) if isinstance(block, dict) else getattr(block, name, default)


def rate_limit_wait(exc) -> float:
    """Seconds a 429 asks us to wait: the larger of "retry after N seconds" in the message and the
    Retry-After / retry-after-ms headers. Falls back to a default when neither is present."""
    waits = []
    m = _RETRY_AFTER.search(str(exc))
    if m:
        n, unit = float(m.group(1)), (m.group(2) or "s").lower()
        waits.append(n / 1000 if unit.startswith(("ms", "milli")) else n * 60 if unit.startswith("m") else n)
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is not None:
        try:
            if headers.get("retry-after-ms"):
                waits.append(float(headers["retry-after-ms"]) / 1000)
        except (TypeError, ValueError):
            pass
        value = headers.get("retry-after")
        if value:
            try:
                waits.append(float(value))
            except (TypeError, ValueError):
                try:          # an HTTP date
                    waits.append(email.utils.parsedate_to_datetime(value).timestamp() - time.time())
                except (TypeError, ValueError, IndexError, OverflowError):
                    pass
    wait = max(waits) if waits else RATE_LIMIT_DEFAULT_WAIT_S
    return min(max(wait, 0.0), RATE_LIMIT_MAX_WAIT_S)


def _is_quota_error(exc) -> bool:
    """Out of credits also comes back as 429, but waiting does not help."""
    return getattr(exc, "code", None) == "insufficient_quota" or bool(_QUOTA.search(str(exc)))


def _plain_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return _plain_text(value.get("text") or value.get("content") or value.get("summary"))
    if isinstance(value, list):
        return "\n".join(t for t in (_plain_text(v) for v in value) if t)
    return ""


def _reasoning_text(msg) -> str:
    """Reasoning an OpenAI-compatible server returns beside the answer (vLLM and SGLang use these field names)."""
    extra = getattr(msg, "model_extra", None)
    extra = extra if isinstance(extra, dict) else {}
    for name in ("reasoning_content", "reasoning", "reasoning_details"):
        value = getattr(msg, name, None)
        if value is None:
            value = extra.get(name)
        text = _plain_text(value).strip()
        if text:
            return text
    return ""


def _openai_client(**kwargs):
    """An OpenAI client that leaves 429s to OpenAICompatBackend.create, which waits as long as the server asks and
    counts the retries. The SDK still retries timeouts, connection errors and 5xx itself."""
    import openai

    class _Client(openai.OpenAI):
        def _should_retry(self, response) -> bool:
            if getattr(response, "status_code", None) == 429:
                return False
            return super()._should_retry(response)

    return _Client(**kwargs)


class AnthropicBackend:
    provider = "anthropic"

    def __init__(self, client=None, refusal_fallbacks: bool = True):
        if client is None:
            import anthropic
            # The SDK default is 2 retries; with several workers 429 and 529 responses exhaust that quickly.
            client = anthropic.Anthropic(max_retries=6)
        self.client = client
        self._use_fallbacks = refusal_fallbacks

    def create(self, *, system: str, tools: list[dict], messages: list[dict], model: str, max_tokens: int, effort: str | None):
        import anthropic
        # Two cache breakpoints: the system block (tools + system prompt), and the top-level cache_control,
        # which moves to the last cacheable block so turns 2+ read the evidence pack and earlier turns from cache.
        kwargs = dict(model=model, max_tokens=max_tokens, tools=tools, messages=messages,
                      system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                      cache_control={"type": "ephemeral"})
        if effort:
            kwargs["output_config"] = {"effort": effort}
        if self._use_fallbacks:
            try:
                return self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
            except anthropic.BadRequestError as exc:
                if "fallback" not in str(exc).lower():
                    raise
                self._use_fallbacks = False   # this model or account does not take the parameter
        return self.client.messages.create(**kwargs)


class OpenAICompatBackend:
    """Chat Completions on any OpenAI-compatible endpoint (OpenAI, Adaption)."""

    def __init__(self, provider: str, client=None, vision: bool = True, max_images: int | None = None):
        self.provider = provider
        spec = PROVIDERS[provider]
        # Adaption rejects a request with more than 4 images in it (measured 2026-12-12; the docs do not say).
        self.max_images = max_images if max_images is not None else int(_env("ADPLAN_MAX_IMAGES") or spec.get("max_images") or 0)
        if client is None:
            key = _env(spec["key_env"])
            if not key:
                raise RuntimeError(f"{spec['key_env']} is not set. Put it in .env at the repo root.")
            client = _openai_client(api_key=key, base_url=_env("ADPLAN_BASE_URL") or spec["base_url"], max_retries=5, timeout=600)
        self.client = client
        self.vision = vision
        self.rate_limit_retries = RATE_LIMIT_RETRIES
        # OpenAI's reasoning models take max_completion_tokens; most compatible servers take max_tokens.
        # The flags are shared by the worker threads; the lock keeps one rejected request from flipping them twice.
        self._max_param = "max_completion_tokens" if provider == "openai" else "max_tokens"
        # reasoning_effort goes out whenever the caller passes an effort. Callers take it from default_effort, which on an
        # opt-in provider (Adaption) is None unless ADPLAN_EFFORT is set. There a refusal stops the run instead of
        # quietly dropping the setting; on OpenAI it is dropped once, as before.
        self._effort_opt_in = bool(spec.get("effort_opt_in"))
        self._send_effort = provider == "openai" or self._effort_opt_in
        self._flags_lock = threading.Lock()

    # -- request ----------------------------------------------------------------

    def _tool_text(self, part: dict, followup: list[dict]) -> str:
        body = part.get("content", "")
        if isinstance(body, str):
            text = body
        else:
            images = [b for b in body if b.get("type") == "image"]
            if images and self.vision:
                # Tool messages carry text only, so the creative goes in a user message right after them.
                followup.append({"type": "text", "text": f"Output of tool call {part['tool_use_id']}:"})
                for b in body:
                    if b.get("type") == "text":
                        followup.append({"type": "text", "text": b["text"]})
                    elif b.get("type") == "image":
                        src = b["source"]
                        followup.append({"type": "image_url", "image_url": {"url": f"data:{src['media_type']};base64,{src['data']}"}})
                text = "The creative is shown in the next user message."
            else:
                text = "\n".join(b["text"] for b in body if b.get("type") == "text")
                if images:
                    text += "\n(Images were not sent because this model does not accept image input.)"
        return f"ERROR: {text}" if part.get("is_error") else text

    def to_chat(self, system: str, messages: list[dict]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            content = m["content"]
            if m["role"] == "assistant":
                text = "".join(_get(b, "text", "") for b in content if _kind(b) == "text")
                calls = [{"id": _get(b, "id"), "type": "function",
                          "function": {"name": _get(b, "name"), "arguments": json.dumps(_get(b, "input") or {}, ensure_ascii=False)}}
                         for b in content if _kind(b) == "tool_use"]
                msg: dict = {"role": "assistant", "content": text if text else (None if calls else "")}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
            elif isinstance(content, str):
                out.append({"role": "user", "content": content})
            else:
                followup: list[dict] = []
                for part in content:
                    if part.get("type") == "tool_result":
                        out.append({"role": "tool", "tool_call_id": part["tool_use_id"], "content": self._tool_text(part, followup)})
                    elif part.get("type") == "text":
                        followup.append({"type": "text", "text": part["text"]})
                if followup:
                    out.append({"role": "user", "content": followup})
        if self.max_images:
            self._cap_images(out)
        return out

    def _cap_images(self, out: list[dict]) -> None:
        """Keep the newest images within the cap, one whole tool result at a time.

        The newest tool result keeps its images (only cut if it alone holds more than the cap). An older result keeps
        all of its images if they still fit, or none: a carousel or a frame sheet is never half shown. Each removed
        image becomes a note that names the ad; it does not ask for a re-inspection, which would only push other
        images out."""
        groups: list[tuple[list, list[int]]] = []          # (parts, indices of one tool result), newest first
        for m in reversed(out):
            parts = m.get("content")
            if not isinstance(parts, list):
                continue
            mine: list[list[int]] = [[]]
            for i, part in enumerate(parts):
                if part.get("type") == "text" and str(part.get("text", "")).startswith("Output of tool call") and mine[-1]:
                    mine.append([])
                mine[-1].append(i)
            groups += [(parts, g) for g in reversed(mine) if g]
        seen, newest = 0, True
        for parts, group in groups:
            images = [i for i in group if parts[i].get("type") == "image_url"]
            if not images:
                continue
            if newest:
                keep, newest = images[: self.max_images], False
            else:
                keep = images if seen + len(images) <= self.max_images else []
            seen += len(keep)
            texts = " ".join(str(parts[i].get("text", "")) for i in group if parts[i].get("type") == "text")
            ad = re.search(r"\bad_\d+\b", texts)
            note = (f"(An image{' of ' + ad.group(0) if ad else ''} shown earlier was removed to keep this request within "
                    f"{self.max_images} images; the text above still describes it.)")
            for i in images:
                if i not in keep:
                    parts[i] = {"type": "text", "text": note}

    # -- call -------------------------------------------------------------------

    def create(self, *, system: str, tools: list[dict], messages: list[dict], model: str, max_tokens: int, effort: str | None):
        import openai
        kwargs = dict(
            model=model, messages=self.to_chat(system, messages), tool_choice="auto",
            tools=[{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
                   for t in tools])
        waited = 0          # 429 retries for this call, reported in its usage
        adjustments = 0     # request parameters dropped or renamed after a 400
        while True:
            call = dict(kwargs)
            param = self._max_param
            call[param] = max_tokens
            sent_effort = self._send_effort and bool(effort)
            if sent_effort:
                call["reasoning_effort"] = effort
            try:
                resp = self.client.chat.completions.create(**call)
            except openai.RateLimitError as exc:
                if waited >= self.rate_limit_retries or _is_quota_error(exc):
                    exc.rate_limit_retries = waited
                    raise
                waited += 1
                time.sleep(rate_limit_wait(exc) + random.uniform(0, RATE_LIMIT_JITTER_S))
                continue
            except openai.BadRequestError as exc:
                # Only a 400 that says the parameter itself is not accepted changes the request. Anything else,
                # such as a context-length error that quotes max_tokens, is re-raised: it is a soft error and the
                # case falls back, without touching the flags the other workers use.
                text = str(exc)
                if sent_effort and "reasoning_effort" in text and self._effort_opt_in:
                    raise EffortRejectedError(f"{PROVIDERS[self.provider]['label']} refused reasoning_effort={effort!r} "
                                              f"({text[:300]}). Unset ADPLAN_EFFORT or choose a value it accepts.") from exc
                if adjustments < 2 and sent_effort and "reasoning_effort" in text:
                    with self._flags_lock:
                        self._send_effort = False
                elif adjustments < 2 and param in text and _UNSUPPORTED.search(text):
                    with self._flags_lock:
                        if self._max_param == param:
                            self._max_param = "max_tokens" if param == "max_completion_tokens" else "max_completion_tokens"
                else:
                    raise
                adjustments += 1
                continue
            return self._reply(resp, model, rate_limit_retries=waited)

    # -- reply ------------------------------------------------------------------

    @staticmethod
    def _reply(resp, model: str, rate_limit_retries: int = 0):
        choices = getattr(resp, "choices", None) or []
        if not choices or getattr(choices[0], "message", None) is None:
            raise EmptyReplyError(f"the endpoint returned no choices (model {getattr(resp, 'model', None) or model})")
        choice = choices[0]
        msg = choice.message
        blocks = []
        reasoning = _reasoning_text(msg)
        if reasoning:       # kept for the trace only; to_chat never sends it back
            blocks.append(SimpleNamespace(type="thinking", text=reasoning))
        if msg.content:
            blocks.append(SimpleNamespace(type="text", text=msg.content))
        for tc in msg.tool_calls or []:
            raw = tc.function.arguments or "{}"
            try:
                args = json.loads(raw)
                if not isinstance(args, dict):
                    args = {"_invalid_json": raw[:500]}
            except json.JSONDecodeError:
                args = {"_invalid_json": raw[:500]}
            blocks.append(SimpleNamespace(type="tool_use", id=tc.id, name=tc.function.name, input=args))
        finish = choice.finish_reason
        if any(b.type == "tool_use" for b in blocks):
            stop = "tool_use"
        elif finish == "content_filter" or (getattr(msg, "refusal", None) and not msg.content):
            stop = "refusal"
        elif finish == "length":
            stop = "max_tokens"
        else:
            stop = "end_turn"
        u = getattr(resp, "usage", None)
        prompt = int(getattr(u, "prompt_tokens", 0) or 0)
        cached = int(getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0)
        # Reasoning tokens are part of completion_tokens; recorded on their own to measure an ADPLAN_EFFORT setting.
        reasoning_tokens = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", 0)
        usage = SimpleNamespace(input_tokens=max(0, prompt - cached), output_tokens=int(getattr(u, "completion_tokens", 0) or 0),
                                cache_creation_input_tokens=0, cache_read_input_tokens=cached, cost=getattr(u, "cost", None),
                                rate_limit_retries=rate_limit_retries,
                                reasoning_tokens=reasoning_tokens if isinstance(reasoning_tokens, int) else 0)
        extra = getattr(msg, "model_extra", None)
        return SimpleNamespace(content=blocks, stop_reason=stop, model=getattr(resp, "model", None) or model, usage=usage,
                               message_fields=sorted(extra) if isinstance(extra, dict) else [])


def make_backend(provider: str, client=None, refusal_fallbacks: bool = True, vision: bool = True):
    if provider == "anthropic":
        return AnthropicBackend(client=client, refusal_fallbacks=refusal_fallbacks)
    return OpenAICompatBackend(provider, client=client, vision=vision)
