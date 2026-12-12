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

import json
import os
from types import SimpleNamespace

PROVIDERS = {
    "anthropic": {"label": "Anthropic", "key_env": "ANTHROPIC_API_KEY", "base_url": None,
                  "model": "claude-opus-5-5", "judge_model": "claude-sonnet-5-5"},
    "adaption": {"label": "Adaption", "key_env": "ADAPTION_API_KEY", "base_url": "https://api.prod.adaptionlabs.ai/api/v1",
                 "model": "qwen3.5-397b", "judge_model": "qwen3.5-397b", "max_images": 4},
    "openai": {"label": "OpenAI", "key_env": "OPENAI_API_KEY", "base_url": None,
               "model": "gpt-5.1", "judge_model": "gpt-5.1"},
}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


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


def error_classes() -> tuple[tuple, tuple]:
    """(stop the run, fall back for this case) exception classes across the installed SDKs."""
    import anthropic
    fatal = [anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError]
    soft = [anthropic.APIStatusError, anthropic.APIConnectionError]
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


class AnthropicBackend:
    provider = "anthropic"

    def __init__(self, client=None, refusal_fallbacks: bool = True):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client
        self._use_fallbacks = refusal_fallbacks

    def create(self, *, system: str, tools: list[dict], messages: list[dict], model: str, max_tokens: int, effort: str | None):
        import anthropic
        kwargs = dict(model=model, max_tokens=max_tokens, tools=tools, messages=messages,
                      system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}])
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
            import openai
            key = _env(spec["key_env"])
            if not key:
                raise RuntimeError(f"{spec['key_env']} is not set. Put it in .env at the repo root.")
            client = openai.OpenAI(api_key=key, base_url=_env("ADPLAN_BASE_URL") or spec["base_url"], max_retries=5, timeout=600)
        self.client = client
        self.vision = vision
        # OpenAI's reasoning models take max_completion_tokens; most compatible servers take max_tokens.
        self._max_param = "max_completion_tokens" if provider == "openai" else "max_tokens"
        self._send_effort = provider == "openai"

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
        """Keep only the newest images; older ones become a short note the model can act on."""
        seen = 0
        for m in reversed(out):
            if not isinstance(m.get("content"), list):
                continue
            parts = m["content"]
            for i in range(len(parts) - 1, -1, -1):
                if parts[i].get("type") != "image_url":
                    continue
                seen += 1
                if seen > self.max_images:
                    parts[i] = {"type": "text", "text": "(An image shown earlier was removed to stay within the image limit. "
                                                        "Call inspect_creative again if you need to see it.)"}

    # -- call -------------------------------------------------------------------

    def create(self, *, system: str, tools: list[dict], messages: list[dict], model: str, max_tokens: int, effort: str | None):
        import openai
        kwargs = dict(
            model=model, messages=self.to_chat(system, messages), tool_choice="auto",
            tools=[{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
                   for t in tools])
        for _ in range(3):
            call = dict(kwargs)
            call[self._max_param] = max_tokens
            if self._send_effort and effort:
                call["reasoning_effort"] = effort
            try:
                return self._reply(self.client.chat.completions.create(**call), model)
            except openai.BadRequestError as exc:
                text = str(exc)
                if "reasoning_effort" in text and self._send_effort:
                    self._send_effort = False
                elif "max_completion_tokens" in text or "max_tokens" in text:
                    self._max_param = "max_tokens" if self._max_param == "max_completion_tokens" else "max_completion_tokens"
                else:
                    raise
        raise RuntimeError("the endpoint rejected both max_tokens and max_completion_tokens")

    # -- reply ------------------------------------------------------------------

    @staticmethod
    def _reply(resp, model: str):
        choice = resp.choices[0]
        msg = choice.message
        blocks = []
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
        u = resp.usage
        prompt = int(getattr(u, "prompt_tokens", 0) or 0)
        cached = int(getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0)
        usage = SimpleNamespace(input_tokens=max(0, prompt - cached), output_tokens=int(getattr(u, "completion_tokens", 0) or 0),
                                cache_creation_input_tokens=0, cache_read_input_tokens=cached, cost=getattr(u, "cost", None))
        return SimpleNamespace(content=blocks, stop_reason=stop, model=getattr(resp, "model", None) or model, usage=usage)


def make_backend(provider: str, client=None, refusal_fallbacks: bool = True, vision: bool = True):
    if provider == "anthropic":
        return AnthropicBackend(client=client, refusal_fallbacks=refusal_fallbacks)
    return OpenAICompatBackend(provider, client=client, vision=vision)
