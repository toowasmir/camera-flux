"""One small interface for five ways to reach a vision model.

Documentation followed:
- openai: developers.openai.com/api/docs (Responses API, images, structured outputs)
- chatgpt: developers.openai.com/siwc/token-sharing-open-source
- gemini: ai.google.dev/gemini-api/docs (Interactions API)
- claude: platform.claude.com/docs (Messages API, structured outputs)
- local: the OpenAI-compatible chat endpoint of Ollama, LM Studio and others
"""

from __future__ import annotations

import base64
import json
import re
from urllib.parse import urlsplit

from camera_flux.understand import chatgpt, credentials
from camera_flux.understand.net import ProviderError, events, failure, fetch, is_loopback, open_url, read_json


def _b64(image: bytes) -> str:
    return base64.b64encode(image).decode("ascii")


class Provider:
    """``complete`` returns the text of the answer; ``plan.ask`` checks it."""

    name = label = base_url = default_model = ""
    timeout = 180.0

    def __init__(self, model: str | None = None, base_url: str | None = None) -> None:
        self.model = model or self.default_model
        self.base_url = (base_url or self.base_url).rstrip("/")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r})"

    @property
    def destination(self) -> str:
        """Where the pictures go; shown to the user before anything is sent."""
        return urlsplit(self.base_url).netloc

    def complete(self, system: str, text: str, images: list[bytes], schema: dict) -> str:
        try:
            return self._complete(system, text, images, schema)
        except (AttributeError, KeyError, TypeError, IndexError, ValueError):
            # The server sent JSON of another shape than its documentation says.
            raise ProviderError("request", f"{self.label} sent an answer that cannot be read.") from None

    def _complete(self, system: str, text: str, images: list[bytes], schema: dict) -> str:
        raise NotImplementedError

    def _post(self, path: str, headers: dict, payload: dict, secret: str = "") -> dict:
        headers = {"Content-Type": "application/json", **headers}
        status, data = fetch("POST", self.base_url + path, headers, json.dumps(payload).encode(), self.timeout, self.label)
        if status != 200:
            raise failure(status, data, self.label, secret)
        return data

    def _refused(self) -> ProviderError:
        return ProviderError("refused", f"{self.label} refused to answer for this video or request.")

    def _cut(self) -> ProviderError:
        return ProviderError("request", f"{self.label} stopped before the answer was complete. Try again or use another model.")

    def _text(self, parts: list[str]) -> str:
        if not parts:
            raise ProviderError("request", f"{self.label} sent an empty answer. Try again or use another model.")
        return "".join(parts)


class LocalProvider(Provider):
    name, label = "local", "The model server on this PC"
    base_url = "http://127.0.0.1:11434/v1"  # Ollama; LM Studio uses port 1234
    timeout = 900.0

    def __init__(self, model: str | None = None, base_url: str | None = None) -> None:
        super().__init__(model, base_url)
        try:
            parts = urlsplit(self.base_url)
            parts.port  # raises for a port that is no number or too large
            good = parts.scheme in ("http", "https") and is_loopback(parts.hostname or "")
        except ValueError:
            good = False
        if not good:
            raise ProviderError("request", "The local AI address must be on this PC, for example http://127.0.0.1:11434/v1.")

    def _find_model(self) -> str:
        status, data = fetch("GET", self.base_url + "/models", {}, None, 30, self.label)
        if status != 200:
            raise failure(status, data, self.label)
        names = [m["id"] for m in data.get("data") or [] if isinstance(m, dict) and isinstance(m.get("id"), str)]
        if not names:
            raise ProviderError("model", "The model server has no model. Install a vision model in it first.")
        # "name:cloud" or "name-cloud" (Ollama) runs on someone else's computer: never chosen for the user.
        names = [n for n in names if not re.search(r"[-:/]cloud\b", n.lower())]
        if not names:
            raise ProviderError("model", "The model server offers only cloud models. Install a vision model that runs on this PC.")
        hints = ("vl", "vision", "llava", "gemma", "minicpm", "moondream")
        return next((n for n in names if any(h in n.lower() for h in hints)), names[0])

    def _complete(self, system, text, images, schema):
        self.model = self.model or self._find_model()
        content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _b64(i)}} for i in images]
        content.append({"type": "text", "text": text})
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "plan", "strict": True, "schema": schema}},
            "stream": False,
        }
        try:
            data = self._post("/chat/completions", {}, payload)
        except ProviderError as error:
            if error.status != 400:
                raise
            del payload["response_format"]  # not every server knows it; the prompt holds the schema too
            data = self._post("/chat/completions", {}, payload)
        choice = (data.get("choices") or [{}])[0]
        if choice.get("finish_reason") == "length":
            raise self._cut()
        message = choice.get("message") or {}
        if message.get("refusal"):
            raise self._refused()
        return self._text([message["content"]] if isinstance(message.get("content"), str) else [])


def _responses_payload(model: str, system: str, text: str, images: list[bytes], schema: dict) -> dict:
    content = [
        {"type": "input_image", "image_url": "data:image/jpeg;base64," + _b64(i), "detail": "high"} for i in images
    ]
    content.append({"type": "input_text", "text": text})
    return {
        "model": model,
        "instructions": system,
        "input": [{"role": "user", "content": content}],
        "text": {"format": {"type": "json_schema", "name": "plan", "strict": True, "schema": schema}},
        "store": False,
    }


class _KeyProvider(Provider):
    def _key(self) -> str:
        key = credentials.load_key(self.name)
        if not key:
            raise ProviderError("key", f"No {self.label} API key is saved. Save your key first.")
        return key


class OpenAIProvider(_KeyProvider):
    name, label = "openai", "OpenAI"
    base_url = "https://api.openai.com/v1"
    default_model = "gpt-6.1-terra"

    def _complete(self, system, text, images, schema):
        key = self._key()
        payload = _responses_payload(self.model, system, text, images, schema)
        data = self._post("/responses", {"Authorization": f"Bearer {key}"}, payload, key)
        parts = []
        for item in data.get("output") or []:
            for part in (item.get("content") or []) if item.get("type") == "message" else []:
                if part.get("type") == "refusal":
                    raise self._refused()
                if part.get("type") == "output_text":
                    parts.append(part.get("text") or "")
        if data.get("status") != "completed":
            raise self._cut()
        return self._text(parts)


class ChatGPTProvider(Provider):
    """The user's own ChatGPT plan. Every request is streamed and not stored."""

    name, label = "chatgpt", "ChatGPT"
    base_url = "https://api.openai.com/v1"
    preferred = ("gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.1-sol")

    def _find_model(self, token: str) -> str:
        status, data = fetch("GET", self.base_url + "/models", {"Authorization": f"Bearer {token}"}, None, 30, self.label)
        if status != 200:
            raise failure(status, data, self.label, token)
        names = [m.get("slug") for m in data.get("models") or [] if m.get("visibility") == "list"]
        if not names:
            raise ProviderError("model", "Your ChatGPT account offers no model to this app.")
        return next((n for n in self.preferred if n in names), names[0])

    def _complete(self, system, text, images, schema):
        token = chatgpt.access_token()
        try:
            return self._stream(token, system, text, images, schema)
        except ProviderError as error:
            if error.status != 401:
                raise
            return self._stream(chatgpt.access_token(stale=token), system, text, images, schema)

    def _stream(self, token, system, text, images, schema):
        self.model = self.model or self._find_model(token)
        payload = {**_responses_payload(self.model, system, text, images, schema), "stream": True}
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json", "Accept": "text/event-stream"}
        body = json.dumps(payload).encode()
        parts: list[str] = []
        with open_url("POST", self.base_url + "/responses", headers, body, self.timeout, self.label) as response:
            if response.status != 200:
                raise self._error(response.status, read_json(response, self.label), token)
            for event in events(response, self.timeout, self.label):
                kind = event.get("type")
                if kind == "response.output_text.delta":
                    parts.append(str(event.get("delta", "")))
                elif kind and kind.startswith("response.refusal"):
                    raise self._refused()
                elif kind == "response.completed":
                    return self._text(parts)
                elif kind in ("response.failed", "error"):
                    error = (event.get("response") or {}).get("error") or event.get("error") or event
                    code = str(error.get("code", ""))
                    status = 429 if "usage_limit" in code else 503 if "unavailable" in code else 400
                    raise self._error(status, {"error": error}, token)
                elif kind == "response.incomplete":
                    break
        raise self._cut()

    def _error(self, status: int, data: dict, token: str) -> ProviderError:
        code = str((data.get("error") or {}).get("code", "")) if isinstance(data.get("error"), dict) else ""
        texts = {
            "subscription_sharing_usage_limit_exceeded": ("quota", "Your ChatGPT usage limit for this app is reached. See https://chatgpt.com/settings/usage."),
            "subscription_sharing_usage_unavailable": ("busy", "ChatGPT could not check your usage limit. Try again later."),
            "subscription_sharing_user_not_eligible": ("refused", "Your ChatGPT account or workspace cannot lend its plan to apps. Use an API key or another provider."),
            "subscription_sharing_unsupported_capability": ("request", "ChatGPT does not support something in this request for this model. Choose another model."),
        }
        if code in texts:
            return ProviderError(*texts[code], status=status, code=code)
        if status == 401:
            return ProviderError("key", "ChatGPT did not accept the sign-in. Sign in with ChatGPT again.", status=401, code=code)
        return failure(status, data, self.label, token)


class GeminiProvider(_KeyProvider):
    name, label = "gemini", "Gemini"
    base_url = "https://generativelanguage.googleapis.com/v1beta"
    default_model = "gemini-helium"

    def _complete(self, system, text, images, schema):
        key = self._key()
        payload = {
            "model": self.model,
            "system_instruction": system,
            "input": [{"type": "image", "data": _b64(i), "mime_type": "image/jpeg"} for i in images]
            + [{"type": "text", "text": text}],
            "response_format": {"type": "text", "mime_type": "application/json", "schema": schema},
            "store": False,
        }
        data = self._post("/interactions", {"x-goog-api-key": key, "Api-Revision": "2026-05-20"}, payload, key)
        state = data.get("status")
        if state in ("incomplete", "requires_continuation"):
            raise self._cut()
        if state != "completed":
            raise self._refused()
        return self._text(
            [
                part.get("text") or ""
                for step in data.get("steps") or []
                if step.get("type") == "model_output"
                for part in step.get("content") or []
                if part.get("type") == "text"
            ]
        )


class ClaudeProvider(_KeyProvider):
    name, label = "claude", "Claude"
    base_url = "https://api.anthropic.com/v1"
    default_model = "claude-sonnet-5-6"

    def _complete(self, system, text, images, schema):
        key = self._key()
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _b64(i)}} for i in images
        ]
        content.append({"type": "text", "text": text})
        payload = {
            "model": self.model,
            "max_tokens": 16000,  # thinking counts too
            "system": system,
            "messages": [{"role": "user", "content": content}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        }
        data = self._post("/messages", {"x-api-key": key, "anthropic-version": "2026-10-21"}, payload, key)
        stop = data.get("stop_reason")
        if stop == "refusal":
            raise self._refused()
        if stop == "max_tokens":
            raise self._cut()
        # "schema_enforcement_failed" goes on: the text is checked, and asked again if it is wrong.
        parts = [b.get("text") or "" for b in data.get("content") or [] if b.get("type") == "text"]
        return self._text(parts[-1:])


PROVIDERS = {p.name: p for p in (LocalProvider, ChatGPTProvider, OpenAIProvider, GeminiProvider, ClaudeProvider)}


def get_provider(name: str, *, model: str | None = None, base_url: str | None = None) -> Provider:
    """``base_url`` is only for the local provider: keys are never sent to another address."""
    if name not in PROVIDERS:
        raise ProviderError("request", f"Unknown AI provider {name!r}. Choose one of: {', '.join(PROVIDERS)}.")
    if base_url and name != "local":
        raise ProviderError("request", "Only the local provider takes an address.")
    return PROVIDERS[name](model, base_url)
