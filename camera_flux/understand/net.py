"""A small HTTPS client on the standard library, with the errors in plain words.

No proxy from the environment, no redirects, and plain http only to this PC.
Neither headers nor bodies ever appear in an error message.
"""

from __future__ import annotations

import contextlib
import http.client
import ipaddress
import json
import ssl
import time
from collections.abc import Iterator
from urllib.parse import urlsplit

from camera_flux.types import CameraFluxError

MAX_BODY = 4_000_000


class ProviderError(CameraFluxError):
    """``kind`` is one of: key, quota, offline, refused, timeout, busy, model, request."""

    def __init__(self, kind: str, message: str, *, status: int = 0, code: str = "") -> None:
        super().__init__(message)
        self.kind, self.status, self.code = kind, status, code


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@contextlib.contextmanager
def open_url(method: str, url: str, headers: dict, body: bytes | None, timeout: float, who: str) -> Iterator:
    """Yield the ``http.client`` response of one request, whatever its status (except redirects)."""
    try:
        parts = urlsplit(url)
        host, port = parts.hostname or "", parts.port
    except ValueError:
        raise ProviderError("request", f"{who}: the address is not valid.") from None
    if parts.scheme == "https":
        connection = http.client.HTTPSConnection(host, port, timeout=timeout, context=ssl.create_default_context())
    elif parts.scheme == "http" and is_loopback(host):
        # "localhost" is not looked up, so that nothing can point it elsewhere.
        connection = http.client.HTTPConnection("127.0.0.1" if host == "localhost" else host, port, timeout=timeout)
    else:
        raise ProviderError("request", f"{who}: only https, or http to this PC, is allowed.")
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        if 300 <= response.status < 400:
            raise ProviderError("request", f"{who} tried to send the request elsewhere (a redirect). Nothing was followed.")
        yield response
    except TimeoutError:
        raise ProviderError("timeout", f"{who} did not answer in {timeout:.0f} seconds. Try again later.") from None
    except ssl.SSLError:
        raise ProviderError("offline", f"A secure connection to {who} could not be made. Check the PC clock and any proxy or antivirus.") from None
    except (OSError, http.client.HTTPException):
        hint = "Is the model server running?" if is_loopback(host) else "Check the internet connection."
        raise ProviderError("offline", f"{who} cannot be reached. {hint}") from None
    except (ValueError, UnicodeError):  # for example a key with a line break
        raise ProviderError("request", f"{who}: the request could not be built. Check the key and the address.") from None
    finally:
        connection.close()


def read_json(response, who: str) -> dict:
    raw = response.read(MAX_BODY + 1)
    try:
        data = json.loads(raw) if len(raw) <= MAX_BODY else None
    except (ValueError, RecursionError):
        data = None
    if not isinstance(data, dict):
        if response.status >= 400:
            return {}
        raise ProviderError("request", f"{who} sent an answer that cannot be read.")
    return data


def fetch(method: str, url: str, headers: dict, body: bytes | None, timeout: float, who: str) -> tuple[int, dict]:
    with open_url(method, url, headers, body, timeout, who) as response:
        return response.status, read_json(response, who)


def events(response, timeout: float, who: str) -> Iterator[dict]:
    """The JSON objects of a server-sent event stream."""
    deadline, size = time.monotonic() + timeout, 0
    while line := response.readline(MAX_BODY):
        size += len(line)
        if time.monotonic() > deadline or size > 4 * MAX_BODY:
            raise ProviderError("timeout", f"{who} did not finish its answer in time.")
        if line.startswith(b"data:"):
            try:
                event = json.loads(line[5:])
            except (ValueError, RecursionError):
                continue
            if isinstance(event, dict):
                yield event


def failure(status: int, data: dict, who: str, secret: str = "") -> ProviderError:
    """Turn an error answer into words that say what to do."""
    error = data.get("error") if isinstance(data.get("error"), dict) else {}
    details = error.get("details")
    reasons = [d.get("reason") for d in details if isinstance(d, dict)] if isinstance(details, list) else []
    if isinstance(details, dict):
        reasons.append(details.get("error_code"))
    code = str(error.get("code") or error.get("type") or "")
    kinds = f"{code} {error.get('type')} {error.get('status')} {' '.join(map(str, reasons))}".lower()
    message = str(error.get("message") or data.get("detail") or "")

    def make(kind: str, text: str) -> ProviderError:
        return ProviderError(kind, text, status=status, code=code)

    if status == 401 or "api_key_invalid" in kinds or "invalid_api_key" in kinds or "api key not valid" in message.lower():
        return make("key", f"{who} did not accept the key. Check it, or make a new one and save it again.")
    quota_words = ("insufficient_quota", "billing", "credit", "spend_limit", "usage_limit", "spend limit", "credit balance")
    if status == 402 or any(w in kinds or (status in (400, 429) and w in message.lower()) for w in quota_words):
        return make("quota", f"{who}: no quota or credit left. Check the plan, billing and limits of your account.")
    if status == 429:
        return make("quota", f"{who}: too many requests or the limit is used up. Wait a while and try again.")
    if status == 403:
        return make("refused", f"{who} does not allow this request for your account or country (403).")
    if status >= 500:
        return make("busy", f"{who} is not available right now ({status}). Try again later.")
    message = message.replace(secret, "***") if secret else message
    message = " ".join(message.split())[:200]
    if status == 404:
        return make("model", f"{who} does not know this model or address. {message}")
    return make("request", f"{who} rejected the request ({status}). {message}")
