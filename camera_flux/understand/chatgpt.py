"""Sign in with ChatGPT for an open-source app that runs locally (OAuth with PKCE, no secret).

Followed: developers.openai.com/siwc/token-sharing-open-source (sign-in, accounts and sessions,
token reference, errors and recovery). The app registers itself at the first sign-in.
``id_token_hint`` is left out on purpose: the address is given to the browser on its command line.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import time
import uuid
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit

from camera_flux.understand import credentials
from camera_flux.understand.net import ProviderError, failure, fetch, open_url

AUTH_BASE = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
APP_NAME = "camera-flux"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = f"openid profile email offline_access resource.invoke {PLAN_SCOPE}"
_DEAD_GRANT = {
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
}


def _fail(text: str) -> ProviderError:
    return ProviderError("key", text)


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64url(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _token_request(form: dict) -> tuple[int, dict]:
    headers = {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"}
    url = AUTH_BASE + "/api/accounts/oauth/token"
    return fetch("POST", url, headers, urlencode(form).encode(), 30, "The ChatGPT sign-in")


def _error_code(data: dict) -> str:
    error = data.get("error")
    return str(error.get("code", "")) if isinstance(error, dict) else str(error or "")


def _discovery() -> dict:
    status, data = fetch("GET", AUTH_BASE + "/.well-known/openid-configuration", {}, None, 30, "The ChatGPT sign-in")
    if status != 200:
        raise failure(status, data, "The ChatGPT sign-in")
    # Every address must be on the same server as the sign-in itself.
    for name in ("jwks_uri", "revocation_endpoint"):
        if name in data and not str(data[name]).startswith(AUTH_BASE + "/"):
            raise _fail("The ChatGPT sign-in gave an unexpected address. Nothing was saved.")
    return data


def verify_id_token(token: str, client_id: str, nonce: str) -> dict:
    """Check the RS256 signature against the published keys, then issuer, audience, time and nonce."""
    discovery = _discovery()
    status, jwks = fetch("GET", str(discovery.get("jwks_uri", "")), {}, None, 30, "The ChatGPT sign-in")
    if status != 200:
        raise failure(status, jwks, "The ChatGPT sign-in")
    try:
        head_text, claims_text, signature_text = token.split(".")
        head = json.loads(_unb64url(head_text))
        claims = json.loads(_unb64url(claims_text))
        signature = int.from_bytes(_unb64url(signature_text), "big")
        key = next(k for k in jwks["keys"] if k.get("kty") == "RSA" and k.get("kid") == head.get("kid"))
        n = int.from_bytes(_unb64url(key["n"]), "big")
        e = int.from_bytes(_unb64url(key["e"]), "big")
        size = (n.bit_length() + 7) // 8
        digest = hashlib.sha256(f"{head_text}.{claims_text}".encode("ascii")).digest()
        tail = bytes.fromhex("3031300d060960864801650304020105000420") + digest  # PKCS #1 v1.5, SHA-256
        expected = b"\x00\x01" + b"\xff" * (size - len(tail) - 3) + b"\x00" + tail
        audience = claims["aud"] if isinstance(claims["aud"], list) else [claims["aud"]]
        good = (
            head.get("alg") == "RS256"
            and size >= 256
            and signature < n
            and pow(signature, e, n).to_bytes(size, "big") == expected
            and claims["iss"] == discovery.get("issuer")
            and client_id in audience
            and claims["exp"] > time.time() - 60
            and claims["nonce"] == nonce
            and bool(claims["sub"])
        )
    except (ValueError, KeyError, TypeError, StopIteration, AttributeError, OverflowError):
        good = False
    if not good:
        raise _fail("The answer of the ChatGPT sign-in could not be verified. Nothing was saved. Try again.")
    return claims


def _wait_for_callback(server: HTTPServer, result: dict, deadline: float) -> None:
    while not result:
        left = deadline - time.monotonic()
        if left <= 0:
            raise ProviderError("timeout", "The sign-in was not finished in the browser. Start it again.")
        server.timeout = min(left, 0.5)
        server.handle_request()


def _callback_server(state: str, result: dict) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def log_message(self, *args) -> None:  # the address holds the code
            pass

        def do_GET(self) -> None:
            parts = urlsplit(self.path)
            query = {k: v[0] for k, v in parse_qs(parts.query).items()}
            host = self.headers.get("Host", "")
            ours = (
                parts.path == "/auth/callback"
                and host == f"127.0.0.1:{self.server.server_port}"
                and secrets.compare_digest(query.get("state", "").encode(), state.encode())
            )
            if ours:
                result.update(query)
            text = "You can close this window and go back to camera-flux." if ours else "Not found."
            body = text.encode()
            self.send_response(200 if ours else 404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    return HTTPServer(("127.0.0.1", 0), Handler)


def sign_in(open_browser: Callable[[str], object], *, timeout: float = 300.0) -> str:
    """Returns the e-mail address of the account. ``open_browser`` gets the address to open."""
    with credentials.locked() as data:
        saved = data.setdefault("chatgpt", {})
        saved.setdefault("host_id", f"urn:uuid:{uuid.uuid4()}")  # random, stable for this PC
        saved = dict(saved)
    state, nonce, verifier = secrets.token_urlsafe(32), secrets.token_urlsafe(32), secrets.token_urlsafe(64)
    result: dict = {}
    server = _callback_server(state, result)
    try:
        redirect = f"http://127.0.0.1:{server.server_port}/auth/callback"
        client_id = saved.get("client_id")
        query = {
            "client_id": client_id or "dynamic_agent_client",
            "ext_agent_host_id": saved["host_id"],
            "response_type": "code",
            "redirect_uri": redirect,
            "scope": SCOPES,
            "resource": RESOURCE,
            "state": state,
            "nonce": nonce,
            "code_challenge_method": "S256",
            "code_challenge": _b64url(hashlib.sha256(verifier.encode("ascii")).digest()),
        }
        if not client_id:
            query["agent_name_hint"] = APP_NAME
        else:
            if saved.get("email"):
                query["login_hint"] = saved["email"]
            if saved.get("plan_usage") is False:
                query["prompt"] = "consent"  # the plan was declined before: ask again
        open_browser(f"{AUTH_BASE}/api/accounts/authorize?{urlencode(query)}")
        _wait_for_callback(server, result, time.monotonic() + timeout)
    finally:
        server.server_close()

    if "error" in result:
        raise _fail("The sign-in was declined in the browser. Nothing was changed.")
    issued = result.get("client_id") or client_id
    if not result.get("code") or not issued or issued == "dynamic_agent_client" or (client_id and issued != client_id):
        raise _fail("The ChatGPT sign-in did not complete the registration. Try again.")
    status, tokens = _token_request(
        {
            "grant_type": "authorization_code",
            "client_id": issued,
            "code": result["code"],
            "code_verifier": verifier,
            "redirect_uri": redirect,
            "resource": RESOURCE,
        }
    )
    if status != 200:
        if _error_code(tokens) == "invalid_client":
            _drop_registration()
        raise _fail(f"ChatGPT did not finish the sign-in ({status}). Start the sign-in again.")
    claims = verify_id_token(str(tokens.get("id_token", "")), issued, nonce)
    if client_id and saved.get("subject") and claims["sub"] != saved["subject"]:
        _drop_registration()
        raise _fail("This is another ChatGPT account than before. Sign in once more to add it.")

    plan_usage = PLAN_SCOPE in str(tokens.get("scope", "")).split()
    session = {
        "host_id": saved["host_id"],
        "client_id": issued,
        "subject": claims["sub"],
        "email": str(claims.get("email", "")),
        "plan_usage": plan_usage,
    }
    if plan_usage:
        if not tokens.get("access_token") or not tokens.get("refresh_token"):
            raise _fail("ChatGPT sent no usable tokens. Try again.")
        session.update(_tokens(tokens))
    with credentials.locked() as data:
        data["chatgpt"] = session
    if not plan_usage:
        raise _fail(
            "You are signed in, but camera-flux may not use your ChatGPT plan. Sign in again and allow "
            "plan usage, or choose another provider."
        )
    return session["email"]


def _tokens(tokens: dict) -> dict:
    return {
        "access_token": tokens["access_token"],
        "refresh_token": tokens["refresh_token"],
        "expires_at": time.time() + float(tokens.get("expires_in", 3600)),
    }


def _drop_registration() -> None:
    with credentials.locked() as data:
        data["chatgpt"] = {"host_id": data.get("chatgpt", {}).get("host_id") or f"urn:uuid:{uuid.uuid4()}"}


def access_token(*, stale: str = "") -> str:
    """A valid access token, renewed if needed. ``stale``: a token that the API did not accept."""
    # The refresh token rotates, so only one process at a time may use it.
    with credentials.locked() as data:
        session = data.get("chatgpt", {})
        if not session.get("refresh_token"):
            raise _fail("Not signed in to ChatGPT. Sign in with ChatGPT first.")
        token = session.get("access_token", "")
        if token and token != stale and session.get("expires_at", 0) > time.time() + 120:
            return token
        status, tokens = _token_request(
            {
                "grant_type": "refresh_token",
                "client_id": session["client_id"],
                "refresh_token": session["refresh_token"],
                "resource": RESOURCE,
            }
        )
        if status == 200 and tokens.get("access_token") and tokens.get("refresh_token"):
            session.update(_tokens(tokens))
            return session["access_token"]
        if _error_code(tokens) not in _DEAD_GRANT:
            raise failure(status, tokens, "The ChatGPT sign-in")
        for name in ("access_token", "refresh_token", "expires_at"):
            session.pop(name, None)
    raise _fail("The ChatGPT sign-in has ended. Sign in with ChatGPT again.")


def sign_out() -> str | None:
    """Revoke and delete the tokens. The registration is kept for the next sign-in."""
    note = None
    with credentials.locked() as data:
        session = data.get("chatgpt", {})
        if session.get("refresh_token"):
            try:
                endpoint = str(_discovery()["revocation_endpoint"])
                form = {
                    "token": session["refresh_token"],
                    "token_type_hint": "refresh_token",
                    "client_id": session["client_id"],
                }
                headers = {"Content-Type": "application/x-www-form-urlencoded"}
                _revoke(endpoint, headers, urlencode(form).encode())
            except (ProviderError, KeyError):
                note = (
                    "Signed out on this PC, but ChatGPT did not confirm it. "
                    "You can disconnect camera-flux in the ChatGPT settings."
                )
        for name in ("access_token", "refresh_token", "expires_at", "email", "plan_usage"):
            session.pop(name, None)
    return note


def _revoke(url: str, headers: dict, body: bytes) -> None:
    with open_url("POST", url, headers, body, 30, "The ChatGPT sign-in") as response:
        if response.status != 200:
            raise ProviderError("busy", "not confirmed")
