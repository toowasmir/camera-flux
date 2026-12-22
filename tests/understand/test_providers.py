"""Providers, sign-in and the key store against a mock server on 127.0.0.1. Nothing leaves this PC."""

import base64
import hashlib
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

import pytest

from camera_flux.types import CameraFluxError
from camera_flux.understand import ProviderError, chatgpt, credentials, get_provider

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="DPAPI")

# A test key pair made for this file only (1024 bits would be refused, so two Mersenne primes are used).
P, Q = 2**1279 - 1, 2**2203 - 1
N, E = P * Q, 65537
D = pow(E, -1, (P - 1) * (Q - 1))
SECRET = "test-key-000000000000"
SCHEMA = {"type": "object"}


def b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def make_jwt(claims, kid="k1", d=D):
    head = b64(json.dumps({"alg": "RS256", "kid": kid}).encode())
    body = b64(json.dumps(claims).encode())
    size = (N.bit_length() + 7) // 8
    tail = bytes.fromhex("3031300d060960864801650304020105000420") + hashlib.sha256(f"{head}.{body}".encode()).digest()
    padded = b"\x00\x01" + b"\xff" * (size - len(tail) - 3) + b"\x00" + tail
    return f"{head}.{body}.{b64(pow(int.from_bytes(padded, 'big'), d, N).to_bytes(size, 'big'))}"


class Mock:
    def __init__(self):
        self.requests, self.replies = [], {}
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def serve(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                mock.requests.append((self.command, self.path, dict(self.headers), body))
                reply = mock.replies[self.path]
                if isinstance(reply, list):
                    reply = reply.pop(0)
                if callable(reply):
                    reply = reply(body)
                status, data = reply
                if isinstance(data, dict):
                    data = json.dumps(data).encode()
                self.send_response(status)
                if status == 302:
                    self.send_header("Location", "http://192.0.2.1/")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = serve

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def json(self, i=-1):
        return json.loads(self.requests[i][3])


@pytest.fixture
def mock():
    m = Mock()
    yield m
    m.server.shutdown()
    m.server.server_close()


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(credentials, "_store_dir", lambda: tmp_path / "store")
    monkeypatch.setattr(credentials, "_unsaved", None, raising=False)
    return tmp_path / "store"


def provider(name, mock, **kwargs):
    if name in credentials.KEY_PROVIDERS:
        credentials.save_key(name, SECRET)
    p = get_provider(name, **kwargs)
    p.base_url = mock.url
    return p


def run(p):
    return p.complete("sys", "text", [b"\xff\xd8pic"], SCHEMA)


def test_store_is_encrypted_and_quiet(store):
    credentials.save_key("openai", SECRET)
    assert SECRET.encode() not in (store / "credentials.bin").read_bytes()
    assert credentials.load_key("openai") == SECRET
    assert credentials.status()["openai"] is True and SECRET not in repr(credentials.status())
    assert SECRET not in repr(get_provider("openai"))
    credentials.forget("openai")
    assert credentials.load_key("openai") is None
    with pytest.raises(CameraFluxError) as caught:
        credentials.save_key("openai", "bad key with spaces")
    assert "bad key" not in str(caught.value)


def test_local(mock):
    mock.replies["/models"] = (200, {"data": [{"id": "llama"}, {"id": "qwen3-vl:8b"}]})
    mock.replies["/chat/completions"] = [
        (400, {"error": {"message": "no response_format"}}),
        (200, {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}),
    ]
    p = get_provider("local", base_url=mock.url)
    assert run(p) == "{}" and p.model == "qwen3-vl:8b"
    assert "response_format" in mock.json(-2) and "response_format" not in mock.json(-1)


def test_local_never_picks_a_cloud_model_by_itself(mock):
    mock.replies["/models"] = (200, {"data": [{"id": "qwen3-vl:235b-cloud"}, {"id": "gemma4:cloud"}, {"id": "llama"}]})
    mock.replies["/chat/completions"] = (200, {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]})
    p = get_provider("local", base_url=mock.url)
    assert run(p) == "{}" and p.model == "llama"


def test_local_with_only_cloud_models_asks_nothing(mock):
    mock.replies["/models"] = (200, {"data": [{"id": "qwen3-vl:235b-cloud"}]})
    with pytest.raises(ProviderError, match="cloud"):
        run(get_provider("local", base_url=mock.url))
    assert len(mock.requests) == 1


@pytest.mark.parametrize("url", ["http://192.168.1.5/v1", "http://example.com/v1", "https://127.0.0.1.example.com"])
def test_local_stays_on_this_pc(url):
    with pytest.raises(ProviderError):
        get_provider("local", base_url=url)


def test_no_redirect_and_no_address_for_keys(mock):
    mock.replies["/chat/completions"] = (302, {})
    with pytest.raises(ProviderError, match="redirect"):
        run(get_provider("local", model="m", base_url=mock.url))
    with pytest.raises(ProviderError):
        get_provider("openai", base_url=mock.url)


def test_openai(mock):
    mock.replies["/responses"] = (200, {"status": "completed", "output": [
        {"type": "reasoning"}, {"type": "message", "content": [{"type": "output_text", "text": "{}"}]}]})
    assert run(provider("openai", mock)) == "{}"
    sent = mock.json()
    assert sent["store"] is False and sent["model"] == "gpt-6.1-terra" and sent["text"]["format"]["strict"]
    assert mock.requests[-1][2]["Authorization"] == f"Bearer {SECRET}"
    mock.replies["/responses"] = (200, {"status": "completed", "output": [
        {"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]})
    with pytest.raises(ProviderError) as caught:
        run(provider("openai", mock))
    assert caught.value.kind == "refused"


def test_gemini(mock):
    mock.replies["/interactions"] = (200, {"status": "completed", "steps": [
        {"type": "thought"}, {"type": "model_output", "content": [{"type": "text", "text": "{}"}]}]})
    assert run(provider("gemini", mock)) == "{}"
    assert mock.json()["store"] is False and mock.json()["response_format"]["mime_type"] == "application/json"


def test_claude(mock):
    mock.replies["/messages"] = (200, {"stop_reason": "end_turn", "content": [
        {"type": "thinking", "thinking": ""}, {"type": "text", "text": "{}"}]})
    assert run(provider("claude", mock)) == "{}"
    assert mock.json()["model"] == "claude-sonnet-5-6"
    assert mock.requests[-1][2]["anthropic-version"] == "2026-10-21"
    mock.replies["/messages"] = (200, {"stop_reason": "refusal", "content": []})
    with pytest.raises(ProviderError, match="refused"):
        run(provider("claude", mock))


@pytest.mark.parametrize(
    "status,body,kind",
    [
        (401, {"error": {"message": f"Incorrect key {SECRET}"}}, "key"),
        (400, {"error": {"status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}]}}, "key"),
        (429, {"error": {"code": "insufficient_quota"}}, "quota"),
        (402, {"error": {"type": "billing_error"}}, "quota"),
        (403, {"error": {}}, "refused"),
        (404, {"error": {"message": "no model"}}, "model"),
        (529, b"<html>", "busy"),
        (400, {"error": {"message": f"odd {SECRET}"}}, "request"),
    ],
)
def test_errors(mock, status, body, kind):
    mock.replies["/messages"] = (status, body)
    with pytest.raises(ProviderError) as caught:
        run(provider("claude", mock))
    assert caught.value.kind == kind and SECRET not in str(caught.value)


def test_offline_and_timeout_and_missing_key(mock):
    with pytest.raises(ProviderError) as caught:
        run(get_provider("local", model="m", base_url="http://127.0.0.1:9/v1"))
    assert caught.value.kind == "offline"
    mock.replies["/chat/completions"] = lambda body: time.sleep(1) or (200, {})
    p = get_provider("local", model="m", base_url=mock.url)
    p.timeout = 0.2
    with pytest.raises(ProviderError) as caught:
        run(p)
    assert caught.value.kind == "timeout"
    with pytest.raises(ProviderError, match="No Claude API key"):
        run(get_provider("claude"))


def test_chatgpt_sign_in_stream_refresh_sign_out(mock, monkeypatch, store):
    monkeypatch.setattr(chatgpt, "AUTH_BASE", mock.url)
    seen = {}
    mock.replies["/.well-known/openid-configuration"] = (200, {
        "issuer": mock.url, "jwks_uri": mock.url + "/jwks", "revocation_endpoint": mock.url + "/revoke"})
    mock.replies["/jwks"] = (200, {"keys": [{"kty": "RSA", "kid": "k1", "n": b64(N.to_bytes((N.bit_length() + 7) // 8, "big")),
                                             "e": b64(E.to_bytes(3, "big"))}]})
    scope = f"openid {chatgpt.PLAN_SCOPE}"

    def token(body):
        form = {k: v[0] for k, v in parse_qs(body.decode()).items()}
        if form["grant_type"] == "refresh_token":
            return 200, {"access_token": "access-2", "refresh_token": "refresh-2", "expires_in": 3600}
        challenge = b64(hashlib.sha256(form["code_verifier"].encode()).digest())
        assert challenge == seen["code_challenge"] and form["client_id"] == "oaiapp_1"
        claims = {"iss": mock.url, "aud": "oaiapp_1", "sub": "user-1", "exp": time.time() + 600,
                  "nonce": seen["nonce"], "email": "test@example.com"}
        return 200, {"access_token": "access-1", "refresh_token": "refresh-1", "scope": scope,
                     "id_token": make_jwt(claims), "expires_in": 3600}

    mock.replies["/api/accounts/oauth/token"] = token

    def browser(url):
        seen.update({k: v[0] for k, v in parse_qs(urlsplit(url).query).items()})
        back = seen["redirect_uri"] + f"?code=c&state={seen['state']}&client_id=oaiapp_1"
        threading.Thread(target=lambda: urlopen(back).read(), daemon=True).start()

    assert credentials.chatgpt_sign_in(browser, timeout=10) == "test@example.com"
    assert seen["client_id"] == "dynamic_agent_client" and seen["agent_name_hint"] == "camera-flux"
    assert seen["ext_agent_host_id"].startswith("urn:uuid:") and seen["redirect_uri"].startswith("http://127.0.0.1:")
    assert credentials.status()["chatgpt"] == {"ready": True, "account": "test@example.com"}
    assert b"access-1" not in (store / "credentials.bin").read_bytes()

    mock.replies["/models"] = (200, {"models": [{"slug": "gpt-x", "visibility": "list"},
                                                {"slug": "hidden", "visibility": "hide"}]})
    stream = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in [
        {"type": "response.output_text.delta", "delta": "{"},
        {"type": "response.output_text.delta", "delta": "}"},
        {"type": "response.completed"}])
    mock.replies["/responses"] = [(401, {"detail": "expired"}), (200, stream)]
    p = provider("chatgpt", mock)
    assert run(p) == "{}" and p.model == "gpt-x"
    sent = mock.json()
    assert sent["store"] is False and sent["stream"] is True and "max_output_tokens" not in sent
    assert mock.requests[-1][2]["Authorization"] == "Bearer access-2"

    failed = {"type": "response.failed", "response": {"error": {"code": "subscription_sharing_usage_limit_exceeded"}}}
    mock.replies["/responses"] = (200, b"data: " + json.dumps(failed).encode() + b"\n\n")
    with pytest.raises(ProviderError) as caught:
        run(p)
    assert caught.value.kind == "quota"

    mock.replies["/revoke"] = (200, b"")
    assert credentials.forget("chatgpt") is None
    assert parse_qs(mock.requests[-1][3].decode())["token"] == ["refresh-2"]
    assert credentials.status()["chatgpt"] == {"ready": False, "account": ""}
    with pytest.raises(ProviderError, match="Not signed in"):
        chatgpt.access_token()


def test_bad_id_tokens_are_refused(mock, monkeypatch):
    monkeypatch.setattr(chatgpt, "AUTH_BASE", mock.url)
    mock.replies["/.well-known/openid-configuration"] = (200, {"issuer": mock.url, "jwks_uri": mock.url + "/jwks"})
    mock.replies["/jwks"] = (200, {"keys": [{"kty": "RSA", "kid": "k1", "n": b64(N.to_bytes((N.bit_length() + 7) // 8, "big")),
                                             "e": b64(E.to_bytes(3, "big"))}]})
    good = {"iss": mock.url, "aud": "c", "sub": "s", "exp": time.time() + 600, "nonce": "n"}
    assert chatgpt.verify_id_token(make_jwt(good), "c", "n")["sub"] == "s"
    bad = [make_jwt({**good, key: value}) for key, value in
           (("iss", "other"), ("aud", "x"), ("nonce", "x"), ("exp", 1))]
    bad += [make_jwt(good, d=D + 2), "a.b.c", make_jwt(good)[:-8] + "AAAAAAAA"]
    for token in bad:
        with pytest.raises(ProviderError):
            chatgpt.verify_id_token(token, "c", "n")


def test_dead_refresh_token_is_removed(mock, monkeypatch):
    monkeypatch.setattr(chatgpt, "AUTH_BASE", mock.url)
    with credentials.locked() as data:
        data["chatgpt"] = {"client_id": "c", "refresh_token": "r", "access_token": "a", "expires_at": 0,
                           "plan_usage": True}
    mock.replies["/api/accounts/oauth/token"] = (400, {"error": "invalid_grant"})
    with pytest.raises(ProviderError, match="has ended"):
        chatgpt.access_token()
    assert credentials.status()["chatgpt"]["ready"] is False


@pytest.mark.parametrize(
    "name,path,body",
    [
        ("local", "/chat/completions", {"choices": [1]}),
        ("local", "/chat/completions", {"choices": {"a": 1}}),
        ("local", "/chat/completions", {"choices": [{"message": "x"}]}),
        ("openai", "/responses", {"status": "completed", "output": [1]}),
        ("openai", "/responses", {"status": "completed", "output": 5}),
        ("gemini", "/interactions", {"status": "completed", "steps": [1]}),
        ("claude", "/messages", {"content": ["x"]}),
        ("claude", "/messages", {"content": [{"type": "text", "text": 5}]}),
    ],
)
def test_malformed_answers(mock, name, path, body):
    mock.replies[path] = (200, body)
    with pytest.raises(ProviderError):
        run(provider(name, mock, **({"model": "m"} if name == "local" else {})))


@pytest.mark.parametrize(
    "models,stream",
    [
        ({"models": [1]}, b""),
        ({"models": [{"slug": "m", "visibility": "list"}]}, b'data: {"type": 5}\n\n'),
        ({"models": [{"slug": "m", "visibility": "list"}]}, b'data: {"type": "response.failed", "response": "x"}\n\n'),
    ],
)
def test_malformed_chatgpt_answers(mock, monkeypatch, models, stream):
    monkeypatch.setattr(chatgpt, "access_token", lambda **_: "t")
    mock.replies["/models"] = (200, models)
    mock.replies["/responses"] = (200, stream)
    with pytest.raises(ProviderError):
        run(provider("chatgpt", mock))


def test_a_busy_file_does_not_lose_the_new_data(monkeypatch):
    credentials.save_key("openai", SECRET)
    real, calls = os.replace, []

    def busy(times):
        def replace(*args):
            calls.append(1)
            if len(calls) <= times:
                raise PermissionError("in use")
            real(*args)

        return replace

    monkeypatch.setattr(os, "replace", busy(3))
    credentials.save_key("openai", "test-key-111111111111")
    assert len(calls) == 4 and credentials.load_key("openai") == "test-key-111111111111"

    calls.clear()
    monkeypatch.setattr(credentials, "REPLACE_SECONDS", 0.2)
    monkeypatch.setattr(os, "replace", busy(10**9))
    with pytest.raises(CameraFluxError, match="could not be saved"):
        credentials.save_key("openai", "test-key-222222222222")
    assert credentials.load_key("openai") == "test-key-222222222222"  # still in memory
    monkeypatch.setattr(os, "replace", real)
    with credentials.locked():
        pass  # the next use writes it
    monkeypatch.setattr(credentials, "_unsaved", None)
    assert credentials.load_key("openai") == "test-key-222222222222"


@pytest.mark.parametrize("url", ["http://127.0.0.1:abc/v1", "http://127.0.0.1:99999/v1", "http://[::1/v1"])
def test_bad_local_address(url):
    with pytest.raises(ProviderError):
        get_provider("local", base_url=url)
