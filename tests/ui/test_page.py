"""app.js run in Node against a stand-in page and server; skipped without Node."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[2] / "camera_flux" / "ui" / "static"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node is not installed")

_PAGE = r"""
const elements = new Map();
function element(key) {
  if (!elements.has(key)) {
    const e = { key, hidden: false, disabled: false, textContent: "", value: "", checked: false, clientWidth: 100, clientHeight: 100,
      paused: true, dataset: {}, style: {}, children: [], files: [], refiner: { value: "guided" }, camera: { value: "auto" }, listeners: {},
      addEventListener() {}, removeEventListener() {}, setAttribute() {}, getAttribute: () => null, removeAttribute() {}, toggleAttribute() {},
      hasAttribute: () => false, getContext: () => null, focus() {}, click() {}, pause() {}, load() {}, play: async () => {},
      append(...c) { this.children.push(...c); }, replaceChildren(...c) { this.children = c; this.redrawn = (this.redrawn || 0) + 1; },
      querySelector: () => null, classList: { add() {}, remove() {} } };
    elements.set(key, e);
  }
  return elements.get(key);
}
let made = 0;
globalThis.document = { body: element("body"), documentElement: {}, getElementById: (id) => element("#" + id),
  createElement: () => element("new" + made++), querySelector: (s) => element(s), querySelectorAll: (s) => s.startsWith("[data-bind") ? [element(s)] : [] };
globalThis.matchMedia = () => ({ matches: true });
globalThis.localStorage = { getItem: () => "en", setItem() {} };
globalThis.requestAnimationFrame = () => {};
globalThis.addEventListener = () => {};
globalThis.setInterval = () => {};
const later = globalThis.setTimeout; globalThis.setTimeout = (f) => later(f, 1);
export const wait = () => new Promise((r) => later(r, 60));
export const $ = (id) => element("#" + id), bound = (name) => element(`[data-bind="${name}"]`).textContent;
export const calls = [], server = {};
globalThis.fetch = async (path, options) => {
  const route = path.split("?")[0]; calls.push({ route, body: options?.body });
  const [status, body] = server[route](options);
  return { ok: status < 300, status, headers: { get: () => "application/json" }, json: async () => structuredClone(body) };
};
server["idle.json"] = () => [200, { fps: 1, frames: [1] }];
"""


def _run(tmp_path: Path, scenario: str) -> None:
    for script in STATIC.glob("*.js"):
        shutil.copy(script, tmp_path / script.name)
    (tmp_path / "figure.js").write_text("export class Figure { load() {} orbit() {} overlay() {} clear() {} }", encoding="utf-8")
    (tmp_path / "picture.js").write_text("export class Picture { draw() {} clear() {} }", encoding="utf-8")
    (tmp_path / "package.json").write_text(json.dumps({"type": "module"}), encoding="utf-8")
    (tmp_path / "page.js").write_text(_PAGE, encoding="utf-8")
    (tmp_path / "scenario.js").write_text(
        'import assert from "node:assert/strict";\nimport { $, bound, calls, server, wait } from "./page.js";\n' + scenario,
        encoding="utf-8",
    )
    done = subprocess.run([NODE, "scenario.js"], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr[-3000:]


def test_consent_follows_the_question_that_is_open(tmp_path):
    _run(tmp_path, r"""
const question = (id) => ({ id, provider: "openai", label: "OpenAI", destination: "api.openai.com", sheets: 1, request: "wish " + id });
const video = { id: "v", name: "a.mp4", width: 2, height: 2, fps: 25, frames: 25, duration: 1 };
let job = { state: "running", stage: 2, seconds: [null, null, null, null, null], done: 0, total: 0, elapsed: 0, consent: question("a") };
server["api/state"] = () => [200, { setup: [], video, trim: [0, 1], job }];
server["api/ai"] = () => [200, { providers: {} }];
let answer = 200;
server["api/consent"] = () => [answer, answer === 200 ? { ok: true } : { error: "That question is no longer open." }];
await import("./app.js"); await wait();
assert.match(bound("consentRequest"), /wish a/);

job = { ...job, consent: question("b") }; await wait();
assert.match(bound("consentRequest"), /wish b/, "another tab started a new job: the page must show its question");

answer = 409; job = { ...job, consent: question("c") };
$("send").onclick(); await wait();
assert.equal(JSON.parse(calls.find((c) => c.route === "api/consent").body).id, "b", "the answer names the question that was shown");
assert.match(bound("consentRequest"), /wish c/);
assert.equal($("send").disabled, false);
assert.match($("notice").textContent, /no longer open/);

answer = 200; $("send").onclick(); await wait();
assert.equal(JSON.parse(calls.filter((c) => c.route === "api/consent").at(-1).body).id, "c");
job = { ...job, state: "failed", consent: undefined, error: "x" }; await wait();
""")


def test_a_reload_during_the_chatgpt_sign_in_still_notices_its_end(tmp_path):
    _run(tmp_path, r"""
let asked = 0;
server["api/state"] = () => [200, { setup: [], video: null, trim: [0, 0], job: null }];
server["api/ai"] = () => [200, { providers: { chatgpt: ++asked > 3 }, signing_in: asked <= 3 }];
await import("./app.js"); await wait();
assert.equal(asked, 4);
""")
