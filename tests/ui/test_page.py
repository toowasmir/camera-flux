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


def test_figure_overlay_uses_moving_camera_and_draws_scene_surfaces(tmp_path):
    shutil.copy(STATIC / "figure.js", tmp_path / "figure.js")
    (tmp_path / "package.json").write_text(json.dumps({"type": "module"}), encoding="utf-8")
    (tmp_path / "scenario.js").write_text(r"""
import assert from "node:assert/strict";
import { Figure } from "./figure.js";
globalThis.devicePixelRatio = 1;
const calls = [];
const ctx = {
  setTransform() {}, clearRect() {}, save() {}, restore() {}, beginPath() {}, rect() {}, clip() {}, stroke() {},
  moveTo(x, y) { calls.push(["moveTo", x, y]); }, lineTo(x, y) { calls.push(["lineTo", x, y]); },
};
const canvas = { clientWidth: 200, clientHeight: 200, width: 0, height: 0, getContext: () => ctx };
const figure = new Figure(canvas);
const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const base = { fps: 1, names: ["Hips", "Spine"], parents: [-1, 0], frames: [[0, 0, 2, 0, 1, 2], [2, 0, 2, 2, 1, 2]],
  camera: { K: [[100, 0, 100], [0, 100, 100], [0, 0, 1]], R: identity, t: [0, 0, 0], size: [100, 100] } };
let seen = null; figure.body = (Q) => { seen = Q; };
figure.load({ ...base, camera: { ...base.camera, Rs: [identity, identity], ts: [[0, 0, 0], [10, 0, 0]] } });
figure.overlay(1, { x: 0, y: 0, w: 100, h: 100 }, 0);
assert.ok(Math.abs(seen[0][0] + 300) < 1e-6 && Math.abs(seen[0][2] - 2) < 1e-6, "moving camera frame 1 is used");
figure.load({ ...base, camera: { ...base.camera, Rs: [identity], ts: [[0, 0, 0]] } });
figure.overlay(1, { x: 0, y: 0, w: 100, h: 100 }, 0);
assert.ok(Math.abs(seen[0][0] - 200) < 1e-6 && Math.abs(seen[0][2] - 2) < 1e-6, "mismatched trajectory length falls back to static camera");
calls.length = 0;
figure.floor = () => {}; figure.shadow = () => {}; figure.body = () => {};
const surface = (id, kind, center, size) => ({ id, kind, center, size, rotation: identity });
figure.load({ ...base, camera: { ...base.camera, t: [0, 0, 5] }, scene: [
  surface("floor", "floor", [0, 0, 0], [1, 0.05, 1]), surface("fence_1", "fence", [0, 1, 0], [2, 1.2, 0.12])] });
figure.orbit(0);
assert.equal(calls.filter((c) => c[0] === "moveTo").length, 12);
assert.equal(calls.filter((c) => c[0] === "lineTo").length, 12);
""", encoding="utf-8")
    done = subprocess.run([NODE, "scenario.js"], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr[-3000:]


def test_figure_overlay_skips_joints_behind_the_camera(tmp_path):
    shutil.copy(STATIC / "figure.js", tmp_path / "figure.js")
    (tmp_path / "package.json").write_text(json.dumps({"type": "module"}), encoding="utf-8")
    (tmp_path / "scenario.js").write_text(r"""
import assert from "node:assert/strict";
import { Figure } from "./figure.js";
globalThis.devicePixelRatio = 1;
const calls = [];
const ctx = {
  setTransform() {}, clearRect() {}, save() {}, restore() {}, beginPath() {}, rect() {}, clip() {}, stroke() {},
  moveTo(x, y) { calls.push(x, y); }, lineTo(x, y) { calls.push(x, y); },
};
const canvas = { clientWidth: 300, clientHeight: 300, width: 0, height: 0, getContext: () => ctx };
const figure = new Figure(canvas);
const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
figure.load({ fps: 1, names: ["Hips", "Spine", "Head"], parents: [-1, 0, 1],
  frames: [[0, 0, -1, 0, 1, 2, 0, 1.6, 3]],
  camera: { K: [[100, 0, 150], [0, 100, 150], [0, 0, 1]], R: identity, t: [0, 0, 0], size: [300, 300] } });
figure.overlay(0, { x: 0, y: 0, w: 300, h: 300 }, 0);
assert.ok(calls.length > 0, "the bone in front of the camera is still drawn");
assert.ok(calls.every((v) => Number.isFinite(v) && Math.abs(v) < 1e5), "no NaN, Infinity or huge coordinates");
""", encoding="utf-8")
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


_PROJECT = """
const layers = [{ start: 0, end: 38, chosen: 1, versions: [{ kind: "read", score: 60 }, { kind: "ai", score: 80 }] }];
const project = (edits) => ({ fps: 25, frames: 75, layers, edits, likeness: null, quality: 70 });
import { Studio } from "./studio.js";
let sent = null;
const ui = { $, t: (key) => key, number: String, clock: String, seek() {}, redraw() {}, edit() {}, run: async (call) => { await call(); return true; },
  api: { choose: async (...a) => { sent = ["choose", ...a]; }, redo: async (...a) => { sent = ["redo", ...a]; }, edits: async (e) => { sent = e; } } };
const studio = new Studio(ui);
"""


def test_edits_survive_the_edit_panel_unchanged(tmp_path: Path) -> None:
    _run(tmp_path, _PROJECT + """
const edits = [{ type: "speed", factor: 2, start: 10, end: 20 }, { type: "speed", factor: 0.5, start: 40, end: 50 }, { type: "jump_height", factor: 1.2 },
  { type: "soft_landing", amount: 0.5 }, { type: "mirror" }, { type: "trim", start: 5, end: 60 }];
studio.load(project(edits));
const sorted = (list) => list.map((e) => JSON.stringify(e, Object.keys(e).sort())).sort();
assert.deepEqual(sorted(studio.edits()), sorted(edits));
studio.load(project([])); assert.deepEqual(studio.edits(), []);
""")


def test_a_part_is_chosen_in_frames_and_keeps_a_shortest_length(tmp_path: Path) -> None:
    _run(tmp_path, _PROJECT + """
studio.load(project([])); assert.equal(studio.part, null);
studio.movePart(0, 0.5); assert.deepEqual(studio.part, [38, 75]); assert.equal(studio.layer, -1);
studio.movePart(1, 0); assert.deepEqual(studio.part, [38, 46]);
studio.movePart(0, 0.4); assert.equal(studio.layer, 0);
studio.choosePart([0, 75]); assert.equal(studio.part, null);
""")


def test_waiting_and_failed_videos_are_still_shown_after_a_reload(tmp_path: Path) -> None:
    _run(tmp_path, r"""
const video = { id: "v", name: "a.mp4", width: 2, height: 2, fps: 25, frames: 25, duration: 1 };
server["api/ai"] = () => [200, { providers: {} }];
server["api/results"] = () => [200, []];
server["api/state"] = () => [200, { setup: [], video, trim: [0, 1], job: { kind: "make", state: "cancelled", seconds: [null, null, null, null, null], error: "" },
  queue: [{ id: "q", name: "b.mp4" }], queue_failed: [{ name: "c.mp4", error: "No person was found." }] }];
await import("./app.js"); await wait();
assert.equal(document.body.dataset.view, "failed");
assert.equal($("queueList").children.length, 1);
assert.match($("queueFailed").children[0].textContent, /c\.mp4.*No person was found/);
""")


@pytest.mark.parametrize("older", [False, True])
def test_a_failed_change_is_told_when_a_waiting_video_follows_at_once(tmp_path: Path, older: bool) -> None:
    _run(tmp_path, f"const older = {str(older).lower()};" + r"""
const video = { id: "v", name: "a.mp4", width: 2, height: 2, fps: 25, frames: 25, duration: 1 }, seconds = [null, null, null, null, null];
let state = { setup: [], video: older ? null : video, trim: older ? null : [0, 1], queue: [], queue_failed: [], last: null, job: { kind: "change", state: "running", stage: 0, seconds, files: [], warnings: [], frames: 25 } };
server["api/ai"] = () => [200, { providers: {} }]; server["api/results"] = () => [200, []];
server["api/preview.json"] = () => [404, { error: "x" }]; server["api/project"] = () => [404, { error: "x" }];
server["api/state"] = () => [200, state];
import("./app.js"); await wait();
assert.equal(document.body.dataset.view, "done");
state = { ...state, trim: [0, 1], video: { ...video, id: "w", name: "b.mp4" }, last: { kind: "change", state: "failed", error: "The disk is full.", name: "a" },
  job: { kind: "make", state: "running", stage: 1, seconds, done: 0, total: 0, elapsed: 0 } }; await wait();
assert.equal(document.body.dataset.view, "running");
assert.match($("notice").textContent, /The disk is full/);
const asked = calls.length; await wait(); assert.ok(calls.length > asked, "the page follows the new job");
state = { ...state, job: { ...state.job, state: "cancelled" } }; await wait();
""")


def test_a_video_that_starts_while_others_are_still_uploaded_is_shown(tmp_path: Path) -> None:
    _run(tmp_path, r"""
const video = { id: "v", name: "a.mp4", width: 2, height: 2, fps: 25, frames: 25, duration: 1 }, seconds = [null, null, null, null, null];
const done = { kind: "make", state: "done", stage: 4, seconds, files: [], warnings: [], frames: 25 };
let state = { setup: [], video, trim: [0, 1], queue: [], queue_failed: [], last: null, job: done };
server["api/ai"] = () => [200, { providers: {} }]; server["api/results"] = () => [200, []];
server["api/preview.json"] = () => [404, { error: "x" }]; server["api/project"] = () => [404, { error: "x" }];
server["api/state"] = () => [200, state];
globalThis.URL = { createObjectURL: () => "blob:x", revokeObjectURL() {} };
globalThis.XMLHttpRequest = class { constructor() { this.upload = {}; } open() {} setRequestHeader() {} getResponseHeader() { return "application/json"; } abort() {}
  addEventListener(name, f) { this["on" + name] = f; }
  send() { this.status = 200; this.response = { ...video, id: "w" }; this.responseText = JSON.stringify(this.response); this.onload(); } };
server["api/start"] = () => { state = { ...state, video: { ...video, id: "w" }, job: { kind: "make", state: "running", stage: 1, seconds, done: 0, total: 0, elapsed: 0 } }; return [200, state.job]; };
await import("./app.js"); await wait();
assert.equal(document.body.dataset.view, "done");
$("moreFiles").onchange({ target: { files: [{ name: "b.mp4", type: "video/mp4" }], value: "" } }); await wait();
assert.equal(JSON.parse(calls.find((c) => c.route === "api/start").body).queue, true);
assert.equal(document.body.dataset.view, "running");
state = { ...state, job: { ...state.job, state: "cancelled" } }; await wait();
""")
