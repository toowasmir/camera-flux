import { STRINGS } from "./strings.js";
import { Figure } from "./figure.js";
import { Picture } from "./picture.js";
import { api } from "./api.js";

const $ = (id) => document.getElementById(id), body = document.body;
const figure = new Figure($("figure")), picture = new Picture($("picture")), source = $("source");
const result = Object.assign(document.createElement("video"), { muted: true, loop: true, playsInline: true });
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const app = { view: "empty", mode: "skeleton", wipe: .3, video: null, trim: [0, 0], job: null, setup: [], ai: { providers: {} }, motion: null, idle: null, started: performance.now(), thumbs: 0 };

/* words */
let lang = localStorage.getItem("lang") || (navigator.language.startsWith("tr") ? "tr" : "en");
const t = (key, values = {}) => STRINGS[lang][key].replace(/\{(\w+)\}/g, (_, k) => values[k]);
const number = (v, digits = 1) => v.toLocaleString(lang, { maximumFractionDigits: digits });
const size = (b) => b >= 1e9 ? `${number(b / 1e9)} GB` : b >= 1e6 ? `${number(b / 1e6, 0)} MB` : `${number(Math.max(1, b / 1e3), 0)} KB`;
const span = (s) => s < 60 ? t("sec", { n: Math.max(1, Math.round(s)) }) : s < 600 && s % 60 >= 30 ? `${t("min", { n: Math.floor(s / 60) })} ${t("sec", { n: 30 })}` : t("min", { n: Math.round(s / 60) });
const clock = (s) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
const bind = (name, text) => document.querySelectorAll(`[data-bind="${name}"]`).forEach((e) => { e.textContent = text; });

function show(view) { if (view !== app.view) $("notice").textContent = ""; app.view = view; body.dataset.view = view; words(); }
function words() {
  document.documentElement.lang = lang;
  document.querySelectorAll("[data-t]").forEach((e) => { e.textContent = t(e.dataset.t); });
  document.querySelectorAll("[data-t-label]").forEach((e) => e.setAttribute("aria-label", t(e.dataset.tLabel)));
  document.querySelectorAll("[data-lang]").forEach((e) => e.setAttribute("aria-pressed", e.dataset.lang === lang));
  document.querySelectorAll("[data-mode]").forEach((e) => e.setAttribute("aria-checked", e.dataset.mode === app.mode));
  body.toggleAttribute("data-orbit", app.view === "empty" || app.view === "reading" || (app.view === "done" && app.mode === "orbit"));
  $("caption").textContent = app.view === "empty" ? t("idleCaption") : app.view === "done" && app.motion && app.mode === "orbit" ? t("orbitCaption") : app.video?.silent && ["ready", "running", "consent"].includes(app.view) ? t("cannotPlay") : app.view === "done" && !app.motion ? t("noPreview") : "";
  if (app.video) { const v = app.video; bind("name", v.name); bind("facts", t("facts", { w: v.width, h: v.height, fps: number(v.fps, 2) })); }
  if (app.view === "ready") options(); if (app.view === "running") progress(); if (app.view === "consent") consent(); if (app.view === "done") files();
  if (app.view === "failed") { const c = app.job.state === "cancelled"; bind("failTitle", t(c ? "cancelledTitle" : "failTitle")); bind("error", c ? t("cancelledBody") : app.job.key ? t(app.job.key) : app.job.error); }
}

/* settings */
function options() {
  const v = app.video, need = app.setup.filter((m) => (!m.optional || $("options").refiner.value === "vitmatte") && (!m.fill || $("fill").checked));
  const unready = aiPanel();
  const bytes = need.reduce((a, m) => a + m.size, 0); $("licences").hidden = !need.length; bind("setupTitle", t("setupTitle", { size: size(bytes) }));
  $("licenceList").replaceChildren(...need.map((m) => { const li = document.createElement("li"), a = Object.assign(document.createElement("a"), { href: m.url, target: "_blank", rel: "noreferrer", textContent: m.licence }); li.append(`${m.name}, ${size(m.size)}`, a); return li; }));
  // Measured on an RTX 5070: motion and reading about 0.25 s a frame, the cut-out 0.55 s a frame at 2160 x 4096.
  const frames = (app.trim[1] - app.trim[0]) * v.fps, work = 12 + frames * (.23 + .58 * Math.min(1, .15 + v.width * v.height / 8.85e6));
  bind("estimate", t("estimate", { time: span(work) })); $("start").disabled = (need.length > 0 && !$("accept").checked) || unready;
}

/* optional AI */
function aiPanel() { // returns true when a provider is chosen that is not set up yet
  const p = $("ai").value, ready = !!app.ai.providers[p], local = p === "local", account = p === "chatgpt", waiting = account && !!app.ai.signing_in;
  $("aiBox").hidden = !Object.keys(app.ai.providers).length; $("aiSetup").hidden = !p || ready; $("aiForget").hidden = !ready; $("request").disabled = !ready;
  $("aiKeyField").hidden = $("aiSave").hidden = account; $("aiSignIn").hidden = !account; $("aiSignIn").disabled = waiting;
  $("aiKey").type = local ? "text" : "password"; $("aiKey").placeholder = local ? "http://127.0.0.1:11434/v1" : "";
  $("aiKeyLabel").textContent = t(local ? "aiAddress" : "aiKey"); $("aiSetupHelp").textContent = waiting ? t("aiWaiting") : t(local ? "aiLocalHelp" : account ? "aiAccountHelp" : "aiKeyHelp");
  $("aiAccount").hidden = !(account && ready && app.ai.account); $("aiAccount").textContent = app.ai.account ? t("aiSignedIn", { name: app.ai.account }) : "";
  $("request").placeholder = t(ready ? "requestExample" : "requestLocked");
  return !!p && !ready;
}
function aiState(state) { app.ai = state; if (state.error) $("notice").textContent = state.error; else if (state.note) $("notice").textContent = state.note; if (app.view === "ready") options(); }
async function aiDo(action) {
  const p = $("ai").value, key = $("aiKey").value.trim(); if (action === "save" && !key) return $("aiKey").focus();
  const buttons = [$("aiSave"), $("aiSignIn"), $("aiForget")]; $("notice").textContent = ""; buttons.forEach((b) => { b.disabled = true; });
  try { const state = await api.aiSetup(action, p, action === "save" ? key : undefined); $("aiKey").value = ""; buttons.forEach((b) => { b.disabled = false; }); aiState(state); } catch (e) { buttons.forEach((b) => { b.disabled = false; }); notice(e); }
  await followSignIn();
}
async function followSignIn() { // until the sign-in in the browser is over, also one started before a reload
  while (app.ai.signing_in) { await new Promise((r) => setTimeout(r, 1000)); try { aiState(await api.ai()); } catch (e) { return notice(e); } }
}
function consent() {
  const c = app.job.consent; if (!c) return; app.asked = c.id;
  const local = c.provider === "local";
  bind("consentText", t(local ? "consentLocal" : "consentText", { n: c.sheets, name: local ? t("ai_local") : c.label, place: c.destination }));
  bind("consentRequest", c.request ? t("consentRequest", { text: c.request }) : "");
  $("sheets").replaceChildren(...Array.from({ length: c.sheets }, (_, i) => {
    const li = document.createElement("li"), src = api.sheet(i + 1), a = Object.assign(document.createElement("a"), { href: src, target: "_blank" });
    a.append(Object.assign(document.createElement("img"), { src, alt: t("sheet", { n: i + 1 }) })); li.append(a); return li;
  }));
  $("send").disabled = $("noAi").disabled = false;
}
async function answer(send) {
  $("send").disabled = $("noAi").disabled = true;
  try { await api.consent(send, app.asked); app.job.consent = null; app.job.asking = send; show("running"); }
  catch (e) { // e.g. another window started a new job: show what is true now
    if (e.status === 409) { const s = await api.state().catch(() => null); if (s) app.job = s.job; }
    if (app.job.consent) consent(); else show("running"); notice(e);
  }
}

/* progress */
const note = (j) => j.stage ? t("framesOf", { done: j.done, total: j.total }) : t("mbOf", { done: size(j.done), total: size(j.total) });
function progress() {
  const j = app.job, first = j.seconds[0] === null && j.stage !== 0 ? 1 : 0, list = [], now = $("steps").querySelector(".now");
  if (now && now.dataset.key === `${lang}${j.stage}${!!j.total}${!!j.asking}`) { // same step: only move the numbers, so the bar keeps its motion
    now.querySelector("time").textContent = clock(j.elapsed); const bar = now.querySelector("progress"); if (j.total) { bar.max = j.total; bar.value = j.done; now.querySelector("small").textContent = note(j); }
  } else {
  for (let i = first; i < 5; i++) {
    const li = document.createElement("li"), name = document.createElement("span"), time = document.createElement("time"); name.textContent = t(`step${i}`); li.append(name, time);
    if (i < j.stage) { li.className = "past"; time.textContent = j.seconds[i] == null ? "" : clock(j.seconds[i]); }
    if (i === j.stage) {
      li.className = "now"; li.dataset.key = `${lang}${j.stage}${!!j.total}${!!j.asking}`; time.textContent = clock(j.elapsed); const bar = document.createElement("progress"), small = document.createElement("small");
      if (j.total) { bar.max = j.total; bar.value = j.done; small.textContent = note(j); } else small.textContent = j.asking ? t("asking") : i === 2 ? t("step2Help") : "";
      li.append(bar, small);
    }
    list.push(li);
  }
  $("steps").replaceChildren(...list); }
  const left = j.total && j.done > j.total * .03 && (j.stage === 4 || j.stage === 0) ? j.elapsed / j.done * (j.total - j.done) : null;
  bind("eta", left == null ? t("etaWork") : t("etaLeft", { time: span(left) })); $("cancel").textContent = t(j.cancelling ? "cancelling" : "cancel"); $("cancel").disabled = !!j.cancelling;
  const [a, b] = app.trim.map((x) => x / app.video.duration); $("finished").style.left = `${a * 100}%`; $("finished").style.width = `${j.stage === 4 && j.total ? (b - a) * 100 * j.done / j.total : 0}%`;
}
function files() {
  const j = app.job, what = { fbx: "f_fbx", bvh: "f_bvh", mp4: "f_mask", json: "f_json" }, edited = (f) => f.name.startsWith("motion_edited."); bind("doneFacts", t("doneFacts", { n: j.frames, time: span(j.seconds.reduce((a, s) => a + (s || 0), 0)) }));
  const rank = (f) => (edited(f) ? -20 : f.character ? -10 : 0) + ["fbx", "mp4", "bvh", "json"].indexOf(f.name.split(".").pop());
  $("files").replaceChildren(...[...j.files].sort((a, b) => rank(a) - rank(b)).map((f) => { const li = document.createElement("li"), s = document.createElement("span"), b = document.createElement("span"), m = document.createElement("small"); s.textContent = f.name; b.textContent = size(f.size); b.className = "quiet"; m.textContent = t(f.character ? "f_character" : edited(f) ? "f_edited" : f.name === "plan.json" ? "f_plan" : what[f.name.split(".").pop()]); li.append(s, b, m); return li; }));
  $("warnings").replaceChildren(...[...j.warnings, ...(j.character?.warnings || [])].map((w) => Object.assign(document.createElement("li"), { textContent: w }))); $("openBlender").hidden = $("character").hidden = !j.blender; character();
  $("understood").hidden = !j.understood; $("summary").textContent = j.understood?.summary || "";
  $("notes").replaceChildren(...(j.understood?.notes || []).map((n) => Object.assign(document.createElement("li"), { textContent: n })));
  $("quality").hidden = j.quality == null; $("quality").textContent = j.quality == null ? "" : t("quality", { n: number(j.quality) });
  $("filled").hidden = !j.filled; $("filled").textContent = j.filled ? t("filled", { times: j.filled.map(([a, b]) => `${clock(a)}–${clock(b)}`).join(", ") }) : "";
}
function character() {
  const c = app.job.character, busy = c?.state === "running"; $("characterBusy").hidden = $("cancelCharacter").hidden = !busy; $("characterFile").disabled = busy;
  $("characterText").textContent = !c ? t("characterHelp") : busy ? t("characterBusy", { name: c.name }) : c.state === "done" ? t("characterDone", { name: c.file }) : `${t("characterFail", { name: c.name })}. ${c.error}`;
  $("openCharacter").hidden = c?.state !== "done"; $("openCharacter").textContent = c?.file ? t("openCharacter", { name: c.file }) : "";
}
const notice = (e) => { $("notice").textContent = e.status ? e.message : t("lost"); };

/* video in */
async function take(file) {
  if (!file || ["running", "reading", "consent"].includes(app.view)) return;
  if (/\.(fbx|glb|gltf|vrm|blend)$/i.test(file.name)) { if (app.view === "done") return putOn(file); $("notice").textContent = t("notVideo"); return; }
  if (file.type && !file.type.startsWith("video/")) return fail("notVideo");
  show("reading"); $("upload").removeAttribute("value");
  try {
    app.video = await api.upload(file, (x) => { $("upload").value = x; }); app.trim = [0, app.video.duration]; app.video.file = file; app.video.silent = false;
    if (source.src) URL.revokeObjectURL(source.src); $("thumbs").width = 0; source.src = URL.createObjectURL(file); source.hidden = false; source.onerror = () => { app.video.silent = true; source.hidden = true; words(); };
    source.onloadeddata = () => source.videoWidth ? thumbnails(source.src, 0, 1) : source.onerror(); show("ready"); if (!still) source.play().catch(() => {});
  } catch (e) { e.offline ? fail("lost") : fail(null, e.message); }
}
function fail(key, message) { app.job = { state: "failed", key, error: message }; show("failed"); }
function reset() { source.pause(); result.pause(); if (source.src) URL.revokeObjectURL(source.src); source.onerror = null; source.removeAttribute("src"); $("notice").textContent = ""; source.hidden = true; app.video = app.job = app.motion = null; $("file").value = ""; app.idle && figure.load(app.idle); show("empty"); }

async function thumbnails(url, x0, part) { // a hidden second player, so the visible one does not jump
  const run = ++app.thumbs, v = Object.assign(document.createElement("video"), { muted: true, preload: "auto", src: url }); await new Promise((r) => { v.onloadeddata = r; v.onerror = r; }); if (!v.videoWidth) return;
  const c = $("thumbs"), w = c.width = c.clientWidth * 2, h = c.height = c.clientHeight * 2, g = c.getContext("2d"), n = Math.max(4, Math.round(w / h / .8)), vw = v.videoWidth * part;
  for (let i = 0; i < n && run === app.thumbs; i++) {
    v.currentTime = v.duration * (i + .5) / n; await new Promise((r) => { v.onseeked = r; }); const cw = w / n, s = Math.max(cw / vw, h / v.videoHeight), sw = cw / s, sh = h / s;
    g.drawImage(v, vw * x0 + (vw - sw) / 2, (v.videoHeight - sh) * .4, sw, sh, i * cw, 0, cw + 1, h);
  }
}

/* run */
async function start(e) {
  e.preventDefault(); const f = $("options"); result.pause(); $("start").disabled = true;
  try { app.job = await api.start({ id: app.video.id, start: app.trim[0], duration: app.trim[1] - app.trim[0], camera: f.camera.value, fill: $("fill").checked, ai: $("ai").value || null, request: $("ai").value ? $("request").value : "", refiner: f.refiner.value, focal_mm: $("focal").value ? +$("focal").value : null, accept_licences: $("accept").checked }); show("running"); poll(); } catch (err) { err.status ? fail(null, err.message) : fail("lost"); }
}
async function poll() {
  for (let missed = 0; app.view === "running" || app.view === "consent";) {
    await new Promise((r) => setTimeout(r, 500));
    try { const s = await api.state(); missed = 0; app.job = { ...s.job, cancelling: app.job?.cancelling }; app.setup = s.setup; } catch { if (++missed > 8) return fail("lost"); continue; }
    if (app.job.state === "running") {
      if (app.job.consent) { if (app.view !== "consent") show("consent"); else if (app.asked !== app.job.consent.id) consent(); } else if (app.view === "consent") show("running"); else progress();
    } else if (app.job.state === "done") return finish(); else return show("failed");
  }
}
async function finish() {
  source.pause(); source.hidden = true; app.motion = await api.previewMotion().catch(() => null);
  if (app.motion) { figure.load(app.motion); result.src = api.previewVideo(); result.onloadeddata = () => thumbnails(result.src, 0, .5); }
  body.toggleAttribute("data-plain", !app.motion); $("notice").textContent = "";
  app.mode = "skeleton"; app.wipe = .3; show("done"); if (!still && app.motion) result.play().catch(() => {});
  if (app.job.character?.state === "running") follow().catch(notice);
}

/* drawing */
function place(w, h) { const W = $("stage").clientWidth, H = $("stage").clientHeight, s = Math.min((W - 48) / w, (H - 48) / h); return { x: (W - w * s) / 2, y: (H - h * s) / 2, w: w * s, h: h * s }; }
function player() { return app.view === "done" ? result : source; }
function frame(now) {
  requestAnimationFrame(frame); const v = player(), playing = !v.paused && !v.ended; $("play").classList.toggle("playing", playing);
  if (app.view === "empty" || app.view === "reading") { picture.clear(); if (app.idle) figure.orbit(still ? .4 : ((now - app.started) / 1000) % (app.idle.frames.length / app.idle.fps)); return; }
  if (app.view === "done" && app.motion) {
    const [w, h] = app.motion.camera.size, r = place(w, h), x = r.x + r.w * app.wipe;
    if (app.mode === "orbit") { picture.clear(); figure.orbit(result.currentTime); }
    else { picture.draw(result, r, app.mode === "cutout" ? 2 : 1, app.wipe); app.mode === "skeleton" ? figure.overlay(result.currentTime, r, x) : figure.clear(); $("wipe").style.left = `${x}px`; $("wipe").setAttribute("aria-valuenow", Math.round(app.wipe * 100)); }
  } else { picture.clear(); figure.clear(); }
  if ((app.view === "ready" || app.view === "running") && app.video && playing && (v.currentTime > app.trim[1] - .02 || v.currentTime < app.trim[0] - .2)) v.currentTime = app.trim[0];
  const total = v.duration || app.video?.duration || 1; $("head").style.left = `${100 * v.currentTime / total}%`;
  const whole = app.view === "ready" && app.trim[1] - app.trim[0] < total - .05 ? `${clock(app.trim[0])}–${clock(app.trim[1])}` : clock(total); $("clock").innerHTML = `<b>${clock(v.currentTime)}</b><br>${whole}`;
  const inside = app.view !== "done" && app.video; const a = inside ? app.trim[0] / app.video.duration : 0, b = inside ? app.trim[1] / app.video.duration : 1;
  $("cutA").style.width = `${a * 100}%`; $("cutB").style.width = `${(1 - b) * 100}%`; $("trimA").style.left = `${a * 100}%`; $("trimB").style.left = `${b * 100}%`;
  if (inside) app.trim.forEach((s, i) => { const e = $(i ? "trimB" : "trimA"); if (e.getAttribute("aria-valuenow") !== s.toFixed(1)) { e.setAttribute("aria-valuemax", app.video.duration.toFixed(1)); e.setAttribute("aria-valuenow", s.toFixed(1)); e.setAttribute("aria-valuetext", clock(s)); } });
}

/* hands */
function drag(el, move) { el.addEventListener("pointerdown", (e) => { e.preventDefault(); e.stopPropagation(); el.focus?.(); el.setPointerCapture(e.pointerId); move(e, true); const m = (x) => move(x, false); el.addEventListener("pointermove", m); el.addEventListener("lostpointercapture", () => el.removeEventListener("pointermove", m), { once: true }); }); }
const limit = (x, a, b) => Math.min(b, Math.max(a, x));
const at = (e) => { const r = $("strip").getBoundingClientRect(); return limit((e.clientX - r.left) / r.width, 0, 1); };
function trim(which, s) { const d = app.video.duration; app.trim[which] = which ? limit(s, app.trim[0] + .5, d) : limit(s, 0, app.trim[1] - .5); source.currentTime = which ? Math.max(app.trim[0], app.trim[1] - .5) : app.trim[0]; options(); }
drag($("strip"), (e) => { const v = player(); if (v.duration) v.currentTime = at(e) * v.duration; });
drag($("trimA"), (e) => trim(0, at(e) * app.video.duration)); drag($("trimB"), (e) => trim(1, at(e) * app.video.duration));
[$("trimA"), $("trimB")].forEach((el, i) => el.addEventListener("keydown", (e) => { const d = { ArrowLeft: -.1, ArrowRight: .1 }[e.key]; if (d) { e.preventDefault(); trim(i, app.trim[i] + d * (e.shiftKey ? 10 : 1)); } }));
drag($("wipe"), (e) => { const [w, h] = app.motion.camera.size, r = place(w, h); app.wipe = limit((e.clientX - $("stage").getBoundingClientRect().left - r.x) / r.w, 0, 1); });
$("wipe").addEventListener("keydown", (e) => { const d = { ArrowLeft: -.02, ArrowRight: .02 }[e.key]; if (d) { e.preventDefault(); app.wipe = limit(app.wipe + d, 0, 1); } });
let last; drag($("figure"), (e, first) => { if (!first && body.hasAttribute("data-orbit")) { figure.azimuth += (e.clientX - last[0]) * .008; figure.height = limit(figure.height + (e.clientY - last[1]) * .005, -.02, 1.3); } last = [e.clientX, e.clientY]; });
$("play").onclick = () => { const v = player(); v.paused ? v.play() : v.pause(); };
addEventListener("keydown", (e) => { if (e.code === "Space" && !/^(INPUT|BUTTON|A|SELECT|TEXTAREA)$/.test(e.target.tagName)) { e.preventDefault(); $("play").click(); } });
$("views").onclick = (e) => { const m = e.target.dataset.mode; if (m) { app.mode = m; words(); } };
$("views").addEventListener("keydown", (e) => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (!d) return; const all = [...$("views").children], n = all[(all.findIndex((b) => b.dataset.mode === app.mode) + d + all.length) % all.length]; n.focus(); n.click(); });
document.querySelectorAll("[data-lang]").forEach((b) => { b.onclick = () => { lang = b.dataset.lang; localStorage.setItem("lang", lang); words(); }; });
document.querySelectorAll('[data-do="reset"]').forEach((b) => { b.onclick = reset; });
document.querySelector('[data-do="back"]').onclick = () => { app.video?.file ? (source.hidden = app.video.silent, show("ready")) : reset(); }; // after a reload the file is gone
$("file").onchange = (e) => take(e.target.files[0]); $("options").onsubmit = start; $("options").oninput = options;
$("cancel").onclick = async () => { app.job.cancelling = true; progress(); await api.cancel().catch(() => {}); };
$("cancelConsent").onclick = () => { app.job.cancelling = true; show("running"); api.cancel().catch(() => {}); };
$("send").onclick = () => answer(true); $("noAi").onclick = () => answer(false);
$("ai").onchange = () => { $("aiKey").value = ""; $("notice").textContent = ""; };
$("aiSave").onclick = () => aiDo("save"); $("aiSignIn").onclick = () => aiDo("sign_in"); $("aiForget").onclick = () => aiDo("forget");
$("aiKey").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); aiDo("save"); } });
$("cancelCharacter").onclick = () => api.cancel().catch(notice);
$("openBlender").onclick = () => api.open("blender").catch(notice); $("openFolder").onclick = () => api.open("folder").catch(notice); $("openCharacter").onclick = () => api.open("character").catch(notice);
async function putOn(file) {
  if (app.job.character?.state === "running") return;
  $("notice").textContent = ""; app.job.character = { state: "running", name: file.name }; character();
  try { await api.character(file); await follow(); } catch (err) { app.job.character = null; notice(err); files(); }
}
$("characterFile").onchange = (e) => { const file = e.target.files[0]; e.target.value = ""; if (file) putOn(file); };
async function follow() { // until the character is finished
  for (;;) { const s = await api.state(); if (app.view !== "done") return; app.job = s.job; if (s.job.character?.state !== "running") return files(); await new Promise((r) => setTimeout(r, 700)); }
}
setInterval(() => { if (app.view !== "running") api.state().catch(() => {}); }, 20000); // tells the server that this window is still open
let depth = 0; addEventListener("dragenter", (e) => { e.preventDefault(); depth++; body.classList.add("dragging"); }); addEventListener("dragleave", () => { if (!--depth) body.classList.remove("dragging"); });
addEventListener("dragover", (e) => e.preventDefault()); addEventListener("drop", (e) => { e.preventDefault(); depth = 0; body.classList.remove("dragging"); take(e.dataTransfer.files[0]); });

show("empty"); api.ai().then((state) => { aiState(state); followSignIn(); }, () => {}); app.idle = await (await fetch("idle.json")).json(); figure.load(app.idle, 14); requestAnimationFrame(frame);
try { const s = await api.state(); app.setup = s.setup; if (s.video && ["running", "done"].includes(s.job?.state)) { app.video = s.video; app.trim = s.trim; app.job = s.job; if (s.job.state === "done") finish(); else { show("running"); poll(); } } } catch { fail("lost"); }
