// Changing a finished result: choose a version of a part, make a part again, and simple changes.
// Works in clip frames, end exclusive, like the project file.
const make = (tag, props = {}, ...children) => { const e = Object.assign(document.createElement(tag), props); e.append(...children); return e; };
const FIELDS = { speed: { type: "speed", neutral: 1 }, jump: { type: "jump_height", neutral: 1 }, landing: { type: "soft_landing", neutral: 0 } };

export class Studio {
  // ui: { $, t, number, clock, api, run(call), seek(seconds), redraw() }
  constructor(ui) {
    this.ui = ui; this.project = null; this.part = null; this.busy = null; const { $ } = ui;
    $("clearPart").onclick = () => this.choosePart(null);
    $("again").onclick = () => this.run("again", () => ui.api.redo(...this.part, $("wholeBody").checked));
    $("keepPart").onclick = () => { this.trim = [...this.part]; this.show(); };
    $("keepAll").onclick = () => { this.trim = null; this.show(); };
    $("undo").onclick = () => this.run("undoing", () => ui.api.undo());
    $("changes").oninput = () => this.values();
    $("changes").onsubmit = (e) => { e.preventDefault(); this.run("changing", () => ui.api.edits(this.edits())); };
    $("noChanges").onclick = () => this.run("changing", () => ui.api.edits([]));
  }

  load(project) {
    this.project = project; this.part = null; this.busy = null; const { $ } = this.ui, edits = project?.edits || [];
    const first = (type) => edits.find((e) => e.type === type), used = new Set();
    for (const [id, f] of Object.entries(FIELDS)) { const e = first(f.type); if (e) used.add(e); $(id).value = id === "speed" ? Math.log2(e?.factor ?? 1) : id === "jump" ? e?.factor ?? 1 : e?.amount ?? 0; }
    const speed = first("speed"); this.slow = speed && speed.start != null ? [speed.start, speed.end] : null;
    const trim = first("trim"); if (trim) used.add(trim); this.trim = trim ? [trim.start, trim.end] : null;
    const loop = first("loop"); if (loop) used.add(loop); $("loop").checked = !!loop; this.loopBlend = loop?.blend_frames ?? null;
    const inPlace = first("in_place"); if (inPlace) used.add(inPlace); $("inPlace").checked = !!inPlace; this.inPlaceAxes = inPlace?.axes ?? "xz";
    const style = first("style"); if (style) used.add(style);
    $("styleEnergy").value = style?.energy ?? 1; $("styleLean").value = style?.lean ?? 0;
    this.style = { arm_spread: style?.arm_spread ?? 0, head_pitch: style?.head_pitch ?? 0 };
    const smooth = first("smooth"); if (smooth) used.add(smooth);
    $("smooth").value = smooth?.amount ?? 0;
    this.smoothPreserveContacts = smooth?.preserve_contacts ?? true;
    $("mirror").checked = edits.filter((e) => e.type === "mirror" && used.add(e)).length % 2 === 1;
    this.rest = edits.filter((e) => !used.has(e)); // what this page cannot show stays as it is
    this.lane(); this.show();
  }

  get layer() { return this.part && this.project ? this.project.layers.findIndex((l) => l.start < this.part[1] && this.part[0] < l.end) : -1; }
  seconds(frame) { return frame / this.project.fps; }
  times([a, b]) { return `${this.ui.clock(this.seconds(a))}–${this.ui.clock(this.seconds(b))}`; }

  choosePart(part) { // null: nothing chosen
    const n = this.project.frames; this.part = part && (part[0] > 0 || part[1] < n) ? part : null; this.show(); if (this.part) this.ui.seek(this.seconds(this.part[0])); }
  movePart(end, share) { // one of the two handles, share of the whole length
    const n = this.project.frames, least = Math.ceil(this.project.fps * .3), p = this.part ? [...this.part] : [0, n], x = Math.round(share * n);
    p[end] = end ? Math.min(n, Math.max(x, p[0] + least)) : Math.max(0, Math.min(x, p[1] - least)); this.choosePart(p);
  }

  lane() {
    const { $, t } = this.ui, lane = $("lane"), p = this.project; lane.hidden = !p; if (!p) return lane.replaceChildren();
    const place = (e, [a, b]) => { e.style.left = `${100 * a / p.frames}%`; e.style.width = `${100 * (b - a) / p.frames}%`; return e; };
    lane.replaceChildren(
      ...(p.likeness?.worst || []).map((w) => place(make("span", { className: "off", title: t("laneOff") }), w)),
      ...p.layers.map((l) => { const b = make("button", { className: l.versions[l.chosen].kind === "ai" ? "made" : "made read", title: t("laneMade") }); b.setAttribute("aria-label", t("lanePart", { times: this.times([l.start, l.end]) })); b.onclick = () => { this.ui.edit(true); this.choosePart([l.start, l.end]); }; return place(b, [l.start, l.end]); }));
  }

  show() {
    const { $, t, number } = this.ui, p = this.project; if (!p) return;
    const busy = !!this.busy, i = this.layer, layer = i < 0 ? null : p.layers[i];
    $("partHint").hidden = !!this.part; $("part").hidden = !this.part;
    if (this.part) $("partTitle").textContent = t("partTitle", { times: this.times(this.part) });
    $("versions").hidden = !layer; if (layer) {
      let n = 0; $("versionList").replaceChildren(...layer.versions.map((v, k) => {
        const input = make("input", { type: "radio", name: "version", checked: k === layer.chosen, disabled: busy }); input.onchange = () => this.run("switching", () => this.ui.api.choose(i, k));
        return make("label", {}, input, make("span", { textContent: v.kind === "ai" ? t("versionAi", { n: ++n }) : t("versionRead") }), make("small", { textContent: t("versionScore", { n: number(v.score, 0) }) }));
      }));
    }
    $("again").textContent = t(layer ? "againMore" : "again");
    $("trimText").textContent = this.trim ? t("trimText", { times: this.times(this.trim) }) : ""; $("trimRow").hidden = !this.trim;
    $("noChanges").hidden = !p.edits.length; $("partSpeed").hidden = !this.part && !this.slow;
    if (this.slow || this.part) $("partSpeedText").textContent = t("partSpeed", { times: this.times(this.slow || this.part) });
    $("partSpeedOn").checked = !!this.slow;
    document.querySelectorAll('[data-for="edit"] button:not([data-always]), [data-for="edit"] input').forEach((e) => { e.disabled = busy; });
    $("undo").disabled = busy || !(p.undo_depth > 0);
    $("editBusy").hidden = !busy; if (busy) $("editBusyText").textContent = t(this.busy);
    this.values(); this.ui.redraw();
  }
  values() {
    const { $, t, number } = this.ui, speed = 2 ** +$("speed").value;
    if ($("partSpeedOn").checked) this.slow ||= this.part && [...this.part]; else this.slow = null;
    const energy = +$("styleEnergy").value, lean = +$("styleLean").value;
    $("speedOut").textContent = t("times", { n: number(speed, 2) }); $("jumpOut").textContent = `${number($("jump").value * 100, 0)}%`; $("landingOut").textContent = `${number($("landing").value * 100, 0)}%`;
    $("smoothOut").textContent = `${number($("smooth").value * 100, 0)}%`;
    $("styleEnergyOut").textContent = t("times", { n: energy.toFixed(2) });
    $("styleLeanOut").textContent = `${lean > 0 ? "+" : ""}${number(lean, 2)}`;
  }
  edits() {
    const { $ } = this.ui, out = [...this.rest], speed = Math.round(2 ** +$("speed").value * 100) / 100;
    if (Math.abs(speed - 1) > .005) out.push({ type: "speed", factor: speed, start: this.slow?.[0] ?? null, end: this.slow?.[1] ?? null });
    if (+$("jump").value !== 1) out.push({ type: "jump_height", factor: +$("jump").value }); if (+$("landing").value) out.push({ type: "soft_landing", amount: +$("landing").value });
    if (+$("smooth").value > 0) out.push({ type: "smooth", amount: Math.round(+$("smooth").value * 100) / 100, preserve_contacts: this.smoothPreserveContacts ?? true });
    if ($("mirror").checked) out.push({ type: "mirror" }); if (this.trim) out.push({ type: "trim", start: this.trim[0], end: this.trim[1] });
    if ($("loop").checked) out.push({ type: "loop", blend_frames: this.loopBlend ?? null });
    if ($("inPlace").checked) out.push({ type: "in_place", axes: this.inPlaceAxes || "xz" });
    const energy = Math.round(+$("styleEnergy").value * 100) / 100, lean = Math.round(+$("styleLean").value * 100) / 100;
    const armSpread = this.style?.arm_spread ?? 0, headPitch = this.style?.head_pitch ?? 0;
    if (Math.abs(energy - 1) > .005 || Math.abs(lean) > .005 || armSpread !== 0 || headPitch !== 0) {
      out.push({ type: "style", energy, lean, arm_spread: armSpread, head_pitch: headPitch });
    }
    return out;
  }
  async run(what, call) { // the page loads the project again when it is finished
    if (this.busy) return; const part = this.part; this.busy = what; this.show();
    const ok = await this.ui.run(call); this.busy = null; if (ok && part) this.choosePart(what === "again" ? this.covering(part) : part); else this.show();
  }
  covering(part) { const l = this.project.layers.find((x) => x.start < part[1] && part[0] < x.end); return l ? [l.start, l.end] : part; }
}
