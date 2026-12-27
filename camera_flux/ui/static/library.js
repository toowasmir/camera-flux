// Earlier results, and videos that wait for their turn.
const make = (tag, props = {}, ...children) => { const e = Object.assign(document.createElement(tag), props); e.append(...children); return e; };

export class Library {
  // ui: { $, t, lang(), clock, api, open(id), notice(error) }
  constructor(ui) { this.ui = ui; this.results = []; this.all = false; ui.$("moreResults").onclick = () => { this.all = true; this.show(); }; }

  async load() { try { this.results = await this.ui.api.results(); } catch { this.results = []; } this.show(); }
  show() {
    this.queue(this.state || {});
    const { $, t, clock } = this.ui, day = new Intl.DateTimeFormat(this.ui.lang(), { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
    const list = this.all ? this.results : this.results.slice(0, 4); $("results").hidden = !this.results.length; $("moreResults").hidden = list.length === this.results.length;
    $("resultList").replaceChildren(...list.map((r) => { const b = make("button", { type: "button" }, make("span", { textContent: r.name }), make("small", { textContent: `${clock(r.seconds)}, ${day.format(new Date(r.created * 1000))}` })); b.onclick = () => this.ui.open(r.id); return make("li", {}, b); }));
  }

  queue(state) { // also called when the language changes
    this.state = state;
    const { $, t, api, notice } = this.ui, waiting = state.queue || [], failed = state.queue_failed || [];
    $("queue").hidden = !waiting.length; $("queueFailed").replaceChildren(...failed.map((f) => make("li", { textContent: t("queueFailed", { name: f.name, error: f.error }) })));
    document.querySelectorAll('[data-do="resume"]').forEach((b) => { b.hidden = !waiting.length; b.textContent = t("resume", { n: waiting.length }); });
    const key = JSON.stringify([this.ui.lang(), waiting]); if (this.key === key) return; this.key = key; // keep the focus while nothing changes
    $("queueList").replaceChildren(...waiting.map((v) => { const b = make("button", { type: "button", className: "plain", textContent: t("queueRemove") }); b.setAttribute("aria-label", t("queueRemoveName", { name: v.name })); b.onclick = () => { b.disabled = true; api.unqueue(v.id).catch((e) => { b.disabled = false; notice(e); }); }; return make("li", {}, make("span", { textContent: v.name }), b); }));
  }
}
