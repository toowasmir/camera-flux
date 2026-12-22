// Draws a skeleton as a shaded figure on a 2D canvas. World: +Y up, metres.
const SIDE = { Left: ["#2f6fd6", "#1d458a"], Right: ["#f07a3c", "#a5481a"], Mid: ["#f4efe4", "#a9a08d"] };
const RADIUS = [[/HeadEnd/, .088], [/Neck2|Head$/, .034], [/Neck/, .036], [/Spine|Chest/, .07], [/Shoulder/, .042], [/ForeArm/, .031], [/Arm/, .037], [/Hand$/, .024], [/Thumb|Index|Middle|Ring|Pinky/, .0085], [/Leg/, .056], [/Shin/, .045], [/Foot/, .032], [/Toe/, .026]];
const radius = (name) => RADIUS.find(([re]) => re.test(name))[1];

export class Figure {
  constructor(canvas) { this.canvas = canvas; this.ctx = canvas.getContext("2d"); this.azimuth = -.3; this.height = .16; this.focus = null; }

  load(data, blend = 0) {
    this.data = data;
    this.bones = data.names.map((n, i) => ({ i, p: data.parents[i], r: radius(n === "Hips" ? "Spine" : n), head: n === "HeadEnd", tone: SIDE[n.startsWith("Left") ? "Left" : n.startsWith("Right") ? "Right" : "Mid"] })).filter((b) => b.p >= 0);
    if (blend) { // make the last frames run into the first ones
      const f = data.frames, n = f.length;
      for (let k = 0; k < blend; k++) { const w = (k + 1) / (blend + 1), s = w * w * (3 - 2 * w); f[n - blend + k] = f[n - blend + k].map((v, j) => v * (1 - s) + (f[k][j]) * s); }
      data.frames = f.slice(blend);
    }
    this.focus = null;
  }

  joints(time) {
    const f = this.data.frames, x = Math.max(0, time * this.data.fps), a = Math.min(Math.floor(x), f.length - 1), b = Math.min(a + 1, f.length - 1), w = x - Math.floor(x);
    const out = []; for (let j = 0; j < f[a].length; j += 3) out.push([0, 1, 2].map((k) => f[a][j + k] * (1 - w) + f[b][j + k] * w));
    return out;
  }

  resize() {
    const d = Math.min(devicePixelRatio || 1, 2), w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (this.canvas.width !== Math.round(w * d) || this.canvas.height !== Math.round(h * d)) { this.canvas.width = Math.round(w * d); this.canvas.height = Math.round(h * d); }
    this.ctx.setTransform(d, 0, 0, d, 0, 0); this.ctx.clearRect(0, 0, w, h); return [w, h];
  }

  // Free view around the figure.
  orbit(time) {
    const [w, h] = this.resize(), P = this.joints(time), c = P[0];
    this.focus = this.focus ? this.focus.map((v, k) => v + ((k === 1 ? .9 : c[k]) - v) * .06) : [c[0], .9, c[2]];
    const t = this.focus, ca = Math.cos(this.azimuth), sa = Math.sin(this.azimuth), ce = Math.cos(this.height), se = Math.sin(this.height);
    const dist = 5.2, f = Math.min(h * 1.85, w * 2.1);
    const project = (p) => {
      const x = p[0] - t[0], y = p[1] - t[1], z = p[2] - t[2];
      const rx = -x * ca + z * sa, d = -(x * sa + z * ca); // the filming camera stands at -Z
      const depth = dist - (d * ce + y * se), up = y * ce - d * se;
      return [w / 2 + rx * f / depth, h * .47 - up * f / depth, depth, f / depth];
    };
    this.floor(project, t); this.shadow(P, project); this.body(P.map(project));
  }

  // Through the exported camera, placed on the picture rectangle.
  overlay(time, rect, clipX) {
    this.resize(); const { K, R, t, size } = this.data.camera, s = rect.w / size[0], g = this.ctx;
    const Q = this.joints(time).map((p) => {
      const d = [p[0] - t[0], p[1] - t[1], p[2] - t[2]], c = [0, 1, 2].map((k) => R[0][k] * d[0] + R[1][k] * d[1] + R[2][k] * d[2]);
      return [rect.x + (K[0][0] * c[0] / c[2] + K[0][2]) * s, rect.y + (K[1][1] * c[1] / c[2] + K[1][2]) * s, c[2], K[0][0] * s / c[2]];
    });
    g.save(); g.beginPath(); g.rect(clipX, rect.y, rect.x + rect.w - clipX, rect.h); g.clip(); this.body(Q, .62); g.restore();
  }

  clear() { this.resize(); }

  floor(project, t) { // crosses like the tracking marks on a studio floor
    const g = this.ctx, cx = Math.round(t[0]), cz = Math.round(t[2]); g.lineWidth = 1.5; g.lineCap = "butt";
    for (let i = -4; i <= 4; i++) for (let j = -4; j <= 4; j++) {
      const x = cx + i, z = cz + j, fade = 1 - Math.hypot(x - t[0], z - t[2]) / 4.4; if (fade <= 0) continue;
      const a = project([x - .06, 0, z]), b = project([x + .06, 0, z]), c = project([x, 0, z - .06]), d = project([x, 0, z + .06]); if (Math.min(a[2], b[2], c[2], d[2]) < .6) continue;
      g.strokeStyle = `rgb(30 30 30 / ${.55 * fade})`; g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.moveTo(c[0], c[1]); g.lineTo(d[0], d[1]); g.stroke();
    }
  }

  shadow(P, project) {
    const g = this.ctx, S = P.map((p) => project([p[0] + p[1] * .28, 0, p[2] + p[1] * .2]));
    g.save(); g.lineCap = "round"; g.filter = "blur(3px)"; g.strokeStyle = g.fillStyle = "#595959"; g.beginPath();
    for (const b of this.bones) { const a = S[b.p], c = S[b.i]; g.lineWidth = b.r * 1.7 * c[3]; g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(c[0], c[1]); g.stroke(); }
    g.restore();
  }

  body(Q, scale = 1) {
    const g = this.ctx; g.lineCap = "round";
    const list = this.bones.map((b) => ({ ...b, z: (Q[b.p][2] + Q[b.i][2]) / 2 })).sort((a, b) => b.z - a.z);
    for (const b of list) {
      let a = Q[b.p], c = Q[b.i]; if (b.head) { const m = (u) => a.map((v, k) => v + (c[k] - v) * u); [a, c] = [m(.42), m(.62)]; }
      const w = Math.max(1.6, b.r * 2 * scale * (a[3] + c[3]) / 2);
      for (const [color, width, dx, dy] of [[b.tone[1], w, 0, 0], [b.tone[0], w * .78, -w * .08, -w * .08]]) {
        g.strokeStyle = color; g.lineWidth = width; g.beginPath(); g.moveTo(a[0] + dx, a[1] + dy); g.lineTo(c[0] + dx, c[1] + dy + .01); g.stroke();
      }
    }
  }
}
