// Shows the preview file: colour picture in the left half, mask in the right half of every frame.
const VERT = "attribute vec2 p; varying vec2 u; void main(){ u = vec2(p.x*.5+.5, .5-p.y*.5); gl_Position = vec4(p,0.,1.); }";
const FRAG = `precision mediump float; varying vec2 u; uniform sampler2D t; uniform float wipe; uniform int mode;
void main(){ vec3 c = texture2D(t, vec2(u.x*.5, u.y)).rgb; if (mode > 0 && u.x > wipe) {
  if (mode == 1) c = mix(c, vec3(dot(c, vec3(.3,.59,.11))), .75) * .62;
  else { float a = texture2D(t, vec2(.5 + clamp(u.x,.002,.998)*.5, u.y)).r; c = mix(vec3(0.,.694,.251), c, smoothstep(.06,.94,a)); } }
  gl_FragColor = vec4(c,1.); }`;

export class Picture {
  constructor(canvas) {
    this.canvas = canvas; const g = this.gl = canvas.getContext("webgl", { preserveDrawingBuffer: false }); if (!g) return;
    const make = (type, src) => { const s = g.createShader(type); g.shaderSource(s, src); g.compileShader(s); return s; };
    const p = this.program = g.createProgram(); g.attachShader(p, make(g.VERTEX_SHADER, VERT)); g.attachShader(p, make(g.FRAGMENT_SHADER, FRAG)); g.linkProgram(p); g.useProgram(p);
    g.bindBuffer(g.ARRAY_BUFFER, g.createBuffer()); g.bufferData(g.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), g.STATIC_DRAW);
    g.enableVertexAttribArray(0); g.bindAttribLocation(p, 0, "p"); g.vertexAttribPointer(g.getAttribLocation(p, "p"), 2, g.FLOAT, false, 0, 0);
    g.bindTexture(g.TEXTURE_2D, g.createTexture()); for (const [k, v] of [[g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE], [g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE], [g.TEXTURE_MIN_FILTER, g.LINEAR], [g.TEXTURE_MAG_FILTER, g.LINEAR]]) g.texParameteri(g.TEXTURE_2D, k, v);
  }
  // mode 0: plain picture, 1: dimmed right of the wipe, 2: cut-out right of the wipe
  draw(video, rect, mode, wipe) {
    const g = this.gl, c = this.canvas, d = Math.min(devicePixelRatio || 1, 2), w = Math.round(c.clientWidth * d), h = Math.round(c.clientHeight * d);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    g.viewport(0, 0, w, h); g.clearColor(0, 0, 0, 0); g.clear(g.COLOR_BUFFER_BIT); if (!video || video.readyState < 2) return;
    g.viewport(Math.round(rect.x * d), Math.round(h - (rect.y + rect.h) * d), Math.round(rect.w * d), Math.round(rect.h * d));
    g.texImage2D(g.TEXTURE_2D, 0, g.RGB, g.RGB, g.UNSIGNED_BYTE, video);
    g.uniform1f(g.getUniformLocation(this.program, "wipe"), wipe); g.uniform1i(g.getUniformLocation(this.program, "mode"), mode); g.drawArrays(g.TRIANGLE_STRIP, 0, 4);
  }
  clear() { const g = this.gl; g.clearColor(0, 0, 0, 0); g.clear(g.COLOR_BUFFER_BIT); }
}
