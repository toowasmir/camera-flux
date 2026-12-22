// Talks to camera_flux/ui/server.py. All calls stay on 127.0.0.1.
async function call(path, options) {
  const r = await fetch(path, { cache: "no-store", ...options });
  const body = (r.headers.get("content-type") || "").includes("json") ? await r.json() : null;
  if (!r.ok) throw Object.assign(new Error(body?.error || `${r.status}`), { status: r.status });
  return body;
}
const post = (path, data = {}) => call(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

export const api = {
  state: () => call("api/state"),
  start: (options) => post("api/start", options),
  cancel: () => post("api/cancel"),
  open: (what) => post("api/open", { what }),
  previewVideo: () => `api/preview.mp4?${Date.now()}`,
  previewMotion: () => call("api/preview.json"),
  ai: () => call("api/ai"),
  aiSetup: (action, provider, key) => post("api/ai", { action, provider, key }),
  consent: (send, id) => post("api/consent", { send, id }),
  sheet: (n) => `api/sheet?n=${n}&${Date.now()}`,
  character: (file) => call(`api/character?name=${encodeURIComponent(file.name)}`, { method: "PUT", body: file }),
  upload: (file, onProgress) => new Promise((resolve, reject) => { // XMLHttpRequest reports upload progress, fetch does not
    const x = new XMLHttpRequest(); x.open("PUT", `api/video?name=${encodeURIComponent(file.name)}`); x.responseType = "json";
    x.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    x.onload = () => x.status < 300 ? resolve(x.response) : reject(new Error(x.response?.error || x.status)); x.onerror = () => reject(Object.assign(new Error("offline"), { offline: true })); x.send(file);
  }),
};
