"use strict";

// ---------- icons (stroke icons, 24 x 24) ----------
const ICONS = {
  chevron: '<path d="M6 9l6 6 6-6"/>',
  video: '<rect x="3" y="5" width="18" height="14" rx="1.5"/><path d="M10 9.2v5.6l4.6-2.8z"/>',
  newFrom: '<rect x="3.5" y="3.5" width="17" height="17" rx="2"/><path d="M12 8v8M8 12h8"/>',
  play: '<path d="M8.5 5.8v12.4L18.5 12z"/>',
  pause: '<path d="M9 6v12M15 6v12"/>',
  globe: '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.4 2.6 3.6 5.6 3.6 9s-1.2 6.4-3.6 9c-2.4-2.6-3.6-5.6-3.6-9s1.2-6.4 3.6-9z"/>',
  video_ref: '<rect x="2" y="7" width="15" height="12" rx="1.5"/><path d="M8 10.6v5l4-2.5z"/><path d="M6 4h14a1.5 1.5 0 011.5 1.5V15"/>',
  image: '<rect x="3" y="4" width="18" height="16" rx="1.5"/><circle cx="9" cy="9.5" r="1.8"/><path d="M3.5 17l5-5 4 4 2.5-2.5 5.5 5.5"/>',
  music3: '<path d="M9 18V6l11-2v12"/><circle cx="6.5" cy="18" r="2.5"/><circle cx="17.5" cy="16" r="2.5"/>',
  ace: '<path d="M3 12h2M7 8v8M11 5v14M15 9v6M19 7v10M21 12h0"/>',
  models: '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M4 7.5l8 4.5 8-4.5M12 12v9"/>',
  upload: '<path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3"/>',
  spark: '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/><path d="M19 16l.7 2 2 .7-2 .7-.7 2-.7-2-2-.7 2-.7z"/>',
  close: '<path d="M6 6l12 12M18 6L6 18"/>',
  download: '<path d="M12 4v12M7 11l5 5 5-5"/><path d="M4 20h16"/>',
  score: '<path d="M9 18V5l11-2v13"/><circle cx="6.5" cy="18" r="2.5"/><circle cx="17.5" cy="16" r="2.5"/><path d="M9 9l11-2"/>',
  doc: '<path d="M14 3H7a2 2 0 00-2 2v14a2 2 0 002 2h10a2 2 0 002-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h6"/>',
  prompt: '<path d="M5 6h14M5 10h14M5 14h9"/><path d="M15 18l2 2 4-4"/>',
  retry: '<path d="M20 11a8 8 0 10-2.3 5.7"/><path d="M20 5v6h-6"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="1"/>',
  works: '<rect x="3.5" y="3.5" width="7" height="7" rx="1"/><rect x="13.5" y="3.5" width="7" height="7" rx="1"/><rect x="3.5" y="13.5" width="7" height="7" rx="1"/><rect x="13.5" y="13.5" width="7" height="7" rx="1"/>',
  nodes: '<rect x="2.5" y="4" width="7" height="5" rx="1"/><rect x="14.5" y="15" width="7" height="5" rx="1"/><rect x="14.5" y="4" width="7" height="5" rx="1"/><path d="M9.5 6.5h5M12 6.5v8.5a2 2 0 002 2h.5"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4"/>',
  moon: '<path d="M20 14.5A8 8 0 119.5 4a6.5 6.5 0 0010.5 10.5z"/>',
  auto: '<circle cx="12" cy="12" r="8.5"/><path d="M12 3.5v17a8.5 8.5 0 000-17z" fill="currentColor" stroke="none"/>',
  trash: '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>',
  audio: '<path d="M4 10v4M8 7v10M12 4v16M16 8v8M20 10.5v3"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.6v.4"/>',
  railCollapse: '<rect x="3" y="4" width="18" height="16" rx="1.5"/><path d="M9 4v16M16 9.5L13.5 12l2.5 2.5"/>',
  railExpand: '<rect x="3" y="4" width="18" height="16" rx="1.5"/><path d="M9 4v16M13.5 9.5L16 12l-2.5 2.5"/>',
  sizeL: '<rect x="3.5" y="3.5" width="7.5" height="7.5" rx="1"/><rect x="13" y="3.5" width="7.5" height="7.5" rx="1"/><rect x="3.5" y="13" width="7.5" height="7.5" rx="1"/><rect x="13" y="13" width="7.5" height="7.5" rx="1"/>',
  sizeM: '<rect x="3" y="3" width="5" height="5" rx=".8"/><rect x="9.5" y="3" width="5" height="5" rx=".8"/><rect x="16" y="3" width="5" height="5" rx=".8"/><rect x="3" y="9.5" width="5" height="5" rx=".8"/><rect x="9.5" y="9.5" width="5" height="5" rx=".8"/><rect x="16" y="9.5" width="5" height="5" rx=".8"/><rect x="3" y="16" width="5" height="5" rx=".8"/><rect x="9.5" y="16" width="5" height="5" rx=".8"/><rect x="16" y="16" width="5" height="5" rx=".8"/>',
  sizeList: '<path d="M3.5 6h3M9 6h11.5M3.5 12h3M9 12h11.5M3.5 18h3M9 18h11.5" stroke-width="2"/>',
  sizeS: '<path d="M4 4h2M9 4h2M14 4h2M19 4h1M4 9h2M9 9h2M14 9h2M19 9h1M4 14h2M9 14h2M14 14h2M19 14h1M4 19h2M9 19h2M14 19h2M19 19h1" stroke-width="2.4"/>',
};
const icon = name => `<svg viewBox="0 0 24 24" aria-hidden="true">${ICONS[name] || ""}</svg>`;
function fillIcons(root = document) {
  for (const s of root.querySelectorAll(".ico[data-icon]")) if (!s.firstChild) s.innerHTML = icon(s.dataset.icon);
}

// ---------- per-function settings (the words are in i18n.js) ----------
// model: shown before the server answers; the server's own names win.
const TAB_BASE = {
  video: { model: "MiniMax H3", maxImages: 2, maxAudios: 1 },
  video_ref: { model: "MiniMax H3 Ref2VA", maxImages: 9, maxAudios: 1, maxVideos: 1 },
  image: { model: "MiniMax H3-Image", maxImages: 3 },
  music3: { model: "MiniMax Music 3", maxImages: 0 },
  ace: { model: "ACE Music V1 Flash", maxImages: 0 },
};
const TAB_KEYS = Object.keys(TAB_BASE);
const tab = key => ({ ...(TAB_BASE[key] || {}), ...((I18N[LANG].tabs || {})[key] || {}) });
function optionText(name, v) {
  if (name === "seconds") return v === "audio" ? t("secondsAudio") : t("seconds", v);
  if (name === "megapixels") return `${v} MP`;   // jobs made before the 1K / 2K / 4K tiers
  if (Array.isArray(v)) return v.map(x => optionText(name, x)).join("、");
  const m = I18N[LANG].options[name];
  return (m && m[String(v)]) || String(v);
}
const ASPECTS = { "16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1, "4:3": 4 / 3, "3:4": 3 / 4 };
// same rules as tasks.py: video by its short side (generated in 32-pixel steps, cropped to the standard size),
// images by their long side
const VIDEO_P = { "480p": 480, "720p": 720, "768p": 768, "1080p": 1080 };
const IMAGE_K = { "1K": 1024, "2K": 2048, "4K": 4096 };
const even = x => Math.max(2, Math.round(x / 2) * 2);
function videoSize(short, ratio) {
  ratio = Math.min(Math.max(ratio, 9 / 16), 16 / 9);
  return ratio >= 1 ? [even(short * ratio), short] : [short, even(short / ratio)];
}
function imageSize(long, ratio) {
  ratio = Math.min(Math.max(ratio, 1 / 4), 4);
  return ratio >= 1 ? [long, Math.max(32, Math.round(long / ratio / 32) * 32)] : [Math.max(32, Math.round(long * ratio / 32) * 32), long];
}
const ACTIVE = ["queued", "expanding", "generating"];
const statusText = st => I18N[LANG].status[st] || st;

const $ = s => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "html") e.innerHTML = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) e.append(kid.nodeType ? kid : document.createTextNode(kid));
  return e;
};
const ico = name => el("span", { class: "ico", html: icon(name) });

let status = null, current = "video", page = "works", files = [], audios = [], videos = [], options = {}, source = "hf", jobs = [], detailJob = null, filter = "all";

async function api(path, init) {
  const r = await fetch(path, init);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(tError(body.code, body.params, body.error) || `HTTP ${r.status}`);
  return body;
}

function fmtBytes(n) {
  if (n >= 1e9) return (n / 1e9).toFixed(1) + " GB";
  if (n >= 1e6) return (n / 1e6).toFixed(0) + " MB";
  return (n / 1e3).toFixed(0) + " KB";
}
const fmtTime = s => t("duration", Math.round(s));
const modelOf = key => (status && status.tasks[key] && status.tasks[key].model) || (TAB_BASE[key] || {}).model || "";
const kindOf = key => (key === "music3" || key === "ace" ? "audio" : key === "video_ref" ? "video" : key);
const maxVideosOf = key => (status && status.tasks[key] && status.tasks[key].max_videos) ?? (TAB_BASE[key] || {}).maxVideos ?? 0;
const maxAudiosOf = key => (status && status.tasks[key] && status.tasks[key].max_audios) ?? (TAB_BASE[key] || {}).maxAudios ?? 0;
const maxImagesOf = key => (status && status.tasks[key] && status.tasks[key].max_images) ?? (TAB_BASE[key] || {}).maxImages ?? 0;
// what each picked image is, shown on its thumbnail: video first / last frame, reference pictures by number
function imageRole(i, n) {
  if (current === "video") return n === 2 ? t(i === 0 ? "frameFirst" : "frameLast") : t(options.frame === "last" ? "frameLast" : "frameFirst");
  if (current === "video_ref") return `<Picture ${i + 1}>`;
  return "";
}

// ---------- star chart background ----------

function rng(seed) {
  return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

function drawSky() {
  const c = $("#sky"), dpr = Math.min(window.devicePixelRatio || 1, 2), w = innerWidth, h = innerHeight;
  c.width = w * dpr; c.height = h * dpr;
  const g = c.getContext("2d");
  const light = document.documentElement.dataset.theme === "light";
  const ink = light ? "47,111,219" : "157,184,232";     // lines and blue stars
  const pale = light ? "89,99,110" : "230,235,242";      // the other stars
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = light ? "#f5f7fa" : "#0b1016"; g.fillRect(0, 0, w, h);
  const glow = (x, y, r, a) => { const gr = g.createRadialGradient(x, y, 0, x, y, r);
    gr.addColorStop(0, `rgba(47,111,219,${a})`); gr.addColorStop(1, "rgba(47,111,219,0)"); g.fillStyle = gr; g.fillRect(0, 0, w, h); };
  glow(w * 0.18, -h * 0.05, Math.max(w, h) * 0.65, light ? 0.09 : 0.2);
  glow(w * 0.98, h * 1.05, Math.max(w, h) * 0.5, light ? 0.05 : 0.1);
  // chart grid: rings and meridians around a pole off the top-right corner
  const px = w * 1.02, py = -h * 0.18;
  g.strokeStyle = `rgba(${ink},0.06)`; g.lineWidth = 1;
  for (let r = 180; r < Math.hypot(w, h) * 1.3; r += 150) { g.beginPath(); g.arc(px, py, r, 0, Math.PI * 2); g.stroke(); }
  for (let a = 0; a < 360; a += 15) { const t = a * Math.PI / 180; g.beginPath(); g.moveTo(px, py); g.lineTo(px + Math.cos(t) * 3000, py + Math.sin(t) * 3000); g.stroke(); }
  g.setLineDash([2, 6]); g.strokeStyle = `rgba(${ink},0.08)`;
  g.beginPath(); g.arc(px, py, Math.hypot(w, h) * 0.62, 0, Math.PI * 2); g.stroke(); g.setLineDash([]);
  // stars
  const R = rng(20261218), stars = [];
  const n = Math.round(w * h / 4200);
  for (let i = 0; i < n; i++) {
    const s = { x: R() * w, y: R() * h, r: 0.35 + Math.pow(R(), 3) * 1.25, a: 0.12 + R() * 0.55, blue: R() < 0.4 };
    stars.push(s);
    const a = light ? s.a * 0.6 : s.a;
    g.fillStyle = s.blue ? `rgba(${ink},${a})` : `rgba(${pale},${light ? a * 0.7 : a})`;
    g.beginPath(); g.arc(s.x, s.y, s.r, 0, Math.PI * 2); g.fill();
  }
  // constellations: short chains of nearby stars
  const k = Math.max(4, Math.round(w * h / 260000));
  for (let i = 0; i < k; i++) {
    let cur = { x: R() * w, y: R() * h };
    const chain = [cur], len = 4 + Math.floor(R() * 3);
    for (let j = 1; j < len; j++) {
      const ang = R() * Math.PI * 2, d = 50 + R() * 90;
      cur = { x: cur.x + Math.cos(ang) * d, y: cur.y + Math.sin(ang) * d };
      chain.push(cur);
    }
    g.strokeStyle = `rgba(${ink},${light ? 0.2 : 0.24})`; g.lineWidth = 0.9;
    g.beginPath(); chain.forEach((p, j) => (j ? g.lineTo(p.x, p.y) : g.moveTo(p.x, p.y))); g.stroke();
    for (const p of chain) {
      const gr = g.createRadialGradient(p.x, p.y, 0, p.x, p.y, 6);
      gr.addColorStop(0, `rgba(${ink},${light ? 0.28 : 0.55})`); gr.addColorStop(1, `rgba(${ink},0)`);
      g.fillStyle = gr; g.beginPath(); g.arc(p.x, p.y, 6, 0, Math.PI * 2); g.fill();
      g.fillStyle = light ? "rgba(47,111,219,0.75)" : "rgba(235,241,250,0.9)"; g.beginPath(); g.arc(p.x, p.y, 1.3, 0, Math.PI * 2); g.fill();
    }
  }
  // a few twinkling stars on top (CSS animation; off with reduced motion)
  const T = rng(7), box = $("#twinkle");
  box.replaceChildren(...Array.from({ length: Math.round(w * h / 60000) + 8 }, () =>
    el("i", { style: `left:${(T() * 100).toFixed(2)}%;top:${(T() * 100).toFixed(2)}%;animation-delay:${(-T() * 6).toFixed(2)}s;animation-duration:${(4 + T() * 5).toFixed(1)}s` })));
}

// ---------- maker ----------

// the rail shows one icon per kind (video, song) with a small model tag in its corner
const GLYPH = { video: ["video", "H3"], video_ref: ["video", "Ref"], image: ["image", "H3"], music3: ["music3", "M3"], ace: ["music3", "ACE"] };

// a task's icon as the rail shows it: the kind's icon with the model's short name in its corner
const glyph = (key, cls) => el("span", { class: cls }, ico((GLYPH[key] || [key])[0]),
  (GLYPH[key] || [])[1] ? el("span", { class: "glyph-tag" }, GLYPH[key][1]) : null);

function renderTabs() {
  $("#nav-works").classList.toggle("active", page === "works");
  const running = jobs.filter(j => ACTIVE.includes(j.status)).length;
  $("#nav-works-sub").textContent = running ? t("worksRunning", { n: running }) : jobs.length ? t("worksCount", { n: jobs.length }) : t("allWorks");
  $("#tabs").replaceChildren(...TAB_KEYS.map(key => {
    const info = status && status.tasks[key], tb = tab(key);
    return el("a", { class: "tab" + (page === "create" && key === current ? " active" : ""), href: "#" + key, title: `${tb.name} · ${modelOf(key)}` },
      glyph(key, "tab-glyph"),
      el("span", {}, el("span", { class: "tab-name" }, tb.name), el("span", { class: "tab-model" }, modelOf(key))),
      el("span", { class: "tab-badges" },
        info && info.experimental ? el("span", { class: "badge" }, t("badgeExperimental")) : null,
        info && info.missing.length ? el("span", { class: "badge warn" }, t("badgeMissing")) : null));
  }));
}

function renderHead() {
  const tb = tab(current);
  $("#kicker").textContent = `${tb.kicker || tb.name} · ${modelOf(current)}`;
  $("#headline").innerHTML = tb.headline;
  const specs = $("#specs");
  specs.style.setProperty("--n", tb.specs.length);
  specs.dataset.n = tb.specs.length;
  const res = status && status.tasks[current] && status.tasks[current].options.resolution;
  specs.replaceChildren(...tb.specs.map(s => el("div", { class: "spec" + (s.main ? " main" : "") + (s.red ? " red" : "") },
    el("div", { class: "k" }, s.k), el("div", { class: "v" }, s.maxres && res ? t("upTo", { v: res[res.length - 1] }) : s.v))));
  $("#go-text").textContent = tb.goText;
}

function renderComposerText() {
  const tb = tab(current);
  $("#upload-block").classList.toggle("hidden", !tb.maxImages && !maxAudiosOf(current) && !maxVideosOf(current));
  $("#upload-label").textContent = tb.label || "";
  $("#drop-hint").textContent = tb.hint || "";
  $("#lyrics-block").classList.toggle("hidden", kindOf(current) !== "audio");
  $("#text-label").textContent = tb.textLabel;
  $("#text").placeholder = tb.placeholder;
  $("#guide-link").href = `/guide/${current}?lang=${LANG}`;
  $("#examples").replaceChildren(...tb.examples.map(x => el("button", { class: "chip", onclick: () => { $("#text").value = x; syncText(); $("#text").focus(); } }, tokens(x))));
}

// each tab keeps its own draft (description, lyrics, seed), so text written for one model does not follow to another
const drafts = {};
function selectTab(key) {
  if (current && current !== key) drafts[current] = { text: $("#text").value, lyrics: $("#lyrics").value, seed: seedText };
  if (current !== key) {
    const d = drafts[key] || {};
    $("#text").value = d.text || ""; syncText();
    $("#lyrics").value = d.lyrics || "";
    seedText = d.seed || "";
  }
  current = key;
  files = []; audios = []; videos = []; slot = { first: null, last: null };
  options = {};
  renderComposerText();
  renderHead();
  renderThumbs();
  renderOptions();
  renderTabs();
  renderMissing();
  if (pendingFrom && pendingFrom.task === key) { const j = pendingFrom; pendingFrom = null; fillFrom(j); }
}

// A new job from an existing one: its tab, filled with the same description, lyrics, options, seed, expansion switch
// and uploads (fetched back from the server, so they show and upload like ones picked by hand), to change and run.
let pendingFrom = null;
function newFrom(job) {
  if ($("#detail").open) $("#detail").close();
  if (location.hash !== "#" + job.task) { pendingFrom = job; location.hash = job.task; return; }   // route() -> selectTab() -> fillFrom()
  selectTab(job.task);
  fillFrom(job);
}
async function fillFrom(job) {
  $("#text").value = job.text || ""; syncText();
  $("#lyrics").value = job.lyrics || "";
  options = JSON.parse(JSON.stringify(job.options || {}));
  seedText = job.seed ? String(job.seed) : "";
  if (!$("#expand").disabled) $("#expand").checked = !!job.expand;
  renderOptions();
  let missing = 0;
  const get = async p => {
    try {
      const r = await fetch(inputUrl(p));
      if (!r.ok) throw new Error(r.status);
      const b = await r.blob();
      return new File([b], p.split("/").pop(), { type: b.type });
    } catch { missing++; return null; }
  };
  const [imgs, auds, vids] = await Promise.all([(job.images || []).map(get), (job.audios || []).map(get),
                                                (job.videos || []).map(v => get(v.file))].map(x => Promise.all(x)));
  if (current !== job.task) return;   // the user went elsewhere meanwhile
  if (job.task === "video") {
    if (imgs.length === 2) slot = { first: imgs[0], last: imgs[1] };
    else if (imgs.length === 1) slot = job.options.frame === "last" ? { first: null, last: imgs[0] } : { first: imgs[0], last: null };
    syncSlots();
    addFiles([...auds, ...vids].filter(Boolean));
  } else addFiles([...imgs, ...auds, ...vids].filter(Boolean));
  toast(missing ? t("fromWorkMissing", { n: missing }) : t("fromWork"));
}

function sizeLine() {
  const o = options;
  if (kindOf(current) === "video") {
    const p = VIDEO_P[o.resolution] || 480;
    if (current === "video_ref") {
      const [w, h] = videoSize(p, ASPECTS[o.aspect] || 9 / 16);
      return t("sizeVideo", { w, h });
    }
    if (files.length) return t("sizeVideoRef", { p });
    const [w, h] = videoSize(p, ASPECTS[o.aspect] || 9 / 16);
    return t("sizeVideo", { w, h });
  }
  if (current === "image") {
    const L = IMAGE_K[o.resolution] || 2048;
    if (files.length) return t("sizeImageRef", { L });
    if (o.aspect === "auto") return t("sizeImageAuto", { L });
    const [w, h] = imageSize(L, ASPECTS[o.aspect] || 1);
    return t("sizeImage", { w, h });
  }
  return "";
}

// some resolutions allow shorter videos only (1080p: 10 s); a longer choice drops to the longest allowed
const maxSeconds = () => (kindOf(current) === "video" && status && (status.tasks[current].max_seconds || {})[options.resolution]) || Infinity;
function fitSeconds() {
  if (kindOf(current) === "video" && options.seconds > maxSeconds()) options.seconds = maxSeconds();
}

// "match the audio": the length the server will use (5 s at least, at most the resolution's longest)
function audioLength() {
  const s = audios[0] && audios[0].seconds;
  if (!s) return 0;
  return Math.round(Math.min(Math.max(s, 5), Math.min(maxSeconds(), 15)) * 10) / 10;
}

function renderOptions() {
  const box = $("#options");
  if (!status) return box.replaceChildren();
  const defs = status.tasks[current].options;
  const rows = Object.entries(defs).filter(([name]) => name !== "frame" /* the two frame places say which picture is which */ && !(name === "aspect" && current === "video" && files.length) /* the video takes the picture's shape */).map(([name, values]) => {
    if (!(name in options)) options[name] = (status.tasks[current].defaults || {})[name] ?? values[0];
    return el("div", { class: "option" }, el("span", { class: "label" }, tab(current).optionNames[name] || name),
      el("div", { class: "seg" }, values.map(v => el("button", {
        class: options[name] === v ? "on" : "",
        disabled: (name === "seconds" && (v > maxSeconds() || (v === "audio" && !audios.length))) || (name === "vocal" && options.instrumental === true && v !== "auto"),
        onclick: () => { options[name] = v; fitSeconds(); name === "frame" ? renderThumbs() : renderOptions(); },
      }, name === "seconds" && v === "audio" && audioLength() ? t("secondsAudioLen", { s: audioLength() }) : optionText(name, v)))));
  });
  for (const [name, values] of Object.entries(status.tasks[current].multi || {})) {
    if (!Array.isArray(options[name])) options[name] = [];
    const picked = options[name], cap = status.tasks[current].multi_max || values.length;
    rows.push(el("div", { class: "option" }, el("span", { class: "label" }, tab(current).optionNames[name] || name),
      el("div", { class: "seg wrap" }, values.map(v => el("button", {
        class: picked.includes(v) ? "on" : "", disabled: !picked.includes(v) && picked.length >= cap,
        onclick: () => { options[name] = picked.includes(v) ? picked.filter(x => x !== v) : [...picked, v]; renderOptions(); },
      }, optionText(name, v))))));
  }
  // the user's own seed; empty: a new random one each time
  const seedIn = el("input", { class: "seed-in", type: "text", inputmode: "numeric", value: seedText, placeholder: t("seedRandom"),
    oninput: e => { seedText = e.target.value.replace(/\D/g, "").slice(0, 15); e.target.value = seedText; clear.classList.toggle("hidden", !seedText); } });
  const clear = el("button", { class: "seed-x" + (seedText ? "" : " hidden"), type: "button", title: t("remove"),
    onclick: () => { seedText = ""; seedIn.value = ""; clear.classList.add("hidden"); } }, "×");
  rows.push(el("div", { class: "option" }, el("span", { class: "label" }, t("seedLabel")), el("div", { class: "seed-box" }, seedIn, clear)));
  const line = sizeLine();
  if (line) rows.push(el("div", { class: "option" }, el("span"), el("span", { class: "size-line" }, ico("works"), line)));
  box.replaceChildren(...rows);
  refreshEta();
}

// ---------- time estimate (server: estimates.py) ----------

let etaTimer = null, etaSeq = 0, etaLast = null;
function refreshEta() {
  clearTimeout(etaTimer);
  etaTimer = setTimeout(async () => {
    if (page !== "create" || !status) return;
    const seq = ++etaSeq;
    const o = options.seconds === "audio" && audios[0] && audios[0].seconds ? { ...options, length: audios[0].seconds } : options;
    const q = new URLSearchParams({ task: current, options: JSON.stringify(o), images: files.length, videos: videos.length,
                                    expand: $("#expand").checked && !$("#expand").disabled ? "1" : "0" });
    try {
      const e = await api("/api/estimate?" + q);
      if (seq === etaSeq) { etaLast = e; renderEta(); }
    } catch { /* keep the last one */ }
  }, 120);
}
function renderEta() {
  const e = etaLast, box = $("#eta");
  box.classList.toggle("hidden", !e);
  if (!e) return;
  const span = s => t("span", s);
  $("#eta-v").textContent = t("eta", { t: span(e.total) });
  $("#eta-q").textContent = e.ahead_jobs ? t("etaAhead", { n: e.ahead_jobs, t: span(e.ahead_seconds) }) : "";
  box.title = e.expand ? t("etaTitle", { e: span(e.expand), g: span(e.generate) }) : t("etaTitleNoExpand", { g: span(e.generate) });
}

// The video tab has two fixed places, first frame and last frame. What is sent stays the same: the pictures in that
// order, and with only one of them the "frame" option says which it is.
let slot = { first: null, last: null }, slotTarget = null;
function syncSlots() {
  files = [slot.first, slot.last].filter(Boolean);
  options.frame = files.length === 1 && slot.last ? "last" : "first";   // two pictures: first and last, whatever this says
}
function slotBox(which) {
  const f = slot[which], label = t(which === "first" ? "frameFirst" : "frameLast");
  const box = f
    ? el("div", { class: "thumb fslot" }, el("img", { src: URL.createObjectURL(f), alt: "" }), el("span", { class: "role" }, label),
        el("button", { class: "x", title: t("remove"), onclick: () => { slot[which] = null; syncSlots(); renderThumbs(); } }, "×"))
    : el("button", { class: "pick fslot", type: "button", onclick: () => { slotTarget = which; $("#file").click(); } }, ico("upload"), el("span", {}, label));
  box.addEventListener("dragover", e => { e.preventDefault(); box.classList.add("over"); });
  box.addEventListener("dragleave", () => box.classList.remove("over"));
  box.addEventListener("drop", e => {
    e.preventDefault(); e.stopPropagation();
    $("#drop").classList.remove("over");
    const img = [...e.dataTransfer.files].find(x => /^image\/(png|jpeg|webp)$/.test(x.type));
    if (img) { slot[which] = img; syncSlots(); }
    renderThumbs();
  });
  return box;
}

// Upload tiles, all the size of a picture's: the role in the corner, × to remove. A sound plays from its button, a
// video plays (muted) while the pointer is on it.
function audioTile(f, role, remove) {
  const a = el("audio", { src: URL.createObjectURL(f), preload: "metadata" });
  const len = el("span", { class: "alen" }, f.seconds ? clock(f.seconds) : "");
  const btn = el("button", { class: "aplay", type: "button", onclick: () => (a.paused ? a.play() : a.pause()) }, ico("play"));
  a.onloadedmetadata = () => { len.textContent = clock(a.duration); };
  a.onplay = () => btn.replaceChildren(ico("pause"));
  a.onpause = a.onended = () => btn.replaceChildren(ico("play"));
  return el("div", { class: "thumb atile", title: f.name }, a, el("div", { class: "arow" }, btn, len), el("span", { class: "aname" }, f.name),
    el("span", { class: "role" }, role), el("button", { class: "x", title: t("remove"), onclick: () => { a.pause(); remove(); } }, "×"));
}
function videoTile(f, role, remove) {
  const v = el("video", { src: URL.createObjectURL(f), preload: "metadata", playsinline: true, loop: true });
  v.muted = true;
  const tile = el("div", { class: "thumb vtile", title: f.name }, v, el("span", { class: "vplay" }, ico("play")),
    el("span", { class: "role" }, role), el("button", { class: "x", title: t("remove"), onclick: remove }, "×"));
  tile.onmouseenter = () => v.play().catch(() => {});
  tile.onmouseleave = () => v.pause();
  return tile;
}

function renderThumbs() {
  if (current === "video") {
    $("#thumbs").replaceChildren(slotBox("first"), el("span", { class: "fslot-arrow", "aria-hidden": "true" }, "→"), slotBox("last"));
    $("#pick").classList.add("hidden");
  } else {
    $("#thumbs").replaceChildren(...files.map((f, i) => el("div", { class: "thumb" },
      el("img", { src: URL.createObjectURL(f), alt: "" }),
      imageRole(i, files.length) ? el("span", { class: "role" }, imageRole(i, files.length)) : null,
      el("button", { class: "x", title: t("remove"), onclick: () => { files.splice(i, 1); renderThumbs(); } }, "×"))));
    $("#pick").classList.toggle("hidden", files.length >= maxImagesOf(current));
  }
  // the sound: the soundtrack itself with first / last frames, a reference (<Audio 1>) in reference mode
  for (const a of document.querySelectorAll("#athumbs audio")) a.pause();
  $("#athumbs").replaceChildren(...audios.map((f, i) => audioTile(f, current === "video_ref" ? `<Audio ${i + 1}>` : t("soundtrack"),
    () => { audios.splice(i, 1); renderThumbs(); })));
  $("#apick").classList.toggle("hidden", audios.length >= maxAudiosOf(current));
  if (options.seconds === "audio" && !audios.length) options.seconds = 5;   // "match the audio" needs a sound
  $("#vthumbs").replaceChildren(...videos.map((f, i) => videoTile(f, `<Video ${i + 1}>`, () => { videos.splice(i, 1); renderThumbs(); })));
  $("#vpick").classList.toggle("hidden", videos.length >= maxVideosOf(current));
  if (status) renderOptions();
}

function addFiles(list) {
  let left = 0;   // over a kind's limit (9 pictures / 1 video / 1 sound in reference mode): left out, and said so
  for (const f of list) {
    if (/^image\/(png|jpeg|webp)$/.test(f.type) && current === "video") {
      const which = slotTarget || (!slot.first ? "first" : !slot.last ? "last" : null);
      if (which) { slot[which] = f; syncSlots(); } else left++;
      slotTarget = null;
    }
    else if (/^image\/(png|jpeg|webp)$/.test(f.type) && files.length < maxImagesOf(current)) files.push(f);
    else if (/\.(wav|mp3|flac|m4a|ogg|aac)$/i.test(f.name) && audios.length < maxAudiosOf(current)) {
      audios.push(f);
      // its length, for the time estimate of "match the audio" (the server measures it again on upload)
      const a = new Audio();
      a.preload = "metadata";
      a.onloadedmetadata = () => { f.seconds = a.duration; renderOptions(); };   // also refreshes the estimate
      a.src = URL.createObjectURL(f);
    }
    else if (/\.(mp4|mov|webm|mkv|m4v)$/i.test(f.name) && videos.length < maxVideosOf(current)) videos.push(f);
    else if (/^image\/(png|jpeg|webp)$/.test(f.type) || /\.(wav|mp3|flac|m4a|ogg|aac|mp4|mov|webm|mkv|m4v)$/i.test(f.name)) left++;
  }
  renderThumbs();
  if (left) toast(t("overLimit", { n: left, i: maxImagesOf(current), v: maxVideosOf(current), a: maxAudiosOf(current) }));
}

function renderMissing() {
  const box = $("#missing");
  if (!status) return;
  const info = status.tasks[current];
  const notes = [];
  if (!status.comfy.ok) notes.push(t("noComfy", { e: status.comfy.error }));
  if (info.missing.length) {
    const ws = info.missing.map(id => status.weights.find(w => w.id === id)).filter(Boolean);
    const size = ws.reduce((a, w) => a + w.size, 0);
    notes.push(el("span", {}, t("missingFiles", { model: modelOf(current), n: ws.length, size: fmtBytes(size) }),
      el("button", { class: "link", onclick: openModels }, t("goDownload"))));
  }
  if ((info.missing_nodes || []).length) notes.push(el("span", { title: "github.com/larryvrh/ComfyUI-MiniMax-H3-Turbo" },
    t("missingNodes", { nodes: info.missing_nodes.join("、") })));
  box.replaceChildren(...notes.map(n => el("div", {}, n)));
  box.classList.toggle("hidden", !notes.length);
  const ok = status.expander;
  $("#expand").disabled = !ok;
  if (!ok) $("#expand").checked = false;
  $("#expand-model").textContent = `${status.expander_model || "Qwen3.5 9B"}`;
  $("#expand-note").textContent = t("expandMissing", { m: status.expander_model || "Qwen3.5 9B" });
  $("#expand-note").classList.toggle("hidden", ok);
  $("#go").disabled = !status.comfy.ok || info.missing.length > 0 || (info.missing_nodes || []).length > 0;
}

async function submit(extra = {}) {
  const fd = new FormData();
  fd.append("task", extra.task || current);
  fd.append("text", extra.text ?? $("#text").value.trim());
  fd.append("options", JSON.stringify(extra.options || options));
  fd.append("expand", extra.final ? "0" : ($("#expand").checked ? "1" : "0"));
  fd.append("lang", LANG);
  if (!extra.task) {
    fd.append("lyrics", $("#lyrics").value.trim());
    for (const f of files) fd.append("images", f, f.name);
    for (const f of audios) fd.append("audios", f, f.name);
    for (const f of videos) fd.append("videos", f, f.name);
  } else {
    fd.append("lyrics", extra.lyrics || "");
    fd.append("reuse_images", JSON.stringify(extra.images || []));
    fd.append("reuse_audios", JSON.stringify(extra.audios || []));
    fd.append("reuse_videos", JSON.stringify(extra.videos || []));
  }
  if (extra.final) fd.append("final", JSON.stringify(extra.final));
  if (extra.seed) fd.append("seed", extra.seed);
  else if (!extra.task && seedText) fd.append("seed", seedText);
  await api("/api/jobs", { method: "POST", body: fd });
  await loadJobs();
}

// ---------- works ----------

function fileUrl(o, download) {
  const q = new URLSearchParams({ filename: o.filename, subfolder: o.subfolder, type: o.type });
  if (download) q.set("download", "1");
  return "/api/file?" + q;
}

function wave(id) {
  // decorative waveform, fixed per job
  let h = 2166136261;
  for (const ch of id) h = Math.imul(h ^ ch.charCodeAt(0), 16777619);
  const R = rng(h), n = 56, bars = [];
  for (let i = 0; i < n; i++) {
    const env = 0.35 + 0.65 * Math.sin(Math.PI * (i + 0.5) / n);
    const v = Math.max(0.08, env * (0.35 + 0.65 * R()));
    bars.push(`<rect x="${i * 5 + 0.75}" y="${(32 - v * 30).toFixed(1)}" width="3" height="${(v * 60).toFixed(1)}" rx="1"/>`);
  }
  return el("div", { html: `<svg class="wave" viewBox="0 0 280 64" preserveAspectRatio="none" aria-hidden="true">${bars.join("")}</svg>` }).firstChild;
}

// Videos get their source only when they come near the screen, so a long works page does not open every file at once.
const nearIO = "IntersectionObserver" in window ? new IntersectionObserver(es => {
  for (const e of es) if (e.isIntersecting) { const v = e.target; nearIO.unobserve(v); v.preload = "metadata"; v.src = v.dataset.src; }
}, { rootMargin: "600px 0px" }) : null;
function lazyVideo(url) {
  const v = el("video", { controls: true, preload: "none", playsinline: true });
  if (nearIO) { v.dataset.src = url; nearIO.observe(v); } else v.src = url;
  return v;
}

function media(job) {
  const active = ACTIVE.includes(job.status);
  if (active) {
    // filled in and kept current by updateLive(), without rebuilding the card
    return el("div", { class: "media live-media" },
      el("div", { class: "pending" },
        el("div", { html: '<svg viewBox="0 0 120 60" aria-hidden="true"><g class="constellation"><path d="M10 44 L34 22 L58 34 L82 12 L108 28"/><circle cx="10" cy="44" r="2.4"/><circle cx="34" cy="22" r="2.4"/><circle cx="58" cy="34" r="2.4"/><circle cx="82" cy="12" r="3"/><circle cx="108" cy="28" r="2.4"/></g><circle class="spark" r="3"><animateMotion dur="1.8s" repeatCount="indefinite" path="M10 44 L34 22 L58 34 L82 12 L108 28"/></circle></svg>' }).firstChild,
        el("div", { class: "pending-t" })),
      el("div", { class: "draft hidden" }, el("span", { class: "draft-tag" }), el("div", { class: "draft-win" }, el("div", { class: "draft-text" }))));
  }
  const o = job.outputs[0];
  if (job.status !== "done" || !o) return null;   // failed / cancelled cards stay compact
  const url = fileUrl(o);
  if (/\.(mp4|webm|mov)$/i.test(o.filename)) return el("div", { class: "media" }, lazyVideo(url));
  if (/\.(png|jpe?g|webp)$/i.test(o.filename)) return el("div", { class: "media" }, el("img", { class: "backdrop", src: url, loading: "lazy", alt: "" }),
    el("a", { href: url, target: "_blank", title: t("openFull") }, el("img", { src: url, loading: "lazy", alt: job.text || "" })));
  return el("div", { class: "media audio" }, wave(job.id), el("audio", { src: url, controls: true, preload: "none" }));
}

let seedText = "";
// a work's seed into the form: its tab, its seed, ready to run again with changes
function useSeed(job) {
  if (location.hash !== "#" + job.task) {   // route() opens that tab, which takes its draft: put the seed there
    drafts[job.task] = { ...(drafts[job.task] || {}), seed: String(job.seed) };
    if (current === job.task) seedText = String(job.seed);
    location.hash = job.task;
  } else { seedText = String(job.seed); renderOptions(); }
  toast(t("seedFilled", { s: job.seed }));
}

function card(job) {
  const tb = tab(job.task);
  const active = ACTIVE.includes(job.status);
  let bar = null;
  if (active && job.status !== "queued") {
    const e = job.eta, split = e && e.expand ? e.expand / (e.expand + e.generate) : 0;
    bar = el("div", { class: "bar" + (e ? " timed" : " indeterminate") },
      el("span"), split ? el("i", { class: "split", style: `left:${(split * 100).toFixed(1)}%` }) : null);
  }
  const took = job.finished && job.started ? t("took", { t: fmtTime(job.finished - job.started) }) : "";
  const opts = Object.entries(job.options || {}).filter(([k, v]) => v !== "auto" && !(Array.isArray(v) && !v.length)
      && (k !== "frame" || (job.images || []).length === 1)
      && !(k === "aspect" && job.task === "video" && (job.images || []).length)   // the video takes the picture's shape
      && k !== "length" && !(k === "turbo" && v !== false))   // the speed-up LoRA is the default; say only when it was off
    .map(([k, v]) => k === "seconds" && v === "audio" && job.options.length ? t("secondsAudioLen", { s: job.options.length })
      : k === "turbo" ? t("noTurbo") : optionText(k, v));
  if (job.images && job.images.length) opts.push(t("refImages", { n: job.images.length }));
  if (job.videos && job.videos.length) opts.push(t("withVideo", { n: job.videos.length }));
  if (job.audios && job.audios.length) opts.push(t("withAudio", { n: job.audios.length }));
  const act = (name, text, onclick, cls = "act") => el("button", { class: cls, onclick }, ico(name), text);
  const again = () => submit({ task: job.task, text: job.text, options: job.options, lyrics: job.lyrics, images: job.images, audios: job.audios, videos: job.videos })
    .then(() => toast(t("resubmitted"))).catch(e => alert(e.message));
  return el("article", { class: "work " + job.status, "data-id": job.id },
    media(job),
    el("div", { class: "work-body" },
      el("div", { class: "work-head" },
        el("span", { class: "model-tag" }, ico(job.task), modelOf(job.task)),
        el("span", { class: "state " + job.status }, statusText(job.status)),
        el("span", { class: "took" }, took)),
      el("p", { class: "work-text", title: job.text || "" }, tokens(job.text || (job.final && (job.final.prompt || job.final.caption)) || "")),
      el("div", { class: "work-meta" }, [tb.name, ...opts].filter(Boolean).join(" · "),
        job.seed ? el("button", { class: "seed-tag", type: "button", onclick: () => useSeed(job) }, t("seedMeta", { s: job.seed })) : null),
      bar,
      job.status === "error" ? el("p", { class: "error-text" }, tError(job.error_code, job.error_params, job.error)) : null,
      el("div", { class: "work-actions" },
        job.status === "done" && job.outputs[0] ? el("a", { class: "act", href: fileUrl(job.outputs[0], true) }, ico("download"), t("download")) : null,
        ...extraLinks(job),
        job.final ? act("prompt", t("prompt"), () => openDetail(job)) : null,
        !active ? act("newFrom", t("newFrom"), () => newFrom(job)) : null,
        !active && job.status !== "done" ? act("retry", t("retry"), again) : null,
        active ? act("stop", t("cancel"), () => api(`/api/jobs/${job.id}/cancel`, { method: "POST" }).then(() => watchCancel(job.id))) : null,
        !active ? act("trash", t("delete"), () => api(`/api/jobs/${job.id}`, { method: "DELETE" }).then(loadJobs), "act danger") : null)));
}

// what the model wrote along with the work (ACE: the score and the plan), each a download
const extraLinks = job => (job.extras || []).map(name =>
  el("a", { class: "act", href: `/api/jobs/${job.id}/extra/${name}`, download: "" }, ico(name === "abc" ? "score" : "doc"), t("extra_" + name)));

// after a cancel, look every half second until the job has stopped (ComfyUI stops within a few seconds)
async function watchCancel(id) {
  for (let i = 0; i < 20; i++) {
    await loadJobs().catch(() => {});
    const job = jobs.find(j => j.id === id);
    if (!job || !ACTIVE.includes(job.status)) return;
    await new Promise(r => setTimeout(r, 500));
  }
}

const matches = (job, f) => f === "all" || (f === "active" ? ACTIVE.includes(job.status) : kindOf(job.task) === f);

function renderStats() {
  const count = f => jobs.filter(j => matches(j, f)).length;
  if (filter === "active" && !count("active")) filter = "all";
  $("#stats").replaceChildren(...Object.entries(I18N[LANG].filters).map(([k, name]) => {
    const n = count(k);
    if (k === "active" && !n) return null;
    return el("button", { class: "stat" + (filter === k ? " on" : "") + (k === "active" ? " live" : ""), onclick: () => setFilter(k) },
      el("div", { class: "k" }, k === "all" ? name : el("span", { class: "k-in" }, ico(k === "audio" ? "music3" : k === "active" ? "spark" : k), name)),
      el("div", { class: "v" }, String(n)));
  }).filter(Boolean));
}

// The works page shows one page of cards at a time, with a pager under them; a page holds more of the smaller cards.
// Cards are kept by id and rebuilt only when their job changes, so a video that is playing keeps playing while
// other cards update.
const PER_PAGE = { L: 12, M: 24, S: 48, List: 20 };
const perPage = () => PER_PAGE[worksSize] || 24;
let lastSig = "", pageNo = 0;
const cardCache = new Map();
function cachedCard(job) {
  const sig = JSON.stringify([LANG, job.status, job.outputs.length, job.error, job.text, job.title]);
  const c = cardCache.get(job.id);
  if (c && c.sig === sig) return c.node;
  const node = card(job);
  cardCache.set(job.id, { sig, node });
  return node;
}
function syncChildren(box, nodes) {
  const keep = new Set(nodes);
  for (const n of [...box.children]) if (!keep.has(n)) n.remove();
  nodes.forEach((n, i) => { if (box.children[i] !== n) box.insertBefore(n, box.children[i] || null); });
}
function setFilter(k) { filter = k; pageNo = 0; renderJobs(); }
function goPage(n) {
  pageNo = n;
  renderJobs();
  window.scrollTo({ top: 0, behavior: "smooth" });   // the pager is at the top
}
// page numbers to show: the first, the last, and two either side of the current one; null marks a gap
function pageList(cur, last) {
  const keep = [...new Set([0, last, cur - 2, cur - 1, cur, cur + 1, cur + 2])].filter(i => i >= 0 && i <= last).sort((a, b) => a - b);
  const out = [];
  keep.forEach((i, k) => { if (k && i - keep[k - 1] > 1) out.push(null); out.push(i); });
  return out;
}
// always shown, at the top next to the card size and again under the cards; with one page the arrows are off
function renderPager(last) {
  for (const box of [$("#pager"), $("#pager-bottom")]) box.replaceChildren(
    el("button", { type: "button", class: "pg", disabled: pageNo === 0, title: t("pagePrev"), onclick: () => goPage(pageNo - 1) }, "‹"),
    ...pageList(pageNo, last).map(i => i === null ? el("span", { class: "pg-gap" }, "…")
      : el("button", { type: "button", class: "pg" + (i === pageNo ? " on" : ""), "aria-current": i === pageNo ? "page" : null,
                       onclick: () => goPage(i) }, String(i + 1))),
    el("button", { type: "button", class: "pg", disabled: pageNo === last, title: t("pageNext"), onclick: () => goPage(pageNo + 1) }, "›"));
}

function renderJobs() {
  const sig = JSON.stringify([LANG, filter, page, current, pageNo, perPage(), jobs.map(j => [j.id, j.status, j.outputs.length, j.error])]);
  renderTabs();
  if (sig === lastSig) return;
  lastSig = sig;
  renderStats();
  const shown = jobs.filter(j => matches(j, filter));
  $("#empty").classList.toggle("hidden", shown.length > 0);
  $("#empty-title").textContent = t(jobs.length ? "emptyFilter" : "emptyAll");
  const ids = new Set(jobs.map(j => j.id));
  for (const id of cardCache.keys()) if (!ids.has(id)) cardCache.delete(id);
  const per = perPage(), last = Math.max(0, Math.ceil(shown.length / per) - 1);
  if (pageNo > last) pageNo = last;   // works deleted from the last page
  syncChildren($("#works"), shown.slice(pageNo * per, (pageNo + 1) * per).map(cachedCard));
  renderPager(last);
  const recent = jobs.filter(j => j.task === current && !["error", "cancelled"].includes(j.status)).slice(0, 3);
  $("#recent-block").classList.toggle("hidden", !recent.length);
  $("#recent-title").textContent = t("recent", { name: tab(current).name || "" });
  $("#recent").replaceChildren(...recent.map(card));
}

let jobsAt = 0, unseenDone = 0;
async function loadJobs() {
  const before = new Map(jobs.map(j => [j.id, j.status]));
  jobs = await api("/api/jobs");
  jobsAt = performance.now();
  if (document.hidden) unseenDone += jobs.filter(j => j.status === "done" && ACTIVE.includes(before.get(j.id))).length;
  renderJobs();
  updateLive();
  setTitle();
}

const clock = s => { s = Math.max(0, Math.round(s)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };

// Progress of running jobs: bar and timer follow the expected stage times (the server's estimate), the expander's
// text appears as it is written. Runs every second and touches only the live parts of active cards.
function updateLive() {
  const since = (performance.now() - jobsAt) / 1000;
  for (const job of jobs) {
    if (!ACTIVE.includes(job.status)) continue;
    for (const art of document.querySelectorAll(`article[data-id="${job.id}"]`)) {
      const draft = job.status === "expanding" && job.draft && job.draft.text ? job.draft : null;
      const label = job.status === "queued" ? statusText("queued")
        : t(job.status === "generating" ? "stageGenerating" : draft && draft.think ? "stageThinking" : "stageExpanding");
      const pend = art.querySelector(".pending");
      if (pend && pend.dataset.state !== job.status) pend.dataset.state = job.status;   // queued / expanding / generating animate differently
      const pt = art.querySelector(".pending-t");
      if (pt && pt.textContent !== label) pt.textContent = label;
      const box = art.querySelector(".draft");
      if (box) {
        box.classList.toggle("hidden", !draft);
        art.querySelector(".pending").classList.toggle("hidden", !!draft);
        if (draft) {
          box.classList.toggle("think", !!draft.think);
          box.querySelector(".draft-tag").textContent = label;
          const text = draft.text.length > 1400 ? "…" + draft.text.slice(-1400) : draft.text;
          const tx = box.querySelector(".draft-text");
          if (tx.textContent !== text) tx.replaceChildren(tokens(text));
        }
      }
      const e = job.eta, live = job.live;
      if (!e || !live || job.status === "queued") continue;
      const total = (e.expand || 0) + e.generate;
      const el_ = live.elapsed + since, stage = live.stage_elapsed + since;
      const f = job.status === "expanding"
        ? Math.min(stage / Math.max(e.expand, 1), 0.98) * e.expand / total
        : ((e.expand || 0) + Math.min(stage / Math.max(e.generate, 1), 0.98) * e.generate) / total;
      const fill = art.querySelector(".bar.timed > span");
      if (fill) fill.style.width = (f * 100).toFixed(1) + "%";
      const took = art.querySelector(".took");
      if (took) took.textContent = t("elapsedOf", { a: clock(el_), b: clock(total) });
    }
  }
}
setInterval(updateLive, 1000);

function setTitle() {
  const n = jobs.filter(j => ACTIVE.includes(j.status)).length;
  const prefix = unseenDone ? "✓ " : n ? `(${n}) ` : "";
  document.title = prefix + (page === "create" ? `${tab(current).name} · ` : "") + brandTitle();
}
document.addEventListener("visibilitychange", () => { if (!document.hidden && unseenDone) { unseenDone = 0; setTitle(); } });

// Tags in prompt text ([Shot 1], [Chorus - …], <Picture 1>, <d>, (S1)) and field names get a tinted background.
const TOKEN_RE = /\[[^\[\]\n]{1,60}\]|<\/?(?:Picture|Subject|Video|Audio) \d+>|<\/?d>|\(S\d+(?:, ?S\d+)*\)|^(?:integrated_multimodal_description|overall_soundscape|non_diegetic_music|subject_definitions|summary|retention_analysis|detailed_description|Global Metadata|Vocal Details|Arrangement)(?=:)/gm;
// one colour per kind of tag: pictures, videos, sounds, subjects / speakers, shots, spoken lines; field names grey
function tokClass(s) {
  if (/^<\/?Picture/.test(s)) return "tok";
  if (/^<\/?Video/.test(s)) return "tok tk-vid";
  if (/^<\/?Audio/.test(s)) return "tok tk-aud";
  if (/^<\/?Subject|^\(S\d/.test(s)) return "tok tk-subj";
  if (/^<\/?d>$/.test(s)) return "tok tk-d";
  if (/^\[/.test(s)) return "tok tk-shot";
  return "tok tok-field";
}

function tokens(text) {
  const frag = document.createDocumentFragment();
  let last = 0;
  for (const m of text.matchAll(TOKEN_RE)) {
    if (m.index > last) frag.append(text.slice(last, m.index));
    frag.append(el("span", { class: tokClass(m[0]) }, m[0]));
    last = m.index + m[0].length;
  }
  frag.append(text.slice(last));
  return frag;
}

// A textarea over a mirror of its text, so tags can be tinted while the text stays editable.
function tintArea(ta) {
  const back = el("div", { class: "hl-back", "aria-hidden": "true" });
  const sync = () => { back.style.fontSize = getComputedStyle(ta).fontSize; back.replaceChildren(tokens(ta.value + "\n")); back.scrollTop = ta.scrollTop; };
  ta.addEventListener("input", sync);
  ta.addEventListener("scroll", () => { back.scrollTop = ta.scrollTop; });
  const wrap = el("div", { class: "hl" });
  ta.replaceWith(wrap);
  wrap.append(back, ta);
  sync();
  return sync;
}

function tokenArea(attrs, value) {
  const ta = el("textarea", attrs, value);
  const back = el("div", { class: "hl-back", "aria-hidden": "true" });
  const sync = () => { back.replaceChildren(tokens(ta.value + "\n")); back.scrollTop = ta.scrollTop; };
  ta.addEventListener("input", sync);
  ta.addEventListener("scroll", () => { back.scrollTop = ta.scrollTop; });
  sync();
  return el("div", { class: "hl" }, back, ta);
}

// everything that went into a work: model, the user's text, every option, seed, uploads with their roles, times
const inputUrl = p => { const i = p.lastIndexOf("/"); return fileUrl({ filename: p.slice(i + 1), subfolder: i < 0 ? "" : p.slice(0, i), type: "input" }); };
function imageRoleOf(job, i) {
  const n = (job.images || []).length;
  if (job.task === "video") return t(n === 2 ? (i === 0 ? "frameFirst" : "frameLast") : job.options.frame === "last" ? "frameLast" : "frameFirst");
  return `<Picture ${i + 1}>`;
}
function detailInputs(job) {
  const tb = tab(job.task), o = job.options || {}, rows = [];
  const row = (k, ...v) => rows.push(el("div", { class: "in-k" }, k), el("div", { class: "in-v" }, ...v));
  row(t("inModel"), modelOf(job.task));
  if (job.text) row(t("inText"), el("span", { class: "in-text" }, tokens(job.text)));
  if (job.lyrics) row(t("fieldLyrics"), el("span", { class: "in-text" }, job.lyrics));
  for (const [k, v] of Object.entries(o)) {
    if (k === "length" || (Array.isArray(v) && !v.length) || (k === "frame" && (job.images || []).length !== 1)
        || (k === "aspect" && job.task === "video" && (job.images || []).length)) continue;
    row(tb.optionNames[k] || k, k === "seconds" && v === "audio" && o.length ? t("secondsAudioLen", { s: o.length }) : optionText(k, v));
  }
  row(t("seedLabel"), el("span", { class: "in-mono" }, String(job.seed)));
  row(t("inExpand"), t(job.expand ? "inOn" : "inOff"));
  const media = [
    ...(job.images || []).map((p, i) => el("figure", { class: "in-media" },
      el("a", { href: inputUrl(p), target: "_blank" }, el("img", { src: inputUrl(p), alt: "" })), el("figcaption", {}, imageRoleOf(job, i)))),
    ...(job.videos || []).map((v, i) => el("figure", { class: "in-media" },
      el("video", { src: inputUrl(v.file), controls: true, muted: true, preload: "metadata", playsinline: true }), el("figcaption", {}, `<Video ${i + 1}>`))),
    ...(job.audios || []).map((p, i) => el("figure", { class: "in-media in-audio" },
      el("audio", { src: inputUrl(p), controls: true, preload: "none" }),
      el("figcaption", {}, job.task === "video_ref" ? `<Audio ${i + 1}>` : t("soundtrack"), " · ", p.split("/").pop()))),
  ];
  if (media.length) row(t("inMedia"), el("div", { class: "in-medias" }, media));
  const when = [new Date(job.created * 1000).toLocaleString(LANG === "zh" ? "zh-CN" : "en-GB", { dateStyle: "medium", timeStyle: "short" })];
  if (job.t_expand) when.push(t("inExpandTook", { t: fmtTime(job.t_expand) }));
  if (job.t_gen) when.push(t("inGenTook", { t: fmtTime(job.t_gen) }));
  row(t("inWhen"), when.join(" · "));
  return el("details", { class: "in-box", open: true }, el("summary", {}, t("inTitle")), el("div", { class: "in-grid" }, rows));
}

function openDetail(job) {
  detailJob = job;
  const tb = tab(job.task);
  $("#detail-inputs").replaceChildren(detailInputs(job));
  $("#detail-extras").replaceChildren(...extraLinks(job).map(a => (a.className = "button", a)));
  $("#detail-guide").href = `/guide/${job.task}?lang=${LANG}`;
  $("#detail-kicker").textContent = `${tb.kicker || tb.name || ""} · ${modelOf(job.task)}`;
  const fields = Object.entries(job.final || {}).filter(([, v]) => typeof v === "string");
  const names = { prompt: t("fieldPrompt"), caption: t("fieldCaption"), lyrics: t("fieldLyrics"), aspect: t("fieldAspect") };
  $("#detail-fields").replaceChildren(...fields.map(([k, v]) => el("label", { class: "field" }, el("span", { class: "label" }, names[k] || k),
    tokenArea({ "data-key": k, rows: k === "aspect" ? 1 : 10 }, v))));
  $("#detail").showModal();
}

function detailRun(newSeed) {
  const job = detailJob;
  const final = { ...job.final };
  for (const ta of document.querySelectorAll("#detail-fields textarea")) final[ta.dataset.key] = ta.value;
  $("#detail").close();
  submit({ task: job.task, text: job.text, options: job.options, lyrics: job.lyrics, images: job.images, audios: job.audios, videos: job.videos,
           final, seed: newSeed ? null : job.seed }).then(() => toast(t("resubmitted"))).catch(e => alert(e.message));
}

// ---------- models ----------

function openModels() {
  renderModels();
  $("#models").showModal();
}

function renderModels() {
  if (!status) return;
  $("#source").replaceChildren(...Object.entries(status.sources).map(([k, name]) =>
    el("button", { class: source === k ? "on" : "", onclick: () => { source = k; renderModels(); } }, name)));
  const groups = [
    ["video", ["h3_fl2va", "h3_turbo_lora", "h3_te", "h3_video_vae", "h3_audio_vae"]],
    ["video_ref", ["h3_ref2va", "h3_turbo_v4", "h3_te", "h3_video_vae", "h3_audio_vae"]],
    ["image", ["h3i_dit", "h3_te", "h3i_vae"]],
    ["music3", ["m3_dit", "m3_te", "m3_vae"]],
    ["ace", ["ace_ckpt"]],
    ["expander", ["qwen35_9b"]],
  ];
  const byId = Object.fromEntries(status.weights.map(w => [w.id, w]));
  const d0 = status.download, busy = d0 && !["finished", "cancelled"].includes(d0.phase);
  $("#model-list").replaceChildren(...groups.map(([g, ids]) => {
    const name = g === "expander" ? t("expander") : tab(g).name;
    const model = g === "expander" ? status.expander_model : modelOf(g);
    // one model's files only (files shared with a model already present are not fetched again)
    const lack = ids.map(id => byId[id]).filter(w => w && !w.present);
    const size = lack.reduce((a, w) => a + w.size, 0);
    const one = lack.length ? el("button", { class: "ghost dl-one", disabled: !status.can_download || busy,
      onclick: () => startDownload(g === "expander" ? { ids } : { task: g, with_expander: false }) }, t("downloadOne", { size: fmtBytes(size) })) : null;
    return el("div", { class: "model-group" },
      el("h3", {}, name, el("span", { class: "kicker" }, model), one),
      ids.map(id => byId[id]).filter(Boolean).map(w => el("div", { class: "model" },
        el("span", { class: "dot " + (w.present ? "ok" : "no") }),
        el("span", { class: "model-name" }, el("div", {}, w.title), el("div", { class: "model-file", title: w.file }, w.file)),
        el("span", { class: "size" }, fmtBytes(w.size)),
        el("span", { class: w.present ? "ok-text" : "no-text" }, t(w.present ? "modelReady" : "modelMissing")))));
  }));
  const missing = status.weights.filter(w => !w.present);
  const total = missing.reduce((a, w) => a + w.size, 0);
  const d = status.download;
  const running = d && !["finished", "cancelled"].includes(d.phase);
  $("#dl-all").disabled = !status.can_download || !missing.length || running;
  $("#dl-all").textContent = !status.can_download ? t("noModelsDir") : missing.length ? t("downloadMissing", { size: fmtBytes(total) }) : t("allReady");
  $("#dl-cancel").classList.toggle("hidden", !running);
  const box = $("#dl");
  box.classList.toggle("hidden", !d);
  if (d) {
    const p = d.total ? d.received / d.total : 0;
    const eta = d.speed ? (d.total - d.received) / d.speed : 0;
    const cur = d.current ? (byId[d.current] || {}).file : "";
    box.replaceChildren(
      el("div", {}, running ? t(d.phase === "verifying" ? "verifying" : "downloading", { f: cur }) : t(d.phase === "finished" ? "downloadDone" : "downloadStopped")),
      el("div", { class: "bar" }, el("span", { style: `width:${(p * 100).toFixed(1)}%` })),
      el("div", { class: "hint" }, `${fmtBytes(d.received)} / ${fmtBytes(d.total)}` + (running && d.speed ? t("downloadEta", { speed: fmtBytes(d.speed), eta: fmtTime(eta) }) : "")),
      ...Object.entries(d.failed || {}).map(([id, e]) => el("div", { class: "error-text" },
        `${(byId[id] || {}).file || id}: ${typeof e === "string" ? e : tError(e.code, e.params, e.error)}`)));
  }
}

// ---------- pages ----------

let toastTimer = null;
function toast(text) {
  const t = $("#toast");
  t.textContent = text;
  t.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add("hidden"), 3200);
}

// #works (or nothing) is the home page; #video / #image / #music3 / #ace open that function; #models opens the model list
function route() {
  const h = location.hash.slice(1);
  const next = h in TAB_BASE ? "create" : "works";
  if (next === "create" && (page !== "create" || current !== h)) selectTab(h);
  if (next !== page) window.scrollTo(0, 0);
  page = next;
  $("#page-works").classList.toggle("hidden", page !== "works");
  $("#page-create").classList.toggle("hidden", page !== "create");
  setTitle();
  lastSig = "";
  renderJobs();
  if (h === "models" && status) openModels();
}

// ---------- theme ----------

const themeName = m => t({ auto: "themeAuto", light: "themeLight", dark: "themeDark" }[m]);
const hhmm = d => d.toLocaleTimeString(LANG === "zh" ? "zh-CN" : "en-GB", { hour: "2-digit", minute: "2-digit", hour12: false });
const placeName = p => (!p ? "" : p.names ? p.names[LANG] || p.names.zh : t(p.source === "geo" ? "placeGeo" : "placeOffset"));
function renderTheme() {
  const T = window.studioTheme;
  if (!T) return;
  const st = T.state;
  $("#theme-seg").replaceChildren(...["auto", "light", "dark"].map(k =>
    el("button", { class: st.mode === k ? "on" : "", onclick: () => T.setMode(k), title: k === "auto" ? t("themeAutoTitle") : "" }, themeName(k))));
  const note = $("#theme-note");
  if (st.mode === "auto") {
    const when = st.next ? t(st.nextKind === "set" ? "themeAtSet" : "themeAtRise", { t: hhmm(st.next) }) : "";
    note.replaceChildren(`${placeName(st.place)}${when ? " · " + when : ""}`,
      st.place && st.place.source === "geo"
        ? el("button", { class: "link", onclick: () => T.forget(), title: t("useZoneTitle") }, t("useZone"))
        : el("button", { class: "link", title: t("locateTitle"),
            onclick: () => T.locate().catch(e => toast(e.code === "insecure" ? t("locateInsecure") : t("locateFailed", { e: e.message }))) }, t("locate")));
  } else {
    note.textContent = t(st.mode === "light" ? "themeAlwaysLight" : "themeAlwaysDark");
  }
  const next = { auto: "light", light: "dark", dark: "auto" }[st.mode];
  const btn = $("#theme-btn");
  btn.replaceChildren(ico(st.mode === "auto" ? "auto" : st.mode === "light" ? "sun" : "moon"));
  btn.title = t("themeBtnTitle", { mode: themeName(st.mode), next: themeName(next) });
  btn.onclick = () => { T.setMode(next); toast(t("themeToast", { mode: themeName(next) })); };
}
window.addEventListener("studio-theme", e => { if (e.detail && e.detail.changed) drawSky(); renderTheme(); });

// "本机" block in the rail folds away; the choice is remembered
let machineOpen = (() => { try { return JSON.parse(localStorage.getItem("studio-machine-open")); } catch { return null; } })();
function setMachine(open, remember) {
  $("#rail-foot").classList.toggle("collapsed", !open);
  $("#machine-toggle").setAttribute("aria-expanded", String(open));
  if (remember) { machineOpen = open; try { localStorage.setItem("studio-machine-open", JSON.stringify(open)); } catch {} }
}
$("#machine-toggle").addEventListener("click", () => setMachine($("#rail-foot").classList.contains("collapsed"), true));
if (machineOpen !== null) setMachine(machineOpen);

// The whole rail folds down to its icons, and the works grid has three card sizes; both are remembered
const keep = (k, d) => { try { const v = JSON.parse(localStorage.getItem(k)); return v === null ? d : v; } catch { return d; } };
const store = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} };
let railFolded = keep("studio-rail-folded", false);
function renderRail() {
  $(".app").classList.toggle("rail-folded", railFolded);
  const b = $("#rail-toggle");
  b.replaceChildren(ico(railFolded ? "railExpand" : "railCollapse"));
  b.title = t(railFolded ? "railExpand" : "railCollapse");
  b.setAttribute("aria-expanded", String(!railFolded));
}
$("#rail-toggle").onclick = () => { railFolded = !railFolded; store("studio-rail-folded", railFolded); renderRail(); };
const SIZES = ["L", "M", "S", "List"];
let worksSize = keep("studio-works-size", "L");
if (!SIZES.includes(worksSize)) worksSize = "L";
function renderSize() {
  $("#works").dataset.size = worksSize;
  // one button: shows the size in use, each click goes to the next (large, medium, small, list, large ...)
  $("#size-seg").replaceChildren(el("button", { type: "button", title: t("size" + worksSize), "aria-label": t("size" + worksSize),
    onclick: () => {
      const first = pageNo * perPage();   // keep the first card of the page in view: its page under the new size
      worksSize = SIZES[(SIZES.indexOf(worksSize) + 1) % SIZES.length];
      store("studio-works-size", worksSize); pageNo = Math.floor(first / perPage());
      renderSize(); renderJobs();
    } }, ico("size" + worksSize)));
}

function comfyUiUrl() {
  if (!status || !status.comfy_ui) return "";
  try {
    const u = new URL(status.comfy_ui);
    if (["127.0.0.1", "localhost", "::1", "[::1]", "0.0.0.0"].includes(u.hostname)) u.hostname = location.hostname;
    return u.toString();
  } catch { return ""; }
}

// ---------- status loop ----------

function deviceName(dev) {
  if (!dev || !dev.name) return "";
  let s = dev.name.replace(/^\w+:\d+\s*/, "").replace(/\s*:\s*[\w-]+$/, "").replace(/\((R|TM)\)/g, "").replace(/\s+Graphics\b/, "").replace(/\s+/g, " ").trim();
  if (dev.vram_total) s += ` · ${Math.round(dev.vram_total / 2 ** 30)} GB`;
  return s;
}

let serverDown = false;
async function loadStatus() {
  try {
    status = await api("/api/status");
    serverDown = false;
  } catch (e) {
    serverDown = true;
    $("#conn").textContent = t("serverDown");
    $("#conn-dot").className = "dot bad";
    return;
  }
  renderStatus();
}

function renderStatus() {
  if (!status) return;
  $("#conn").textContent = status.comfy.ok ? (status.queue ? t("readyQueued", { n: status.queue }) : t("ready")) : t("comfyDown");
  $("#conn-dot").className = "dot " + (status.comfy.ok ? "ok" : "bad");
  $("#device").textContent = deviceName(status.device);
  const cu = comfyUiUrl();
  if (cu) $("#comfy-link").href = cu;
  $("#comfy-link").classList.toggle("hidden", !cu);
  $("#expander-state").textContent = t("expanderState", { m: status.expander_model }) + (status.expander ? "" : t("notDownloaded"));
  const missing = status.weights.filter(w => !w.present).length;
  $("#models-badge").textContent = missing;
  $("#models-badge").classList.toggle("hidden", !missing);
  $("#machine-badge").textContent = missing ? t("missingShort", { n: missing }) : "";
  $("#machine-badge").classList.toggle("hidden", !missing);
  if (machineOpen === null) setMachine(missing > 0);  // first visit: open only when something needs downloading
  renderTabs();
  renderHead();
  if (!$("#options").children.length) renderOptions();
  renderMissing();
  if ($("#models").open) renderModels();
}

async function tick() {
  await loadStatus();
  await loadJobs().catch(() => {});
  refreshEta();   // the queue ahead changes
  const busy = jobs.some(j => ACTIVE.includes(j.status)) ||
               (status && status.download && !["finished", "cancelled"].includes(status.download.phase));
  setTimeout(tick, busy ? 2000 : 6000);
}

// ---------- wiring ----------

document.body.append(el("div", { html: '<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs><linearGradient id="wavegrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#6fa0f0"/><stop offset="1" stop-color="#2f6fdb" stop-opacity=".55"/></linearGradient></defs></svg>' }).firstChild);
fillIcons();
drawSky();
renderTheme();
let skyTimer = null;
window.addEventListener("resize", () => { clearTimeout(skyTimer); skyTimer = setTimeout(drawSky, 150); });
$("#pick").onclick = () => $("#file").click();
$("#file").onchange = e => { addFiles(e.target.files); e.target.value = ""; };
$("#apick").onclick = () => $("#afile").click();
$("#afile").onchange = e => { addFiles(e.target.files); e.target.value = ""; };
$("#vpick").onclick = () => $("#vfile").click();
$("#vfile").onchange = e => { addFiles(e.target.files); e.target.value = ""; };
const drop = $("#drop");
drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", e => { e.preventDefault(); drop.classList.remove("over"); addFiles(e.dataTransfer.files); });
document.addEventListener("paste", e => { if (TAB_BASE[current].maxImages) addFiles([...e.clipboardData.files]); });
$("#go").onclick = async () => {
  const btn = $("#go");
  btn.disabled = true;
  try {
    await submit();
    $("#text").value = ""; syncText(); $("#lyrics").value = ""; files = []; audios = []; videos = []; slot = { first: null, last: null }; renderThumbs();
    filter = "all"; pageNo = 0;
    location.hash = "works";
    toast(t("submitted"));
  }
  catch (e) { alert(e.message); }
  finally { btn.disabled = false; renderMissing(); }
};
$("#open-models").onclick = openModels;
$("#expand").addEventListener("change", refreshEta);
const startDownload = body => api("/api/weights/download", { method: "POST", headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ ...body, source }) }).then(loadStatus).catch(e => alert(e.message));
$("#dl-all").onclick = () => startDownload({ all: true });
$("#dl-cancel").onclick = () => api("/api/weights/cancel", { method: "POST" }).then(loadStatus);
$("#detail-run").onclick = () => detailRun(false);
$("#detail-reseed").onclick = () => detailRun(true);
$("#detail-new").onclick = () => newFrom(detailJob);
for (const b of document.querySelectorAll("[data-close]")) b.onclick = () => b.closest("dialog").close();

// ---------- language ----------

// --title, as the server put it in the page; the default title has an English form
const CONFIGURED_TITLE = document.querySelector(".brand-name").textContent.trim();
const brandTitle = () => (CONFIGURED_TITLE === I18N.zh.brand ? t("brand") : CONFIGURED_TITLE);

function renderStaticText() {
  document.documentElement.lang = LANG === "zh" ? "zh-CN" : "en";
  for (const e of document.querySelectorAll("[data-i18n]")) e.textContent = t(e.dataset.i18n);
  for (const e of document.querySelectorAll("[data-i18n-title]")) e.title = t(e.dataset.i18nTitle);
  for (const e of document.querySelectorAll("[data-i18n-placeholder]")) e.placeholder = t(e.dataset.i18nPlaceholder);
  $(".brand-name").textContent = brandTitle();
  $("#works-kicker").textContent = `${brandTitle()} · ${t("works")}`;
  $("#lang-btn").replaceChildren(ico("globe"), el("span", {}, t("langNow")));   // the language in use; the title says where it goes
  $("#lang-btn").title = t("switchLangTitle");
  $("#quick").replaceChildren(...TAB_KEYS.map(key =>
    el("a", { class: "quick-btn", href: "#" + key, title: modelOf(key) }, glyph(key, "qglyph"), tab(key).name)));
  renderRail();
  renderSize();
}

function switchLang() {
  setLang(LANG === "zh" ? "en" : "zh");
  renderStaticText();
  renderComposerText();
  renderHead();
  renderOptions();
  renderThumbs();
  if (status) { renderStatus(); } else if (serverDown) { $("#conn").textContent = t("serverDown"); }
  lastSig = "";
  renderJobs();
  renderTheme();
  renderEta();
  if ($("#models").open) renderModels();
  setTitle();
}
$("#lang-btn").onclick = switchLang;

renderStaticText();
window.addEventListener("hashchange", route);
const syncText = tintArea($("#text"));   // tags in the description are tinted as typed
selectTab(location.hash.slice(1) in TAB_BASE ? location.hash.slice(1) : "video");
route();
tick().then(() => { if (location.hash === "#models") openModels(); });
