// One video. Review: the pipeline's tracking drawn on the video, with one-click fixes saved as hand labels.
// Setup: assay, prep date, strain per well and scale, confirmed by a person.
// Positions are image pixels as the pipeline stores them (pixel centres at whole numbers).
import { esc, int, num, plural } from "./util.js";

const VID = decodeURIComponent(location.pathname.split("/").filter(Boolean).pop());
const API = `/api/video/${encodeURIComponent(VID)}`;
const $ = (id) => document.getElementById(id);
const ASSAY = { CRAWL: "Crawling", SWIM: "Swimming" };
const COLORS = ["#2a78d6", "#d9480f", "#2b8a3e", "#9c36b5", "#e67700", "#0b7285", "#c2255c", "#5c940d"];
const GREY = "rgba(120, 120, 128, 0.75)";
const CHUNK = 200; // frames of tracking per request
const KIND_TEXT = { head: "Head position", same: "Same worm", different: "ID switch", notworm: "Not a worm" };
const CLASS_TEXT = { w: "Worm", b: "Touching worms (not measured)", o: "Short track or object (not measured)" };

const S = {
  info: null, frame: 0, tab: "review",
  s: 1, vx: 0, vy: 0, fitS: 1, // view: canvas px per image px, and the image point at the canvas top-left
  img: null, imgRect: null, imgFrame: null, loading: false, pending: false,
  playing: false, playT0: 0, playF0: 0,
  chunks: new Map(), sel: null, mode: null, blind: false, labels: [],
  setup: null, scaleStep: 0, hoverWell: null,
};
const canvas = $("view");
const ctx = canvas.getContext("2d");
let cw = 0, ch = 0, dpr = 1;

async function api(path = "", opts = {}) {
  const r = await fetch(API + path, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await r.json().catch(() => null);
  if (!r.ok) throw new Error(body?.detail || `request failed (${r.status})`);
  return body;
}

// ------------------------------------------------------------------ view geometry
const toC = (x, y) => [(x + 0.5 - S.vx) * S.s, (y + 0.5 - S.vy) * S.s];
const toI = (X, Y) => [X / S.s + S.vx - 0.5, Y / S.s + S.vy - 0.5];

function resize() {
  const box = $("viewer").getBoundingClientRect();
  dpr = window.devicePixelRatio || 1;
  cw = box.width;
  // fill the window below the viewer's top, leaving room for the play bar
  const room = window.innerHeight - Math.max(0, box.top + window.scrollY) - 96;
  ch = Math.max(320, Math.min(room, cw * S.info.height / S.info.width));
  canvas.style.width = `${cw}px`;
  canvas.style.height = `${ch}px`;
  canvas.width = Math.round(cw * dpr);
  canvas.height = Math.round(ch * dpr);
  S.fitS = Math.min(cw / S.info.width, ch / S.info.height);
}

function fit() {
  S.s = S.fitS;
  S.vx = (S.info.width - cw / S.s) / 2;
  S.vy = (S.info.height - ch / S.s) / 2;
  draw();
  requestImage();
}

function clampView() {
  const w = cw / S.s, h = ch / S.s;
  S.vx = Math.min(S.info.width - w / 2, Math.max(-w / 2, S.vx));
  S.vy = Math.min(S.info.height - h / 2, Math.max(-h / 2, S.vy));
}

function zoomAt(X, Y, k) {
  const ix = X / S.s + S.vx, iy = Y / S.s + S.vy;
  S.s = Math.min(16, Math.max(S.fitS * 0.8, S.s * k));
  S.vx = ix - X / S.s;
  S.vy = iy - Y / S.s;
  clampView();
  draw();
  requestImageSoon();
}

// ------------------------------------------------------------------ frames
function requestImage() {
  if (S.loading) { S.pending = true; return; }
  const W = S.info.width, H = S.info.height;
  const x0 = Math.max(0, Math.floor(S.vx)), y0 = Math.max(0, Math.floor(S.vy));
  const x1 = Math.min(W, Math.ceil(S.vx + cw / S.s)), y1 = Math.min(H, Math.ceil(S.vy + ch / S.s));
  if (x1 - x0 < 2 || y1 - y0 < 2) return;
  const w = Math.max(16, Math.min(2400, Math.round((x1 - x0) * S.s * dpr)));
  const f = S.frame;
  const img = new Image();
  S.loading = true;
  S.pending = false;
  img.onload = () => {
    S.loading = false;
    S.img = img;
    S.imgRect = { x0, y0, x1, y1 };
    S.imgFrame = f;
    draw();
    updatePanel();
    afterLoad();
  };
  img.onerror = () => { S.loading = false; afterLoad(); };
  img.src = `${API}/frame/${f}.jpg?x0=${x0}&y0=${y0}&x1=${x1}&y1=${y1}&w=${w}`;
}

function afterLoad() {
  if (S.playing) tick();
  else if (S.pending) requestImage();
}

let soon = 0;
function requestImageSoon() {
  clearTimeout(soon);
  soon = setTimeout(requestImage, 120);
}

function setFrame(f) {
  S.frame = Math.max(0, Math.min(S.info.n_frames - 1, f));
  $("slider").value = S.frame;
  $("frame-no").textContent = `Frame ${int(S.frame + 1)} of ${int(S.info.n_frames)} · ${num(S.frame / S.info.fps, 1)} s`;
  if (S.mode && S.mode.kind === "swap" && S.mode.f !== S.frame) S.mode = null;
  ensureChunks(S.frame);
  requestImage();
  updatePanel();
}

function play(on = !S.playing) {
  if (on && S.frame >= S.info.n_frames - 1) setFrame(0);
  S.playing = on;
  S.playT0 = performance.now();
  S.playF0 = S.frame;
  $("play").textContent = on ? "❚❚" : "▶";
  if (on) tick();
}

function tick() {
  if (!S.playing) return;
  const rate = S.info.fps * Number($("speed").value);
  const target = Math.min(S.info.n_frames - 1, S.playF0 + Math.floor(((performance.now() - S.playT0) / 1000) * rate));
  if (target <= S.frame) { setTimeout(tick, 10); return; }
  setFrame(target);
  if (target >= S.info.n_frames - 1) play(false);
}

// ------------------------------------------------------------------ tracking data
function ensureChunks(f) {
  const ks = new Set([Math.floor(Math.max(0, f - 1) / CHUNK), Math.floor(f / CHUNK), Math.floor(f / CHUNK) + 1]);
  for (const k of ks) {
    if (k * CHUNK >= S.info.n_frames || S.chunks.has(k)) continue;
    S.chunks.set(k, null); // in flight
    fetch(`${API}/overlay?start=${k * CHUNK}&stop=${(k + 1) * CHUNK}`)
      .then((r) => r.json())
      .then((d) => {
        S.chunks.set(k, d.frames);
        if (Math.floor(shown() / CHUNK) === k) { draw(); updatePanel(); }
      })
      .catch(() => S.chunks.delete(k));
  }
}

function objsAt(f) {
  const c = S.chunks.get(Math.floor(f / CHUNK));
  return c ? c[f % CHUNK] || [] : null; // null: not loaded yet
}

// review actions use the frame on screen, which can lag S.frame while the next image loads
const shown = () => S.imgFrame ?? S.frame;
const selected = () => (S.sel ? (objsAt(shown()) || []).find((o) => o.t === S.sel.t) || null : null);

function pick(ix, iy, objs) {
  let best = null, bd = 14 / S.s;
  for (const o of objs) {
    let d = Math.hypot(o.x - ix, o.y - iy) - (o.k ? 0 : o.r * 0.6);
    if (o.k) for (let i = 0; i < o.k.length; i += 2) d = Math.min(d, Math.hypot(o.k[i] - ix, o.k[i + 1] - iy));
    if (o.c !== "w") d += 3 / S.s; // prefer worms where objects overlap
    if (d < bd) { bd = d; best = o; }
  }
  return best;
}

// ------------------------------------------------------------------ drawing
function draw() {
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#f2f2f4";
  ctx.fillRect(0, 0, cw, ch);
  if (S.img) {
    const r = S.imgRect;
    ctx.imageSmoothingEnabled = S.s < 3;
    ctx.drawImage(S.img, (r.x0 - S.vx) * S.s, (r.y0 - S.vy) * S.s, (r.x1 - r.x0) * S.s, (r.y1 - r.y0) * S.s);
  }
  if (S.tab === "review") drawTracking();
  else drawSetup();
}

function line(k) {
  ctx.beginPath();
  for (let i = 0; i < k.length; i += 2) {
    const [X, Y] = toC(k[i], k[i + 1]);
    if (i) ctx.lineTo(X, Y);
    else ctx.moveTo(X, Y);
  }
}

function ring(X, Y, r, color, width, dash = []) {
  ctx.setLineDash(dash);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.arc(X, Y, r, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.setLineDash([]);
}

function text(s, X, Y, color, size = 12) {
  ctx.font = `600 ${size}px -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.lineWidth = 3;
  ctx.strokeStyle = "rgba(255,255,255,0.9)";
  ctx.strokeText(s, X, Y);
  ctx.fillStyle = color;
  ctx.fillText(s, X, Y);
}

function drawTracking() {
  const f = shown();
  const objs = objsAt(f) || [];
  const lw = Math.max(1.5, Math.min(3, S.s * 1.5));
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  for (const o of objs) {
    const sel = S.sel && o.t === S.sel.t;
    const [X, Y] = toC(o.x, o.y);
    if (o.c === "w") {
      const col = COLORS[o.t % COLORS.length];
      if (o.k) {
        if (sel) { ctx.strokeStyle = "#fff"; ctx.lineWidth = lw + 5; line(o.k); ctx.stroke(); }
        ctx.strokeStyle = col;
        ctx.lineWidth = sel ? lw + 1.5 : lw;
        line(o.k);
        ctx.stroke();
        if (o.h && !S.blind) {
          const i = o.h > 0 ? 0 : o.k.length - 2;
          const [hx, hy] = toC(o.k[i], o.k[i + 1]);
          ctx.fillStyle = col;
          ctx.beginPath();
          ctx.arc(hx, hy, Math.max(3.5, lw + 1.5), 0, 2 * Math.PI);
          ctx.fill();
          ctx.strokeStyle = "#fff";
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      } else {
        ring(X, Y, Math.max(6, o.r * S.s * 0.6), col, sel ? 3 : 1.5, [4, 3]);
      }
      const [ax, ay] = toC(o.ax, o.ay);
      text(String(o.t), ax, ay - Math.max(10, o.r * S.s * 0.6), col);
    } else if (o.c === "b") {
      ring(X, Y, Math.max(8, o.r * S.s * 0.7), sel ? "#1d1d1f" : GREY, sel ? 3 : 1.5, [5, 4]);
    } else {
      ring(X, Y, Math.max(4, o.r * S.s * 0.5), sel ? "#1d1d1f" : GREY, sel ? 2.5 : 1);
    }
  }
  // labels already made at this frame
  for (const l of S.labels) {
    for (const [lf, x, y] of [[l.frame, l.x, l.y], [l.frame2, l.x2, l.y2]]) {
      if (lf !== f || x === null) continue;
      const [X, Y] = toC(x, y);
      const mark = { head: "H", same: "=", different: "≠", notworm: "×" }[l.kind];
      if (l.kind === "head" && x === l.x2 && y === l.y2) continue; // the tail end of a head label is not marked
      text(mark, X + 9, Y - 9, "#1d1d1f", 13);
    }
  }
}

function drawSetup() {
  const s = S.setup;
  if (!s) return;
  for (const w of S.info.wells) {
    const inc = s.wells[String(w.well)]?.include !== false;
    const [X, Y] = toC(w.cx, w.cy);
    const hot = S.hoverWell === w.well;
    ring(X, Y, w.r * S.s, inc ? "#2a78d6" : GREY, hot ? 3.5 : 2, inc ? [] : [6, 5]);
    const strain = s.wells[String(w.well)]?.strain || "?";
    text(inc ? `${w.well} · ${strain}` : `${w.well} · excluded`, X, Y - w.r * S.s + 16, inc ? "#1d1d1f" : "#8e8e93", 14);
  }
  const sc = s.scale;
  if (sc && sc.p1) {
    const [X1, Y1] = toC(sc.p1[0], sc.p1[1]);
    ctx.fillStyle = "#d9480f";
    ctx.beginPath();
    ctx.arc(X1, Y1, 4, 0, 2 * Math.PI);
    ctx.fill();
    if (sc.p2) {
      const [X2, Y2] = toC(sc.p2[0], sc.p2[1]);
      ctx.strokeStyle = "#d9480f";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(X1, Y1);
      ctx.lineTo(X2, Y2);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(X2, Y2, 4, 0, 2 * Math.PI);
      ctx.fill();
      if (sc.length_mm) text(`${sc.length_mm} mm`, (X1 + X2) / 2, (Y1 + Y2) / 2 - 12, "#d9480f", 13);
    }
  }
}

// ------------------------------------------------------------------ review: selection and fixes
let toastTimer = 0;
function toast(msg, undoIds = null) {
  const t = $("toast");
  t.innerHTML = `${esc(msg)}${undoIds ? ` <button class="link" id="undo">Undo</button>` : ""}`;
  t.hidden = false;
  if (undoIds) $("undo").onclick = () => removeLabels(undoIds);
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 4000);
}

// one fix is one or more labels: all are saved, or none are kept
async function save(labels, msg) {
  const rows = [];
  try {
    for (const label of labels) {
      rows.push(await api("/labels", { method: "POST", body: JSON.stringify({ blind: false, ...label }) }));
    }
  } catch (e) {
    for (const r of rows) await api(`/labels/${r.id}`, { method: "DELETE" }).catch(() => {});
    toast(e.message);
    return;
  }
  S.labels.push(...rows);
  renderLabels();
  draw();
  toast(`Saved: ${msg}`, rows.map((r) => r.id));
  refreshScore();
}

async function removeLabels(ids) {
  try {
    for (const id of ids) {
      await api(`/labels/${id}`, { method: "DELETE" });
      S.labels = S.labels.filter((l) => l.id !== id);
    }
    toast(ids.length > 1 ? "Labels removed" : "Label removed");
  } catch (e) {
    toast(e.message);
  }
  renderLabels();
  draw();
  refreshScore();
}

const ends = (o) => [[o.k[0], o.k[1]], [o.k[o.k.length - 2], o.k[o.k.length - 1]]];

const ACTIONS = [
  { id: "right", key: "h", label: "Head is right", ok: (o) => o.k && o.h && !S.blind,
    run(o) {
      const [a, b] = ends(o);
      const [h, t] = o.h > 0 ? [a, b] : [b, a];
      save([{ kind: "head", frame: shown(), x: h[0], y: h[1], frame2: shown(), x2: t[0], y2: t[1] }], "head is right");
    } },
  { id: "flip", key: "f", label: "Flip head", ok: (o) => o.k && o.h && !S.blind,
    run(o) {
      const [a, b] = ends(o);
      const [h, t] = o.h > 0 ? [b, a] : [a, b];
      save([{ kind: "head", frame: shown(), x: h[0], y: h[1], frame2: shown(), x2: t[0], y2: t[1] }], "head flipped");
    } },
  { id: "mark", key: "m", label: "Mark head…", ok: (o) => o.k,
    run(o) { S.mode = { kind: "head", t: o.t }; updatePanel(); } },
  { id: "notworm", key: "n", label: "Not a worm", ok: () => true,
    run(o) { save([{ kind: "notworm", frame: shown(), x: o.ax, y: o.ay }], "not a worm"); } },
  { id: "split", key: "s", label: "ID switch here", ok: () => shown() > 0,
    run(o) {
      const f = shown(), prev = (objsAt(f - 1) || []).find((p) => p.t === o.t);
      if (!prev) return toast(`ID ${o.t} is not in the previous frame`);
      save([{ kind: "different", frame: f - 1, x: prev.ax, y: prev.ay, frame2: f, x2: o.ax, y2: o.ay }],
        `ID ${o.t} switches to another worm here`);
    } },
  { id: "join", key: "j", label: "Same worm as…", ok: () => true,
    run(o) { S.mode = { kind: "join", t: o.t, f: shown(), x: o.ax, y: o.ay }; updatePanel(); } },
  { id: "swap", key: "w", label: "Swap IDs…", ok: () => shown() > 0,
    run(o) { S.mode = { kind: "swap", t: o.t, f: shown() }; updatePanel(); } },
];

const MODE_TEXT = {
  head: "Click the head end of the worm.",
  join: "Find the same worm (any frame) and click it.",
  swap: "Click the worm it swapped IDs with.",
};

function onReviewClick(ix, iy) {
  const f = shown();
  const objs = objsAt(f);
  if (!objs) return;
  const m = S.mode;
  if (m && m.kind === "head") {
    const o = objs.find((p) => p.t === m.t && p.k);
    if (!o) { S.mode = null; updatePanel(); return toast("This worm has no outline in this frame"); }
    const [a, b] = ends(o);
    const da = Math.hypot(a[0] - ix, a[1] - iy), db = Math.hypot(b[0] - ix, b[1] - iy);
    if (Math.min(da, db) > 20 / S.s) return toast("Click closer to one end of the worm");
    const [h, t] = da < db ? [a, b] : [b, a];
    S.mode = null;
    updatePanel();
    // blind when the pipeline's call was hidden or there was none
    return save([{ kind: "head", frame: f, x: h[0], y: h[1], frame2: f, x2: t[0], y2: t[1], blind: S.blind || !o.h }], "head marked");
  }
  const o = pick(ix, iy, objs);
  if (m && m.kind === "join") {
    if (!o) return toast("Click a worm, or press Esc to cancel");
    if (o.t === m.t && f === m.f) return toast("Pick the worm in another place or frame");
    S.mode = null;
    S.sel = { t: o.t };
    updatePanel();
    return save([{ kind: "same", frame: m.f, x: m.x, y: m.y, frame2: f, x2: o.ax, y2: o.ay }], "same worm");
  }
  if (m && m.kind === "swap") {
    const a = objs.find((p) => p.t === m.t);
    if (!o || !a || o.t === m.t) return toast("Click the other worm, or press Esc to cancel");
    const prev = objsAt(f - 1) || [];
    const pa = prev.find((p) => p.t === a.t), pb = prev.find((p) => p.t === o.t);
    S.mode = null;
    updatePanel();
    if (!pa || !pb) return toast("Both IDs must also be in the previous frame");
    // one fix = two labels, saved and undone together
    return save([{ kind: "same", frame: f - 1, x: pa.ax, y: pa.ay, frame2: f, x2: o.ax, y2: o.ay },
      { kind: "same", frame: f - 1, x: pb.ax, y: pb.ay, frame2: f, x2: a.ax, y2: a.ay }], `IDs ${a.t} and ${o.t} swapped`);
  }
  S.sel = o ? { t: o.t } : null;
  updatePanel();
  draw();
}

function updatePanel() {
  if (S.tab !== "review") return;
  const card = $("selection");
  const objs = objsAt(shown());
  if (!S.info.tracked) {
    card.innerHTML = `<p class="muted">This video has not been tracked yet. Set it up, then run the pipeline.</p>`;
    return;
  }
  if (!S.sel) {
    card.innerHTML = `<p class="muted">Click a worm on the video to check it.</p>`;
    return;
  }
  const o = selected();
  if (!o) {
    card.innerHTML = `<p><b>ID ${S.sel.t}</b></p><p class="muted">${objs ? "Not in this frame." : "Loading…"}</p>`;
    return;
  }
  const head = o.c !== "w" ? "" : !o.k ? "No outline in this frame." : S.blind ? "Head call hidden."
    : o.h ? `Head called, ${num(100 * o.p, 0)}% sure.` : "No head call.";
  card.innerHTML = `
    <p><b>ID ${o.t}</b> <span class="muted">${esc(CLASS_TEXT[o.c])}</span></p>
    ${head ? `<p class="muted">${head}</p>` : ""}
    ${S.mode ? `<p class="mode">${MODE_TEXT[S.mode.kind]} <span class="muted">Esc to cancel.</span></p>` : ""}
    <div class="actions">${ACTIONS.map((a) => `<button class="btn ghost" data-a="${a.id}" ${a.ok(o) ? "" : "disabled"}>
      ${esc(a.label)}<kbd>${a.key.toUpperCase()}</kbd></button>`).join("")}</div>`;
  for (const b of card.querySelectorAll("button[data-a]")) {
    b.onclick = () => runAction(b.dataset.a);
  }
}

function runAction(id) {
  const o = selected();
  const a = ACTIONS.find((x) => x.id === id);
  if (!o || !a || !a.ok(o)) return;
  a.run(o);
}

function renderLabels() {
  $("n-labels").textContent = S.labels.length ? `(${int(S.labels.length)})` : "";
  const rows = [...S.labels].reverse().slice(0, 300);
  $("labels").innerHTML = rows.length
    ? rows.map((l) => `<li><button class="link" data-f="${l.frame}">Frame ${int(l.frame + 1)}</button>
        <span>${esc(KIND_TEXT[l.kind])}${l.blind ? " · blind" : ""}</span>
        <button class="x" data-id="${l.id}" title="Delete label" aria-label="Delete label">×</button></li>`).join("")
    : `<li class="muted">None yet.</li>`;
  for (const b of $("labels").querySelectorAll("button[data-f]")) b.onclick = () => { play(false); setFrame(Number(b.dataset.f)); };
  for (const b of $("labels").querySelectorAll("button[data-id]")) b.onclick = () => removeLabels([Number(b.dataset.id)]);
}

let scoreTimer = 0;
function refreshScore() {
  clearTimeout(scoreTimer);
  scoreTimer = setTimeout(async () => {
    const sc = await api("/score").catch(() => null);
    if (!sc) { $("score").textContent = ""; return; }
    const parts = [];
    if (sc.head_all.runs) parts.push(`${sc.head_all.correct} of ${plural(sc.head_all.runs, "head call")}`);
    const id = { scored: sc.same.scored + sc.different.scored, agree: sc.same.agree + sc.different.agree };
    if (id.scored) parts.push(`${id.agree} of ${plural(id.scored, "identity check")}`);
    if (sc.notworm.scored) parts.push(`${sc.notworm.agree} of ${plural(sc.notworm.scored, "non-worm")}`);
    $("score").textContent = parts.length ? `The pipeline agrees with you on ${parts.join(", ")}.` : "";
  }, 400);
}

// ------------------------------------------------------------------ setup
function setupStatus() {
  const i = S.info;
  if (!i.ready) return "Not set up. Choose the assay, prep date and strain, then confirm.";
  if (i.wells_to_check) return "The wells were found or moved after this setup was confirmed. Check the strain in each well, then confirm again.";
  return `Confirmed${i.needs_rerun ? ". Press Run on the Videos page to use the latest setup." : "."}`;
}

function renderSetup() {
  const s = S.setup, i = S.info;
  $("setup-status").textContent = setupStatus();
  $("setup-status").className = `status-line ${i.setup_confirmed && !i.wells_to_check ? "ok" : "todo"}`;
  for (const b of $("assay").querySelectorAll("button")) b.classList.toggle("on", b.dataset.v === s.assay);
  $("assay-hint").hidden = !(i.roi_assay && s.assay && s.assay !== i.roi_assay);
  $("prep").value = s.prep_date || "";
  const name = (r) => (i.roi_assay === "CRAWL" ? "Plate" : `Well ${r}`);
  $("wells").innerHTML = i.regions.length
    ? i.regions.map((r) => {
        const w = s.wells[String(r)] || { strain: s.strain || "", include: true };
        s.wells[String(r)] = w;
        return `<tr data-r="${r}"><td>${name(r)}</td>
          <td><label class="check inline"><input type="checkbox" data-inc="${r}" ${w.include ? "checked" : ""}> use</label></td>
          <td><input type="text" list="strains" data-strain="${r}" value="${esc(w.strain)}" placeholder="Strain" ${w.include ? "" : "disabled"}></td></tr>`;
      }).join("")
    : `<tr><td colspan="3"><input type="text" list="strains" id="strain-all" value="${esc(s.strain || "")}" placeholder="Strain">
         <p class="hint">The wells appear after the pipeline's first step. Come back then to check each one.</p></td></tr>`;
  for (const el of $("wells").querySelectorAll("input[data-inc]")) {
    el.onchange = () => { s.wells[el.dataset.inc].include = el.checked; renderSetup(); draw(); };
  }
  for (const el of $("wells").querySelectorAll("input[data-strain]")) {
    el.oninput = () => { s.wells[el.dataset.strain].strain = el.value; draw(); };
  }
  for (const tr of $("wells").querySelectorAll("tr[data-r]")) {
    tr.onmouseenter = () => { S.hoverWell = Number(tr.dataset.r); draw(); };
    tr.onmouseleave = () => { S.hoverWell = null; draw(); };
  }
  if ($("strain-all")) $("strain-all").oninput = (e) => { s.strain = e.target.value; };
  const est = i.estimated_scale;
  $("scale-hint").textContent = est
    ? `Without a line the pipeline uses ${num(est.mm_per_px, 5)} mm per pixel, estimated from the well spacing.`
    : "Without a line, lengths stay in pixels and body lengths.";
  $("scale-mm").value = s.scale && s.scale.length_mm ? s.scale.length_mm : "";
  scaleText();
  $("use-cmp").checked = s.use_in_comparisons !== false;
  $("note").value = s.note || "";
}

function scaleText() {
  const sc = S.setup.scale;
  let out = "";
  if (S.scaleStep === 1) out = "Click one end of something of known length.";
  else if (S.scaleStep === 2) out = "Now click the other end.";
  else if (sc && sc.p1 && sc.p2) {
    const px = Math.hypot(sc.p2[0] - sc.p1[0], sc.p2[1] - sc.p1[1]);
    out = sc.length_mm > 0 ? `${num(px, 0)} px line = ${num(sc.length_mm / px, 5)} mm per pixel.` : `${num(px, 0)} px line. Enter its length in mm.`;
  }
  $("scale-out").textContent = out;
}

function onSetupClick(ix, iy) {
  if (!S.scaleStep) return;
  const s = S.setup;
  if (S.scaleStep === 1) {
    s.scale = { p1: [ix, iy], p2: null, length_mm: s.scale?.length_mm || null };
    S.scaleStep = 2;
  } else {
    s.scale.p2 = [ix, iy];
    S.scaleStep = 0;
    $("scale-mm").focus();
  }
  renderSetup();
  draw();
}

async function confirmSetup() {
  const s = S.setup;
  $("setup-err").textContent = "";
  $("setup-done").innerHTML = "";
  let scale = null;
  if (s.scale && (s.scale.p1 || s.scale.p2)) {
    if (!s.scale.p2) return ($("setup-err").textContent = "Finish the scale line, or clear it.");
    if (!(s.scale.length_mm > 0)) return ($("setup-err").textContent = "Enter the scale line's length in mm, or clear it.");
    scale = s.scale;
  }
  const wells = Object.fromEntries(S.info.regions.map((r) => [String(r), s.wells[String(r)]]));  // not wells that are gone
  const body = { assay: s.assay, prep_date: $("prep").value, strain: s.strain || "", wells,
    scale, use_in_comparisons: $("use-cmp").checked, note: $("note").value };
  try {
    await api("/setup", { method: "PUT", body: JSON.stringify(body) });
  } catch (e) {
    $("setup-err").textContent = `${e.message[0].toUpperCase()}${e.message.slice(1)}.`;
    return;
  }
  await load(false);
  $("setup-done").innerHTML = `<p class="ok-text">Saved.</p><p class="hint">To use it, press Run on the <a href="/">Videos</a> page.</p>`;
}

// ------------------------------------------------------------------ page
function setTab(tab) {
  S.tab = tab;
  S.mode = null;
  S.scaleStep = 0;
  for (const b of document.querySelectorAll(".tabs button")) b.classList.toggle("on", b.dataset.tab === tab);
  $("review-panel").hidden = tab !== "review";
  $("setup-panel").hidden = tab !== "setup";
  if (tab === "setup") renderSetup();
  else updatePanel();
  draw();
}

function header() {
  const i = S.info;
  document.title = `${i.label} · OpenWormLabs`;
  $("title").textContent = i.label;
  $("sub").textContent = [i.folder, ASSAY[i.assay], i.strain, `${int(i.n_frames)} frames at ${num(i.fps, 1)} fps`]
    .filter(Boolean).join(" · ");
  const q = i.quality?.flags || [];
  $("flags").innerHTML = q.length
    ? q.map((f) => `<span class="chip warn" title="${esc(f.message)}">${esc(f.label)}</span> <span class="flag-text">${esc(f.message)}.</span>`).join("<br>")
    : i.tracked ? `<span class="muted">No quality warnings.</span>` : "";
}

async function load(first = true) {
  S.info = await api("");
  S.setup = JSON.parse(JSON.stringify(S.info.setup || {}));
  S.setup.wells = S.setup.wells || {};
  header();
  if (first) {
    $("slider").max = S.info.n_frames - 1;
    resize();
    fit();
    setFrame(0);
    S.labels = await api("/labels");
    renderLabels();
    refreshScore();
    const vids = await (await fetch("/api/videos")).json();
    const strains = [...new Set(vids.map((v) => v.strain).filter((x) => x && x !== "mixed"))].sort();
    $("strains").innerHTML = strains.map((x) => `<option value="${esc(x)}">`).join("");
  }
  if (S.tab === "setup") renderSetup();
  document.body.classList.add("ready");
}

function wire() {
  let drag = null;
  canvas.addEventListener("pointerdown", (e) => {
    drag = { x: e.offsetX, y: e.offsetY, vx: S.vx, vy: S.vy, moved: false };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const dx = e.offsetX - drag.x, dy = e.offsetY - drag.y;
    if (Math.hypot(dx, dy) > 4) drag.moved = true;
    if (!drag.moved) return;
    S.vx = drag.vx - dx / S.s;
    S.vy = drag.vy - dy / S.s;
    clampView();
    draw();
  });
  canvas.addEventListener("pointerup", (e) => {
    if (!drag) return;
    const wasDrag = drag.moved;
    drag = null;
    if (wasDrag) return requestImage();
    const [ix, iy] = toI(e.offsetX, e.offsetY);
    if (S.tab === "review") onReviewClick(ix, iy);
    else onSetupClick(ix, iy);
  });
  canvas.addEventListener("wheel", (e) => { e.preventDefault(); zoomAt(e.offsetX, e.offsetY, Math.exp(-e.deltaY * 0.0015)); }, { passive: false });
  canvas.addEventListener("dblclick", (e) => zoomAt(e.offsetX, e.offsetY, 2));
  $("play").onclick = () => play();
  $("prev").onclick = () => { play(false); setFrame(S.frame - 1); };
  $("next").onclick = () => { play(false); setFrame(S.frame + 1); };
  $("slider").oninput = (e) => { play(false); setFrame(Number(e.target.value)); };
  $("speed").onchange = () => { S.playT0 = performance.now(); S.playF0 = S.frame; };
  $("fit").onclick = fit;
  $("blind").onchange = (e) => { S.blind = e.target.checked; draw(); updatePanel(); };
  for (const b of document.querySelectorAll(".tabs button")) b.onclick = () => setTab(b.dataset.tab);
  for (const b of $("assay").querySelectorAll("button")) b.onclick = () => { S.setup.assay = b.dataset.v; renderSetup(); };
  $("prep").onchange = (e) => { S.setup.prep_date = e.target.value; };
  $("note").oninput = (e) => { S.setup.note = e.target.value; };
  $("use-cmp").onchange = (e) => { S.setup.use_in_comparisons = e.target.checked; };
  $("draw-scale").onclick = () => { S.scaleStep = 1; renderSetup(); };
  $("clear-scale").onclick = () => { S.setup.scale = null; S.scaleStep = 0; renderSetup(); draw(); };
  $("scale-mm").oninput = (e) => {
    const v = parseFloat(e.target.value);
    if (!S.setup.scale) S.setup.scale = { p1: null, p2: null, length_mm: null };
    S.setup.scale.length_mm = Number.isFinite(v) && v > 0 ? v : null;
    scaleText();
    draw();
  };
  $("confirm").onclick = confirmSetup;
  window.addEventListener("resize", () => { resize(); clampView(); draw(); requestImageSoon(); });
  document.addEventListener("keydown", (e) => {
    if (e.target.closest("input, textarea, select")) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === " ") { e.preventDefault(); play(); return; }
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      play(false);
      const step = e.shiftKey ? Math.round(S.info.fps) : 1;
      setFrame(S.frame + (e.key === "ArrowRight" ? step : -step));
      return;
    }
    if (e.key === "Escape") {
      if (S.mode || S.scaleStep) { S.mode = null; S.scaleStep = 0; } else S.sel = null;
      if (S.tab === "setup") renderSetup();
      updatePanel();
      draw();
      return;
    }
    if (S.tab !== "review") return;
    const a = ACTIONS.find((x) => x.key === e.key.toLowerCase());
    if (a) { e.preventDefault(); runAction(a.id); }
  });
}

wire();
load().catch((e) => { $("title").textContent = "Could not load this video"; $("sub").textContent = e.message; });
