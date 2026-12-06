// Videos page: the video folder, the Run button, and one row per video with its setup status, quality warnings and
// number of hand labels. Videos can be selected (shift-click for a range) and set up together.
import { esc, int, plural } from "./util.js";

const ASSAY = { CRAWL: "Crawling", SWIM: "Swimming" };
const $ = (id) => document.getElementById(id);
const S = { vids: [], wasRunning: false, timer: null, picked: new Set(), filter: "", lastPick: null };

async function getJSON(url, opts) {
  const r = await fetch(url, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail || `${r.status}`);
  return body;
}

// ------------------------------------------------------------------ folder
function showFolder(f, canCancel) {
  $("folder").hidden = false;
  $("list").hidden = true;
  $("folder-cancel").hidden = !canCancel;
  $("folder-pick-row").hidden = !f.can_pick;
  $("folder-path").value = f.video_root || "";
  $("folder-err").textContent = f.video_root && !f.exists ? `${f.video_root} is not there any more. Choose the folder again.` : "";
  $("folder-path").focus();
}

$("folder-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await getJSON("/api/folder", { method: "PUT", body: JSON.stringify({ path: $("folder-path").value }) });
    location.reload();
  } catch (err) {
    $("folder-err").textContent = err.message;
  }
});
$("folder-cancel").addEventListener("click", () => { $("folder").hidden = true; $("list").hidden = false; });
$("folder-pick").addEventListener("click", async () => {
  $("folder-err").textContent = "";
  try {
    const r = await getJSON("/api/folder/pick", { method: "POST" });  // returns when the dialog is closed
    if (r.picked) location.reload();
  } catch (err) {
    $("folder-err").textContent = err.message;
  }
});

// ------------------------------------------------------------------ run
function renderRun(st) {
  const ready = S.vids.filter((v) => v.ready).length;
  const last = st.last_run;
  $("run-btn").hidden = st.running;
  $("stop-btn").hidden = !st.running;
  $("run-meter").hidden = !st.running;
  $("run-log").hidden = !last || (st.running ? false : last.finished && !last.failed.length);
  if (last) $("run-log-text").textContent = last.log_tail;
  if (st.running) {
    const total = last?.steps_total || 0, done = last?.steps_done || 0;
    $("run-line").textContent = total ? `Running: step ${Math.min(done + 1, total)} of ${total}` : "Running";
    $("run-fill").style.width = total ? `${(100 * done) / total}%` : "0";
    $("run-sub").textContent = done >= total && total ? "Comparing strains" : "You can keep reviewing while it runs.";
    return;
  }
  const parts = [];
  if (st.todo_track) parts.push(`${plural(st.todo_track, "video")} to track`);
  if (st.todo_update) parts.push(`${plural(st.todo_update, "video")} to update`);
  if (!parts.length && st.analysis_needed) parts.push("results to update");
  $("run-line").textContent = !ready ? "Set up a video, then press Run."
    : parts.length ? `${parts.join(", ")}.`.replace(/^./, (c) => c.toUpperCase()) : "Everything is up to date.";
  $("run-btn").disabled = !parts.length;
  $("run-sub").textContent = !last ? "" : !last.finished ? `The last run stopped before it finished (${last.at}).`
    : last.failed.length ? `Last run ${last.at}: ${plural(last.failed.length, "video")} failed (${last.failed.join(", ")}). See the run log.`
    : `Last run finished ${last.at}.`;
}

async function pollRun() {
  clearTimeout(S.timer);
  const st = await getJSON("/api/run");
  if (S.wasRunning && !st.running) await loadVideos();  // a run just ended: show its results
  S.wasRunning = st.running;
  renderRun(st);
  S.timer = setTimeout(pollRun, st.running ? 2000 : 15000);
}

$("run-btn").addEventListener("click", async () => {
  try {
    renderRun(await getJSON("/api/run", { method: "POST" }));
  } catch (err) {
    $("run-sub").textContent = err.message;
  }
  pollRun();
});
$("stop-btn").addEventListener("click", async () => { await getJSON("/api/run/stop", { method: "POST" }); pollRun(); });

// ------------------------------------------------------------------ videos
function setupCell(v) {
  if (!v.ready) return `<span class="status todo">Needs setup</span>`;
  if (v.wells_to_check) return `<span class="status todo">Check wells</span>`;
  return `<span class="status ok">Set up</span>${v.needs_rerun ? `<span class="sub">press Run to use it</span>` : ""}`;
}

function qualityCell(v) {
  if (!v.tracked) return `<span class="muted">Not tracked yet</span>`;
  if (!v.flags.length) return `<span class="muted">No warnings</span>`;
  return v.flags.map((f) => `<span class="chip warn" title="${esc(f.message)}">${esc(f.label)}</span>`).join(" ");
}

function shown() {
  const q = S.filter.trim().toLowerCase();
  if (!q) return S.vids;
  return S.vids.filter((v) => [v.label, v.folder, v.strain, ASSAY[v.assay]].some((x) => (x || "").toLowerCase().includes(q)));
}

function syncPicks() {
  const vis = shown();
  for (const tr of document.querySelectorAll("#videos tbody tr")) {
    const on = S.picked.has(tr.dataset.id);
    tr.classList.toggle("picked", on);
    tr.querySelector("input[data-pick]").checked = on;
  }
  const n = vis.filter((v) => S.picked.has(v.video_id)).length;
  const all = $("pick-all");
  if (all) { all.checked = n > 0 && n === vis.length; all.indeterminate = n > 0 && n < vis.length; }
  $("picked-count").textContent = n ? `${n} selected` : "";
  $("bulk-open").disabled = !n;
  if (!$("bulk").hidden) {
    if (!n) $("bulk").hidden = true;
    $("bulk-title").textContent = `Set up ${plural(n, "video")}`;
  }
}

function renderTable() {
  const vis = shown();
  for (const id of [...S.picked]) if (!vis.some((v) => v.video_id === id)) S.picked.delete(id);  // only what is shown
  $("videos").innerHTML = `
    <thead><tr><th class="pick"><input type="checkbox" id="pick-all" aria-label="Select all shown"></th>
      <th class="text">Video</th><th class="text">Assay</th><th class="text">Strain</th><th>Worms</th>
      <th class="text">Setup</th><th class="text">Quality</th><th>Labels</th></tr></thead>
    <tbody>${vis.map((v) => `
      <tr data-id="${esc(v.video_id)}" tabindex="0">
        <td class="pick"><input type="checkbox" data-pick aria-label="Select ${esc(v.label)}"></td>
        <td class="text name"><a href="/video/${encodeURIComponent(v.video_id)}">${esc(v.label)}</a><span class="sub">${esc(v.folder)}</span></td>
        <td class="text">${esc(ASSAY[v.assay] || "–")}</td>
        <td class="text">${esc(v.strain || "–")}</td>
        <td>${v.n_worms === null ? "–" : int(v.n_worms)}</td>
        <td class="text">${setupCell(v)}</td>
        <td class="text">${qualityCell(v)}</td>
        <td>${v.n_labels ? int(v.n_labels) : "–"}</td>
      </tr>`).join("")}
    </tbody>`;
  $("empty").hidden = vis.length > 0;
  $("empty").textContent = S.vids.length ? "No videos match the filter." : "No videos found in this folder.";
  syncPicks();
}

function pick(tr, shift) {
  const ids = shown().map((v) => v.video_id);
  const i = ids.indexOf(tr.dataset.id);
  const on = !S.picked.has(tr.dataset.id);
  const from = shift && S.lastPick !== null && ids.includes(S.lastPick) ? ids.indexOf(S.lastPick) : i;
  for (const id of ids.slice(Math.min(from, i), Math.max(from, i) + 1)) on ? S.picked.add(id) : S.picked.delete(id);
  S.lastPick = tr.dataset.id;
  syncPicks();
}

$("videos").addEventListener("click", (e) => {
  if (e.target.id === "pick-all") {
    const vis = shown(), all = vis.every((v) => S.picked.has(v.video_id));
    for (const v of vis) all ? S.picked.delete(v.video_id) : S.picked.add(v.video_id);
    return syncPicks();
  }
  const tr = e.target.closest("tbody tr");
  if (!tr) return;
  if (e.target.closest("td.pick")) return pick(tr, e.shiftKey);  // the whole cell is the hit target
  if (!e.target.closest("a")) location.href = `/video/${encodeURIComponent(tr.dataset.id)}`;
});
$("videos").addEventListener("keydown", (e) => {
  const tr = e.target.closest("tbody tr");
  if (tr && e.key === "Enter" && e.target === tr) location.href = `/video/${encodeURIComponent(tr.dataset.id)}`;
});
$("filter").addEventListener("input", (e) => { S.filter = e.target.value; renderTable(); });

// ------------------------------------------------------------------ set up many videos at once
$("bulk-open").addEventListener("click", () => {
  $("bulk").hidden = false;
  $("bulk-done").hidden = true;
  $("bulk-err").textContent = "";
  syncPicks();
  $("bulk-assay").focus();
});
$("bulk-cancel").addEventListener("click", () => { $("bulk").hidden = true; });
$("bulk").addEventListener("submit", async (e) => {
  e.preventDefault();
  const ids = shown().map((v) => v.video_id).filter((id) => S.picked.has(id));
  const changes = {};
  if ($("bulk-assay").value) changes.assay = $("bulk-assay").value;
  if ($("bulk-prep").value) changes.prep_date = $("bulk-prep").value;
  if ($("bulk-strain").value.trim()) changes.strain = $("bulk-strain").value.trim();
  if ($("bulk-cmp").value) changes.use_in_comparisons = $("bulk-cmp").value === "yes";
  if (!Object.keys(changes).length) return ($("bulk-err").textContent = "Fill in at least one field.");
  try {
    const r = await getJSON("/api/setup", { method: "PUT", body: JSON.stringify({ video_ids: ids, changes }) });
    S.picked.clear();
    $("bulk").reset();
    $("bulk").hidden = true;
    $("bulk-done").textContent = `Saved the setup of ${plural(r.saved, "video")}. Press Run to use it.`;
    $("bulk-done").hidden = false;
    await loadVideos();
    pollRun();
  } catch (err) {
    $("bulk-err").textContent = `${err.message[0].toUpperCase()}${err.message.slice(1)}.`;
  }
});

async function loadVideos() {
  const vids = (S.vids = await getJSON("/api/videos"));
  $("videos").hidden = !vids.length;
  $("runbar").hidden = !vids.length;
  $("list-tools").hidden = !vids.length;
  const ready = vids.filter((v) => v.ready).length;
  const warned = vids.filter((v) => v.flags.length).length;
  $("count").textContent = `${plural(vids.length, "video")} · ${ready} set up · ${warned} with warnings`;
  const strains = [...new Set(vids.map((v) => v.strain).filter((x) => x && x !== "mixed"))].sort();
  $("strains").innerHTML = strains.map((x) => `<option value="${esc(x)}">`).join("");
  renderTable();
}

async function main() {
  const f = await getJSON("/api/folder");
  if (!f.exists) {
    showFolder(f, false);
  } else {
    $("list").hidden = false;
    $("folder-now").textContent = f.video_root;
    $("folder-change").addEventListener("click", () => showFolder(f, true));
    await loadVideos();
    await pollRun();
  }
  document.body.classList.add("ready");
}

main();
