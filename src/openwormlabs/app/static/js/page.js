// The results page. Every number comes from /api/page (pipeline outputs, passed through unchanged). The takeaway
// headline and the short notes under each chart are written from those numbers: wording that states a result
// ("thrash less often", "too few groups", "meets its targets") is chosen by the stored adjusted p-values, group
// counts and gates, never typed in by hand.
import { ACCENT, INK, INK2, INK3, LINE, MUTED_BAR, CONFIG, esc, num, pct, int, pval, list, plural, groupDate, jitter, layout } from "./util.js";

const FEATURES = {
  thrash_rate_per_min: { title: "Thrash rate", unit: "thrashes per minute", fmt: (v) => num(v, 0) },
  frac_active: { title: "Time active", unit: "share of time", fmt: (v) => pct(v), share: true },
  speed_abs_median_bl_s: { title: "Speed", unit: "body lengths per second", fmt: (v) => num(v, 2) },
  reversal_rate_per_min: { title: "Reversals", unit: "per minute", fmt: (v) => num(v, 1) },
};
const STRIPS = { swim: ["thrash_rate_per_min", "frac_active"], crawl: ["speed_abs_median_bl_s", "reversal_rate_per_min"] };
// time budget: one accent hue in three steps plus gray, each segment labelled with its value
const STATE_BARS = [
  { k: "frac_forward", name: "forward", color: ACCENT, text: "#fff" },
  { k: "frac_backward", name: "reversing", color: "#174a8b", text: "#fff" },
  { k: "frac_turn", name: "turning", color: "#9cc2ee", text: INK },
  { k: "frac_paused", name: "paused", color: "#d6d6db", text: INK },
];
const STATE_WORD = { forward: "forward", backward: "reverse", turn: "turn", paused: "pause" };
const ASSAY_WORD = { SWIM: "Swimming", CRAWL: "Crawling" };
const WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
const $ = (id) => document.getElementById(id);
const clear = (q) => q !== null && q !== undefined && q < 0.05;  // adjusted p; null = not testable
const chance = (q) => (clear(q) ? "is unlikely to be chance" : "could be chance");
const say = (id, s) => { $(id).textContent = s; };
const show = (id, yes) => { $(id).hidden = !yes; return yes; };  // a part with no data is hidden

let P;

async function main() {
  try {
    const r = await fetch("/api/page");
    if (r.status === 404) throw new Error((await r.json()).detail);
    if (!r.ok) throw new Error(`Could not load the results (the server answered ${r.status}).`);
    P = await r.json();
  } catch (e) {
    say("lede", e.message);
    document.querySelectorAll("main.page > section").forEach((s) => { s.hidden = true; });
    return;
  }
  hero();
  dataset();
  swimming();
  crawling();
  transitions();
  posture();
  bench();
  videos();
  table();
  document.querySelectorAll("main.page > section:not([hidden]) .eyebrow").forEach((e, i) => { e.textContent = String(i + 1).padStart(2, "0"); });
  document.body.classList.add("ready");
}

// ------------------------------------------------------------------------------------------------ hero
function hero() {
  const D = P.dataset;
  const how = ["CRAWL", "SWIM"].filter((a) => D.assays.includes(a)).map((a) => ASSAY_WORD[a].toLowerCase());
  say("lede", `What the tracking pipeline measured in ${D.n_recorded} videos of ${list(D.strains)} worms${how.length ? ` ${list(how)}` : ""}.`);
}

// ------------------------------------------------------------------------------------------------ 1. dataset
function dataset() {
  const D = P.dataset;
  const rows = D.rows.map((r, i) => {
    const first = i === 0 || D.rows[i - 1].assay !== r.assay;
    return `<tr class="${first && i ? "gap" : ""}"><td class="text">${first ? ASSAY_WORD[r.assay] : ""}</td><td class="text strong">${esc(r.strain)}</td>
      <td>${r.n_videos}</td><td class="em">${r.n_groups}</td><td>${r.n_worm_segments}</td><td>${int(r.worm_minutes)}</td></tr>`;
  }).join("");
  $("dataset-table").innerHTML = `<table class="clean"><thead><tr><th class="text">Assay</th><th class="text">Strain</th><th>Videos</th>
    <th class="em">Groups</th><th>Worm tracks</th><th>Worm minutes</th></tr></thead><tbody>${rows}</tbody></table>`;
  say("dataset-takeaway", "A group is a set of worms prepared on the same day, and the statistics compare groups, not single worms.");
  say("dataset-text",
    `Each row counts the videos, groups and adult-sized moving worm tracks used to compare strains, from ${D.n_compared} of the ${D.n_recorded} recorded videos. ` +
    "A worm track is one worm followed without a break, so one animal can give several.");
}

// ------------------------------------------------------------------------------------------------ 2 + 3. strains
function strainMeans(sec, feat) {
  // average of the group means per strain, as stored in the strain-test tables (mean_a / mean_b)
  const out = {};
  for (const c of sec.comparisons) {
    const t = c.tests.find((x) => x.feature === feat);
    if (!t) continue;
    if (!(t.strain_a in out) && t.mean_a !== null) out[t.strain_a] = t.mean_a;
    if (!(t.strain_b in out) && t.mean_b !== null) out[t.strain_b] = t.mean_b;
  }
  return out;
}
const testOf = (c, f) => c.tests.find((t) => t.feature === f);

function stripSection(id, sec) {
  $(`${id}-key`).innerHTML = `<span><i class="k-dot"></i>one worm</span><span><i class="k-dia"></i>one group average</span><span><i class="k-line"></i>average of the groups</span>`;
  $(`${id}-panels`).innerHTML = STRIPS[id].map((f) => `<div class="panel"><h3>${FEATURES[f].title}</h3><p class="unit">${FEATURES[f].unit}</p><div class="chart" id="${id}-${f}"></div></div>`).join("");
  STRIPS[id].forEach((f) => strip($(`${id}-${f}`), sec, f, id === "swim" ? 400 : 340));
}

function strip(div, sec, feat, height) {
  const F = FEATURES[feat];
  const strains = sec.strains;
  const means = strainMeans(sec, feat);
  const wx = [], wy = [], wcd = [], gx = [], gy = [], gcd = [], shapes = [], ann = [];
  strains.forEach((s, i) => {
    sec.worms.filter((w) => w.strain === s.strain && w[feat] !== null).forEach((w, j) => {
      wx.push(i + jitter(j, 0.5)); wy.push(w[feat]);
      wcd.push([s.strain, w.track, P.titles[w.video_id] || w.video_id, F.fmt(w[feat])]);
    });
    sec.groups.filter((g) => g.strain === s.strain && g[feat] !== null).forEach((g) => {
      gx.push(i); gy.push(g[feat]);
      gcd.push([s.strain, groupDate(g.group), F.fmt(g[feat]), plural(g.n_videos, "video"), plural(g.n_worm_segments, "worm track")]);
    });
    if (means[s.strain] !== undefined) {
      shapes.push({ type: "line", x0: i - 0.3, x1: i + 0.3, y0: means[s.strain], y1: means[s.strain], line: { color: INK, width: 2 } });
      ann.push({ x: i + 0.32, y: means[s.strain], text: `<b>${F.fmt(means[s.strain])}</b>`, showarrow: false, xanchor: "left", font: { color: INK, size: 14 },
        bgcolor: "rgba(255,255,255,0.85)", borderpad: 1 });
    }
  });
  const traces = [
    { type: "scatter", mode: "markers", x: wx, y: wy, customdata: wcd, marker: { color: ACCENT, opacity: 0.22, size: 6 },
      hovertemplate: "<b>%{customdata[0]}</b> worm track %{customdata[1]}<br>video %{customdata[2]}<br>%{customdata[3]}<extra></extra>" },
    { type: "scatter", mode: "markers", x: gx, y: gy, customdata: gcd,
      marker: { symbol: "diamond", color: ACCENT, size: 12, line: { color: "#fff", width: 1.5 } },
      hovertemplate: "<b>%{customdata[0]}</b> group prepared %{customdata[1]}<br>average %{customdata[2]}<br>%{customdata[3]}, %{customdata[4]}<extra></extra>" },
  ];
  const small = (t) => `<span style="color:${INK3};font-size:12px">${t}</span>`;
  const ticks = strains.map((s) => `<b>${esc(s.strain)}</b><br>${small(plural(s.n_worm_segments, "worm"))}<br>${small(plural(s.n_groups, "group"))}`);
  Plotly.newPlot(div, traces, layout({
    height, shapes, annotations: ann, margin: { l: 52, r: 40, t: 6, b: 64 },
    xaxis: { tickvals: strains.map((_, i) => i), ticktext: ticks, tickangle: 0, range: [-0.6, strains.length - 0.4], tickfont: { size: 14, color: INK } },
    yaxis: { rangemode: "tozero", tickformat: F.share ? ".0%" : undefined },
  }), CONFIG);
}

function swimming() {
  const sec = P.swim;
  if (!show("swimming", sec.strains.length > 0)) return;
  stripSection("swim", sec);
  const c = sec.comparisons[0];
  const th = c && testOf(c, "thrash_rate_per_min"), ac = c && testOf(c, "frac_active");
  if (sec.comparisons.length !== 1 || !th || !ac) { compareText("swim", sec, "swimming"); return; }
  const thLess = th.mean_b < th.mean_a, acLess = ac.mean_b < ac.mean_a;
  say("swim-takeaway", clear(th.q_bh)
    ? `${c.b} worms thrash ${thLess ? "less" : "more"} often than ${c.a} worms.`
    : `Thrash rate does not differ clearly between ${c.a} and ${c.b} worms.`);
  const sameVerdict = clear(th.q_bh) === clear(ac.q_bh);
  say("swim-text",
    `${c.b} groups averaged ${num(th.mean_b, 0)} thrashes per minute and ${c.a} groups ${num(th.mean_a, 0)}, a gap that ${chance(th.q_bh)} ` +
    `(adjusted p = ${pval(th.q_bh)}, from ${th.n_groups_a} ${c.a} and ${th.n_groups_b} ${c.b} groups). ` +
    `${c.b} groups were ${acLess === thLess ? "also " : ""}active ${acLess ? "less" : "more"} of the time, ${pct(ac.mean_b)} versus ${pct(ac.mean_a)}, ` +
    `${sameVerdict ? "and" : "but"} that gap ${chance(ac.q_bh)} (adjusted p = ${pval(ac.q_bh)}).`);
}

function crawling() {
  const sec = P.crawl;
  if (!show("crawling", sec.strains.length > 0)) return;
  stripSection("crawl", sec);
  stateBudget(sec);
  compareText("crawl", sec, "crawling");
}

function compareText(id, sec, word) {
  // the verdict over every strain pair, from the stored adjusted p-values and group counts
  if (!sec.comparisons.length) {
    say(`${id}-takeaway`, `Only ${sec.strains[0].strain} was recorded ${word}, so there is nothing to compare yet.`);
    say(`${id}-text`, "");
    return;
  }
  const single = sec.strains.filter((s) => s.n_groups < 2).map((s) => s.strain);
  const testable = sec.comparisons.filter((c) => c.min_q !== null);
  const differ = testable.filter((c) => clear(c.min_q));
  const has = sec.strains.map((s, i) => `${s.strain} has ${i === 0 ? plural(s.n_groups, "group") : s.n_groups}`);
  if (!differ.length) {
    say(`${id}-takeaway`, single.length || !testable.length ? `There are too few groups to tell the ${word} strains apart yet.`
      : `No ${word} measure differs clearly between the strains.`);
    say(`${id}-text`, `${list(has)}${single.length ? `, so ${list(single)} cannot be tested` : ""}. ` +
      testable.map((c) => `None of the ${c.n_tests} measures differs clearly between ${c.a} and ${c.b} (smallest adjusted p = ${pval(c.min_q)}).`).join(" "));
  } else {
    say(`${id}-takeaway`, `Some ${word} measures differ between ${list(differ.map((c) => `${c.a} and ${c.b}`))}, but there are few groups.`);
    say(`${id}-text`, `${list(has)}. The smallest adjusted p is ${pval(Math.min(...differ.map((c) => c.min_q)))}, so treat this as a first look.`);
  }
}

function stateBudget(sec) {
  const strains = sec.strains;
  const means = Object.fromEntries(STATE_BARS.map((s) => [s.k, strainMeans(sec, s.k)]));
  $("state-key").innerHTML = STATE_BARS.map((s) => `<span><i class="sw" style="background:${s.color}"></i>${s.name}</span>`).join("");
  const y = strains.map((s) => `<b>${esc(s.strain)}</b>  <span style="color:${INK3};font-size:12px">${plural(s.n_groups, "group")}</span>`);
  const traces = STATE_BARS.map((s) => ({
    type: "bar", orientation: "h", name: s.name, y, x: strains.map((st) => means[s.k][st.strain] ?? null),
    marker: { color: s.color, line: { color: "#fff", width: 2 } },
    text: strains.map((st) => pct(means[s.k][st.strain])), textposition: "inside", insidetextanchor: "middle",
    textfont: { color: s.text, size: 13 }, customdata: strains.map((st) => [st.strain, plural(st.n_groups, "group")]),
    hovertemplate: `<b>%{customdata[0]}</b>, ${s.name} %{x:.0%} of the time<br>average of %{customdata[1]}<extra></extra>`,
  }));
  Plotly.newPlot($("crawl-states"), traces, layout({
    barmode: "stack", bargap: 0.38, height: 70 + 56 * strains.length, margin: { l: 110, r: 28, t: 4, b: 34 },
    uniformtext: { mode: "hide", minsize: 11 },
    xaxis: { range: [0, 1], tickformat: ".0%", dtick: 0.25, showgrid: false },
    yaxis: { autorange: "reversed", showgrid: false, tickfont: { size: 14, color: INK } },
  }), CONFIG);
}

// ------------------------------------------------------------------------------------------------ 4. transitions
function transitions() {
  const T = P.transitions;
  if (!show("transitions", T.n_crawl_worms > 0)) return;
  const rows = T.rows, cols = T.columns;
  show("trans-chart", rows.length > 0);
  const parse = (c) => /^p_(\w+?)_to_(\w+)$/.exec(c).slice(1);
  const blocks = [];
  rows.forEach((r, i) => {
    const b = blocks[blocks.length - 1];
    if (b && b.strain === r.strain) b.i1 = i; else blocks.push({ strain: r.strain, i0: i, i1: i });
  });
  const z = rows.map((r) => cols.map((c) => r[c]));
  const cd = rows.map((r) => cols.map((c) => {
    const [a, b] = parse(c);
    return [r.strain, r.track, P.titles[r.video_id] || r.video_id, `${STATE_WORD[a]} to ${STATE_WORD[b]}`];
  }));
  const from = [...new Set(cols.map((c) => parse(c)[0]))];
  const per = cols.length / from.length;
  const shapes = [];
  for (let k = 1; k < from.length; k++) shapes.push({ type: "line", x0: k * per - 0.5, x1: k * per - 0.5, y0: -0.5, y1: rows.length - 0.5, line: { color: "#fff", width: 8 } });
  blocks.slice(1).forEach((b) => shapes.push({ type: "line", x0: -0.5, x1: cols.length - 0.5, y0: b.i0 - 0.5, y1: b.i0 - 0.5, line: { color: "#fff", width: 8 } }));
  const ann = from.map((s, k) => ({ x: k * per + (per - 1) / 2, y: 1, xref: "x", yref: "paper", yanchor: "bottom", showarrow: false,
    text: `<b>from ${STATE_WORD[s]}</b>`, font: { size: 14, color: INK } }));
  if (rows.length) Plotly.newPlot($("trans-chart"), [{
    type: "heatmap", z, customdata: cd, x: cols.map((_, i) => i), y: rows.map((_, i) => i), zmin: 0, zmax: 1, hoverongaps: false,
    colorscale: [[0, "#e8f0fa"], [1, ACCENT]],
    colorbar: { title: { text: "how often", side: "top", font: { size: 12 } }, tickformat: ".0%", thickness: 12, len: 0.5, outlinewidth: 0, y: 0.5 },
    hovertemplate: "<b>%{customdata[0]}</b> worm track %{customdata[1]}<br>video %{customdata[2]}<br>%{customdata[3]}, %{z:.0%}<extra></extra>",
  }], layout({
    height: 600, shapes, annotations: ann, plot_bgcolor: "#ffffff", margin: { l: 96, r: 20, t: 34, b: 44 },
    xaxis: { tickvals: cols.map((_, i) => i), ticktext: cols.map((c) => `to ${STATE_WORD[parse(c)[1]]}`), tickfont: { size: 13, color: INK2 } },
    yaxis: { tickvals: blocks.map((b) => (b.i0 + b.i1) / 2), ticktext: blocks.map((b) => `<b>${esc(b.strain)}</b><br><span style="color:${INK3};font-size:12px">${plural(b.i1 - b.i0 + 1, "worm")}</span>`),
      autorange: "reversed", showgrid: false, tickfont: { size: 14, color: INK } },
  }), CONFIG);
  const left = T.n_crawl_worms - rows.length;
  say("trans-caption", `${rows.length} of ${T.n_crawl_worms} crawling worms` + (left ? `. The other ${left} had no switches to count.` : ".") +
    (T.swim_has_transitions ? "" : " The pipeline measures switches for crawling only."));
  const tested = T.tested_in_strain_tests.length > 0;
  say("trans-takeaway", tested ? "How each crawling worm switches between moving forward, reversing, turning and pausing."
    : "This describes how each crawling worm switches between states, and it was not tested between strains.");
  say("trans-text", "Each row is one worm and each column is one switch. " +
    "A dark cell under from reverse, to forward means that worm usually went forward after reversing, and a blank cell means it never left that state.");
}

// ------------------------------------------------------------------------------------------------ 5. posture
function posture() {
  const E = P.posture;
  const assays = ["CRAWL", "SWIM"].filter((a) => E[a]);
  if (!show("posture", assays.length > 0)) return;
  const nShow = 4;
  const lim = Math.max(...assays.flatMap((a) => E[a].modes.slice(0, nShow).flat().map(Math.abs))) * 1.15;
  $("modes").innerHTML = assays.map((a) => `<div class="mode-label"><b>${ASSAY_WORD[a]}</b><span>${int(E[a].n_frames)} frames</span></div>` +
    E[a].modes.slice(0, nShow).map((_, k) => `<div class="mode"><div class="mode-head"><b>Shape ${k + 1}</b><span>${pct(E[a].var_explained[k])}</span></div><div class="chart" id="mode-${a}-${k}"></div></div>`).join("")).join("");
  assays.forEach((a) => E[a].modes.slice(0, nShow).forEach((m, k) => {
    const end = (x, text, anchor) => ({ x, y: 0, xref: "x", yref: "paper", yanchor: "top", xanchor: anchor, showarrow: false, text, font: { size: 12, color: INK3 } });
    Plotly.newPlot($(`mode-${a}-${k}`), [{ type: "scatter", mode: "lines", x: m.map((_, i) => i + 1), y: m, line: { color: ACCENT, width: 2.5, shape: "spline" },
      hovertemplate: `point %{x} of ${m.length}, head to tail<extra></extra>` }], layout({
      height: 140, margin: { l: 6, r: 6, t: 6, b: 24 }, annotations: [end(1, "head", "left"), end(m.length, "tail", "right")],
      xaxis: { range: [0.5, m.length + 0.5], showticklabels: false, showline: false },
      yaxis: { range: [-lim, lim], showticklabels: false, showgrid: false, showline: false, zeroline: true, zerolinecolor: "#dcdce2", zerolinewidth: 1 },
    }), CONFIG);
  }));
  const cum = (a) => E[a].var_explained.slice(0, nShow).reduce((s, v) => s + v, 0);
  const n = WORDS[nShow] || String(nShow);
  const words = list(assays.map((a) => ASSAY_WORD[a].toLowerCase()));
  const parts = list(assays.map((a) => `${pct(cum(a))} of ${ASSAY_WORD[a].toLowerCase()}`));
  say("posture-takeaway", assays.every((a) => cum(a) >= 0.9)
    ? `${n[0].toUpperCase()}${n.slice(1)} basic body shapes describe almost every ${words} pose.`
    : `The first ${n} body shapes explain ${parts} posture.`);
  const top = [...assays].sort((x, y) => E[y].var_explained[0] - E[x].var_explained[0])[0];
  const v0 = E[top].var_explained[0];
  say("posture-text", "Each panel shows how one shape bends the body from head to tail, and the percentage is how much of all posture change it explains. " +
    `Together the ${n} shapes explain ${parts} posture` +
    (v0 >= 0.5 ? `, and ${ASSAY_WORD[top].toLowerCase()} is mostly the first shape alone at ${pct(v0)}.` : "."));
}

// ------------------------------------------------------------------------------------------------ 6. accuracy
function bench() {
  const A = P.accuracy;
  if (!A) {
    say("bench-takeaway", "The synthetic benchmark has not been run on this computer yet.");
    say("bench-text", "It measures the pipeline on computer-made videos where the true answer is known. Run python -m openwormlabs.bench tracking-eval, " +
      "python -m openwormlabs.bench headtail-eval and python -m openwormlabs.bench_reversal TEST, then reopen this page.");
    return;
  }
  const G = A.gates, C = A.assays.CRAWL, S = A.assays.SWIM;
  const rows = [
    { label: "Isolated worms found", k: "recall_isolated_mean", fmt: (v) => pct(v, 1), gate: G.detection_recall_isolated_min, op: ">=", target: `${pct(G.detection_recall_isolated_min)} or more`, plain: "finding every isolated worm" },
    { label: "Detections that are real worms", k: "precision_mean", fmt: (v) => pct(v, 1), gate: G.detection_precision_min, op: ">=", target: `${pct(G.detection_precision_min)} or more`, plain: "avoiding false detections" },
    { label: "Identity swaps per 30 worm minutes", k: "identity_swaps_per_30_worm_min", fmt: (v) => num(v, v % 1 ? 1 : 0), gate: G.id_switches_per_30_worm_minutes_max, op: "<=", target: `${G.id_switches_per_30_worm_minutes_max} or fewer`, plain: "keeping identities" },
    { label: "Body outline error, share of body length", k: "skeleton_err_median_bl", fmt: (v) => pct(v, 1), gate: G.skeleton_median_error_bl_max, op: "<=", target: `${pct(G.skeleton_median_error_bl_max)} or less`, plain: "drawing the body outline" },
    { section: A.breaks === "real" ? "Head and tail, with tracking gaps like those in your videos" : "Head and tail" },
    { label: "Correct head end, when a call is made", k: "headtail_acc_called", fmt: (v) => pct(v) },
    { label: "Time with a head call", k: "headtail_coverage", fmt: (v) => pct(v) },
    { label: "Correct head end in long reversals, when a call is made", k: "reversal_acc_rev", fmt: (v) => pct(v) },
  ];
  const pass = (r, v) => (r.op === ">=" ? v >= r.gate : v <= r.gate);
  const cell = (r, X) => {
    const v = X[r.k];
    const gated = r.gate !== undefined;
    const miss = gated && !pass(r, v);
    const mark = !gated ? "" : miss ? `<span class="flag">✗ below target</span>` : `<span class="met" title="meets target">✓</span>`;
    return `<td class="${miss ? "miss" : ""}">${r.fmt(v)}${mark}</td>`;
  };
  const body = rows.map((r) => r.section ? `<tr class="section-row"><td class="text" colspan="4">${r.section}</td></tr>`
    : `<tr><td class="text">${r.label}</td>${cell(r, C)}${cell(r, S)}<td class="target">${r.target || "no target set"}</td></tr>`).join("");
  const nw = (X) => X.n_worms.reduce((s, v) => s + v, 0);
  $("bench-table").innerHTML = `<table class="clean bench"><thead><tr><th class="text"></th><th>Crawling</th><th>Swimming</th><th class="target">Target</th></tr></thead>
    <tbody><tr class="section-row"><td class="text" colspan="4">Detection and tracking</td></tr>${body}</tbody>
    <tfoot><tr><td class="text">Test videos</td><td>${C.n_scenes} videos, ${nw(C)} worms</td><td>${S.n_scenes} videos, ${nw(S)} worms</td><td></td></tr></tfoot></table>`;
  const misses = rows.filter((r) => r.gate !== undefined && (!pass(r, C[r.k]) || !pass(r, S[r.k])));
  say("bench-takeaway", misses.length ? `On simulated videos the pipeline meets its targets except ${list(misses.map((r) => r.plain))}.`
    : "On simulated videos the pipeline meets every target.");
  const sameN = [C, S].every((X) => X.n_worms.every((n) => n === X.n_worms[0])) && C.n_worms[0] === S.n_worms[0];
  say("bench-text", `These are computer-made videos where the true answer is known, ${C.n_scenes} per assay with ` +
    `${sameN ? `${C.n_worms[0]} worms each` : `${nw(C)} and ${nw(S)} worms`}${A.partition === "TEST" ? ", never used for tuning" : ""}. ` +
    "How well this holds on real videos is unknown until hand labels exist.");
}

function videos() {
  const V = P.videos;
  const assays = ["CRAWL", "SWIM"].filter((a) => V.some((v) => v.assay === a));
  $("video-panels").innerHTML = assays.map((a) => `<div class="panel"><h3>${ASSAY_WORD[a]}</h3><p class="unit">${plural(new Set(V.filter((v) => v.assay === a).map((v) => v.video_id)).size, "video")}</p><div class="chart" id="vq-${a}"></div></div>`).join("");
  const ranges = {};
  assays.forEach((a) => {
    const vs = V.filter((v) => v.assay === a).sort((x, y) => x.video_id.localeCompare(y.video_id));
    const vals = vs.map((v) => v.frac_frames_skeleton);
    ranges[a] = [Math.min(...vals), Math.max(...vals)];
    const labels = vs.map((v) => `${v.title} · ${esc(v.strain)} · ${plural(v.n_worm_segments, "track")}`);
    Plotly.newPlot($(`vq-${a}`), [{
      type: "bar", orientation: "h", y: labels, x: vals, marker: { color: vs.map((v) => (v.strain_stats ? ACCENT : MUTED_BAR)) },
      text: vals.map((x) => pct(x)), textposition: "outside", cliponaxis: false, textfont: { color: INK, size: 12 },
      customdata: vs.map((v) => [v.strain_stats ? "used to compare strains" : "not used to compare strains"]),
      hovertemplate: "%{y}<br>%{x:.0%} of worm time with a clean outline<br>%{customdata[0]}<extra></extra>",
    }], layout({
      height: 40 + 26 * vs.length, bargap: 0.35, margin: { l: 8, r: 36, t: 4, b: 30 },
      xaxis: { range: [0, 1], tickformat: ".0%", showgrid: true, gridcolor: "#f1f1f4", dtick: 0.25 },
      yaxis: { autorange: "reversed", showgrid: false, tickfont: { size: 12, color: INK } },
    }), CONFIG);
  });
  if (!assays.length) return;
  const lo = Math.min(...assays.map((a) => ranges[a][0])), hi = Math.max(...assays.map((a) => ranges[a][1]));
  say("video-takeaway", `In the real videos, ${pct(lo)} to ${pct(hi)} of worm time has a clean body outline, and only that time is measured.`);
  say("video-text", assays.map((a, i) => `${i ? ASSAY_WORD[a].toLowerCase() : ASSAY_WORD[a]} videos ${i ? "" : "range "}from ${pct(ranges[a][0])} to ${pct(ranges[a][1])}`).join(" and ") + "." +
    (V.some((v) => !v.strain_stats) ? " Gray bars are videos left out of the strain comparisons." : ""));
}

// ------------------------------------------------------------------------------------------------ 7. all data
const COMMON = [
  { k: "video_id", label: "Video", text: true, show: (r) => esc(P.titles[r.video_id] || r.video_id) },
  { k: "track", label: "Track" },
  { k: "strain", label: "Strain", text: true },
  { k: "group", label: "Group", text: true, show: (r) => esc(groupDate(r.group)) },
  { k: "class", label: "Type", text: true, show: (r) => (r.class === "worm" ? "moving" : r.class === "immobile" ? "still" : esc(r.class)) },
  { k: "size_class", label: "Size", text: true },
  { k: "duration_s", label: "Tracked", unit: "s", f: (v) => num(v, 0) },
];
const TABLE = {
  SWIM: [...COMMON, { k: "length_mm", label: "Length", unit: "mm", f: (v) => num(v, 2) }, { k: "frac_frames_skeleton", label: "Clean outline", unit: "of time", f: pct },
    { k: "thrash_rate_per_min", label: "Thrash rate", unit: "per min", f: (v) => num(v, 0) }, { k: "frac_active", label: "Active", unit: "of time", f: pct },
    { k: "bend_freq_fft_hz", label: "Bend frequency", unit: "Hz", f: (v) => num(v, 2) }],
  CRAWL: [...COMMON, { k: "length_px", label: "Length", unit: "px", f: (v) => num(v, 0) }, { k: "frac_frames_skeleton", label: "Clean outline", unit: "of time", f: pct },
    { k: "speed_abs_median_bl_s", label: "Speed", unit: "BL per s", f: (v) => num(v, 3) }, { k: "reversal_rate_per_min", label: "Reversals", unit: "per min", f: (v) => num(v, 1) },
    { k: "frac_forward", label: "Forward", unit: "of time", f: pct }, { k: "frac_backward", label: "Reverse", unit: "of time", f: pct },
    { k: "frac_turn", label: "Turn", unit: "of time", f: pct }, { k: "frac_paused", label: "Pause", unit: "of time", f: pct }],
};

function table() {
  const T = P.table;
  const assays = ["SWIM", "CRAWL"].filter((a) => T.rows.some((r) => r.assay === a));
  const st = { assay: assays[0], sort: null, dir: 1 };
  const tools = $("table-tools");
  tools.innerHTML = `<div class="seg" role="tablist">${assays.map((a) => `<button role="tab" data-a="${a}" class="${a === st.assay ? "on" : ""}">${ASSAY_WORD[a]}</button>`).join("")}</div>
    <span class="count" id="table-count"></span><span class="spacer"></span><a class="btn" id="csv" href="/download/worm_features.csv" download>Download CSV</a>`;
  tools.querySelector(".seg").onclick = (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    st.assay = b.dataset.a; st.sort = null; st.dir = 1;
    tools.querySelectorAll(".seg button").forEach((x) => x.classList.toggle("on", x === b));
    draw();
  };
  const tbl = $("worm-table");
  tbl.onclick = (e) => {
    const th = e.target.closest("th");
    if (!th) return;
    st.dir = st.sort === th.dataset.k ? -st.dir : 1;
    st.sort = th.dataset.k;
    draw();
  };
  function draw() {
    const cols = TABLE[st.assay];
    let rows = T.rows.filter((r) => r.assay === st.assay);
    if (st.sort) {
      const k = st.sort, d = st.dir;
      rows = [...rows].sort((a, b) => {
        const x = a[k], y = b[k];
        if (x === null || x === undefined) return 1;
        if (y === null || y === undefined) return -1;
        return (typeof x === "number" ? x - y : String(x).localeCompare(String(y))) * d || (a.video_id.localeCompare(b.video_id) || a.track - b.track);
      });
    }
    say("table-count", `${int(rows.length)} worm tracks`);
    const arrow = (k) => (st.sort === k ? (st.dir > 0 ? " ↑" : " ↓") : "");
    tbl.innerHTML = `<thead><tr>${cols.map((c) => `<th data-k="${c.k}" class="${c.text ? "text" : ""} ${st.sort === c.k ? "sorted" : ""}">${c.label}${arrow(c.k)}${c.unit ? `<span>${c.unit}</span>` : "<span>&nbsp;</span>"}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((r) => `<tr>${cols.map((c) => `<td class="${c.text ? "text" : ""}">${c.show ? c.show(r) : c.f ? c.f(r[c.k]) : esc(r[c.k] ?? "–")}</td>`).join("")}</tr>`).join("")}</tbody>`;
  }
  draw();
  say("table-takeaway", "Every tracked worm in every video is listed here with its measurements.");
  say("table-text", "This includes the small and still worms that the comparisons above leave out. " +
    `Click a column name to sort, and download the CSV for all ${T.n_columns} measures of all ${int(T.n_rows)} worm tracks.`);
}

main();
