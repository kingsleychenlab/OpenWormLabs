// Shared helpers. The page only DISPLAYS values returned by /api/page (pipeline outputs); the formatting below
// changes how a number is written (decimals, percent), never what it is.

export const ACCENT = "#2a78d6";
export const INK = "#1d1d1f";
export const INK2 = "#5f5f66";
export const INK3 = "#8e8e93";
export const LINE = "#e8e8ec";
export const MUTED_BAR = "#c9c9ce";

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

const missing = (x) => x === null || x === undefined || Number.isNaN(x);
export const num = (x, d = 2) => (missing(x) ? "–" : Number(x).toFixed(d));
export const pct = (x, d = 0) => (missing(x) ? "–" : `${(100 * x).toFixed(d)}%`);
export const int = (x) => (missing(x) ? "–" : Math.round(x).toLocaleString("en-US"));

// p-values in prose: three decimals below 0.01, two above
export const pval = (p) => (missing(p) ? "–" : p < 0.001 ? "below 0.001" : p < 0.01 ? p.toFixed(3) : p.toFixed(2));

export function list(items) {
  if (items.length <= 1) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}
export const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export function groupDate(group) {
  // groups are '<strain>_<YYYY-MM-DD>' (prep date)
  const m = /_(?:\d{4}-)?(\d\d)-(\d\d)$/.exec(group || "");
  return m ? `${+m[2]} ${MONTHS[+m[1] - 1]}` : group;
}

export function jitter(i, width) {
  // deterministic spread for strip plots (golden-ratio sequence): same data, same picture
  return (((i * 0.6180339887) % 1) - 0.5) * width;
}

export const CONFIG = { displayModeBar: false, responsive: true };
export function layout(extra = {}) {
  const base = {
    font: { family: getComputedStyle(document.body).fontFamily, size: 13, color: INK2 },
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    margin: { l: 56, r: 12, t: 8, b: 48 },
    hoverlabel: { bgcolor: "#fff", bordercolor: LINE, font: { color: INK, size: 13 } },
    xaxis: { showgrid: false, zeroline: false, linecolor: LINE, ticks: "", automargin: true, fixedrange: true },
    yaxis: { gridcolor: "#f1f1f4", zeroline: false, linecolor: LINE, automargin: true, fixedrange: true },
    showlegend: false,
  };
  return merge(base, extra);
}
function merge(a, b) {
  const o = { ...a };
  for (const [k, v] of Object.entries(b)) o[k] = v && typeof v === "object" && !Array.isArray(v) && a[k] ? merge(a[k], v) : v;
  return o;
}
