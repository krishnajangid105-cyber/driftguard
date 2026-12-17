PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>DriftGuard</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { color-scheme: light dark; --fg:#1b1f24; --bg:#fff; --mut:#6b7280; --line:#d0d7de; --bad:#cf222e; }
@media (prefers-color-scheme: dark) { :root { --fg:#e6edf3; --bg:#0d1117; --mut:#8b949e; --line:#30363d; --bad:#ff7b72; } }
body { font:14px/1.45 system-ui,sans-serif; margin:0 auto; max-width:1100px; padding:16px; color:var(--fg); background:var(--bg); }
h1 { font-size:18px; margin:0 0 12px; } h2 { font-size:14px; margin:20px 0 6px; }
select { font:inherit; } table { border-collapse:collapse; width:100%; }
td,th { border-bottom:1px solid var(--line); padding:4px 8px; text-align:left; vertical-align:top; }
.mut { color:var(--mut); } .bad { color:var(--bad); font-weight:600; }
canvas { width:100%; height:220px; border:1px solid var(--line); }
.legend span { margin-right:12px; white-space:nowrap; } .legend i { display:inline-block; width:10px; height:10px; margin-right:4px; }
</style></head><body>
<h1>DriftGuard <span class="mut" id="status"></span></h1>
<label>Model <select id="model"></select></label>
<h2>PSI per column (dashed line: 0.2)</h2><canvas id="chart"></canvas><div class="legend" id="legend"></div>
<h2>Recent alerts</h2><table id="alerts"></table>
<h2>Root-cause slices</h2><div id="slices"></div>
<script>
const COLORS = ["#2f81f7","#3fb950","#d29922","#f85149","#a371f7","#db61a2","#39c5cf","#8b949e","#e3b341"];
const $ = (id) => document.getElementById(id);
const get = (u) => fetch(u).then((r) => r.json());
function cell(tr, text, cls) { const td = tr.insertCell(); td.textContent = text; if (cls) td.className = cls; }
function draw(points) {
  const cv = $("chart"), dpr = devicePixelRatio || 1;
  cv.width = cv.clientWidth * dpr; cv.height = cv.clientHeight * dpr;
  const g = cv.getContext("2d"); g.scale(dpr, dpr);
  const w = cv.clientWidth, h = cv.clientHeight, by = {};
  points.forEach((p) => (by[p.feature] = by[p.feature] || []).push(p));
  const seqs = points.map((p) => p.seq), lo = Math.min(...seqs), hi = Math.max(...seqs, lo + 1);
  const top = Math.max(0.3, ...points.map((p) => p.statistic)) * 1.1;
  const x = (s) => 30 + ((s - lo) / (hi - lo)) * (w - 40), y = (v) => h - 16 - (v / top) * (h - 26);
  g.strokeStyle = "#888"; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(30, y(0.2)); g.lineTo(w - 10, y(0.2)); g.stroke(); g.setLineDash([]);
  g.fillStyle = "#888"; g.fillText("0.2", 2, y(0.2) + 4); g.fillText(String(lo), 30, h - 3); g.fillText(String(hi), w - 50, h - 3);
  $("legend").replaceChildren();
  Object.keys(by).forEach((f, i) => {
    g.strokeStyle = COLORS[i % COLORS.length]; g.beginPath();
    by[f].forEach((p, k) => (k ? g.lineTo(x(p.seq), y(p.statistic)) : g.moveTo(x(p.seq), y(p.statistic))));
    g.stroke();
    const s = document.createElement("span"), sw = document.createElement("i");
    sw.style.background = g.strokeStyle; s.append(sw, f); $("legend").append(s);
  });
}
async function refresh() {
  const id = $("model").value; if (!id) return;
  const q = encodeURIComponent(id);
  const [m, a, s] = await Promise.all([
    get(`/v1/models/${q}/metrics?detector=psi&limit=1500`), get(`/v1/models/${q}/alerts?limit=15`), get(`/v1/models/${q}/slices?limit=3`)]);
  if (m.length) draw(m);
  const t = $("alerts"); t.replaceChildren();
  const head = t.insertRow(); ["event #", "detector", "column", "statistic"].forEach((h) => cell(head, h, "mut"));
  a.forEach((r) => { const tr = t.insertRow(); cell(tr, r.seq); cell(tr, r.detector, "bad"); cell(tr, r.feature || "-"); cell(tr, r.statistic.toFixed(4)); });
  const box = $("slices"); box.replaceChildren();
  s.forEach((rep) => {
    const p = document.createElement("p");
    p.textContent = `#${rep.seq} ${rep.kind} (triggers: ${rep.triggers.join(", ")}; n=${rep.sample_size}; base rate ${rep.base_rate.toFixed(3)})`;
    box.append(p);
    const tb = document.createElement("table"); box.append(tb);
    if (!rep.slices.length) { const tr = tb.insertRow(); cell(tr, "no concentrated slice found", "mut"); }
    rep.slices.forEach((sl) => { const tr = tb.insertRow(); cell(tr, sl.slice); cell(tr, `rate ${sl.rate.toFixed(3)}`); cell(tr, `lift ${sl.lift.toFixed(2)}x`); cell(tr, `z ${sl.z.toFixed(1)}`); });
  });
}
async function init() {
  const models = await get("/v1/models"), sel = $("model"), keep = sel.value;
  sel.replaceChildren(...models.map((m) => new Option(m.model_id, m.model_id)));
  if (keep) sel.value = keep;
  $("status").textContent = models.length ? "" : "no models reporting yet";
  await refresh();
}
$("model").onchange = refresh; init(); setInterval(init, 5000);
</script></body></html>
"""
