// chartkit stage-1 forms (enhanced only): donut, slope, line_period, ridge;
// stage-2 forms: scatter (canvas) and heatmap (a table built in the page);
// stage-3 form: flow (an inline SVG built in the page);
// stage-4 forms: bubble (the scatter with a third measure as the circle's
// area) and rank (lines of computed ranks, 1 at the top);
// stage-5 forms: area (the parts of one whole over time, stacked) and spread
// (what different sources say about the same number: one row per item, one
// dot per source).
// Appended after prelude.js only when the page has such a panel; SPEC1 is
// defined by render_html. Everything that depends on the data's meaning
// (slope direction, ridge range and fill, donut centre text, extra notes)
// was decided by the spec and is only drawn here.
const DIRECTION = { up: ROLE.emphasis, down: ROLE.negative, flat: ROLE.context, mixed_source: ROLE.context2 };
const tint = (hex, a) => 'rgba(' + [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)).join(',') + ',' + a + ')';
const isNum = (v) => typeof v === 'number' && isFinite(v);

// a broken contract is never drawn as something else
function check1(p) {
  const bad = (what) => { throw new Error(p.form + ' の形式が不正です（' + what + '）'); };
  if (!Array.isArray(p.labels) || !Array.isArray(p.series) || !p.series.length) bad('labels / series');
  const n = p.labels.length;
  p.series.forEach(s => { if (!Array.isArray(s.values) || s.values.length !== n) bad('values'); });
  if (p.form === 'donut' && (p.series.length !== 1 || !p.series[0].values.every(v => isNum(v) && v >= 0))) bad('values');
  if (p.form === 'slope' && (n !== 2 || !p.series.every(s => s.values.every(isNum) && DIRECTION[s.direction]))) bad('direction');
  if ((p.form === 'line_period' || p.form === 'ridge' || p.form === 'rank' || p.form === 'area') && (!Array.isArray(p.x) || p.x.length !== n || !p.x.every(isNum))) bad('x');
  if (p.form === 'ridge' && (!Array.isArray(p.y_range) || p.y_range.length !== 2 || !p.y_range.every(isNum)
      || !(p.y_range[0] < p.y_range[1]) || typeof p.fill !== 'boolean')) bad('y_range / fill');
  const range = (r, flat) => Array.isArray(r) && r.length === 2 && r.every(isNum) && (r[0] < r[1] || (flat && r[0] === r[1]));
  if (p.form === 'scatter') {
    if (p.series.length !== 2 || !n || !p.series.every(s => s.values.every(isNum))) bad('values');
    if (!range(p.x_range) || !range(p.y_range)) bad('x_range / y_range');
  }
  if (p.form === 'bubble') {
    if (p.series.length !== 3 || !n || !p.series.every(s => s.values.every(isNum))) bad('values');
    if (!range(p.x_range) || !range(p.y_range)) bad('x_range / y_range');
    // an area shows a positive amount only, and the largest value fills the largest circle
    const r = p.size_range;
    if (!range(r, true) || !(r[0] > 0)
        || !p.series[2].values.every(v => v > 0 && v >= r[0] * (1 - 1e-9) && v <= r[1] * (1 + 1e-9))) bad('size_range');
    if (p.size_floor != null && !(isNum(p.size_floor) && p.size_floor > 0 && p.size_floor < r[1])) bad('size_floor');
  }
  if (p.form === 'rank') {
    if (!n || p.n !== p.series.length || ![0, 1, 2, 3, 4].includes(p.decimals)) bad('n / decimals');
    if (!p.series.every(s => s.values.every(isNum) && Array.isArray(s.ranks) && s.ranks.length === n
        && s.ranks.every(r => Number.isInteger(r) && r >= 1 && r <= p.n))) bad('ranks');
    // the ranks are the spec's; a larger value never has the worse rank
    p.series.forEach(a => p.series.forEach(b => a.values.forEach((v, j) => {
      if (v > b.values[j] && a.ranks[j] > b.ranks[j]) bad('ranks'); })));
  }
  if (p.form === 'heatmap') {
    if (!n || !p.series.every(s => s.values.every(v => v == null || isNum(v)))) bad('values');
    if (!range(p.v_range, true) || typeof p.diverging !== 'boolean' || ![0, 1, 2].includes(p.decimals)) bad('v_range / diverging / decimals');
  }
  if (p.form === 'flow') {
    if (!n || !p.series.every(s => s.values.every(v => isNum(v) && v >= 0))) bad('values');
    if (![0, 1, 2].includes(p.decimals)) bad('decimals');
    // the node totals are the spec's; they must be the sums of the bands drawn
    const same = (a, b) => isNum(a) && a > 0 && Math.abs(a - b) <= 1e-6 * Math.max(Math.abs(a), Math.abs(b));
    const rows = p.labels.map((_, i) => p.series.reduce((t, s) => t + s.values[i], 0));
    const cols = p.series.map(s => s.values.reduce((t, v) => t + v, 0));
    if (!Array.isArray(p.left_totals) || p.left_totals.length !== n || !rows.every((t, i) => same(p.left_totals[i], t))) bad('left_totals');
    if (!Array.isArray(p.right_totals) || p.right_totals.length !== cols.length || !cols.every((t, j) => same(p.right_totals[j], t))) bad('right_totals');
    if (!same(p.total, rows.reduce((t, v) => t + v, 0))) bad('total');
  }
  if (p.form === 'area') {
    if (!n || !p.x.every((v, j) => !j || v > p.x[j - 1])) bad('x');
    if (!p.series.every(s => s.values.every(v => isNum(v) && v >= 0))) bad('values');
    if (![0, 1, 2].includes(p.decimals)) bad('decimals');
    // the totals are the spec's; they must be the sums of the bands drawn, and the axis must hold them
    const near = (a, b) => isNum(a) && Math.abs(a - b) <= 1e-6 * Math.max(Math.abs(a), Math.abs(b), 1e-9);
    const sums = p.labels.map((_, j) => p.series.reduce((t, s) => t + s.values[j], 0));
    if (!Array.isArray(p.totals) || p.totals.length !== n || !sums.every((t, j) => near(p.totals[j], t))) bad('totals');
    if (!isNum(p.y_max) || !(p.y_max > 0) || p.y_max < Math.max(...sums) * (1 - 1e-9)) bad('y_max');
  }
  if (p.form === 'spread') {
    // a gap is a gap; every row has a dot, every dot is inside the axis
    if (!n || !p.series.every(s => s.values.every(v => v == null || isNum(v)))
        || !p.labels.every((_, i) => p.series.some(s => isNum(s.values[i])))) bad('values');
    if (!range(p.x_range) || ![0, 1, 2].includes(p.decimals)) bad('x_range / decimals');
    const [lo, hi] = p.x_range, slack = 1e-9 * Math.max(Math.abs(lo), Math.abs(hi));
    if (!p.series.every(s => s.values.every(v => v == null || (v >= lo - slack && v <= hi + slack)))) bad('x_range');
    // the marked dot is a dot of that row
    if (!Array.isArray(p.chosen) || p.chosen.length !== n || !p.chosen.every((k, i) => k == null
        || (Number.isInteger(k) && k >= 0 && k < p.series.length && isNum(p.series[k].values[i])))) bad('chosen');
  }
}

// one emphasised series: it alone is blue, the rest grey; none: one colour each
function seriesColors(p) {
  const any = p.series.some(s => s.role === 'emphasis');
  return p.series.map((s, i) => !any ? CAT[i % CAT.length] : s.role === 'emphasis' ? ROLE.emphasis : ROLE[s.role] || ROLE.context);
}

// a line dataset with the fixed certainty rules: a point that is a forecast
// or not 公表 is hollow, a segment into or out of a forecast is dashed, and
// a gap (null) is never bridged
function lineSet(s, i, color, data, width, radius) {
  const fc = forecastOf(s), basis = s.basis || [];
  const open = s.values.map((_, j) => fc[j] || !published(basis[j]));
  return { label: s.name, data, legendColor: color, role: s.role, fc, borderColor: color, backgroundColor: color,
    borderWidth: width, pointStyle: SHAPES[i % SHAPES.length], pointRadius: radius, pointHoverRadius: radius + 1,
    pointBorderWidth: 1.5, pointBackgroundColor: open.map(o => o ? hollow : color), pointBorderColor: color,
    tension: 0, showLine: true, spanGaps: false, order: s.role === 'emphasis' ? 0 : 1,
    segment: { borderDash: ctx => (fc[ctx.p0DataIndex] || fc[ctx.p1DataIndex]) ? FORECAST_DASH : undefined } };
}

// the period axis: points at p.x, tick text = the period label, every k-th
function periodScale(p) {
  const n = p.x.length, k = Math.ceil(n / 8), at = new Map(p.x.map((v, j) => [v, j]));
  const pad = n > 1 ? (p.x[n - 1] - p.x[0]) / (n - 1) / 2 : 0.5;
  return { type: 'linear', min: p.x[0] - pad, max: p.x[n - 1] + pad, grid: { display: false },
    afterBuildTicks: axis => { axis.ticks = p.x.filter((_, j) => j % k === 0).map(v => ({ value: v })); },
    ticks: { maxRotation: 0, callback: v => at.has(v) ? p.labels[at.get(v)] : '' } };
}
const periodTitle = (p) => ({ callbacks: { title: items => items.length ? p.labels[items[0].dataIndex] : '' } });

// a legend item that is one long word (a full name listed because it is cut
// on the drawing) breaks inside the legend box instead of widening the page
function setLegend(lg, items) {
  if (!lg) return;
  lg.innerHTML = items.join('');
  if (lg.children) Array.from(lg.children).forEach(el => { el.style.overflowWrap = 'anywhere'; el.style.minWidth = '0'; });
}
// legend box: series items (when the form has them), the encoding notes,
// then the spec's notes verbatim
function buildLegend1(p, items, lineLike) {
  if (p.form === 'scatter') return scatterLegend(p, items);
  // (bubble, rank, area and spread bring their whole legend: notes first, each once)
  if (p.form === 'bubble' || p.form === 'rank' || p.form === 'area' || p.form === 'spread') return setLegend(document.getElementById('lg_' + p.id), items);
  const lg = document.getElementById('lg_' + p.id); if (!lg) return;
  const fc = p.series.map(forecastOf);
  if (p.series.some((s, i) => (s.basis || []).some((b, j) => !published(b) && !fc[i][j])))
    items.push('<span>' + (lineLike ? NOTE_HOLLOW : NOTE_STRIPE) + '</span>');
  if (fc.some(f => f.some(Boolean))) items.push('<span>' + NOTE_FORECAST + '</span>');
  (p.notes || []).forEach(t => items.push('<span>' + esc(t) + '</span>'));
  setLegend(lg, items);
}
const swatch = (color, text) => '<span><span class="sw" style="background:' + color + '"></span>' + esc(text) + '</span>';

// donut: the value on each slice wide enough to hold it
const arcLabels = { id: 'arc', afterDatasetsDraw(c) {
  const x = c.ctx, ds = c.data.datasets[0]; x.save(); x.font = '600 12px sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle';
  c.getDatasetMeta(0).data.forEach((el, j) => {
    const a = el.getProps(['startAngle', 'endAngle', 'innerRadius', 'outerRadius', 'x', 'y'], true);
    if (a.endAngle - a.startAngle < 0.3) return;
    const mid = (a.startAngle + a.endAngle) / 2, r = (a.innerRadius + a.outerRadius) / 2;
    const t = ds.fmt(ds.data[j]), tx = a.x + r * Math.cos(mid), ty = a.y + r * Math.sin(mid);
    // a forecast slice is dotted: its text takes the slice colour on a clear patch
    if (ds.fc[j]) { const w = x.measureText(t).width + 6; x.fillStyle = hollow; x.fillRect(tx - w / 2, ty - 8, w, 16); }
    x.fillStyle = ds.fc[j] ? ds.edge[j] : '#ffffff';
    x.fillText(t, tx, ty);
  }); x.restore();
}};
// donut: the true total in the ring centre (only when the spec wrote one)
const centerText = { id: 'ctr', afterDatasetsDraw(c) {
  if (typeof c.$center !== 'string') return;
  const x = c.ctx, el = c.getDatasetMeta(0).data[0]; if (!el) return;
  x.save(); x.font = '13px sans-serif'; x.fillStyle = Chart.defaults.color; x.textAlign = 'center'; x.textBaseline = 'middle';
  x.fillText(c.$center, el.x, el.y); x.restore();
}};
// room at the right of the plot for names (less on a narrow screen)
const nameRoom = (ctx) => Math.min(130, Math.round(ctx.chart.width * 0.3));
// a name too long for its room is cut; the text after it (a value) never is
function cut(x, name, tail, room) {
  if (x.measureText(name + tail).width <= room) return name + tail;
  while (name.length > 1 && x.measureText(name + '…' + tail).width > room) name = name.slice(0, -1);
  return name + '…' + tail;
}
// a cut name is still readable on the page: while any name of the panel is
// cut, the full names are listed in the legend box, in the drawn order
function fullNames(c, on) {
  const d = c.data; if (!d.$names || d.$named === on) return;
  d.$named = on;
  // (bubble and rank: the spec's notes and the key stay first, the names follow)
  const lg = document.getElementById(d.$lg); setLegend(lg, (d.$head || []).concat(on ? d.$names : [], d.$items));
}
// ridge: the first and last round number inside the range, as the PNG's
// _two_ticks (step = the largest of 5 / 2 / 1 x 10^n within 80% of the range)
function twoTicks(lo, hi) {
  const span = hi - lo, base = Math.pow(10, Math.floor(Math.log10(span * 0.8)));
  const step = ([5, 2, 1].find(m => m * base <= span * 0.8) || 1) * base;
  const at = (k) => Number((k * step).toPrecision(12));
  const first = at(Math.ceil(lo / step - 1e-9)), last = at(Math.floor(hi / step + 1e-9));
  return last <= first ? [first] : [first, last];
}
// slope: the value at the left end, "name value" at the right end; labels
// that would touch are moved apart (none is left out)
const endLabels = { id: 'ends', afterDatasetsDraw(c) {
  const x = c.ctx, area = c.chartArea, gap = 14; x.save(); x.font = '11px sans-serif'; x.textBaseline = 'middle';
  let short = false;
  [0, 1].forEach(side => {
    const rows = c.data.datasets.map((ds, i) => { const el = c.getDatasetMeta(i).data[side];
      return { ds, x: el.x, y: el.y, text: ds.fmt(ds.data[side]) }; })
      .sort((a, b) => a.y - b.y);
    rows.forEach((r, k) => { if (k && r.y < rows[k - 1].y + gap) r.y = rows[k - 1].y + gap; });
    for (let k = rows.length - 1; k >= 0; k--) {
      const lim = k === rows.length - 1 ? area.bottom : rows[k + 1].y - gap;
      if (rows[k].y > lim) rows[k].y = lim;
    }
    rows.forEach(r => {
      x.textAlign = side ? 'left' : 'right'; x.fillStyle = r.ds.borderColor;
      x.font = (r.ds.role === 'emphasis' ? '600 ' : '') + '11px sans-serif';
      const full = r.ds.label + ' ' + r.ds.fmt(r.ds.data[1]);
      const t = side ? cut(x, r.ds.label, ' ' + r.ds.fmt(r.ds.data[1]), c.width - r.x - 12) : r.text;
      if (side && t !== full) short = true;
      x.fillText(t, r.x + (side ? 10 : -10), r.y);
    });
  }); x.restore();
  fullNames(c, short);
}};
// ridge: the series name at the right of its band (never on the line), the zero line
const bandNames = { id: 'bands', afterDatasetsDraw(c) {
  const x = c.ctx, area = c.chartArea; x.save(); x.textBaseline = 'middle'; x.textAlign = 'left';
  let short = false;
  c.data.datasets.forEach((ds, i) => { const sc = c.scales['y' + i];
    if (c.$zero) { const y0 = sc.getPixelForValue(0); x.strokeStyle = grid; x.lineWidth = 1; x.beginPath();
      x.moveTo(area.left, y0); x.lineTo(area.right, y0); x.stroke(); }
    x.font = (ds.role === 'emphasis' ? '600 ' : '') + '12px sans-serif'; x.fillStyle = ds.borderColor;
    const t = cut(x, ds.label, '', c.width - area.right - 10);
    if (t !== ds.label) short = true;
    x.fillText(t, area.right + 8, (sc.top + sc.bottom) / 2);
  }); x.restore();
  fullNames(c, short);
}};

// ---- stage 2 ----
// a number with exactly d decimals and thousands separators, rounded half
// away from zero on its shortest decimal form (0.125 -> 0.13, 1.005 -> 1.01,
// -0.125 -> -0.13); a result that is zero has no minus sign (-0.004 -> 0.00).
// The PNG rounds the same way.
function fixedText(v, d) {
  let s = String(Math.abs(v));
  if (s.includes('e+')) return v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  if (s.includes('e')) s = '0';                       // below 1e-6: zero at any d used here
  const [whole, frac = ''] = s.split('.');
  let n = BigInt(whole + frac.slice(0, d).padEnd(d, '0'));
  if (frac.charAt(d) >= '5') n += BigInt(1);
  const t = n.toString().padStart(d + 1, '0'), at = t.length - d;
  return (v < 0 && n !== BigInt(0) ? '-' : '') + t.slice(0, at).replace(/\B(?=(\d{3})+$)/g, ',') + (d ? '.' + t.slice(at) : '');
}
// scatter: a value as it is (up to 4 decimals, no padding zeros) with its
// unit ("12.55%", "1,234,567.891 億円") — the tooltip is where the numbers are read
const exact = (v) => { const t = fixedText(v, 4); return t.replace(/\.?0+$/, ''); };
const withUnit = (v, u) => exact(v) + (u ? (u === '%' ? '%' : ' ' + u) : '');
// the encoding notes of a scatter (one point = two values: hollow when either
// is not 公表 or a forecast), then the spec's notes — a note is never printed twice
function scatterLegend(p, items) {
  const lg = document.getElementById('lg_' + p.id); if (!lg) return;
  const fc = p.series.map(forecastOf), notes = [];
  if (p.labels.some((_, j) => !fc[0][j] && !fc[1][j] && p.series.some(s => !published((s.basis || [])[j])))) notes.push(NOTE_HOLLOW);
  if (fc.some(f => f.some(Boolean))) notes.push(NOTE_FORECAST);
  (p.notes || []).forEach(t => { if (!notes.includes(t)) notes.push(t); });
  notes.forEach(t => items.push('<span>' + esc(t) + '</span>'));
  setLegend(lg, items);
}
// scatter: every point carries its entity name. A name goes to the first free
// place around its point: right, left, above, below, the corners, then step
// by step further out. Free = inside the plot, on no other name, on no other
// point, on no leader (and no leader runs across a name). A name next to its point (and nearer to it than to any
// other point) needs nothing more; one further away is tied to its point by a
// thin leader. A name with no free place anywhere is not drawn on the plot:
// the full names are then listed in the legend box (as for a cut name).
// A bubble is a point with a radius: its name starts outside its circle, sits
// on no circle (its own or another), and its leader starts at the circle's edge.
const AROUND = [[1, 0], [-1, 0], [0, -1], [0, 1], [1, -1], [1, 1], [-1, -1], [-1, 1]].map(([dx, dy]) => [dx / Math.hypot(dx, dy), dy / Math.hypot(dx, dy)]);
// (further out a ring has more places: the 8 first, then the directions between them)
const ring = (n) => AROUND.concat(Array.from({ length: n }, (_, k) => [Math.cos(2 * k * Math.PI / n), Math.sin(2 * k * Math.PI / n)]).filter((_, k) => k % (n / 8)));
const RINGS = { 8: AROUND, 16: ring(16), 32: ring(32), 64: ring(64) };
const cover = (a, b) => Math.max(0, Math.min(a.r, b.r) - Math.max(a.l, b.l)) * Math.max(0, Math.min(a.b, b.b) - Math.max(a.t, b.t));
const NEAR = 16;
function placeNames(c) {
  const x = c.ctx, a = c.chartArea, ds = c.data.datasets[0], h = 13, bub = ds.$bubble;
  // e: the mark's edge as the name sees it (a scatter point counts as its centre), s: where a leader starts,
  // off: how much further out than a scatter point the first place is
  const pts = c.getDatasetMeta(0).data.map((el, k) => { const r = bub ? bub(c.width, ds.data[k]) : 0;
    return Object.assign(el.getProps(['x', 'y'], true), { d: ds.data[k], e: r, s: bub ? r + 2 : 7, off: bub ? Math.max(0, r - 5) : 0 }); });
  const marks = pts.map(q => ({ l: q.x - 7, r: q.x + 7, t: q.y - 7, b: q.y + 7 }));
  const room = Math.max(48, Math.round((a.right - a.left) * 0.42)), right = c.width - 2;
  const far = Math.hypot(right - a.left, a.bottom), grow = (b) => ({ l: b.l - 1, r: b.r + 1, t: b.t - 1, b: b.b + 1 });
  const inside = (b, d) => d[0] > b.l && d[0] < b.r && d[1] > b.t && d[1] < b.b;
  const gap = (b, q) => Math.hypot(Math.max(b.l - q.x, 0, q.x - b.r), Math.max(b.t - q.y, 0, q.y - b.b));
  const onMark = bub ? (b, i) => gap(b, pts[i]) < pts[i].e + 1.5 : (b, i) => cover(b, marks[i]) > 0;
  // a point in a crowd: how many points are around it, and the way out of the crowd
  pts.forEach((q, k) => {
    const near = pts.filter((o, i) => i !== k && Math.hypot(o.x - q.x, o.y - q.y) < 48);
    const mx = near.reduce((t, o) => t + o.x, 0) / (near.length || 1), my = near.reduce((t, o) => t + o.y, 0) / (near.length || 1);
    const d = Math.hypot(q.x - mx, q.y - my);
    q.crowd = near.length; q.out = !near.length ? null : d > 0.5 ? [(q.x - mx) / d, (q.y - my) / d] : [Math.cos(k * 2.4), Math.sin(k * 2.4)];
  });
  // the emphasised point chooses first, then the most crowded (their names go
  // furthest and need a clear way for the leader), then left to right
  let order = pts.map((_, k) => k).sort((i, j) => (pts[j].d.em - pts[i].d.em) || (pts[j].crowd - pts[i].crowd) || (pts[i].x - pts[j].x));
  const attempt = () => { const placed = [], dots = [], missing = []; let short = false; order.forEach(k => {
    const q = pts[k]; x.font = (q.d.em ? '600 ' : '') + '11px sans-serif';
    const t = cut(x, q.d.name, '', room); if (t !== q.d.name) short = true;
    const w = x.measureText(t).width;
    let got = null;
    for (let g = 8; g <= far && !got; g += g < 22 ? 7 : 6) {
      let dirs = RINGS[g < 22 ? 8 : g < 60 ? 16 : g < 140 ? 32 : 64];
      // (out of the crowd first: the names spread around it and the leaders do not cross)
      if (q.out && g >= 22) dirs = dirs.slice().sort((u, v) => (v[0] * q.out[0] + v[1] * q.out[1]) - (u[0] * q.out[0] + u[1] * q.out[1]));
      for (const [ux, uy] of dirs) {
        const sx = Math.abs(ux) < 0.3 ? 0 : Math.sign(ux), sy = Math.abs(uy) < 0.3 ? 0 : Math.sign(uy);
        const cx = q.x + ux * (g + q.off) + sx * w / 2, cy = q.y + uy * (g + q.off) + sy * h / 2;
        const box = { l: cx - w / 2, r: cx + w / 2, t: cy - h / 2, b: cy + h / 2 }, wide = grow(box);
        if (box.l < a.left + 1 || box.r > right || box.t < 1 || box.b > a.bottom - 1) continue;
        if (placed.some(o => o.box && cover(wide, o.box) > 0) || pts.some((_, i) => (bub || i !== k) && onMark(wide, i))) continue;
        if (dots.some(d => inside(wide, d))) continue;
        const full = gap(box, q), dist = full - q.e;
        let line = null, way = [];
        if (dist > NEAR) {
          // the leader: from the point's edge to the nearest spot of the name, across no other name
          const ex = Math.max(box.l, Math.min(q.x, box.r)), ey = Math.max(box.t, Math.min(q.y, box.b));
          const vx = (ex - q.x) / full, vy = (ey - q.y) / full;
          line = [q.x + vx * q.s, q.y + vy * q.s, ex - vx * 2, ey - vy * 2];
          for (let d = q.s; d < full - 1; d += 2) way.push([q.x + vx * d, q.y + vy * d]);
          if (way.some(d => placed.some(o => o.box && inside(o.box, d)))) continue;
        } else if (pts.some((o, i) => i !== k && gap(box, o) - o.e <= dist + 2)) continue;   // (it would read as the other point's name)
        got = { box, line }; way.forEach(d => dots.push(d));
        break;
      }
    }
    if (!got) { short = true; missing.push(k); }
    placed.push({ name: q.d.name, text: got ? t : null, box: got ? got.box : null, line: got ? got.line : null,
      omitted: !got, em: q.d.em, color: q.d.color });
  }); return { placed, short, missing }; };
  // a name that found no place chooses first in the next try (a few tries; the
  // try that leaves the fewest names out is kept)
  let best = null;
  for (let n = 0; n < 8; n++) {
    const got = attempt();
    if (!best || got.missing.length < best.missing.length) best = got;
    if (!got.missing.length) break;
    order = got.missing.concat(order.filter(k => !got.missing.includes(k)));
  }
  return best;
}
const pointNames = { id: 'names', afterDatasetsDraw(c) {
  const x = c.ctx, a = c.chartArea, key = [c.width, c.height, a.left, a.right, a.bottom].join(' ');
  x.save(); x.textBaseline = 'middle'; x.textAlign = 'left';
  // (laid out once per size, from the points' final places)
  if (!c.$layout || c.$layout.key !== key) c.$layout = Object.assign(placeNames(c), { key });
  c.$layout.placed.forEach(o => {
    if (!o.box) return;
    if (o.line) { x.save(); x.globalAlpha = 0.6; x.strokeStyle = label2; x.lineWidth = 0.8; x.beginPath();
      x.moveTo(o.line[0], o.line[1]); x.lineTo(o.line[2], o.line[3]); x.stroke(); x.restore(); }
    x.font = (o.em ? '600 ' : '') + '11px sans-serif'; x.fillStyle = o.em ? o.color : label2;
    x.fillText(o.text, o.box.l, (o.box.t + o.box.b) / 2);
  });
  x.restore();
  c.$placed = c.$layout.placed;
  fullNames(c, c.$layout.short);
}};
const label2 = dark ? '#c3c2b7' : '#52514e';

// heatmap: one sequential blue (light = low, dark = high); with negative and
// positive values two hues around 0 (white at 0), equal distance from 0 =
// equal depth. The same colours in light and dark mode (every cell is opaque
// and prints its number in the tone that contrasts with it).
const HEAT = { seq: ['#dcebfa', '#3f86dc', '#0b3d7a'], pos: ['#ffffff', '#6ba3e6', '#0b3d7a'], neg: ['#ffffff', '#ec7f7e', '#8f1d1c'] };
const rgbOf = (hex) => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
function ramp(stops, t) {
  t = Math.max(0, Math.min(1, t));
  const k = Math.min(stops.length - 2, Math.floor(t * (stops.length - 1))), f = t * (stops.length - 1) - k;
  const a = rgbOf(stops[k]), b = rgbOf(stops[k + 1]);
  return a.map((v, i) => Math.round(v + (b[i] - v) * f));
}
function heatColor(p, v) {
  const [lo, hi] = p.v_range;
  if (p.diverging) return ramp(v < 0 ? HEAT.neg : HEAT.pos, Math.abs(v) / (Math.max(Math.abs(lo), Math.abs(hi)) || 1));
  return ramp(HEAT.seq, hi > lo ? (v - lo) / (hi - lo) : 0.5);
}
// the text tone with the higher contrast on a cell (WCAG relative luminance;
// white or pure black: one of the two always reaches 4.5 : 1)
function textOn(c) {
  const [r, g, b] = c.map(v => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); });
  const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  return 1.05 / (lum + 0.05) > (lum + 0.05) / 0.05 ? '#ffffff' : '#000000';
}
const css = (c) => 'rgb(' + c.join(',') + ')';
const HEAT_CSS = '.hm{overflow-x:auto;max-width:100%;margin:0 0 2px}'
  + '.hmt{border-collapse:separate;border-spacing:2px;width:100%;font-size:12px;line-height:1.3;font-variant-numeric:tabular-nums}'
  + '.hmt th{font-weight:400;color:var(--text-secondary);white-space:nowrap}'
  + '.hmt thead th{text-align:center;font-size:11px;padding:2px 4px}'
  + '.hmt tbody th,.hmt thead td{position:sticky;left:0;z-index:1;background:var(--surface-1)}'
  + '.hmt tbody th{text-align:left;padding:3px 8px 3px 0;max-width:9.5em;min-width:3em;white-space:normal;overflow-wrap:anywhere}'
  + '.hmt tbody th.hme{font-weight:700;color:var(--text-primary)}'
  + '.hmt td{text-align:center;padding:5px 6px;white-space:nowrap;border:1.5px solid transparent;border-radius:3px}'
  + '.hmt td.hmv{box-shadow:inset 0 0 0 1px rgba(128,128,128,.22)}'
  + '.hmt td.hmf{border:1.5px dashed currentColor;box-shadow:none}'
  + '.hmt td.hmg{color:var(--text-muted)}'
  + '.hmd{font-size:11px;border-spacing:1px}.hmd td{padding:4px 3px}.hmd thead th{padding:2px 3px}'
  + '.hmb{display:inline-block;height:10px;border-radius:2px;margin:0 6px;vertical-align:-1px;box-shadow:inset 0 0 0 1px rgba(128,128,128,.3)}';
function heatmap(p) {
  const box = document.getElementById('hm_' + p.id); if (!box) throw new Error('heatmap の置き場所がありません');
  if (!document.getElementById('hm_css')) {
    const st = document.createElement('style'); st.id = 'hm_css'; st.textContent = HEAT_CSS; document.head.appendChild(st);
  }
  const text = (v) => fixedText(v, p.decimals);
  const n = p.labels.length;
  // the name column keeps the room of the longest name (up to 9.5em, then it wraps)
  const em = Math.min(9.5, Math.max(...p.series.map(s => Array.from(String(s.name == null ? '' : s.name))
    .reduce((w, ch) => w + (ch.charCodeAt(0) > 255 ? 1 : 0.62), 0)))) + 0.8;
  let h = '<table class="hmt' + (n > 12 ? ' hmd' : '') + '" style="max-width:' + (140 + 96 * n) + 'px" aria-label="' + esc(p.title) + '">'
    + '<thead><tr><td style="min-width:' + em.toFixed(1) + 'em"></td>' + p.labels.map(l => '<th scope="col">' + esc(l) + '</th>').join('') + '</tr></thead><tbody>';
  p.series.forEach(s => {
    const fc = forecastOf(s), basis = s.basis || [];
    h += '<tr><th scope="row"' + (s.role === 'emphasis' ? ' class="hme"' : '') + '>' + esc(s.name) + '</th>';
    s.values.forEach((v, j) => {
      // a gap stays a gap: no colour, no number
      if (!isNum(v)) { h += '<td class="hmg">–</td>'; return; }
      const c = heatColor(p, v), t = text(v);
      h += '<td class="hmv' + (fc[j] ? ' hmf' : '') + '" style="background:' + css(c) + ';color:' + textOn(c) + '">'
        + (published(basis[j]) ? t : '(' + t + ')') + '</td>';
    });
    h += '</tr>';
  });
  box.innerHTML = h + '</tbody></table>';
  // the scale: lowest and highest value at the ends of the colour bar, the unit
  const [lo, hi] = p.v_range, unit = p.unit ? '（' + esc(p.unit) + '）' : '';
  const bar = (vals, w) => '<span class="hmb" style="width:' + w + 'px;background:linear-gradient(90deg,'
    + vals.map(v => css(heatColor(p, v))).join(',') + ')"></span>';
  const steps = (a, b) => [0, 0.25, 0.5, 0.75, 1].map(f => a + (b - a) * f);
  const wNeg = Math.max(16, Math.min(80, Math.round(96 * -lo / ((hi - lo) || 1))));
  const items = ['<span class="hml">' + (p.diverging
    ? text(lo) + bar(steps(lo, 0), wNeg) + '0' + bar(steps(0, hi), 96 - wNeg) + text(hi)
    : text(lo) + bar(steps(lo, hi), 72) + text(hi)) + unit + '</span>'];
  (p.notes || []).forEach(t => items.push('<span>' + esc(t) + '</span>'));
  const lg = document.getElementById('lg_' + p.id); if (lg) lg.innerHTML = items.join('');
}

// ---- stage 3 ----
// flow: a published breakdown table (entity x part) as two columns of nodes
// on ONE value scale, joined by bands as thick as the cell's value. Built as
// an inline SVG at the panel's width (drawn again when the width changes).
// Colours follow the entity; text wears the page's text colours (so it reads
// in light and dark mode); every number is the spec's.
const FLOW_CSS = '.fl{position:relative;width:100%;margin:0 0 2px}'
  + '.fl svg{display:block;max-width:100%;height:auto;overflow:visible}'
  + '.fl text{font-size:12px;fill:var(--text-secondary);paint-order:stroke;stroke:var(--surface-1);stroke-width:3px;stroke-linejoin:round}'
  + '.fl text.fln{font-size:11px}.fl .flt{fill:var(--text-primary);font-weight:600}'
  + '.fl text.fle{fill:var(--text-primary);font-weight:600}'
  + '.fl text.flx{font-size:11px;fill:var(--text-primary);pointer-events:none}'
  + '.fl .flb{fill-opacity:.45;stroke-width:0}.fl .flb.flh{fill-opacity:.62}.fl .flb.flc{fill-opacity:.3}'
  + '.fl .flb.fls{fill-opacity:1}.fl .flb.flm{fill-opacity:.8}.fl .flb.flc.flm{fill-opacity:.6}'
  + '.fl .flb:hover{fill-opacity:.85;stroke-width:1px}.fl .flb.fls:hover{fill-opacity:1}'
  + '.fl .flv{position:absolute;left:0;top:0;width:1px;height:1px;margin:-1px;padding:0;border:0;overflow:hidden;clip-path:inset(50%);white-space:nowrap}';
const FLOW_ALPHA = { flb: 0.45, flh: 0.62, flc: 0.3 };
let flowSeq = 0;
// text widths in the page's font (a rough count where there is no canvas)
function flowMeasure(box) {
  let g = null, family = 'sans-serif';
  try { g = document.createElement('canvas').getContext('2d'); if (typeof g.measureText !== 'function') g = null; } catch (e) { g = null; }
  try { family = getComputedStyle(box).fontFamily || family; } catch (e) { /* no styles here */ }
  return (t, px, bold) => {
    if (!g) return Array.from(t).reduce((w, ch) => w + (ch.charCodeAt(0) > 255 ? 1 : 0.6), 0) * px;
    g.font = (bold ? '600 ' : '') + px + 'px ' + family; return g.measureText(t).width;
  };
}
// how far a band has moved from its left height to its right height at the
// fraction u of the way across (the cubic Bezier whose two inner control
// points sit at the middle: level at both ends, steepest halfway) — as the PNG
function flowEase(u) {
  u = Math.min(1, Math.max(0, u));
  let a = 0, b = 1;
  for (let n = 0; n < 40; n++) { const t = (a + b) / 2; if (1.5 * t - 1.5 * t * t + t * t * t < u) a = t; else b = t; }
  const t = (a + b) / 2;
  return 3 * t * t - 2 * t * t * t;
}
function flowDraw(p, box, k, W) {
  const nL = p.labels.length, nR = p.series.length, d = p.decimals, text = (v) => fixedText(v, d);
  const measure = flowMeasure(box), r1 = (v) => Math.round(v * 10) / 10;
  const em = p.emphasis == null ? -1 : p.labels.indexOf(p.emphasis);
  const color = p.labels.map((_, i) => em < 0 ? CAT[i % CAT.length] : i === em ? ROLE.emphasis : ROLE.context);
  const kind = p.labels.map((_, i) => em < 0 ? 'flb' : i === em ? 'flh' : 'flc');
  const names = [p.labels.map(l => String(l == null ? '' : l)), p.series.map(s => String(s.name == null ? '' : s.name))];
  const totals = [p.left_totals.map(text), p.right_totals.map(text)];
  // the node heights: the sums of the bands (check1 made sure they are the spec's totals)
  const sums = [p.labels.map((_, i) => p.series.reduce((t, s) => t + s.values[i], 0)), p.series.map(s => s.values.reduce((t, v) => t + v, 0))];
  const all = sums[0].reduce((t, v) => t + v, 0);
  // the labels: "name  total" beside the columns when the bands keep enough
  // room; on a narrow panel above each node instead; a name that still does
  // not fit is cut (its total never is) and the full names go to the legend
  const NODE = 10, PAD = 7, GAPX = 6, px = W < 520 ? 11 : 12;
  const width = (side, i, name) => measure(name, px, side === 0 && i === em) + GAPX + measure(totals[side][i], px, true);
  const need = [0, 1].map(side => Math.max(...names[side].map((t, i) => width(side, i, t))));
  const least = Math.max(120, 0.36 * W);
  let above = false, room;
  if (W - need[0] - need[1] - 2 * (NODE + PAD) >= least) room = need.slice();
  else if (W < 520) { above = true; room = [W / 2 - 8, W / 2 - 8]; }
  else {
    const free = W - 2 * (NODE + PAD) - least, a = Math.min(need[0], Math.max(free / 2, free - need[1]));
    room = [a, Math.min(need[1], free - a)];
  }
  let short = false;
  const shown = [0, 1].map(side => names[side].map((t, i) => {
    let s = t;
    if (width(side, i, s) > room[side] + 0.5) {
      short = true;
      while (s.length > 1 && width(side, i, s + '…') > room[side]) s = s.slice(0, -1);
      s += '…';
    }
    return s;
  }));
  // the columns: one scale for both (the column with more nodes fills the
  // height, the other is centred on it); node order = list order, top down
  const most = Math.max(nL, nR), gap = above ? 24 : 16, top = above ? 18 : 8;
  const plot = Math.max(above ? 240 : 220, (above ? 46 : 36) * most + 40);
  const scale = (plot - (most - 1) * gap) / all, H = Math.round(top + plot + 8);
  const xL = above ? 0 : Math.ceil(room[0]) + PAD, xR = W - NODE - (above ? 0 : Math.ceil(room[1]) + PAD);
  const nodes = [0, 1].map(side => {
    const n = sums[side].length; let y = top + (plot - (all * scale + (n - 1) * gap)) / 2;
    return sums[side].map(t => { const o = { y, h: t * scale, used: 0 }; y += o.h + gap; return o; });
  });
  // the bands: stacked inside a node in the other column's order (no crossing
  // inside a node), as thick as the value at both ends; a zero cell has none;
  // a very thin one is drawn at least about 1 px thick, around its true place
  const x0 = xL + NODE, x1 = xR, mx = r1((x0 + x1) / 2);
  const bands = [], values = [], used = {};
  p.labels.forEach((_, i) => p.series.forEach((s, j) => {
    const v = s.values[i]; if (!(v > 0)) return;
    const t = v * scale, a = nodes[0][i], b = nodes[1][j], ya = a.y + a.used, yb = b.y + b.used;
    a.used += t; b.used += t;
    const td = Math.max(t, 1.2), s0 = r1(ya - (td - t) / 2), s1 = r1(yb - (td - t) / 2), e0 = r1(s0 + td), e1 = r1(s1 + td);
    const striped = !published((s.basis || [])[i]), thin = td < 2.5;
    if (striped) used[i] = true;
    const tip = names[0][i] + ' → ' + names[1][j] + ': ' + text(v) + (p.unit ? ' ' + p.unit : '');
    bands.push({ em: i === em, html: '<path class="flb' + (kind[i] === 'flb' ? '' : ' ' + kind[i]) + (striped ? ' fls' : thin ? ' flm' : '')
      + '" data-i="' + i + '" data-j="' + j + '" fill="' + (striped ? 'url(#flp' + k + '_' + i + ')' : color[i]) + '" stroke="' + color[i]
      + '" d="M' + r1(x0) + ',' + s0 + 'C' + mx + ',' + s0 + ' ' + mx + ',' + s1 + ' ' + r1(x1) + ',' + s1 + 'L' + r1(x1) + ',' + e1
      + 'C' + mx + ',' + e1 + ' ' + mx + ',' + e0 + ' ' + r1(x0) + ',' + e0 + 'Z"><title>' + esc(tip) + '</title></path>' });
    // the value, at the entity's end of the band (there the bands lie side by
    // side): at the mean height of the band's centre line under the text, and
    // only when the band, less what its centre line moves over the text's
    // width, still holds the text (the tooltip and the table always have it)
    const vt = text(v), tw = measure(vt, 11, false), tx = x0 + 5;
    if (t >= 14 && tw + 12 <= (x1 - x0) * 0.4) {
      const c0 = ya + t / 2 + (yb - ya) * flowEase((tx - 1 - x0) / (x1 - x0)), c1 = ya + t / 2 + (yb - ya) * flowEase((tx + tw + 1 - x0) / (x1 - x0));
      if (t - Math.abs(c1 - c0) >= 14)
        values.push('<text class="flx" data-i="' + i + '" data-j="' + j + '" x="' + r1(tx) + '" y="' + r1((c0 + c1) / 2) + '" dominant-baseline="central">' + vt + '</text>');
    }
  }));
  // (the emphasised entity's bands are drawn last: on top where bands cross)
  bands.sort((a, b) => a.em - b.em);
  const defs = Object.keys(used).map(i => '<pattern id="flp' + k + '_' + i + '" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
    + '<rect width="6" height="6" fill="' + color[i] + '" fill-opacity="' + FLOW_ALPHA[kind[i]] + '"/>'
    + '<rect width="2.2" height="6" fill="' + color[i] + '" fill-opacity=".9"/></pattern>').join('');
  const rects = [0, 1].map(side => nodes[side].map((o, i) => '<rect class="flr" data-side="' + side + '" data-n="' + i + '" x="' + r1(side ? xR : xL)
    + '" y="' + r1(o.h < 2 ? o.y - (2 - o.h) / 2 : o.y) + '" width="' + NODE + '" height="' + r1(Math.max(o.h, 2)) + '" rx="2" fill="' + (side ? ROLE.context : color[i]) + '"/>').join('')).join('');
  const labels = [0, 1].map(side => nodes[side].map((o, i) => {
    const x = above ? (side ? W : 0) : side ? xR + NODE + PAD : xL - PAD, y = above ? o.y - 5 : o.y + o.h / 2;
    const cls = (px === 11 ? 'fln' : '') + (side === 0 && i === em ? ' fle' : '');
    return '<text' + (cls ? ' class="' + cls.trim() + '"' : '') + ' data-side="' + side + '" data-n="' + i + '" x="' + r1(x) + '" y="' + r1(y)
      + '" text-anchor="' + ((above ? !side : side) ? 'start' : 'end') + '"' + (above ? '' : ' dominant-baseline="central"') + '>'
      + esc(shown[side][i]) + '<tspan class="flt" dx="' + GAPX + '">' + totals[side][i] + '</tspan></text>';
  }).join('')).join('');
  const svg = '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="' + esc(p.title) + '" width="' + W + '" height="' + H
    + '" viewBox="0 0 ' + W + ' ' + H + '"' + (above ? ' data-labels="above"' : '') + '>' + (defs ? '<defs>' + defs + '</defs>' : '')
    + '<g>' + bands.map(b => b.html).join('') + '</g><g>' + rects + '</g><g>' + values.join('') + '</g><g>' + labels + '</g></svg>';
  // the legend box: the full names while a name is cut, then the spec's notes
  const items = !short ? [] : names[0].map((t, i) => swatch(color[i], t + ' ' + totals[0][i]))
    .concat(names[1].map((t, j) => swatch(ROLE.context, t + ' ' + totals[1][j])));
  (p.notes || []).forEach(t => items.push('<span>' + esc(t) + '</span>'));
  return { svg, items };
}
// the same numbers as text for a screen reader: the whole table, with headers
function flowTable(p) {
  const text = (v) => fixedText(v, p.decimals), head = (p.part_of == null ? '' : String(p.part_of)) + (p.unit ? '（' + p.unit + '）' : '');
  let h = '<div class="flv"><table><caption>' + esc(p.title) + (head ? ' ' + esc(head) : '') + '</caption><thead><tr><td></td>'
    + p.series.map(s => '<th scope="col">' + esc(s.name) + '</th>').join('') + '<th scope="col">計</th></tr></thead><tbody>';
  p.labels.forEach((l, i) => {
    h += '<tr><th scope="row">' + esc(l) + '</th>' + p.series.map(s => { const b = (s.basis || [])[i];
      return '<td>' + text(s.values[i]) + (published(b) ? '' : '（' + esc(b) + '）') + '</td>'; }).join('') + '<td>' + text(p.left_totals[i]) + '</td></tr>';
  });
  return h + '</tbody><tfoot><tr><th scope="row">計</th>' + p.right_totals.map(v => '<td>' + text(v) + '</td>').join('')
    + '<td>' + text(p.total) + '</td></tr></tfoot></table></div>';
}
function flow(p) {
  const box = document.getElementById('fl_' + p.id); if (!box) throw new Error('flow の置き場所がありません');
  if (!document.getElementById('fl_css')) {
    const st = document.createElement('style'); st.id = 'fl_css'; st.textContent = FLOW_CSS; document.head.appendChild(st);
  }
  const k = flowSeq++, table = flowTable(p);
  let drawn = 0;
  const draw = () => {
    const W = Math.max(240, Math.floor(box.clientWidth || 640)); if (W === drawn) return;
    const got = flowDraw(p, box, k, W); drawn = W;
    box.innerHTML = got.svg + table;
    setLegend(document.getElementById('lg_' + p.id), got.items);
  };
  draw();
  if (typeof ResizeObserver === 'function') new ResizeObserver(() => { try { draw(); } catch (e) { console.error('panel ' + p.id, e); } }).observe(box);
}

// ---- stage 4 ----
// bubble: the circle's AREA is the value (radius = R * sqrt(value / largest
// value)); R follows the chart's width (26 px on a wide page, 18 px on a
// phone). A value below the spec's size_floor (the largest value x (3/26)²)
// is drawn at the smallest visible circle, R * 3/26, at every width
const BUBBLE_ALPHA = 0.55, BUBBLE_LEAST = 3 / 26;
const bubbleRmax = (w) => !isNum(w) ? 26 : Math.max(18, Math.min(26, 18 + (w - 318) * 8 / 510));
const bubbleFloor = (p) => isNum(p.size_floor) ? p.size_floor : p.size_range[1] * BUBBLE_LEAST * BUBBLE_LEAST;
const bubbleShare = (p, v) => v < bubbleFloor(p) ? BUBBLE_LEAST : Math.max(BUBBLE_LEAST, Math.sqrt(v / p.size_range[1]));
// a value in its shortest exact form: as scatter prints it when that is the
// value; else up to 6 significant digits (0.00001 is never "0")
function precise(v) {
  const t = exact(v);
  if (Number(t.replace(/,/g, '')) === v || !isNum(v) || v === 0) return t;
  const n = Number(v.toPrecision(6)), d = Math.max(0, Math.min(20, 5 - Math.floor(Math.log10(Math.abs(n)))));
  const [whole, frac = ''] = Math.abs(n).toFixed(d).split('.'), tail = frac.replace(/0+$/, '');
  return (n < 0 ? '-' : '') + whole.replace(/\B(?=(\d{3})+$)/g, ',') + (tail ? '.' + tail : '');
}
const preciseUnit = (v, u) => precise(v) + (u ? (u === '%' ? '%' : ' ' + u) : '');
const STAGE4_CSS = '.bbk{display:inline-flex;align-items:center;flex-wrap:wrap;gap:4px 6px}.bbk svg{flex:none;display:block}'
  + '.bbk circle{fill:rgba(136,135,128,.3);stroke:#888780;stroke-width:1.2}'
  + '.rkv{position:absolute;left:0;top:0;width:1px;height:1px;margin:-1px;padding:0;border:0;overflow:hidden;clip-path:inset(50%);white-space:nowrap}';
function stage4Css() {
  if (document.getElementById('s4_css')) return;
  const st = document.createElement('style'); st.id = 's4_css'; st.textContent = STAGE4_CSS; document.head.appendChild(st);
}
// the legend box of a bubble panel. Head: the spec's notes, in its order (the
// first says what the area means), then the size key — the largest and the
// smallest circle at the radius they are drawn with, each with its real value
// and the unit; a smallest value below the floor says that its circle is the
// smallest one drawn. Tail (after the list of full names, when one is shown):
// the encoding notes the spec did not write. A note is never printed twice
function bubbleItems(p, R) {
  const [lo, hi] = p.size_range, notes = p.notes || [], fc = p.series.map(forecastOf), head = [], tail = [];
  const circle = (v, least) => { const r = R * bubbleShare(p, v), w = Math.ceil(2 * r + 2);
    return '<svg width="' + w + '" height="' + w + '" viewBox="0 0 ' + w + ' ' + w + '" aria-hidden="true"><circle cx="' + w / 2 + '" cy="' + w / 2
      + '" r="' + Number(r.toFixed(2)) + '"/></svg><span>' + esc(preciseUnit(v, p.size_unit)) + (least ? '（最小サイズ）' : '') + '</span>'; };
  notes.forEach((t, k) => { if (notes.indexOf(t) === k) head.push('<span>' + esc(t) + '</span>'); });
  head.push('<span class="bbk">' + circle(hi) + (lo < hi ? circle(lo, lo < bubbleFloor(p)) : '') + '</span>');
  if (p.labels.some((_, j) => !fc.some(f => f[j]) && p.series.some(s => !published((s.basis || [])[j]))) && !notes.includes(NOTE_HOLLOW))
    tail.push('<span>' + NOTE_HOLLOW + '</span>');
  if (fc.some(f => f.some(Boolean)) && !notes.includes(NOTE_FORECAST)) tail.push('<span>' + NOTE_FORECAST + '</span>');
  return { head, tail };
}
// (the circles of the key follow the chart's width, as the bubbles do)
const bubbleKey = { id: 'bkey', beforeDatasetsDraw(c) {
  const R = bubbleRmax(c.width); if (c.$R === R || !c.data.$key) return;
  c.$R = R; c.data.$head = c.data.$key(R).head; c.data.$named = null;
}};

// rank: "name  value" beside the first and the last period (the value with the
// panel's decimals, never cut; a long name is cut and then listed in full in
// the legend box). Series that share a rank share a point: their labels are
// set apart, around the point's height.
const rankValue = (p, v) => fixedText(v, p.decimals);
// one side's labels and the room they take: the widest label, up to a share of
// the chart. On a narrow chart whose first-period labels do not fit, the left
// side prints the values alone (the names stand at the right, in the same colours)
function rankSide(c, side) {
  const x = c.ctx; x.save(); x.font = '600 11px sans-serif';
  let rows = c.data.datasets.map(ds => ({ name: ds.label, tail: '  ' + ds.shown[side] }));
  const wide = (list) => Math.max(...list.map(r => x.measureText(r.name + r.tail).width));
  const cap = c.width < 520 ? c.width * (side ? 0.3 : 0.2) : Math.min(180, c.width * 0.24);
  let need = wide(rows);
  if (!side && c.width < 520 && need > cap) { rows = rows.map(r => ({ name: '', tail: r.tail.trim() })); need = wide(rows); }
  const least = Math.max(...rows.map(r => x.measureText((r.name ? '…' : '') + r.tail).width)) + (side ? 14 : 0);
  x.restore();
  return { rows, room: Math.ceil(Math.min(need, Math.max(cap, least))) + 12 };
}
const rankLabels = { id: 'rank', afterDatasetsDraw(c) {
  const x = c.ctx, a = c.chartArea, gap = 14, out = []; let short = false;
  x.save(); x.textBaseline = 'middle';
  [0, 1].forEach(side => {
    const texts = rankSide(c, side).rows;
    const rows = c.data.datasets.map((ds, i) => { const els = c.getDatasetMeta(i).data;
      const el = els[side ? els.length - 1 : 0].getProps(['x', 'y'], true);
      return { ds, i, x: el.x, at: el.y, y: el.y }; }).sort((p, q) => (p.at - q.at) || (p.i - q.i));
    // (labels of one point: around its height; then no two closer than a line of text)
    for (let k = 0; k < rows.length;) {
      let m = k; while (m < rows.length && Math.abs(rows[m].at - rows[k].at) < 0.5) m++;
      for (let j = k; j < m; j++) rows[j].y = rows[k].at + (j - (k + m - 1) / 2) * gap;
      k = m;
    }
    rows.forEach((r, k) => { if (k && r.y < rows[k - 1].y + gap) r.y = rows[k - 1].y + gap; });
    for (let k = rows.length - 1; k >= 0; k--) {
      const lim = k === rows.length - 1 ? a.bottom - 7 : rows[k + 1].y - gap;
      if (rows[k].y > lim) rows[k].y = lim;
    }
    const room = side ? c.width - rows[0].x - 10 : rows[0].x - 9 - (c.scales.y.right + 2);
    rows.forEach(r => {
      const bold = r.ds.role === 'emphasis', t0 = texts[r.i];
      x.font = (bold ? '600 ' : '') + '11px sans-serif'; x.textAlign = side ? 'left' : 'right';
      x.fillStyle = r.ds.borderColor === ROLE.context ? label2 : r.ds.borderColor;
      const t = cut(x, t0.name, t0.tail, room), w = x.measureText(t).width, tx = r.x + (side ? 9 : -9);
      if (t !== t0.name + t0.tail) short = true;
      x.fillText(t, tx, r.y);
      out.push({ side, i: r.i, name: r.ds.label, text: t, at: r.at, x: r.x,
        box: { l: side ? tx : tx - w, r: side ? tx + w : tx, t: r.y - 6.5, b: r.y + 6.5 } });
    });
  }); x.restore();
  c.$rank = out;
  fullNames(c, short);
}};
// the legend box of a rank panel. Head: the spec's notes, in its order (the
// first one says what the ranks are), then the unit. Tail (after the list of
// full names, when one is shown): the encoding notes the spec did not write
function rankItems(p) {
  const notes = p.notes || [], fc = p.series.map(forecastOf), head = [], tail = [];
  notes.forEach((t, k) => { if (notes.indexOf(t) === k) head.push('<span>' + esc(t) + '</span>'); });
  if (p.unit) head.push('<span>単位：' + esc(p.unit) + '</span>');
  if (p.series.some((s, i) => (s.basis || []).some((b, j) => !published(b) && !fc[i][j])) && !notes.includes(NOTE_HOLLOW))
    tail.push('<span>' + NOTE_HOLLOW + '</span>');
  if (fc.some(f => f.some(Boolean)) && !notes.includes(NOTE_FORECAST)) tail.push('<span>' + NOTE_FORECAST + '</span>');
  return { head, tail };
}
// the same numbers as text for a screen reader: every value with its rank
function rankTable(p) {
  let h = '<div class="rkv"><table><caption>' + esc(p.title) + (p.unit ? '（' + esc(p.unit) + '）' : '') + '</caption><thead><tr><td></td>'
    + p.labels.map(l => '<th scope="col">' + esc(l) + '</th>').join('') + '</tr></thead><tbody>';
  p.series.forEach(s => { const fc = forecastOf(s);
    h += '<tr><th scope="row">' + esc(s.name) + '</th>' + s.values.map((v, j) => { const b = (s.basis || [])[j];
      return '<td data-rank="' + s.ranks[j] + '">' + rankValue(p, v) + '（' + s.ranks[j] + '位' + (published(b) ? '' : '・' + esc(b))
        + (fc[j] ? '・予測' : '') + '）</td>'; }).join('') + '</tr>';
  });
  return h + '</tbody></table></div>';
}

// ---- stage 5 ----
const STAGE5_CSS = '.s5v{position:absolute;left:0;top:0;width:1px;height:1px;margin:-1px;padding:0;border:0;overflow:hidden;clip-path:inset(50%);white-space:nowrap}';
function stage5Css() {
  if (document.getElementById('s5_css')) return;
  const st = document.createElement('style'); st.id = 's5_css'; st.textContent = STAGE5_CSS; document.head.appendChild(st);
}
// the colour for TEXT of a categorical colour: the same hue, darkened (dark
// mode: lightened) in 5 % steps until its contrast on the panel is 4.5 : 1
function textTone(hex) {
  const lum = (c) => { const [r, g, b] = c.map(v => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  const rgb = rgbOf(hex), back = lum(rgbOf(hollow));
  for (let k = 0; k <= 20; k++) {
    const c = rgb.map(v => Math.round(dark ? v + (255 - v) * 0.05 * k : v * (1 - 0.05 * k))), l = lum(c);
    if ((Math.max(l, back) + 0.05) / (Math.min(l, back) + 0.05) >= 4.5) return css(c);
  }
  return dark ? '#ffffff' : '#000000';
}
const primary = dark ? '#f0efec' : '#0b0b0b';
// a value as it is (tooltips), with at least the decimals the panel prints
const atLeast = (v, d) => { const t = precise(v), k = (t.split('.')[1] || '').length; return k < d ? fixedText(v, d) : t; };
const unitTail = (u) => u ? (u === '%' ? '%' : ' ' + u) : '';
// the spec's notes, in its order, each once (the head of the legend box)
const notesHead = (p) => (p.notes || []).filter((t, k, all) => all.indexOf(t) === k).map(t => '<span>' + esc(t) + '</span>');

// area: the parts of one whole over the periods, stacked from the bottom in
// list order. Every band is as thick as its value on the y scale (which starts
// at 0); straight segments join the real points and every boundary has a
// point at every period. The fill is translucent, the boundary line the same
// colour; the half-way stretch on both sides of a value that is not 公表 is striped.
const AREA_ALPHA = 0.45, AREA_GAP = 14;
function areaHatch(color) {
  const c = document.createElement('canvas'); c.width = c.height = 8;
  const g = c.getContext('2d'); g.strokeStyle = tint(color, 0.9); g.lineWidth = 2; g.beginPath();
  g.moveTo(-2, 8); g.lineTo(8, -2); g.moveTo(2, 12); g.lineTo(12, 2); g.stroke();
  return g.createPattern(c, 'repeat');
}
const areaBands = { id: 'areabands', beforeDatasetsDraw(c) {
  const x = c.ctx, a = c.chartArea, sets = c.data.datasets, y0 = c.scales.y.getPixelForValue(0);
  const pts = sets.map((_, i) => c.getDatasetMeta(i).data.map(el => ({ x: el.x, y: el.y })));
  x.save();
  sets.forEach((ds, i) => {
    const top = pts[i], low = i ? pts[i - 1] : top.map(q => ({ x: q.x, y: y0 })), n = top.length; if (!n) return;
    const band = () => { x.beginPath(); top.forEach((q, j) => { if (j) x.lineTo(q.x, q.y); else x.moveTo(q.x, q.y); });
      for (let j = n - 1; j >= 0; j--) x.lineTo(low[j].x, low[j].y); x.closePath(); };
    x.fillStyle = ds.band; band(); x.fill();
    ds.striped.forEach((on, j) => { if (!on) return;
      const l = j ? (top[j - 1].x + top[j].x) / 2 : top[j].x, r = j < n - 1 ? (top[j].x + top[j + 1].x) / 2 : top[j].x;
      x.save(); x.beginPath(); x.rect(l, a.top - 20, r - l, a.bottom - a.top + 40); x.clip();
      x.fillStyle = ds.hatch; band(); x.fill(); x.restore(); });
  });
  x.restore();
}};
// the room at the right for "name  value" (the value is never cut)
function areaSide(c) {
  const x = c.ctx, sets = c.data.datasets; x.save(); x.font = '11px sans-serif';
  const need = Math.max(...sets.map(ds => x.measureText(ds.label + '  ' + ds.shown).width));
  const least = Math.max(...sets.map(ds => x.measureText(String(ds.label).slice(0, 1) + '…  ' + ds.shown).width));
  x.restore();
  const cap = c.width < 520 ? c.width * 0.34 : Math.min(200, c.width * 0.26);
  return Math.ceil(Math.min(need, Math.max(cap, least))) + AREA_GAP + 4;
}
// "name  value" at the right end of each band, at the band's middle; labels
// that would touch are moved apart and tied to their band by a thin leader.
// The total of the parts above the stack at the first and the last period.
const areaLabels = { id: 'area', afterDatasetsDraw(c) {
  const x = c.ctx, a = c.chartArea, sets = c.data.datasets, gap = 14, out = { labels: [], totals: [] };
  const last = c.getDatasetMeta(0).data.length - 1, y0 = c.scales.y.getPixelForValue(0);
  const at = (i, j) => c.getDatasetMeta(i).data[j].getProps(['x', 'y'], true);
  x.save(); x.font = '11px sans-serif'; x.textAlign = 'left'; x.textBaseline = 'middle';
  const rows = sets.map((ds, i) => { const t = at(i, last), b = i ? at(i - 1, last).y : y0;
    return { ds, i, x: t.x, at: (t.y + b) / 2, y: (t.y + b) / 2 }; }).sort((p, q) => (p.at - q.at) || (q.i - p.i));
  rows.forEach((r, k) => { if (k && r.y < rows[k - 1].y + gap) r.y = rows[k - 1].y + gap; });
  for (let k = rows.length - 1; k >= 0; k--) {
    const lim = k === rows.length - 1 ? a.bottom + 4 : rows[k + 1].y - gap;
    if (rows[k].y > lim) rows[k].y = lim;
  }
  const tx = rows[0].x + AREA_GAP, room = c.width - tx - 2; let short = false;
  rows.forEach(r => {
    const tail = '  ' + r.ds.shown, t = cut(x, r.ds.label, tail, room), w = x.measureText(t).width, moved = Math.abs(r.y - r.at) > 3;
    if (t !== r.ds.label + tail) short = true;
    if (moved) { x.save(); x.globalAlpha = 0.7; x.strokeStyle = r.ds.tone; x.lineWidth = 0.8; x.beginPath();
      x.moveTo(r.x + 4, r.at); x.lineTo(tx - 3, r.y); x.stroke(); x.restore(); }
    x.fillStyle = r.ds.tone; x.fillText(t, tx, r.y);
    out.labels.push({ i: r.i, name: r.ds.label, text: t, at: r.at, moved, box: { l: tx, r: tx + w, t: r.y - 6.5, b: r.y + 6.5 } });
  });
  x.font = '600 11px sans-serif'; x.textBaseline = 'bottom'; x.lineJoin = 'round';
  out.totals = (last > 0 ? [last, 0] : [0]).map(j => {
    const q = at(sets.length - 1, j), t = c.data.$totals[j], w = x.measureText(t).width, b = q.y - 6;
    // (centred on the period where there is room: never on the axis, never on a band's label)
    const l = j ? Math.min(q.x + w / 2, q.x + AREA_GAP - 4) - w : Math.max(a.left + 2, q.x - w / 2);
    return { j, text: t, box: { l, r: l + w, t: b - 13, b } };
  });
  // (two long totals on a narrow chart: the first one goes above the last one)
  if (out.totals.length > 1) { const [e, f] = out.totals.map(o => o.box);
    if (f.r > e.l - 3 && f.b > e.t - 1 && f.t < e.b + 1) { f.b = e.t - 1; f.t = f.b - 13; } }
  out.totals.forEach(o => { x.strokeStyle = hollow; x.lineWidth = 3; x.strokeText(o.text, o.box.l, o.box.b);
    x.fillStyle = primary; x.fillText(o.text, o.box.l, o.box.b); });
  x.restore();
  c.$area = out;
  fullNames(c, short);
}};
// the period ticks the axis has room for at its real width: the first and the
// last period always, between them every k-th from the first (k as small as
// the widths of the texts allow, at most 8 or so); a tick that would touch the
// last one is left out. Texts never touch: AREA_TICK_GAP px stay between them.
const AREA_TICK_GAP = 6;
function areaTicks(axis, xs, text) {
  const n = xs.length, g = axis.ctx, w = axis.width, span = axis.max - axis.min;
  if (n < 2 || !g || !g.measureText || !(w > 0) || !(span > 0)) return;
  g.save(); g.font = Chart.defaults.font.size + 'px ' + Chart.defaults.font.family;
  const half = xs.map(v => g.measureText(String(text(v))).width / 2); g.restore();
  const at = (j) => (xs[j] - axis.min) / span * w, free = (i, j) => at(j) - half[j] - at(i) - half[i] >= AREA_TICK_GAP;
  for (let k = Math.ceil(n / 8); k < n; k++) {
    const idx = []; for (let j = 0; j < n - 1; j += k) idx.push(j);
    while (idx.length > 1 && !free(idx[idx.length - 1], n - 1)) idx.pop();
    idx.push(n - 1);
    if (idx.every((j, m) => !m || free(idx[m - 1], j))) { axis.ticks = idx.map(j => ({ value: xs[j] })); return; }
  }
  axis.ticks = [{ value: xs[0] }];                         // (not even two fit: the first period)
}
// the same numbers as text for a screen reader: every value and every total
function areaTable(p) {
  const text = (v) => fixedText(v, p.decimals), head = (p.part_of == null ? '' : String(p.part_of)) + (p.unit ? '（' + p.unit + '）' : '');
  let h = '<div class="s5v"><table><caption>' + esc(p.title) + (head ? ' ' + esc(head) : '') + '</caption><thead><tr><td></td>'
    + p.labels.map(l => '<th scope="col">' + esc(l) + '</th>').join('') + '</tr></thead><tbody>';
  p.series.forEach(s => { const fc = forecastOf(s);
    h += '<tr><th scope="row">' + esc(s.name) + '</th>' + s.values.map((v, j) => { const b = (s.basis || [])[j];
      const marks = (published(b) ? [] : [esc(b)]).concat(fc[j] ? ['予測'] : []);
      return '<td>' + text(v) + (marks.length ? '（' + marks.join('・') + '）' : '') + '</td>'; }).join('') + '</tr>';
  });
  return h + '</tbody><tfoot><tr><th scope="row">計</th>' + p.totals.map(v => '<td>' + text(v) + '</td>').join('') + '</tr></tfoot></table></div>';
}

// spread: one row per item (top to bottom in list order), one dot per source
// at its value, coloured by source. Nothing is computed: the thin grey line
// only joins the row's lowest and highest dot. The dot of the value the report
// uses has a ring; a value that is not 公表, or a forecast, is hollow. Dots
// that would sit on each other are set apart vertically inside the row (never
// sideways: x is the value), by the lane rule of the PNG; the row is as tall
// as its lanes need, and the canvas as tall as its rows.
const SPREAD_R = 5, SPREAD_RING = 3.5, SPREAD_GAP = 1.5, SPREAD_ROW = 54, SPREAD_HEAD = 18, SPREAD_TEXT = 13;
// the px around a dot's centre that it covers (the ring, for the chosen one)
const spreadRad = (q) => SPREAD_R + 1 + (q.chosen ? SPREAD_RING : 0);
// one row: how far each dot is moved up (+) or down (-) from the row's line,
// in px, so that no two dots overlap. The chosen dot (first) stays on the
// line; the others take the nearest free height, above before below, in the
// order of the sources — the lowest and the highest dot last, so that they
// end up on the outside of a pile, where their numbers have room.
function spreadLanes(xs, radii, first) {
  const lo = Math.min(...xs), hi = Math.max(...xs), rest = xs.map((_, i) => i).filter(i => i !== first);
  const ends = rest.filter(i => xs[i] === lo || xs[i] === hi);
  const order = (first == null ? [] : [first]).concat(rest.filter(i => !ends.includes(i)), ends), out = xs.map(() => 0), done = [];
  order.forEach(i => {
    const free = (off) => done.every(j => Math.hypot(xs[i] - xs[j], off - out[j]) >= radii[i] + radii[j] + SPREAD_GAP);
    for (let step = 0; step < 400; step++) {
      const off = step === 0 || free(step) ? step : -step;
      if (free(off)) { out[i] = off; break; }
    }
    done.push(i);
  });
  return out;
}
// the room beside the plot: the row names at the left (above the rows on a
// narrow chart), and on both sides a value label's width
function spreadSide(c) {
  const x = c.ctx, d = c.data.$spread; x.save(); x.font = '11px sans-serif';
  const vw = Math.ceil(Math.max(...d.texts.map(t => x.measureText(t).width)));
  x.font = '12px sans-serif';
  const above = c.width < 520, need = Math.max(...d.names.map(t => x.measureText(t).width));
  const nameW = above ? 0 : Math.ceil(Math.min(need, 220, c.width * 0.26));
  x.restore();
  return { above, vw, nameW, left: (above ? 0 : nameW + 10) + vw + 16, right: vw + 16 };
}
// the rows at the plot's width: every dot's lane, every row's band (a narrow
// chart: the name's line on top of it) and the height the canvas needs
function spreadRows(c) {
  const sx = c.scales.x, sy = c.scales.y, d = c.data.$spread, head = spreadSide(c).above ? SPREAD_HEAD : 0;
  const rows = d.names.map((_, i) => {
    const dots = []; c.data.datasets.forEach(ds => ds.data.forEach(q => { if (q.row === i) dots.push(q); }));
    dots.sort((p, q) => p.k - q.k);
    const rad = dots.map(spreadRad), first = dots.findIndex(q => q.chosen);
    const offs = spreadLanes(dots.map(q => sx.getPixelForValue(q.x)), rad, first < 0 ? null : first);
    // (a number has room above and below the outermost dot)
    const reach = Math.max(0, ...offs.map((off, j) => Math.abs(off) + rad[j]));
    return { dots, offs, h: head + 2 * Math.max(SPREAD_ROW / 2, reach + SPREAD_TEXT + 4) };
  });
  const total = rows.reduce((t, r) => t + r.h, 0), plot = sy.bottom - sy.top, f = plot > 0 ? plot / total : 1;
  let top = sy.top;
  rows.forEach(r => { const h = r.h * f;
    Object.assign(r, { top, bottom: top + h, cy: top + head + (h - head) / 2 }); top += h;
    // (the y scale only carries the pixel: the dot stands on its lane, the lane's px from the row's line)
    r.dots.forEach((q, j) => { q.dy = -r.offs[j]; q.y = sy.getValueForPixel(r.cy + q.dy); }); });
  return { head, rows: rows.map(r => ({ top: r.top, bottom: r.bottom, cy: r.cy })), need: Math.ceil(total + c.height - plot) };
}
function spreadLayout(c) {
  const x = c.ctx, a = c.chartArea, d = c.data.$spread, side = spreadSide(c), R = c.$rows;
  const out = { above: side.above, rows: R.rows, names: [], labels: [], dots: [], lines: [], short: false };
  c.data.datasets.forEach((ds, k) => c.getDatasetMeta(k).data.forEach((el, j) => { const q = ds.data[j], pt = el.getProps(['x', 'y'], true);
    out.dots.push({ row: q.row, k, v: q.x, x: pt.x, y: pt.y, dy: q.dy, chosen: q.chosen, open: q.open, text: q.text, color: ds.borderColor,
      rad: spreadRad(q) }); }));
  const hit = (b, o) => b.l < o.r + 2 && o.l < b.r + 2 && b.t < o.b + 1 && o.t < b.b + 1;
  // (how far a box is from a dot's centre)
  const far = (b, q) => Math.hypot(Math.max(b.l - q.x, 0, q.x - b.r), Math.max(b.t - q.y, 0, q.y - b.b));
  const least = a.left - side.vw - 14, most = c.width - 2, th = SPREAD_TEXT;
  x.save();
  d.names.forEach((name, i) => {
    const r = R.rows[i], cy = r.cy, row = out.dots.filter(q => q.row === i).sort((p, q) => (p.v - q.v) || (p.k - q.k));
    x.font = '12px sans-serif';
    const t = cut(x, name, '', side.above ? c.width - 4 : side.nameW), nw = x.measureText(t).width, ny = side.above ? r.top + 9 : cy;
    if (t !== name) out.short = true;
    out.names.push({ i, name, text: t, box: { l: 2, r: 2 + nw, t: ny - 7, b: ny + 7 } });
    if (!row.length) return;
    const lo = row[0], hi = row[row.length - 1], band = [r.top + (side.above ? R.head : 1), r.bottom - 1];
    if (row.length > 1) out.lines.push({ row: i, x0: lo.x, x1: hi.x, y: cy });
    const taken = [out.names[i].box].concat(lo.v !== hi.v ? [{ l: lo.x, r: hi.x, t: cy - 1, b: cy + 1 }] : []);
    x.font = '11px sans-serif';
    // one number for the dots of one value (sources that say the same share it): beside them, above or below
    // them (or one of them, where other dots stand between them) — where it is free, inside the row, and
    // nearer to its own dots than to any other dot of the row
    const put = (v, kind, sides) => {
      const own = row.filter(q => q.v === v).sort((p, q) => p.y - q.y), rest = row.filter(q => q.v !== v), w = x.measureText(own[0].text).width;
      const spots = (set) => {
        const l0 = Math.min(...set.map(q => q.x - q.rad)), r0 = Math.max(...set.map(q => q.x + q.rad));
        const t0 = Math.min(...set.map(q => q.y - q.rad)), b0 = Math.max(...set.map(q => q.y + q.rad)), my = (t0 + b0) / 2, mx = (l0 + r0) / 2;
        // (… beyond every dot that stands at its height)
        const level = row.filter(q => Math.abs(q.y - my) < q.rad + th / 2 + 1);
        return { right: [r0 + 3, my - th / 2], left: [l0 - 3 - w, my - th / 2],
          right2: [Math.max(r0, ...level.map(q => q.x + q.rad)) + 3, my - th / 2], left2: [Math.min(l0, ...level.map(q => q.x - q.rad)) - 3 - w, my - th / 2],
          above: [mx - w / 2, t0 - 2 - th], below: [mx - w / 2, b0 + 2], above_r: [l0, t0 - 2 - th], below_r: [l0, b0 + 2],
          above_l: [r0 - w, t0 - 2 - th], below_l: [r0 - w, b0 + 2] };
      };
      const sets = [own].concat(own.length > 1 ? own.map(q => [q]) : []).map(spots);
      const box = (at) => ({ l: at[0], r: at[0] + w, t: at[1], b: at[1] + th });
      const own1 = (b) => Math.min(...own.map(q => far(b, q))) < Math.min(Infinity, ...rest.map(q => far(b, q)));
      const clear = (b) => b.l >= least && b.r <= most && b.t >= band[0] && b.b <= band[1]
        && row.every(q => far(b, q) >= q.rad + 1) && !taken.some(o => hit(b, o)) && own1(b);
      let b = [].concat(...sides.map(name => sets.map(set => box(set[name])))).find(clear);
      if (!b) {
        if (kind === 'mid') return;                       // (a middle value is printed only where it is free)
        b = box(sets[sets.length - 1][sides[1]]);         // (never the case while the plot keeps its side room)
        const dx = Math.max(least - b.l, 0) - Math.max(b.r - most, 0); b.l += dx; b.r += dx;
      }
      out.labels.push({ row: i, k: own[0].k, kind, text: own[0].text, box: b }); taken.push(b);
    };
    const toRight = ['right', 'right2', 'above', 'below', 'above_r', 'below_r', 'left', 'left2', 'above_l', 'below_l'];
    const toLeft = ['left', 'left2', 'above', 'below', 'above_l', 'below_l', 'right', 'right2', 'above_r', 'below_r'];
    if (lo.v === hi.v) put(hi.v, row.length > 1 ? 'all' : 'hi', toRight);                 // (every source says the same: once)
    else {
      put(hi.v, 'hi', toRight); put(lo.v, 'lo', toLeft);
      // three dots with three values: the one between them too, above or below it, when it fits
      if (row.length === 3 && row[1].v !== lo.v && row[1].v !== hi.v) put(row[1].v, 'mid', ['above', 'below']);
    }
  });
  x.restore();
  return out;
}
const spreadMarks = { id: 'spread',
  // (after the layout, before the points are placed: the plot's width is known)
  afterLayout(c) { c.$rows = spreadRows(c); },
  // the canvas is as tall as its rows need at this width (never lower than the height the page gave it)
  afterUpdate(c) {
    const box = c.canvas && c.canvas.parentNode, R = c.$rows; if (!box || !box.style || !R || c.$fitting) return;
    if (c.$least == null) c.$least = parseFloat(box.style.height) || 0;
    const need = Math.max(c.$least, R.need);
    // (the rows depend on the width alone: a second pass at the same width changes nothing)
    if (Math.abs(need - c.height) < 1 || (c.$fit && c.$fit.w === c.width && c.$fit.n >= 3)) return;
    c.$fit = { w: c.width, n: c.$fit && c.$fit.w === c.width ? c.$fit.n + 1 : 1 };
    c.$fitting = true;
    try { box.style.height = need + 'px'; c.resize(); } finally { c.$fitting = false; }
  },
  beforeDatasetsDraw(c) {
    const x = c.ctx, a = c.chartArea, key = [c.width, c.height, a.left, a.right, a.bottom].join(' ');
    if (!c.$layout || c.$layout.key !== key) c.$layout = Object.assign(spreadLayout(c), { key });
    const L = c.$layout, side = spreadSide(c);
    x.save(); x.lineWidth = 1; x.strokeStyle = grid;
    L.rows.forEach(o => { const y = Math.round(o.cy) + 0.5; x.beginPath();
      x.moveTo(a.left - side.vw - 16, y); x.lineTo(a.right, y); x.stroke(); });
    x.lineWidth = 1.5; x.strokeStyle = ROLE.context;
    L.lines.forEach(o => { x.beginPath(); x.moveTo(o.x0, o.y); x.lineTo(o.x1, o.y); x.stroke(); });
    x.restore();
  },
  afterDatasetsDraw(c) {
    const x = c.ctx, L = c.$layout; if (!L) return;
    x.save(); x.lineWidth = 1.5;
    L.dots.forEach(q => { if (!q.chosen) return; x.strokeStyle = q.color; x.beginPath();
      x.arc(q.x, q.y, SPREAD_R + SPREAD_RING, 0, 2 * Math.PI); x.stroke(); });
    x.textAlign = 'left'; x.textBaseline = 'middle';
    x.font = '12px sans-serif'; x.fillStyle = label2;
    L.names.forEach(o => x.fillText(o.text, o.box.l, (o.box.t + o.box.b) / 2));
    // (a number reads on the row's line: the panel's colour around it)
    x.font = '11px sans-serif'; x.strokeStyle = hollow; x.lineWidth = 3; x.lineJoin = 'round';
    L.labels.forEach(o => { const y = (o.box.t + o.box.b) / 2; x.strokeText(o.text, o.box.l, y); x.fillText(o.text, o.box.l, y); });
    x.restore();
    c.$spread = L;
    fullNames(c, L.short);
  }
};
// the same numbers as text for a screen reader: rows x sources
function spreadTable(p) {
  let h = '<div class="s5v"><table><caption>' + esc(p.title) + (p.unit ? '（' + esc(p.unit) + '）' : '') + '</caption><thead><tr><td></td>'
    + p.series.map(s => '<th scope="col">' + esc(s.name) + '</th>').join('') + '</tr></thead><tbody>';
  const fc = p.series.map(forecastOf);
  p.labels.forEach((l, i) => {
    h += '<tr><th scope="row">' + esc(l) + '</th>' + p.series.map((s, k) => { const v = s.values[i], b = (s.basis || [])[i];
      if (!isNum(v)) return '<td>–</td>';
      const marks = (published(b) ? [] : [esc(b)]).concat(fc[k][i] ? ['予測'] : []);
      return '<td' + (p.chosen[i] === k ? ' data-chosen="1"' : '') + '>' + fixedText(v, p.decimals) + (marks.length ? '（' + marks.join('・') + '）' : '')
        + (p.chosen[i] === k ? ' ◎' : '') + '</td>'; }).join('') + '</tr>';
  });
  return h + '</tbody></table></div>';
}

function renderPanel1(p) {
  check1(p);
  if (p.form === 'heatmap') return heatmap(p);
  if (p.form === 'flow') return flow(p);
  const fmt = p.form === 'donut' ? (p.unit === '%' ? (v => v + '%') : num) : fmtOf(p);
  const options = { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } };
  const valueAxis = { beginAtZero: lineFromZero(p), grace: '5%', grid: { color: grid }, border: { display: false },
    title: { display: !!p.unit, text: p.unit } };
  let type = 'line', data, plugins = [], items = [], names = null, head = null;
  if (p.form === 'donut') {
    const s = p.series[0], fc = forecastOf(s), colors = p.labels.map((_, i) => CAT[i % CAT.length]);
    type = 'doughnut';
    data = { labels: p.labels, datasets: [{ label: s.name, data: s.values, fc, edge: colors, fmt,
      backgroundColor: fillFor(colors, s.basis || [], fc), borderColor: colors.map((col, i) => fc[i] ? col : hollow), borderWidth: 2 }] };
    options.cutout = '58%';
    plugins = [arcLabels, centerText];
    items = p.labels.map((l, i) => swatch(colors[i], l + ' ' + fmt(s.values[i])));
  } else if (p.form === 'slope') {
    data = { labels: p.labels, datasets: p.series.map((s, i) => Object.assign(
      lineSet(s, i, DIRECTION[s.direction], s.values, s.role === 'emphasis' ? 2.6 : 2, 5), { fmt, direction: s.direction })) };
    options.scales = { x: { type: 'category', offset: true, grid: { display: false } }, y: valueAxis };
    options.layout = { padding: { right: nameRoom } };
    plugins = [endLabels];
    // (listed only while a name is cut; the value tells same-coloured lines apart)
    names = ['<span>右端の値が大きい順：</span>'].concat(data.datasets.slice().sort((a, b) => b.data[1] - a.data[1])
      .map(d => swatch(d.borderColor, d.label + ' ' + fmt(d.data[1]))));
  } else if (p.form === 'line_period') {
    const colors = seriesColors(p), several = p.series.length > 1, r = p.x.length > 24 ? 3 : 5;
    data = { datasets: p.series.map((s, i) => lineSet(s, i, colors[i],
      s.values.map((v, j) => ({ x: p.x[j], y: isNum(v) ? v : null })), s.role === 'emphasis' && several ? 2.6 : 2, r)) };
    options.scales = { x: periodScale(p), y: valueAxis };
    options.plugins.tooltip = periodTitle(p);
    if (several) items = data.datasets.map(d => swatch(d.legendColor, d.label));
  } else if (p.form === 'ridge') {
    const colors = seriesColors(p);
    // one band per series, top to bottom in list order, every band on the
    // same range; the area is read from 0 (never from the band's bottom)
    data = { datasets: p.series.map((s, i) => Object.assign(
      lineSet(s, i, colors[i], s.values.map((v, j) => ({ x: p.x[j], y: isNum(v) ? v : null })), 2, 3),
      { yAxisID: 'y' + i, backgroundColor: tint(colors[i], 0.15), fill: p.fill ? { value: 0 } : false })) };
    options.scales = { x: periodScale(p) };
    // (stacked scales are laid out bottom-up: the last series is added first)
    // two ticks per band, the same on every band. The bands touch: when the
    // upper tick of one band and the lower tick of the band above would
    // print on each other, the upper text goes below its line and the lower
    // text above it (a two-line label with one empty line)
    const [lo, hi] = p.y_range, marks = twoTicks(lo, hi);
    const close = marks.length > 1 && (marks[0] - lo + hi - marks[1]) / (hi - lo) < 0.2;
    const tickText = v => !close ? num(v) : v === marks[0] ? [num(v), ''] : ['', num(v)];
    for (let i = p.series.length - 1; i >= 0; i--) options.scales['y' + i] = { stack: 'bands', stackWeight: 1, min: lo, max: hi,
      grid: { color: grid }, border: { display: false },
      afterBuildTicks: axis => { axis.ticks = marks.map(v => ({ value: v })); },
      ticks: { autoSkip: false, callback: tickText } };
    options.layout = { padding: { right: nameRoom } };
    options.plugins.tooltip = periodTitle(p);
    plugins = [bandNames];
    names = ['<span>帯は上から順：</span>'].concat(data.datasets.map(d => swatch(d.legendColor, d.label)));
    if (p.unit) items = ['<span>単位：' + esc(p.unit) + '</span>'];
  } else if (p.form === 'scatter' || p.form === 'bubble') {
    const [sx, sy] = p.series, fx = forecastOf(sx), fy = forecastOf(sy);
    const bub = p.form === 'bubble', sz = bub ? p.series[2] : { values: [] }, fz = forecastOf(sz);
    const em = p.labels.includes(p.emphasis) ? p.emphasis : null;
    // one point per entity; the emphasised one is drawn last (on top)
    // (bubbles: the largest first, so that a small one is never hidden; open when any of the three values is)
    const pts = p.labels.map((name, j) => ({ x: sx.values[j], y: sy.values[j], name: String(name), em: em !== null && name === em,
      color: em === null ? CAT[0] : name === em ? ROLE.emphasis : ROLE.context,
      open: fx[j] || fy[j] || !published((sx.basis || [])[j]) || !published((sy.basis || [])[j])
        || (bub && (fz[j] || !published((sz.basis || [])[j]))), size: sz.values[j] }))
      .sort((a, b) => (bub ? b.size - a.size : 0) || (a.em - b.em));
    type = 'scatter';
    data = { datasets: [{ label: p.title, data: pts, showLine: false, clip: false, pointStyle: 'circle',
      pointRadius: pts.map(q => q.em ? 6 : 5), pointHoverRadius: 7, pointBorderWidth: 1.5,
      pointBackgroundColor: pts.map(q => q.open ? hollow : q.color), pointBorderColor: pts.map(q => q.color),
      pointHoverBackgroundColor: pts.map(q => q.open ? hollow : q.color), pointHoverBorderColor: pts.map(q => q.color) }] };
    if (bub) {
      // translucent discs with a thin outline in the same colour; open = the outline alone, a little thicker
      const rOf = (w, q) => bubbleRmax(w) * bubbleShare(p, q.size), rad = ctx => ctx.raw ? rOf(ctx.chart.width, ctx.raw) : 3;
      const fill = pts.map(q => q.open ? 'rgba(0,0,0,0)' : tint(q.color, BUBBLE_ALPHA));
      Object.assign(data.datasets[0], { $bubble: rOf, pointRadius: rad, pointHoverRadius: ctx => rad(ctx) + 1,
        pointBorderWidth: pts.map(q => q.em ? 2 : q.open ? 1.8 : 1.2), pointBackgroundColor: fill, pointHoverBackgroundColor: fill });
    }
    // the ranges are the spec's, exactly; a zero line is drawn darker when the range crosses 0
    // (the axis titles are text above and below the canvas: render_html writes them, whole)
    const axis = (r) => ({ type: 'linear', min: r[0], max: r[1], border: { display: false },
      grid: { color: ctx => (r[0] < 0 && ctx.tick && ctx.tick.value === 0) ? ink : grid },
      ticks: { includeBounds: false, maxRotation: 0 }, title: { display: false } });
    options.scales = { x: axis(p.x_range), y: axis(p.y_range) };
    options.layout = { padding: { top: 6, right: 12 } };
    options.plugins.tooltip = { displayColors: false, callbacks: { title: its => its.length ? its[0].raw.name : '',
      label: it => { const text = bub ? preciseUnit : withUnit;
        return [(p.x_title == null ? '' : p.x_title + ': ') + text(it.raw.x, p.x_unit),
          (p.y_title == null ? '' : p.y_title + ': ') + text(it.raw.y, p.y_unit)]
          .concat(bub ? [(p.size_title == null ? '' : p.size_title + ': ') + text(it.raw.size, p.size_unit)] : []); } } };
    plugins = bub ? [bubbleKey, pointNames] : [pointNames];
    // (listed only while a name is cut on the plot)
    names = p.labels.map(l => pts.find(q => q.name === String(l))).map(q => swatch(q.color, q.name));
    if (bub) {
      stage4Css();
      const lg = document.getElementById('lg_' + p.id); if (lg && lg.style) lg.style.alignItems = 'center';
      const cv = document.getElementById('cv_' + p.id), w0 = cv && cv.parentNode ? cv.parentNode.clientWidth : null;
      data.$key = (R) => bubbleItems(p, R);
      ({ head, tail: items } = data.$key(bubbleRmax(w0 > 0 ? w0 : null)));
    }
  } else if (p.form === 'rank') {
    stage4Css();
    const colors = seriesColors(p), last = p.x.length - 1;
    // (the points shrink when the periods stand close together)
    const r = ctx => { const a = ctx.chart.chartArea; return a ? Math.max(1.5, Math.min(4.5, 0.32 * a.width / Math.max(1, last))) : 4.5; };
    // one line per series through (period, rank), a point at every period;
    // the emphasised series is thicker and drawn on top
    data = { datasets: p.series.map((s, i) => Object.assign(
      lineSet(s, i, colors[i], s.ranks.map((k, j) => ({ x: p.x[j], y: k })), s.role === 'emphasis' ? 3.2 : 2, r),
      { pointStyle: 'circle', clip: false, pointHoverRadius: ctx => r(ctx) + 1, vals: s.values, shown: [rankValue(p, s.values[0]), rankValue(p, s.values[last])] })) };
    // rank 1 at the top, one tick per rank and nothing between; the names
    // of the first period stand between the rank numbers and the plot
    const xs = periodScale(p), pad = last > 0 ? (p.x[last] - p.x[0]) * 0.03 : 0.5;
    Object.assign(xs, { min: p.x[0] - pad, max: p.x[last] + pad });
    xs.ticks.autoSkipPadding = 10;
    options.scales = { x: xs, y: { type: 'linear', position: 'left', weight: 1, reverse: true, min: 0.5, max: p.n + 0.5,
      border: { display: false }, grid: { color: grid, drawTicks: false },
      afterBuildTicks: axis => { axis.ticks = p.series.map((_, k) => ({ value: k + 1 })); },
      ticks: { autoSkip: false, padding: 4, callback: v => v + '位' } },
      // (an empty axis between the rank numbers and the plot: the room of the first period's labels)
      names: { type: 'linear', position: 'left', weight: 0, grid: { display: false }, border: { display: false },
        ticks: { display: false }, afterFit: axis => { axis.width = rankSide(axis.chart, 0).room; } } };
    options.layout = { padding: { right: ctx => rankSide(ctx.chart, 1).room } };
    const unit = p.unit ? (p.unit === '%' ? '%' : ' ' + p.unit) : '';
    const own = (v) => { const t = precise(v), d = (t.split('.')[1] || '').length; return d < p.decimals ? rankValue(p, v) : t; };
    options.plugins.tooltip = { callbacks: { title: () => '',
      label: it => it.dataset.label + ', ' + p.labels[it.dataIndex] + ': ' + own(it.dataset.vals[it.dataIndex]) + unit
        + '（' + it.raw.y + '位）' } };
    plugins = [rankLabels];
    // (listed only while a name is cut; the order tells same-coloured lines apart)
    names = ['<span>右端の順位が高い順：</span>'].concat(data.datasets.map(d => swatch(d.legendColor, d.label + ' ' + d.shown[1])));
    ({ head, tail: items } = rankItems(p));
    const hid = document.getElementById('rt_' + p.id); if (hid) hid.innerHTML = rankTable(p);
  } else if (p.form === 'area') {
    stage5Css();
    const last = p.x.length - 1, r = p.x.length > 12 ? 2 : 3, text = (v) => fixedText(v, p.decimals), unit = unitTail(p.unit);
    let striped = false;
    // one line per part through the top of its band (the y scale stacks them), a point at every period
    data = { datasets: p.series.map((s, i) => { const col = CAT[i % CAT.length], fc = forecastOf(s), basis = s.basis || [];
      const open = s.values.map((_, j) => fc[j] || !published(basis[j]));
      if (open.some(Boolean)) striped = true;
      return { label: s.name, data: s.values.map((v, j) => ({ x: p.x[j], y: v })), legendColor: col, borderColor: col, backgroundColor: col,
        borderWidth: 1.5, pointStyle: 'circle', pointRadius: r, pointHoverRadius: r + 1, pointBorderWidth: 1, pointBackgroundColor: col,
        pointBorderColor: col, tension: 0, showLine: true, spanGaps: false, fill: false, clip: false,
        band: tint(col, AREA_ALPHA), hatch: open.some(Boolean) ? areaHatch(col) : null, striped: open, tone: textTone(col),
        vals: s.values, basis, shown: text(s.values[last]) }; }), $totals: p.totals.map(text) };
    // (the last period stands near the right end: the labels start beside it)
    const xs = periodScale(p), pad = last > 0 ? (p.x[last] - p.x[0]) * 0.03 : 0.5;
    Object.assign(xs, { min: p.x[0] - pad, max: p.x[last] + pad });
    // (a period's text that is far too long is cut on the axis: the plot keeps its width; the tooltip and the table have it whole)
    const whole = xs.ticks.callback;
    xs.ticks.callback = v => { const t = String(whole(v)); return t.length > 14 ? t.slice(0, 13) + '…' : t; };
    // (… and the periods are thinned by what the plot's width holds, at every layout)
    const every = xs.afterBuildTicks;
    xs.afterBuildTicks = axis => { every(axis); areaTicks(axis, p.x, xs.ticks.callback); };
    xs.ticks.autoSkip = false;
    options.scales = { x: xs, y: { type: 'linear', stacked: true, min: 0, max: p.y_max, grid: { color: grid }, border: { display: false },
      ticks: { includeBounds: false }, title: { display: false },
      // (the numbers of the axis are never cut, however much room the labels at the right take)
      afterFit: axis => { const g = axis.ctx; g.save(); g.font = Chart.defaults.font.size + 'px ' + Chart.defaults.font.family;
        const w = Math.max(0, ...axis.ticks.map(t => g.measureText(String(t.label == null ? '' : t.label)).width)); g.restore();
        axis.width = Math.max(axis.width, Math.ceil(w) + 12); } } };
    options.layout = { padding: { top: ctx => ctx.chart.width < 520 ? 24 : 10, right: ctx => areaSide(ctx.chart) } };
    options.interaction = { mode: 'index', intersect: false };
    // per period: every part (top band first, as drawn) and the total
    options.plugins.tooltip = { itemSort: (u, v) => v.datasetIndex - u.datasetIndex, callbacks: {
      title: its => its.length ? p.labels[its[0].dataIndex] : '',
      label: it => { const b = it.dataset.basis[it.dataIndex];
        return it.dataset.label + ': ' + atLeast(it.dataset.vals[it.dataIndex], p.decimals) + unit + (published(b) ? '' : '（' + b + '）'); },
      footer: its => its.length ? '計: ' + atLeast(p.totals[its[0].dataIndex], p.decimals) + unit : '' } };
    plugins = [areaBands, areaLabels];
    // (listed only while a name is cut)
    names = ['<span>帯は下から順：</span>'].concat(data.datasets.map(d => swatch(d.legendColor, d.label + ' ' + d.shown)));
    head = notesHead(p);
    items = striped && !(p.notes || []).some(t => String(t).indexOf('斜線') === 0) ? ['<span>' + NOTE_STRIPE + '</span>'] : [];
    const hid = document.getElementById('rt_' + p.id); if (hid) hid.innerHTML = areaTable(p);
  } else if (p.form === 'spread') {
    stage5Css();
    const fcs = p.series.map(forecastOf), notes = p.notes || [], texts = [];
    type = 'scatter';
    // one dataset per source; its points in value order (they are passed as they are: the layout sets them apart)
    data = { datasets: p.series.map((s, k) => { const col = CAT[k % CAT.length], basis = s.basis || [], pts = [];
      s.values.forEach((v, i) => { if (!isNum(v)) return;
        pts.push({ x: v, y: i, row: i, k, dy: 0, chosen: p.chosen[i] === k, open: fcs[k][i] || !published(basis[i]), text: fixedText(v, p.decimals) });
        texts.push(fixedText(v, p.decimals)); });
      pts.sort((u, v) => (u.x - v.x) || (u.row - v.row));
      const fill = pts.map(q => q.open ? hollow : col);
      return { label: s.name, data: pts, legendColor: col, showLine: false, clip: false, pointStyle: 'circle', pointRadius: SPREAD_R,
        pointHoverRadius: SPREAD_R + 1, pointBorderWidth: 1.5, borderColor: col, backgroundColor: col, pointBackgroundColor: fill,
        pointBorderColor: col, pointHoverBackgroundColor: fill, pointHoverBorderColor: col }; }),
      $spread: { names: p.labels.map(l => String(l == null ? '' : l)), texts } };
    options.parsing = false;
    const r = p.x_range, n = p.labels.length;
    options.scales = { x: { type: 'linear', min: r[0], max: r[1], border: { display: false },
        grid: { color: ctx => (r[0] < 0 && ctx.tick && ctx.tick.value === 0) ? ink : grid },
        ticks: { includeBounds: false, maxRotation: 0 }, title: { display: false } },
      // (row i at y = i, the first row at the top; the axis itself is the room of the names)
      y: { type: 'linear', reverse: true, min: -0.5, max: n - 0.5, grid: { display: false }, border: { display: false },
        ticks: { display: false }, afterFit: axis => { axis.width = spreadSide(axis.chart).left; } } };
    options.layout = { padding: { top: 4, right: ctx => spreadSide(ctx.chart).right } };
    options.plugins.tooltip = { callbacks: { title: () => '',
      label: it => p.labels[it.raw.row] + ' — ' + it.dataset.label + ': ' + atLeast(it.raw.x, p.decimals) + unitTail(p.unit) } };
    plugins = [spreadMarks];
    // the legend: the spec's notes, the sources; the rows' full names while one is cut
    head = notesHead(p).concat(data.datasets.map(d => '<span><span class="sw" style="background:' + d.legendColor + ';border-radius:50%"></span>' + esc(d.label) + '</span>'));
    names = ['<span>行は上から順：</span>'].concat(data.$spread.names.map(t => '<span>' + esc(t) + '</span>'));
    if (p.series.some((s, k) => (s.basis || []).some((b, i) => isNum(s.values[i]) && !published(b) && !fcs[k][i])) && !notes.includes(NOTE_HOLLOW))
      items.push('<span>' + NOTE_HOLLOW + '</span>');
    if (p.series.some((s, k) => s.values.some((v, i) => isNum(v) && fcs[k][i])) && !notes.includes(NOTE_FORECAST)) items.push('<span>' + NOTE_FORECAST + '</span>');
    const hid = document.getElementById('rt_' + p.id); if (hid) hid.innerHTML = spreadTable(p);
  } else {
    throw new Error('この形式は描画できません（' + p.form + '）');
  }
  buildLegend1(p, head ? head.concat(items) : items, p.form !== 'donut');
  if (names) Object.assign(data, { $names: names, $items: items, $lg: 'lg_' + p.id });
  if (head) data.$head = head;
  const chart = new Chart(document.getElementById('cv_' + p.id), { type, data, options, plugins });
  chart.$unit = p.unit; chart.$center = p.center; chart.$zero = p.form === 'ridge' && p.y_range[0] < 0;
}
SPEC1.forEach(p => { try { renderPanel1(p); } catch (e) { console.error('panel ' + p.id, e); } });
