// chartkit stage-1 forms (enhanced only): donut, slope, line_period, ridge;
// stage-2 forms: scatter (canvas) and heatmap (a table built in the page).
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
  if ((p.form === 'line_period' || p.form === 'ridge') && (!Array.isArray(p.x) || p.x.length !== n || !p.x.every(isNum))) bad('x');
  if (p.form === 'ridge' && (!Array.isArray(p.y_range) || p.y_range.length !== 2 || !p.y_range.every(isNum)
      || !(p.y_range[0] < p.y_range[1]) || typeof p.fill !== 'boolean')) bad('y_range / fill');
  const range = (r, flat) => Array.isArray(r) && r.length === 2 && r.every(isNum) && (r[0] < r[1] || (flat && r[0] === r[1]));
  if (p.form === 'scatter') {
    if (p.series.length !== 2 || !n || !p.series.every(s => s.values.every(isNum))) bad('values');
    if (!range(p.x_range) || !range(p.y_range)) bad('x_range / y_range');
  }
  if (p.form === 'heatmap') {
    if (!n || !p.series.every(s => s.values.every(v => v == null || isNum(v)))) bad('values');
    if (!range(p.v_range, true) || typeof p.diverging !== 'boolean' || ![0, 1, 2].includes(p.decimals)) bad('v_range / diverging / decimals');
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

// legend box: series items (when the form has them), the encoding notes,
// then the spec's notes verbatim
function buildLegend1(p, items, lineLike) {
  if (p.form === 'scatter') return scatterLegend(p, items);
  const lg = document.getElementById('lg_' + p.id); if (!lg) return;
  const fc = p.series.map(forecastOf);
  if (p.series.some((s, i) => (s.basis || []).some((b, j) => !published(b) && !fc[i][j])))
    items.push('<span>' + (lineLike ? NOTE_HOLLOW : NOTE_STRIPE) + '</span>');
  if (fc.some(f => f.some(Boolean))) items.push('<span>' + NOTE_FORECAST + '</span>');
  (p.notes || []).forEach(t => items.push('<span>' + esc(t) + '</span>'));
  lg.innerHTML = items.join('');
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
  const lg = document.getElementById(d.$lg); if (lg) lg.innerHTML = (on ? d.$names : []).concat(d.$items).join('');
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
  lg.innerHTML = items.join('');
}
// scatter: every point carries its entity name. A name goes to the first free
// place around its point: right, left, above, below, the corners, then step
// by step further out. Free = inside the plot, on no other name, on no other
// point, on no leader (and no leader runs across a name). A name next to its point (and nearer to it than to any
// other point) needs nothing more; one further away is tied to its point by a
// thin leader. A name with no free place anywhere is not drawn on the plot:
// the full names are then listed in the legend box (as for a cut name).
const AROUND = [[1, 0], [-1, 0], [0, -1], [0, 1], [1, -1], [1, 1], [-1, -1], [-1, 1]].map(([dx, dy]) => [dx / Math.hypot(dx, dy), dy / Math.hypot(dx, dy)]);
// (further out a ring has more places: the 8 first, then the directions between them)
const ring = (n) => AROUND.concat(Array.from({ length: n }, (_, k) => [Math.cos(2 * k * Math.PI / n), Math.sin(2 * k * Math.PI / n)]).filter((_, k) => k % (n / 8)));
const RINGS = { 8: AROUND, 16: ring(16), 32: ring(32), 64: ring(64) };
const cover = (a, b) => Math.max(0, Math.min(a.r, b.r) - Math.max(a.l, b.l)) * Math.max(0, Math.min(a.b, b.b) - Math.max(a.t, b.t));
const NEAR = 16;
function placeNames(c) {
  const x = c.ctx, a = c.chartArea, ds = c.data.datasets[0], h = 13;
  const pts = c.getDatasetMeta(0).data.map((el, k) => Object.assign(el.getProps(['x', 'y'], true), { d: ds.data[k] }));
  const marks = pts.map(q => ({ l: q.x - 7, r: q.x + 7, t: q.y - 7, b: q.y + 7 }));
  const room = Math.max(48, Math.round((a.right - a.left) * 0.42)), right = c.width - 2;
  const far = Math.hypot(right - a.left, a.bottom), grow = (b) => ({ l: b.l - 1, r: b.r + 1, t: b.t - 1, b: b.b + 1 });
  const inside = (b, d) => d[0] > b.l && d[0] < b.r && d[1] > b.t && d[1] < b.b;
  const gap = (b, q) => Math.hypot(Math.max(b.l - q.x, 0, q.x - b.r), Math.max(b.t - q.y, 0, q.y - b.b));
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
        const cx = q.x + ux * g + sx * w / 2, cy = q.y + uy * g + sy * h / 2;
        const box = { l: cx - w / 2, r: cx + w / 2, t: cy - h / 2, b: cy + h / 2 }, wide = grow(box);
        if (box.l < a.left + 1 || box.r > right || box.t < 1 || box.b > a.bottom - 1) continue;
        if (placed.some(o => o.box && cover(wide, o.box) > 0) || marks.some((o, i) => i !== k && cover(wide, o) > 0)) continue;
        if (dots.some(d => inside(wide, d))) continue;
        const dist = gap(box, q);
        let line = null, way = [];
        if (dist > NEAR) {
          // the leader: from the point's edge to the nearest spot of the name, across no other name
          const ex = Math.max(box.l, Math.min(q.x, box.r)), ey = Math.max(box.t, Math.min(q.y, box.b));
          const vx = (ex - q.x) / dist, vy = (ey - q.y) / dist;
          line = [q.x + vx * 7, q.y + vy * 7, ex - vx * 2, ey - vy * 2];
          for (let d = 7; d < dist - 1; d += 2) way.push([q.x + vx * d, q.y + vy * d]);
          if (way.some(d => placed.some(o => o.box && inside(o.box, d)))) continue;
        } else if (pts.some((o, i) => i !== k && gap(box, o) <= dist + 2)) continue;   // (it would read as the other point's name)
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

function renderPanel1(p) {
  check1(p);
  if (p.form === 'heatmap') return heatmap(p);
  const fmt = p.form === 'donut' ? (p.unit === '%' ? (v => v + '%') : num) : fmtOf(p);
  const options = { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } };
  const valueAxis = { beginAtZero: lineFromZero(p), grace: '5%', grid: { color: grid }, border: { display: false },
    title: { display: !!p.unit, text: p.unit } };
  let type = 'line', data, plugins = [], items = [], names = null;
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
  } else if (p.form === 'scatter') {
    const [sx, sy] = p.series, fx = forecastOf(sx), fy = forecastOf(sy);
    const em = p.labels.includes(p.emphasis) ? p.emphasis : null;
    // one point per entity; the emphasised one is drawn last (on top)
    const pts = p.labels.map((name, j) => ({ x: sx.values[j], y: sy.values[j], name: String(name), em: em !== null && name === em,
      color: em === null ? CAT[0] : name === em ? ROLE.emphasis : ROLE.context,
      open: fx[j] || fy[j] || !published((sx.basis || [])[j]) || !published((sy.basis || [])[j]) }))
      .sort((a, b) => a.em - b.em);
    type = 'scatter';
    data = { datasets: [{ label: p.title, data: pts, showLine: false, clip: false, pointStyle: 'circle',
      pointRadius: pts.map(q => q.em ? 6 : 5), pointHoverRadius: 7, pointBorderWidth: 1.5,
      pointBackgroundColor: pts.map(q => q.open ? hollow : q.color), pointBorderColor: pts.map(q => q.color),
      pointHoverBackgroundColor: pts.map(q => q.open ? hollow : q.color), pointHoverBorderColor: pts.map(q => q.color) }] };
    // the ranges are the spec's, exactly; a zero line is drawn darker when the range crosses 0
    // (the axis titles are text above and below the canvas: render_html writes them, whole)
    const axis = (r) => ({ type: 'linear', min: r[0], max: r[1], border: { display: false },
      grid: { color: ctx => (r[0] < 0 && ctx.tick && ctx.tick.value === 0) ? ink : grid },
      ticks: { includeBounds: false, maxRotation: 0 }, title: { display: false } });
    options.scales = { x: axis(p.x_range), y: axis(p.y_range) };
    options.layout = { padding: { top: 6, right: 12 } };
    options.plugins.tooltip = { displayColors: false, callbacks: { title: its => its.length ? its[0].raw.name : '',
      label: it => [(p.x_title == null ? '' : p.x_title + ': ') + withUnit(it.raw.x, p.x_unit),
        (p.y_title == null ? '' : p.y_title + ': ') + withUnit(it.raw.y, p.y_unit)] } };
    plugins = [pointNames];
    // (listed only while a name is cut on the plot)
    names = p.labels.map(l => pts.find(q => q.name === String(l))).map(q => swatch(q.color, q.name));
  } else {
    throw new Error('この形式は描画できません（' + p.form + '）');
  }
  buildLegend1(p, items, p.form !== 'donut');
  if (names) Object.assign(data, { $names: names, $items: items, $lg: 'lg_' + p.id });
  const chart = new Chart(document.getElementById('cv_' + p.id), { type, data, options, plugins });
  chart.$unit = p.unit; chart.$center = p.center; chart.$zero = p.form === 'ridge' && p.y_range[0] < 0;
}
SPEC1.forEach(p => { try { renderPanel1(p); } catch (e) { console.error('panel ' + p.id, e); } });
