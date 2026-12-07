// chartkit stage-1 forms (enhanced only): donut, slope, line_period, ridge.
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
// slope: the value at the left end, "name value" at the right end; labels
// that would touch are moved apart (none is left out)
const endLabels = { id: 'ends', afterDatasetsDraw(c) {
  const x = c.ctx, area = c.chartArea, gap = 14; x.save(); x.font = '11px sans-serif'; x.textBaseline = 'middle';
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
      const t = side ? cut(x, r.ds.label, ' ' + r.ds.fmt(r.ds.data[1]), c.width - r.x - 12) : r.text;
      x.fillText(t, r.x + (side ? 10 : -10), r.y);
    });
  }); x.restore();
}};
// ridge: the series name at the right of its band (never on the line), the zero line
const bandNames = { id: 'bands', afterDatasetsDraw(c) {
  const x = c.ctx, area = c.chartArea; x.save(); x.textBaseline = 'middle'; x.textAlign = 'left';
  c.data.datasets.forEach((ds, i) => { const sc = c.scales['y' + i];
    if (c.$zero) { const y0 = sc.getPixelForValue(0); x.strokeStyle = grid; x.lineWidth = 1; x.beginPath();
      x.moveTo(area.left, y0); x.lineTo(area.right, y0); x.stroke(); }
    x.font = (ds.role === 'emphasis' ? '600 ' : '') + '12px sans-serif'; x.fillStyle = ds.borderColor;
    x.fillText(cut(x, ds.label, '', c.width - area.right - 10), area.right + 8, (sc.top + sc.bottom) / 2);
  }); x.restore();
}};

function renderPanel1(p) {
  check1(p);
  const fmt = p.form === 'donut' ? (p.unit === '%' ? (v => v + '%') : num) : fmtOf(p);
  const options = { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } };
  const valueAxis = { beginAtZero: lineFromZero(p), grace: '5%', grid: { color: grid }, border: { display: false },
    title: { display: !!p.unit, text: p.unit } };
  let type = 'line', data, plugins = [], items = [];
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
    // two ticks per band, the upper one clear of the band above
    const [lo, hi] = p.y_range, twoTicks = axis => {
      const t = axis.ticks.filter(k => k.value <= hi - 0.15 * (hi - lo));
      axis.ticks = t.length > 2 ? [t[0], t[t.length - 1]] : t; };
    for (let i = p.series.length - 1; i >= 0; i--) options.scales['y' + i] = { stack: 'bands', stackWeight: 1, min: lo, max: hi,
      grid: { color: grid }, border: { display: false }, afterBuildTicks: twoTicks,
      ticks: { includeBounds: false, maxTicksLimit: 4, callback: v => num(v) } };
    options.layout = { padding: { right: nameRoom } };
    options.plugins.tooltip = periodTitle(p);
    plugins = [bandNames];
    if (p.unit) items = ['<span>単位：' + esc(p.unit) + '</span>'];
  } else {
    throw new Error('この形式は描画できません（' + p.form + '）');
  }
  const chart = new Chart(document.getElementById('cv_' + p.id), { type, data, options, plugins });
  chart.$unit = p.unit; chart.$center = p.center; chart.$zero = p.form === 'ridge' && p.y_range[0] < 0;
  buildLegend1(p, items, p.form !== 'donut');
}
SPEC1.forEach(p => { try { renderPanel1(p); } catch (e) { console.error('panel ' + p.id, e); } });
