// Drawing for Hitter Heatmaps: hitter_charts.py's single chart (Blandalytics/pitch-modeling) on a
// canvas. The bands and Tanaka contours are Batted Ball Charts', the header's layout Swing Profiles',
// and the frame the PLV Hitter Heatmaps': the pitcher's view, 40 by 54 inches up from the ground.
// Everything around the maps is the Pitcher List Design System's: its tokens and type, the legend
// and source above the maps, and no footer. The Python's charts keep their own.
// Everything is laid out from the width the chart is shown at, and no text goes under 12 px, so a
// phone gets a chart drawn for it rather than a small copy. All four values go two by two, as on the
// Python's sheet, or one goes alone, as on its single chart.
(() => {
  "use strict";

  const VALUES = [
    { key: "aggression", name: "Aggression", unit: "Swings", digits: 1 },
    { key: "decisions", name: "Decisions", unit: "Runs", digits: 2 },
    { key: "contact", name: "Contact", unit: "Runs", digits: 2 },
    { key: "power", name: "Power", unit: "Runs", digits: 2 },
  ];

  // ---- the scheme (batted-balls/chart.js) ------------------------------------------------------
  const LEVELS = [-9, -7, -5, -3, -1, 1, 3, 5, 7, 9];
  const BANDS = ["#2369bd", "#4678bc", "#7896c1", "#a7b6ce", "#d4d8e2", "#faf5f4",
    "#eacfcd", "#d8a3a0", "#c67875", "#b34d4e", "#a9373b"];
  const STEPS = ["#2369bd", "#5b84bd", "#87a0c4", "#afbcd1", "#d9dce5", "#faf5f5",
    "#ecd3d2", "#dcacaa", "#cc8582", "#bc605e", "#a9373b"];
  const LIGHT = [-Math.SQRT1_2, -Math.SQRT1_2];
  const TANAKA = { lit: 0.7, shade: 0.45, width: 1.4, base: 0.3 };
  // ---- the design system's tokens, by name -------------------------------------------------------
  const GROUND = ["#1f213a", "#3a3a58"];                                // gradient-chart-bg, corner to corner
  const FRAME = "#385c911a", OUTLINE = "#ffffff21";                     // chart-process-plus-frame-border, overlay-white-13
  const NAME = "#73efff", HEADING = "#ffc277", BODY = "#ebeae7";        // brand-cyan-header, brand-amber, body-text
  const LOW = "#98b3de", HIGH = "#f08a8a";                              // blue-200, red-300
  const FONT = '"DM Sans", "Segoe UI", "DejaVu Sans", sans-serif';      // display: headings and labels
  const DATA = '"Work Sans", "Segoe UI", "DejaVu Sans", sans-serif';    // text: data and meta lines
  const MIN_TEXT = 12, SHEET = 1132;  // px

  // ---- the frame, in inches --------------------------------------------------------------------
  const HALF = 20, TALL = 54, ZONE = 8.5, INSET = 1.5, STANDS = 17.1;
  const PLATE = [[-8.5, 1], [-8.25, 2], [0, 3], [8.25, 2], [8.5, 1]];
  const NX = 135, NZ = 181;                       // the grid drawn, hitter_charts.py's
  // the maps come as cubic B-spline coefficients over the frame, in this many intervals (build.py)
  const CELLS = { aggression: [10, 14], decisions: [10, 14], contact: [10, 14], power: [8, 11] };

  // the four splines that reach each of `count` even steps of the frame, and their weights there
  function splines(cells, count) {
    return Array.from({ length: count }, (_, j) => {
      const u = j * cells / (count - 1), i = Math.min(Math.floor(u), cells - 1), f = u - i;
      return [i, [(1 - f) ** 3 / 6, (3 * f ** 3 - 6 * f * f + 4) / 6, (-3 * f ** 3 + 3 * f * f + 3 * f + 1) / 6, f ** 3 / 6]];
    });
  }

  // a map's coefficients -> its values on the drawn grid, in LEVELS' units
  function field({ value, step, coefs }) {
    const [nx, nz] = CELLS[value], wide = nx + 3, X = splines(nx, NX), Z = splines(nz, NZ);
    const rows = new Float64Array((nz + 3) * NX), out = new Float64Array(NZ * NX);
    for (let r = 0; r < nz + 3; r++) X.forEach(([i, w], x) => {
      for (let k = 0; k < 4; k++) rows[r * NX + x] += w[k] * coefs[r * wide + i + k] * step;
    });
    Z.forEach(([i, w], z) => {
      for (let x = 0; x < NX; x++) for (let k = 0; k < 4; k++) out[z * NX + x] += w[k] * rows[(i + k) * NX + x];
    });
    return out;
  }

  // one hitter-side's record of the season's .bin file (its layout is in build.py)
  function parse(buffer) {
    const d = new DataView(buffer), rec = { zone: [0, 2].map((o) => d.getUint16(o, true) / 100), total: [], maps: [] };
    let at = 28;
    VALUES.forEach(({ key }, i) => {
      const n = (CELLS[key][0] + 3) * (CELLS[key][1] + 3);
      rec.total.push(d.getInt16(4 + 2 * i, true) / 100);
      rec.maps.push({ value: key, step: d.getFloat32(12 + 4 * i, true), coefs: new Int8Array(buffer, at, n) });
      at += n;
    });
    return rec;
  }

  // -0.61 with a true minus, and never -0.00
  function signed(v, digits) {
    const s = Math.abs(v).toFixed(digits);
    return Number(s) === 0 ? `+${s}` : (v < 0 ? "−" : "+") + s;
  }

  const WORDMARK_URL = "/pitcher-cards/PitcherList_Stats_watermark_with_logo.webp";
  let wordmarkPromise = null;
  function loadWordmark() {
    if (!wordmarkPromise) {
      wordmarkPromise = fetch(WORDMARK_URL).then((r) => (r.ok ? r.blob() : Promise.reject(new Error(`HTTP ${r.status}`))))
        .then((b) => createImageBitmap(b)).catch(() => { wordmarkPromise = null; return null; });
    }
    return wordmarkPromise;
  }
  async function ensureFonts() {
    if (!document.fonts) return;
    try {
      await Promise.all([`400 40px ${FONT}`, `700 40px ${FONT}`, `400 40px ${DATA}`].map((f) => document.fonts.load(f)));
    } catch { /* the fallback face draws instead */ }
  }

  // Where everything goes for `cols` by `rows` maps, `w` px wide. Sizes are the Python's, scaled from
  // its single chart's 1048 px (its sheet is drawn at one size, SHEET), with floors that keep them
  // readable; the heights follow the text. The header scales with the width on both.
  function layout(w, cols, rows) {
    const h = w / 1048, k = cols > 1 ? w / SHEET : h, at = (px, least = MIN_TEXT) => Math.max(least, px * k);
    const side = Math.max(14, 44 * k), across = 44 * k, per = (w - 2 * side - (cols - 1) * across) / cols / (2 * HALF);
    const f = { name: Math.max(18, 40 * h), line: Math.max(MIN_TEXT, 25.5 * h), title: at(38.9, 17), total: at(25), ends: at(22), mid: at(18), source: at(20) };
    const y = {};
    y.name = 0.25 * w / 8 + 0.762 * f.name;
    y.line = y.name + Math.max(38 * h, 1.5 * f.line);
    const bar = Math.max(50 * k, 2.4 * f.ends), end = 3.8 * f.ends, pill = 7.6 * f.source;
    y.bar = y.line + Math.max(44 * k, 18);
    // the legend's steps: to the right of the source, with its two ends named
    const cell = Math.min(46 * k, (w - 2 * side - pill - 2 * end - 12) / STEPS.length), inside = cell >= 2.3 * f.mid;
    y.title = y.bar + bar + (inside ? 0 : 1.2 * f.mid) + Math.max(72 * k, 1.9 * f.title);
    y.total = y.title + Math.max(37 * k, 1.55 * f.total);
    y.top = y.total + Math.max(17 * k, 0.85 * f.total);
    // from one row of maps to the next: room for the titles between
    const down = TALL * per + Math.max(118 * k, y.top - y.title + 1.5 * f.title);
    y.bottom = y.top + (rows - 1) * down + TALL * per;
    return { w, k, side, per, f, y, across: 2 * HALF * per + across, down, bar, end, pill, cell, inside, height: Math.ceil(y.bottom + side) };
  }

  // view: {name, season, side: "L"|"R", zone: [bottom, top], charts: rows of {value: a VALUES key,
  // total, map: one of parse()'s}}
  function draw(canvas, view, w, scale, wordmark) {
    const L = layout(w, view.charts[0].length, view.charts.length), { side, f, y } = L;
    canvas.width = Math.round(w * scale); canvas.height = Math.round(L.height * scale);
    const ctx = canvas.getContext("2d");
    ctx.scale(scale, scale);
    // 135deg, as CSS draws it: the line runs through the middle, and its ends reach the corners
    const reach = (w + L.height) / 4, ground = ctx.createLinearGradient(w / 2 - reach, L.height / 2 - reach, w / 2 + reach, L.height / 2 + reach);
    GROUND.forEach((c, i) => ground.addColorStop(i, c));
    ctx.fillStyle = ground;
    ctx.fillRect(0, 0, w, L.height);
    ctx.strokeStyle = FRAME; ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, w - 1, L.height - 1);

    const text = (s, x, base, size, { weight = 400, colour = BODY, ha = "center", fit = 0, face = FONT } = {}) => {
      ctx.font = `${weight} ${size}px ${face}`;
      const wide = ctx.measureText(s).width;
      if (fit && wide > fit) ctx.font = `${weight} ${Math.max(MIN_TEXT, size * fit / wide)}px ${face}`;
      ctx.fillStyle = colour; ctx.textAlign = ha; ctx.textBaseline = "alphabetic";
      ctx.fillText(s, x, base);
    };

    // the header
    const mark = 0.25 * w, room = w - 2 * side - mark - 12;
    text(view.name, side, y.name, f.name, { weight: 700, colour: NAME, ha: "left", fit: room });
    text(`${view.season} Hitter Process Map, as ${view.side}HB`, side, y.line, f.line, { face: DATA, ha: "left", fit: room });
    if (wordmark) ctx.drawImage(wordmark, w - side - mark, 0.3 * w / 8, mark, mark * wordmark.height / wordmark.width);
    view.charts.forEach((row, r) => row.forEach((c, i) => panel(ctx, text, view, c, L, side + i * L.across, r * L.down)));

    // the source, then the legend: its steps between their two ends, on the right
    const middle = y.bar + L.bar / 2, right = w - side, start = right - L.end - STEPS.length * L.cell;
    ctx.strokeStyle = OUTLINE; ctx.lineWidth = Math.max(1, 1.5 * L.k);
    ctx.beginPath();
    ctx.roundRect(side, middle - 0.95 * f.source, L.pill, 1.9 * f.source, 0.4 * f.source);
    ctx.stroke();
    text("MLB Statcast", side + L.pill / 2, middle + 0.34 * f.source, f.source, { face: DATA });
    STEPS.forEach((c, i) => {
      ctx.fillStyle = c;
      ctx.fillRect(start + i * L.cell, y.bar, L.cell + (i < STEPS.length - 1 ? 0.5 : 0), L.bar);
    });
    const lines = (rows, x, size, colour) => rows.forEach((s, i) =>
      text(s, x, middle + 0.35 * size + (i - (rows.length - 1) / 2) * 1.08 * size, size, { weight: 700, colour }));
    lines(["Less/", "Fewer"], start - L.end / 2, f.ends, LOW);
    lines(["More"], right - L.end / 2, f.ends, HIGH);
    const centre = start + STEPS.length * L.cell / 2;
    if (L.inside) lines(["MLB", "Avg"], centre, f.mid, "black");
    else text("MLB Avg", centre, y.bar + L.bar + 1.2 * f.mid, f.mid, { weight: 700 });   // no room in its step: under it
    return L;
  }

  // one map under its title, its left edge at `left`, `down` px below the first row
  function panel(ctx, text, view, chart, L, left, down) {
    const { per, f, y } = L, top0 = y.top + down, middle = left + HALF * per, cols = view.charts[0].length;
    const what = VALUES.find((v) => v.key === chart.value);
    text(what.name, middle, y.title + down, f.title, { weight: 700, colour: HEADING });
    const total = `${signed(chart.total, what.digits)} ${what.unit}`;
    text(`${total} ${cols > 1 && L.w < 420 ? "/" : "per"} 100 Pitches`, middle, y.total + down, f.total, { face: DATA });

    // the map: the pitcher's view, so the catcher's right is on the left
    const px = (inches) => left + (HALF - inches) * per, py = (inches) => top0 + (TALL - inches) * per;
    const values = field(chart.map);
    // d3 puts sample i at coordinate i + 0.5
    const cx = (c) => px(-HALF + (c - 0.5) * 2 * HALF / (NX - 1)), cy = (c) => py((c - 0.5) * TALL / (NZ - 1));
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top0, 2 * HALF * per, TALL * per);
    ctx.clip();
    ctx.fillStyle = BANDS[0];
    ctx.fillRect(left, top0, 2 * HALF * per, TALL * per);
    const rings = d3.contours().size([NX, NZ]).thresholds(LEVELS)(values);
    rings.forEach((multi, i) => {
      ctx.fillStyle = BANDS[i + 1];
      ctx.beginPath();
      for (const polygon of multi.coordinates) for (const ring of polygon) {
        ring.forEach(([a, b], j) => { if (j) ctx.lineTo(cx(a), cy(b)); else ctx.moveTo(cx(a), cy(b)); });
        ctx.closePath();
      }
      ctx.fill("evenodd");
    });
    tanaka(ctx, rings, values, cx, cy, cols > 1 ? 1.5 * L.k : Math.max(0.6, L.k));

    // the zone in thirds, the plate, and the side the hitter stands on
    const [bot, top] = [view.zone[0] + INSET, view.zone[1] - INSET];
    ctx.strokeStyle = "black"; ctx.lineJoin = "miter"; ctx.lineCap = "butt";
    const path = (points, close, width) => {
      ctx.lineWidth = width * per;
      ctx.beginPath();
      points.forEach(([a, b], i) => { if (i) ctx.lineTo(px(a), py(b)); else ctx.moveTo(px(a), py(b)); });
      if (close) ctx.closePath();
      ctx.stroke();
    };
    for (const i of [1, 2]) {
      const across = -ZONE + i * 2 * ZONE / 3, up = bot + i * (top - bot) / 3;
      path([[across, bot], [across, top]], false, 0.22);
      path([[-ZONE, up], [ZONE, up]], false, 0.22);
    }
    path([[-ZONE, bot], [-ZONE, top], [ZONE, top], [ZONE, bot]], true, 0.43);
    path(PLATE, true, 0.22);
    const lefty = view.side === "L", size = Math.max(MIN_TEXT, 3 * per);
    ctx.save();
    ctx.translate(px(lefty ? STANDS : -STANDS), py((bot + top) / 2));
    ctx.rotate(lefty ? Math.PI / 2 : -Math.PI / 2);
    ctx.font = `400 ${size}px ${FONT}`;
    const half = ctx.measureText("Stands Here").width / 2 + 0.2 * size;
    ctx.fillStyle = "rgba(255,255,255,0.5)";
    ctx.beginPath();
    ctx.roundRect(-half, -0.7 * size, 2 * half, 1.4 * size, 0.2 * size);
    ctx.fill();
    text("Stands Here", 0, 0.34 * size, size, { colour: "black" });
    ctx.restore();
    ctx.restore();
  }

  // the illuminated edges: each is stroked white where its downhill side faces the light and black
  // where it faces away, thinning as it turns parallel to it
  function tanaka(ctx, rings, values, cx, cy, weight) {
    const sample = (gx, gy) => {  // bilinear, in d3's coordinates
      const x = Math.min(Math.max(gx - 0.5, 0), NX - 1), z = Math.min(Math.max(gy - 0.5, 0), NZ - 1);
      const x0 = Math.floor(x), z0 = Math.floor(z), x1 = Math.min(x0 + 1, NX - 1), z1 = Math.min(z0 + 1, NZ - 1);
      const fx = x - x0, fz = z - z0;
      return values[z0 * NX + x0] * (1 - fx) * (1 - fz) + values[z0 * NX + x1] * fx * (1 - fz)
           + values[z1 * NX + x0] * (1 - fx) * fz + values[z1 * NX + x1] * fx * fz;
    };
    ctx.lineCap = "butt";  // round ends would overlap, and show as dots
    for (const multi of rings) for (const polygon of multi.coordinates) for (const ring of polygon) {
      for (let i = 1; i < ring.length; i++) {
        const [ax, ay] = ring[i - 1], [bx, by] = ring[i];
        let nx = -(by - ay), ny = bx - ax;
        const len = Math.hypot(nx, ny);
        if (len < 1e-9) continue;
        nx /= len; ny /= len;
        const mx = (ax + bx) / 2, my = (ay + by) / 2;
        if (sample(mx + nx * 0.5, my + ny * 0.5) > sample(mx - nx * 0.5, my - ny * 0.5)) { nx = -nx; ny = -ny; }
        const d = -nx * LIGHT[0] - ny * LIGHT[1], a = Math.abs(d);  // both grid axes run against the screen's
        if (a < 0.05) continue;
        ctx.strokeStyle = d > 0 ? `rgba(255,255,255,${(TANAKA.lit * a).toFixed(3)})` : `rgba(0,0,0,${(TANAKA.shade * a).toFixed(3)})`;
        ctx.lineWidth = (TANAKA.base + TANAKA.width * a) * weight;
        ctx.beginPath();
        ctx.moveTo(cx(ax), cy(ay));
        ctx.lineTo(cx(bx), cy(by));
        ctx.stroke();
      }
    }
  }

  async function render(canvas, view, w, scale) {
    await ensureFonts();
    const wordmark = await loadWordmark();
    return draw(canvas, view, w, scale, wordmark);
  }

  window.HitterHeatmaps = { VALUES, parse, field, signed, render, SHEET, NX, NZ };
})();
