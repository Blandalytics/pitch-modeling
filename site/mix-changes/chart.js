/* A pitcher-season's pitch mix chart, as one SVG: the difference line with a mark at each change, the usage table and the
   usage of the types that moved. It is pitch_mix_charts.py's, by the same rules, so the two always agree. A phone gets the
   same parts in one column, and a narrow one less room beside the text. No text is under 20 units, which is 12px once the
   wide chart is 840px across, the tall one 360, or the narrow one 300. An image to share is the square one, which the page
   itself never shows. */
const MixChart = (() => {
  "use strict";
  // the Pitcher List Design System's pitch-* tokens; types it has none for take the nearest one's
  const COLOR = { FF: "#ff839b", SI: "#ffc277", FC: "#c59c9c", SL: "#ce66ff", ST: "#ffaaf7", CU: "#2a98ff", KC: "#2a98ff", CS: "#2a98ff",
    SV: "#2a98ff", CH: "#6de95d", FS: "#83d6ff", FO: "#78e0ae", SC: "#90c890", KN: "#a0a0a0", "": "#a0a0a0" };
  const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
  const ORDER = ["1st", "2nd", "3rd"]; // the changes, as the table names them: its mixes start before the marks' dates
  const LEAST = 100, WINDOW = 200;   // pitch_mix.py's: pitches to judge a mix by, and of the rolling usage
  const MOVED = 10, FEWEST = 2, LISTED = 3; // pitch_mix_charts.py's: points moved to be charted, types charted at least, and usage to be listed

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const day = (mmdd) => `${MONTHS[+mmdd.slice(0, 2) - 1]} ${+mmdd.slice(2)}`;
  const short = (mmdd) => `${+mmdd.slice(0, 2)}/${+mmdd.slice(2)}`;
  const thousands = (n) => Number(n).toLocaleString("en-US");
  const near = (v) => Math.round(v * 10) / 10;

  // ---------- a season's record, and what the chart takes from it ----------
  // rec: build.py's record, with id, name and season. types: [[code, name]]
  function read(rec, types, step) {
    const n = rec.pitches.length, T = types.length;
    const k = Uint8Array.from(rec.pitches, (c) => c.charCodeAt(0) - 97);
    const run = Array.from({ length: T }, () => new Uint16Array(n + 1)); // run[type][i]: how many of the first i pitches
    for (let t = 0; t < T; t++) for (let i = 0; i < n; i++) run[t][i + 1] = run[t][i] + (k[i] === t);
    const usage = (a, b) => run.map((r) => (100 * (r[b] - r[a])) / (b - a));
    const ends = []; // pitches thrown through each outing
    rec.outings.reduce((sum, x) => (ends.push(sum + x), sum + x), 0);
    const outing = (pitch) => ends.findIndex((e) => e >= pitch), date = (g) => rec.dates.slice(4 * g, 4 * g + 4);
    const all = rec.last && rec.last.reduce((a, b) => a + b, 0), last = rec.last && rec.last.map((v) => (100 * v) / all);
    const found = rec.found.map(([hit, start, at]) => ({ hit, start, at: at / 10, date: date(outing(hit)) }));

    // the line, a run of [pitch, difference] between the marks and the gaps
    const lines = [];
    let part = [], next = 0;
    const cut = () => { if (part.length) lines.push(part); part = []; };
    const mark = (upto) => { while (next < found.length && found[next].hit <= upto) { part.push([found[next].hit, found[next].at]); next++; cut(); } };
    rec.line.forEach((v, i) => {
      const at = (i + 1) * step;
      mark(at);
      if (v === null) cut(); else if (!found.some((f) => f.hit === at)) part.push([at, v / 10]);
    });
    mark(n);
    cut();

    // the table's mixes, by pitch_mix_charts.py's rules
    const year = rec.season, old = last && (!found.length || found[0].start < WINDOW);
    let mixes, names, head;
    if (found.length > 1 || (found.length && !old)) {
      const at = found.map((f) => f.start);
      mixes = [old ? last : usage(0, at[0]), ...at.map((a, i) => usage(a, at[i + 1] ?? n))];
      names = found.length > 1 ? [old ? String(year - 1) : "Before", ...found.map((_, i) => ORDER[i] || `${i + 1}th`)] : ["Before", "Since"];
      head = found.length > 1 ? "Usage Since Each Change" : "Usage Before and Since Change";
    } else if (old) [mixes, names, head] = [[last, usage(0, n)], [String(year - 1), String(year)], "Usage by Season"];
    else [mixes, names, head] = [[usage(0, n)], ["Usage"], `Usage in ${year}`];
    const whole = mixes.map((m) => m.map(Math.round)), moves = whole.slice(1).map((m, i) => m.map((v, t) => v - whole[i][t]));
    const end = mixes.length - 1, listed = types.map((_, t) => t).filter((t) => Math.max(...mixes.map((m) => m[t])) >= LISTED)
      .sort((a, b) => mixes[0][a] - mixes[end][a] - (mixes[0][b] - mixes[end][b]) || mixes[end][b] - mixes[end][a]);

    // rolling usage of the types that moved
    let charted = [], rolling = [];
    if (moves.length) {
      const most = (t) => Math.max(...mixes.slice(1).map((m, i) => Math.abs(m[t] - mixes[i][t])));
      charted = listed.filter((t) => moves.some((m) => Math.abs(m[t]) > MOVED));
      charted.push(...listed.filter((t) => !charted.includes(t)).sort((a, b) => most(b) - most(a)).slice(0, Math.max(0, FEWEST - charted.length)));
      const at = [];
      for (let e = last ? 0 : LEAST; e < n; e += 5) at.push(e);
      if (n >= LEAST || last) at.push(n);
      rolling = at.map((e) => {
        const a = Math.max(0, e - WINDOW), fill = last ? WINDOW - (e - a) : 0;
        return [e, charted.map((t) => (100 * (run[t][e] - run[t][a]) + fill * (last ? last[t] : 0)) / (e - a + fill))];
      });
    }
    // a later change in the season is measured from an earlier one, so only a lone change is from last season's mix throughout
    const from = old && found.length === 1 ? year - 1 : "Earlier";
    return { ...rec, n, from, found, lines, mixes, names, head, whole, moves, listed, charted, rolling, types, ends, date, outing };
  }

  // ---------- the drawing ----------
  const LAYOUTS = {
    wide: { W: 1400, H: 800, left: 45, right: 1355, name: [66, 43], sub: 107, title: 164, plot: [90, 212, 923, 676], table: [987, 164], logo: [1075, 32, 280], foot: 772, columns: [1190, 1270, 1355], row: 36.5 },
    square: { W: 1000, H: 1000, left: 40, right: 960, name: [70, 46], sub: 112, title: 170, plot: [92, 200, 960, 528], table: [40, 648], logo: [690, 34, 270], foot: 972, columns: [298, 380, 474], from: 238, row: 34, room: 232, usage: [592, 671, 960, 872] },
    tall: { W: 600, left: 22, right: 578, name: [50, 38], sub: 86, title: 140, plot: [72, 172, 578, 480], table: [22, 604], columns: [370, 470, 578], from: 270, row: 38 },
    narrow: { W: 500, left: 16, right: 484, name: [50, 36], sub: 86, title: 140, plot: [68, 172, 484, 480], table: [16, 604], columns: [290, 380, 484], from: 236, row: 38 },
  };
  const text = (cls, x, y, words, more = "") => `<text class="${cls}" x="${near(x)}" y="${near(y)}"${more}>${esc(words)}</text>`;
  const path = (points) => points.map(([x, y], i) => `${i ? "L" : "M"}${near(x)} ${near(y)}`).join("");
  const STYLE = `
.mix-chart { display: block; background: #292c42; }
.mix-chart text { font-family: "DM Sans", system-ui, sans-serif; font-weight: 400; font-size: 20px; fill: #c3c8d9; }
.mix-chart .ground { fill: #292c42; }
.mix-chart .name, .mix-chart .title, .mix-chart .type, .mix-chart .big, .mix-chart .flag { font-weight: 700; fill: #fefefe; }
.mix-chart .title { font-size: 22px; }
.mix-chart .flag { font-size: 24px; }
.mix-chart .type, .mix-chart .big, .mix-chart .small { font-size: 21px; }
.mix-chart .sub, .mix-chart .foot, .mix-chart .col { fill: #a4aaca; }
.mix-chart .sub { font-size: 24px; font-weight: 500; }
.mix-chart .col { font-weight: 500; }
.mix-chart .r { text-anchor: end; } .mix-chart .m { text-anchor: middle; }
.mix-chart .grid { stroke: #3a3e58; stroke-width: 1.4; }
.mix-chart .cutoff { stroke: #c3c8d9; stroke-width: 2; stroke-dasharray: 12 8; }
.mix-chart .line { fill: none; stroke: #00d4ff; stroke-width: 4; stroke-linecap: round; stroke-linejoin: round; }
.mix-chart .usage { fill: none; stroke-width: 2.8; stroke-linejoin: round; }
.mix-chart .changed { stroke: #f0605f; stroke-width: 4; opacity: .8; }
.mix-chart .diamond { fill: #f0605f; stroke: #292c42; stroke-width: 3; }
.mix-chart .behind { fill: #292c42; }
.mix-chart .hit { fill: transparent; }
.mix-chart .cross { stroke: #ffffff80; stroke-width: 1.5; }`;

  const marks = (n) => { const by = n < 1250 ? 250 : 500, out = []; for (let m = 0; m <= n; m += by) out.push(m); return out; };
  // an axis pair: rules and labels. few: every other mark on the x axis, where it is narrow
  function axes([x0, y0, x1, y1], end, top, by, n, few) {
    const X = (v) => x0 + ((x1 - x0) * v) / end, Y = (v) => y1 - ((y1 - y0) * v) / top;
    let out = "";
    for (let t = 0; t <= top + 1e-9; t += by) out += `<line class="grid" x1="${x0}" x2="${x1}" y1="${near(Y(t))}" y2="${near(Y(t))}"/>` + text("r", x0 - 9, Y(t) + 7, `${t}%`);
    marks(n).filter((_, i) => !few || i % 2 === 0).forEach((m) => { const s = thousands(m); out += text("m", Math.min(X(m), x1 + 10 - 5.8 * s.length), y1 + 28, s); }); // the last one stays on the page
    out += text("m", (x0 + x1) / 2, y1 + 58, "Pitches Thrown");
    return { X, Y, out };
  }

  function svg(d, { layout = "wide", logo = "", more = "", line = 22.5 } = {}) {
    const L = LAYOUTS[layout], tall = !L.H, end = d.n * 1.015;
    const several = d.mixes.length > 2, [tx, ty] = L.table, row0 = ty + 80;
    const row = tall ? L.row : Math.min(L.row, (L.room || 256) / Math.max(1, d.listed.length - 1)); // closer together past eight types
    const listEnd = row0 + row * (d.listed.length - 1);
    // the usage chart takes what the table leaves of the wide one, and has a height of its own in the tall one
    const small = d.charted.length ? L.usage || [tx + 50, listEnd + 66, L.right, tall ? listEnd + 316 : L.plot[3]] : null;
    const H = L.H || (small ? small[3] + 146 : listEnd + 100);
    let body = `<rect class="ground" width="${L.W}" height="${H}"/>`;
    body += text("name", L.left, L.name[0], d.name, ` style="font-size:${L.name[1]}px"`);
    body += text("sub", L.left, L.sub, `Pitch Mix Change${d.found.length > 1 ? "s" : ""}, ${d.season}`);
    const mark = L.logo || [L.left, H - 60, 200];
    if (logo) body += `<image href="${logo}" x="${mark[0]}" y="${mark[1]}" width="${mark[2]}" height="${near(mark[2] * 0.205)}" preserveAspectRatio="xMinYMid meet"/>`;
    body += text("foot r", L.right, L.foot || H - 30, "Data: MLB Statcast");

    // the line
    body += text("title", L.left, L.title, `% Difference from ${d.from} Mix`);
    const [x0, y0, x1, y1] = L.plot, across = (pitch) => x0 + ((x1 - x0) * pitch) / end;
    // A change's label goes left of its mark when it would run off the right, or into the next one's; where that isn't free,
    // on the other side, or with a shorter date, or as a last resort over a mark and under the labels already there.
    const bars = d.found.map((f) => [across(f.hit) - 3, y0, across(f.hit) + 3, y1]), placed = [];
    const labels = d.found.map((f, i) => {
      const x = across(f.hit), crowded = d.found[i + 1] && d.found[i + 1].hit - f.hit < 0.34 * end, left = f.hit > 0.75 * end || crowded;
      const spot = ([s, flip, down]) => { const wide = Math.max(98, s.length * 10.8) + 8, from = flip ? x - 9 - wide : x + 9, up = y0 - 2 + 54 * down; return [from, up, from + wide, up + 50]; };
      const free = ([l, t, r, u], others) => l >= x0 && r <= (tall || L.usage ? L.right : tx - 10) && !others.some((o) => l < o[2] && r > o[0] && t < o[3] && u > o[1]);
      const dates = [day(f.date), short(f.date)], both = [left, !left];
      const beside = dates.flatMap((s) => both.map((flip) => [s, flip, 0])), over = [0, 1, 2].flatMap((down) => both.map((flip) => [dates[1], flip, down]));
      const pick = beside.find((o) => free(spot(o), [...bars, ...placed])) || over.find((o) => free(spot(o), placed)) || beside[0];
      const [l, t, r, u] = spot(pick);
      placed.push([l - 16, t, r + 16, u]);
      return { x, date: pick[0], flip: pick[1], down: pick[2], box: spot(pick) };
    });
    // the line stays under the labels, however many deep they are
    const deep = Math.max(0, ...labels.map((l) => l.down)), room = deep ? 1 - (54 * (deep + 1) + 12) / (y1 - y0) : 0.85;
    const peak = Math.max(0, ...d.lines.flat().map((p) => p[1])), top = Math.max(30, Math.ceil(peak / room / 5) * 5);
    const a = axes(L.plot, end, top, top > 60 ? 20 : 10, d.n, layout === "narrow" && marks(d.n).length > 5);
    body += a.out + `<line class="cutoff" x1="${x0}" x2="${x1}" y1="${near(a.Y(line))}" y2="${near(a.Y(line))}"/>`;
    d.found.forEach((f) => { body += `<line class="changed" x1="${near(a.X(f.hit))}" x2="${near(a.X(f.hit))}" y1="${y0}" y2="${y1}"/>`; });
    if (d.lines.length) d.lines.forEach((p) => { body += `<path class="line" d="${path(p.map(([x, y]) => [a.X(x), a.Y(y)]))}"/>`; });
    else body += text("m", (x0 + x1) / 2, (y0 + y1) / 2, "Too Few Pitches for an Earlier Mix");
    labels.forEach(({ x, date, flip, box }, i) => {
      const y = a.Y(d.found[i].at), at = x + (flip ? -13 : 13);
      body += `<rect class="behind" x="${near(box[0])}" y="${near(box[1])}" width="${near(box[2] - box[0])}" height="50"/>`
        + text(`flag${flip ? " r" : ""}`, at, box[1] + 20, "Changed") + text(`date${flip ? " r" : ""}`, at, box[1] + 44, date)
        + `<path class="diamond" d="M${near(x)} ${near(y - 12)}l12 12l-12 12l-12 -12z"/>`;
    });

    // the table
    body += text("title", tx, ty, d.head);
    const from = L.from || L.columns[0];
    const cols = d.mixes.length === 2 ? L.columns : d.mixes.map((_, i) => (d.mixes.length > 1 ? from + ((L.columns[2] - from) * i) / (d.mixes.length - 1) : L.columns[2]));
    [...d.names, ...(d.mixes.length === 2 ? ["Change"] : [])].forEach((s, i) => { body += text("col r", cols[i], ty + 40, s); });
    d.listed.forEach((t, i) => {
      const y = row0 + row * i;
      body += `<text class="type" x="${tx}" y="${near(y)}" style="fill:${COLOR[d.types[t][0]]}">${esc(d.types[t][1])}</text>`;
      d.whole.forEach((m, j) => {
        const big = d.whole.length === 1 || (several && j && Math.abs(d.moves[j - 1][t]) > MOVED);
        body += text(`${big ? "big" : "small"} r`, cols[j], y, `${m[t]}%`);
      });
      if (d.mixes.length === 2) { const v = d.moves[0][t]; body += text("big r", L.columns[2], y, v ? `${v > 0 ? "+" : "\u2212"}${Math.abs(v)}` : "0"); }
    });

    // rolling usage
    let b = null;
    if (small) {
      const high = Math.max(...d.rolling.flatMap((p) => p[1])), by = high > 30 ? 20 : 10, roof = by * Math.ceil((high + 1) / by);
      b = axes(small, end, roof, by, d.n, layout !== "tall" && marks(d.n).length > 5);
      body += text("title", small[0] - 52, small[1] - 23, "Significant Type Changes") + b.out;
      d.charted.forEach((t, i) => { body += `<path class="usage" style="stroke:${COLOR[d.types[t][0]]}" d="${path(d.rolling.map(([e, v]) => [b.X(e), b.Y(v[i])]))}"/>`; });
      d.found.forEach((f) => { body += `<line class="changed" x1="${near(b.X(f.hit))}" x2="${near(b.X(f.hit))}" y1="${near(small[1])}" y2="${near(small[3])}"/>`; });
    }
    const hit = (box, kind) => (box ? `<rect class="hit" data-plot="${kind}" x="${box[0]}" y="${near(box[1])}" width="${box[2] - box[0]}" height="${near(box[3] - box[1])}"/>` : "");
    const said = d.found.length ? `Mix changed ${d.found.map((f) => `${day(f.date)}, at pitch ${thousands(f.hit)}`).join("; ")}` : "No change found";
    return { W: L.W, H, boxes: { line: L.plot, usage: small }, end,
      markup: `<svg class="mix-chart" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${L.W} ${near(H)}" role="img" aria-label="${esc(`${d.name}, ${d.season}. ${said}.`)}"><style>${more}${STYLE}</style>${body}`
        + hit(L.plot, "line") + hit(small, "usage") + `<g class="over"></g></svg>` };
  }

  // ---------- the chart as an image ----------
  const FONT = "https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,700&display=swap";
  const inline = (url) => fetch(url).then((r) => { if (!r.ok) throw new Error(`${r.status} ${url}`); return r.blob(); })
    .then((b) => new Promise((done, fail) => { const f = new FileReader(); f.onload = () => done(f.result); f.onerror = fail; f.readAsDataURL(b); }));
  let kept; // the font and the logo, fetched once: an SVG drawn to a canvas loads nothing itself
  function assets(logo) {
    kept ||= Promise.all([
      fetch(FONT).then((r) => r.text()).then(async (css) => {
        const urls = [...new Set(css.match(/https:[^)"']+/g) || [])], data = await Promise.all(urls.map(inline));
        return urls.reduce((c, u, i) => c.replaceAll(u, data[i]), css);
      }).catch(() => ""),
      inline(logo),
    ]).catch((e) => { kept = null; throw e; });
    return kept;
  }
  // a PNG of the square chart, whichever one the page shows: 2000 by 2000
  async function png(d, { logo, line }) {
    const [more, mark] = await assets(logo), { W, H, markup } = svg(d, { layout: "square", logo: mark, more, line });
    const url = URL.createObjectURL(new Blob([markup.replace("<svg ", `<svg width="${W}" height="${H}" `)], { type: "image/svg+xml;charset=utf-8" }));
    try {
      const img = new Image();
      await new Promise((done, fail) => { img.onload = done; img.onerror = () => fail(new Error("the chart didn't draw")); img.src = url; });
      const c = document.createElement("canvas");
      [c.width, c.height] = [2 * W, 2 * H];
      c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
      return await new Promise((done, fail) => c.toBlob((b) => (b ? done(b) : fail(new Error("no image"))), "image/png"));
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  return { read, svg, png, COLOR, day, short };
})();
