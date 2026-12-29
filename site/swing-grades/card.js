/* The Swing Grades card, as one SVG: Swing Models across the top, then a box for each part of the swing. It is laid out
   as the pitcher cards are (blandalytics.com/pitcher-cards): their 1500 by 2000 page, header, ruled boxes with the title
   in a gap in the top edge, and gray labels over large values. A phone gets the same boxes in one column, so that its
   text stays readable. No text is under 30 units, which is 12px once the wide card is 600px across, or the tall one 300. */
const Card = (() => {
  const { W: FW, TRAITS, FIGURES } = Charts;
  const LEFT = 15, BOX = 735, TALL = 687; // the page's margin, and a part's box
  const LAYOUTS = { // name: its line, its largest size, and that size times its letters. key: its line, its size, the length of a sample, and where each starts.
    // grade: a grade's name's size and line under the box's top, and its number's. columns: the first grade's middle, how far to the next, and half a sign's width
    wide: { W: 1500, H: 2000, name: [130, 150, 1230], bio: 188, key: [254, 30, 44, [322, 554, 868, 1050]], logo: [1035, 67, 435], models: [300, 526], grade: [32, 73, 100, 176], columns: [162, 294, 18], rows: [567, 1295], across: 2 },
    tall: { W: 750, H: 3478, name: [118, 120, 1110], bio: 190, key: [268, 27, 32, [41, 211, 456, 592]], logo: [445, 152, 290], models: [314, 504], grade: [27, 71, 60, 138], columns: [87, 145, 12], rows: [550, 1287, 2024, 2761], across: 1 },
  };
  LAYOUTS.one = { ...LAYOUTS.tall, H: 1267, rows: [550] }; // the tall one down to its first box, for an image of a single part
  const SCALE = (BOX - 51) / FW; // a figure's size in its box

  const KEYS = { "MLB Avg": 3.98, "90% of Hitters": 6.74, "Better": 2.923, "Worse": 2.997 }; // the key's words' widths, over their size: held to these, as titles are
  const NAMES = { "Contact+": 4.41, "Power+": 3.456, "Path+": 2.684, "Bat-to-Ball+": 5.94, "Swing+": 3.39 }; // the grades, and their names' widths likewise
  const GRADES = Object.keys(NAMES);
  const PLUS = (r) => `M${-r} 0H${r}M0 ${-r}V${r}`, ARROW = (r) => `M${-r} 0H${r}M${r * 0.3} ${-r * 0.7}L${r} 0L${r * 0.3} ${r * 0.7}`;
  const SIGNS = [PLUS, ARROW, PLUS, ARROW]; // between them: Contact and Power make Path, and Path and Bat-to-Ball make Swing
  const STEPS = ["f", "d", "c", "b", "a", "top"]; // low to high, named for the pitcher cards' letters whose colors these take; top is A+
  const RATES = [ // good: which way helps the hitter
    { name: "Whiff%", good: -1, say: (v) => `${(Math.abs(v) / 10).toFixed(1)}%` },
    { name: "BAcon", good: 1, say: (v) => (Math.abs(v) / 1000).toFixed(3).replace("0.", ".") },
    { name: "HR/BBE", good: 1, say: (v) => `${(Math.abs(v) / 10).toFixed(1)}%` },
  ];
  // The titles' widths at their size, and the widths of what a callout's value can hold, in em: DM Sans Bold's
  const TITLES = { "Swing Models": 262, "Bat Speed": 193, "Attack Direction": 307, "Attack Angle": 243, "Swing Tilt": 181 };
  const ADVANCE = { 0: 0.694, 1: 0.318, 2: 0.539, 3: 0.567, 4: 0.621, 5: 0.563, 6: 0.593, 7: 0.528, 8: 0.59, 9: 0.593, ".": 0.236, "%": 0.887 };

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const text = (cls, x, y, words, more = "") => `<text class="${cls}" x="${x}" y="${y}"${more}>${esc(words)}</text>`;
  const triangle = (x, y, up) => `<path d="${up ? `M${x} ${y + 11}l13 -22 13 22Z` : `M${x} ${y - 11}l13 22 13 -22Z`}"/>`;

  // A frame open around each title ([middle, title]), with a rule down at each of `splits`. One path, so nothing doubles up.
  // A title is held to its gap's width, for a browser that is sent another cut of the font.
  function box(right, [y1, y2], titles, splits = []) {
    const gaps = titles.map(([x, s]) => `H${x - TITLES[s] / 2 - 20}M${x + TITLES[s] / 2 + 20} ${y1}`).join("");
    return `<path class="frame" d="M${LEFT} ${y1}${gaps}H${right}V${y2}H${LEFT}V${y1}${splits.map((x) => `M${x} ${y1}V${y2}`).join("")}"/>`
      + titles.map(([x, s]) => text("title", x, y1 + 14, s, ` textLength="${TITLES[s]}"`)).join("");
  }

  // What one part of the swing adds to each rate, in tenths of a percentage point. Within 0.25 of none either way, which
  // is EVEN tenths, it is neither better nor worse: white, with an arrow unless it prints as zero.
  const EVEN = 2;
  const effects = (adds) => RATES.map((R, i) => {
    const up = adds[i] > 0, side = Math.abs(adds[i]) <= EVEN ? "even" : up === R.good > 0 ? "better" : "worse";
    return { name: R.name, say: R.say(adds[i]), none: !adds[i], up, side };
  });

  function header(L, h, season, logo) {
    const [y, most, fit] = L.name, [x, top, wide] = L.logo, [k, size, long, at] = L.key;
    const label = (x, words) => text("key", x + size * 0.4, k, words, ` font-size="${size}" textLength="${(KEYS[words] * size).toFixed(1)}"`);
    return text("name", 45, y, h.name, ` font-size="${Math.min(most, fit / [...h.name].length).toFixed(1)}"`)
      + `<image href="${logo}" x="${x}" y="${top}" width="${wide}" height="${(wide * 178 / 928).toFixed(1)}"/>` + text("bio", 48, L.bio, `${h.bats}HB - ${season}`)
      + `<path class="mean" d="M${at[0]} ${k - 10}h${long}"/>` + label(at[0] + long, "MLB Avg")
      + `<rect class="band" x="${at[1]}" y="${k - 22}" width="${long}" height="24" rx="4"/>` + label(at[1] + long, "90% of Hitters")
      + `<g class="better">${triangle(at[2], k - 10, true)}${label(at[2] + 26, "Better")}</g>`
      + `<g class="worse">${triangle(at[3], k - 10, false)}${label(at[3] + 26, "Worse")}</g>`;
  }

  // grades: each of GRADES' value and which of STEPS it is on
  function models(L, grades) {
    const [y1, y2] = L.models, [size, y, big, yBig] = L.grade, [first, next, r] = L.columns, right = L.W - LEFT;
    return `<g class="tip" data-tip="models" role="img" tabindex="0" aria-label="Swing Models: ${grades.map((g, i) => `${GRADES[i]} ${g.value}`).join(", ")}.">`
      + `<rect class="hit" x="${LEFT}" y="${y1}" width="${right - LEFT}" height="${y2 - y1}"/>`
      + grades.map((g, i) => text("model", first + next * i, y1 + y, GRADES[i], ` font-size="${size}" textLength="${(NAMES[GRADES[i]] * size).toFixed(1)}"`)
        + text(`grade grade-${STEPS[g.step]}`, first + next * i, y1 + yBig, g.value, ` font-size="${big}"`)
        + (i ? `<path class="sign" transform="translate(${first + next * (i - 0.5)} ${y1 + yBig - big * 0.35})" stroke-width="${r / 3}" d="${SIGNS[i - 1](r)}"/>` : "")).join("") + "</g>"
      + box(right, [y1, y2], [[L.W / 2, "Swing Models"]]);
  }

  function callout(T, adds, x1, y) {
    const list = effects(adds), wide = BOX / 3;
    const words = list.map((e) => (e.none ? `${e.name} no change` : `${e.name} ${e.up ? "up" : "down"} ${e.say}, ${e.side === "even" ? "about even" : e.side}`)).join("; ");
    return `<g class="tip" data-tip="callout" data-trait="${T.key}" role="img" tabindex="0" aria-label="${T.name}: ${words}.">`
      + `<rect class="hit" x="${x1}" y="${y - 40}" width="${BOX}" height="136"/>` + list.map((e, i) => {
        const cx = x1 + wide * (i + 0.5), w = [...e.say].reduce((n, c) => n + ADVANCE[c], 0) * 42, lead = e.none ? 0 : 36, from = cx - (w + lead) / 2;
        return text("label", cx, y, e.name) + `<g class="${e.side}">${e.none ? "" : triangle(from.toFixed(1), y + 41, e.up)}`
          + text("effect", (from + lead).toFixed(1), y + 56, e.say) + "</g>";
      }).join("") + "</g>";
  }

  // One part of the swing: its name on the frame, the hitter's value under it, the figure, and what it does. `moving`
  // draws the parts that change with the value, so they can be redrawn on their own.
  const moving = (F, v, { field, lefty, pitch }) => text("value", FW / 2, -18, TRAITS[F.trait].say(v)) + F.draw(v, field, lefty, TRAITS[F.trait], pitch);
  function part(F, x1, y1, { v, adds, label, ...how }) {
    const T = TRAITS[F.trait];
    return `<g class="tip" data-tip="part" data-trait="${F.trait}" role="img" tabindex="0" aria-label="${esc(label)}">`
      + `<rect class="hit" x="${x1}" y="${y1 - 22}" width="${BOX}" height="567"/>`
      + `<g class="figure" transform="translate(${x1 + 25.5} ${y1 + 130}) scale(${SCALE})">${moving(F, v, how)}</g></g>` + callout(T, adds, x1, y1 + 589);
  }

  // The card's own colors and type, inside the SVG so that a saved image looks the same as the page. DM Sans's optical
  // size is set here so that every browser draws the letters TITLES measures.
  const STYLE = `
.swing-card { --cyan: #55e8ff; --ground: #292c42; --line: #a4aaca; --hot: #f86b82; --cold: #5b9fff; }
.swing-card text { font-family: "DM Sans", system-ui, sans-serif; font-weight: 700; font-variation-settings: "opsz" 40; letter-spacing: 0; fill: #fff; }
.swing-card .ground { fill: var(--ground); }
.swing-card .name { fill: url(#ink); }
.swing-card .ink0 { stop-color: var(--cyan); } .swing-card .ink1 { stop-color: #37a2b7; }
.swing-card .bio { font-size: 34px; }
.swing-card .bio, .swing-card .label, .swing-card .model, .swing-card .value, .swing-card .key { font-variation-settings: "opsz" 32; }
.swing-card .bio, .swing-card .key, .swing-card .label, .swing-card .model, .swing-card .axis { fill: var(--line); }
.swing-card .frame, .swing-card .sign { fill: none; stroke: var(--cyan); stroke-linecap: round; stroke-linejoin: round; opacity: 0.67; }
.swing-card .frame { stroke-width: 4.2; }
.swing-card .title, .swing-card .label, .swing-card .model, .swing-card .grade, .swing-card .value { text-anchor: middle; }
.swing-card .title, .swing-card .effect { font-size: 42px; }
.swing-card .label { font-size: 32px; }
.swing-card .value { font-size: 32px; } /* in a figure's units, as .note and .axis are */
.swing-card .note, .swing-card .axis { font-size: 16px; font-variation-settings: "opsz" 16; }
.swing-card .better, .swing-card .better text { fill: var(--hot); }
.swing-card .worse, .swing-card .worse text { fill: var(--cold); }
.swing-card .even { fill: #fff; }
.swing-card .grade-f { fill: #55e8ff; } .swing-card .grade-d { fill: #adf6ff; } .swing-card .grade-b { fill: #f7b8b9; }
.swing-card .grade-a { fill: #f4707c; } .swing-card .grade-top { fill: #ffc277; }
.swing-card .hit { fill: transparent; }
.swing-card .track { fill: #ffffff14; }
.swing-card .band { fill: #ffffff40; }
.swing-card .mean { stroke: #fff; stroke-width: 3.8; stroke-dasharray: 7 5.33; } /* the key's sample of .avg, at the size it is on the card */
.swing-card .avg { stroke: #fff; stroke-width: 2; stroke-dasharray: 4 3; fill: none; }
.swing-card .path { stroke: var(--cyan); stroke-width: 2.5; stroke-linecap: round; stroke-linejoin: round; fill: none; }
.swing-card .bat { stroke: var(--cyan); stroke-linejoin: round; fill: #33556c; }
.swing-card circle.bat { stroke-width: 2; }
.swing-card .wake { fill: url(#wake); }
.swing-card .wake0 { stop-color: var(--cyan); stop-opacity: 0; } .swing-card .wake1 { stop-color: var(--cyan); stop-opacity: 0.42; }
.swing-card .level { stroke: #ffffff80; stroke-width: 1; }
.swing-card .faint { stroke: #ffffff52; stroke-width: 1; fill: none; stroke-linecap: round; stroke-linejoin: round; }
.swing-card .ball { fill: #fff; }
.swing-card .seam { fill: none; stroke: var(--hot); stroke-width: 1.3; } .swing-card .stitch { stroke-width: 0.8; }
.swing-card .ghost0 { opacity: 0.12; } .swing-card .ghost1 { opacity: 0.22; } .swing-card .ghost2 { opacity: 0.36; }
`;

  // `parts` is in FIGURES' order. `only` is the one of them to draw, with the "one" layout. `more` is CSS to add: the
  // fonts, for an image.
  function svg({ hitter, season, grades, parts, logo, layout = "wide", only = null, more = "" }) {
    const shown = only === null ? FIGURES : [FIGURES[only]];
    const L = LAYOUTS[layout], right = L.W - LEFT, at = (i) => [LEFT + BOX * (i % L.across), L.rows[Math.floor(i / L.across)]];
    return `<svg class="swing-card" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${L.W} ${L.H}" role="group" aria-label="${esc(hitter.name)}'s ${season} swing"><style>${more}${STYLE}</style><defs>`
      + '<linearGradient id="ink" x1="0" y1="1" x2="0" y2="0"><stop class="ink0" offset="0"/><stop class="ink1" offset="1"/></linearGradient></defs>'
      + `<rect class="ground" width="${L.W}" height="${L.H}"/>` + header(L, hitter, season, logo) + models(L, grades)
      + shown.map((F, i) => part(F, ...at(i), parts[only ?? i])).join("")
      + L.rows.map((y, r) => box(right, [y, y + TALL], shown.slice(L.across * r, L.across * (r + 1)).map((F, c) => [LEFT + BOX * (c + 0.5), TRAITS[F.trait].name]), L.across > 1 ? [LEFT + BOX] : [])).join("") + "</svg>";
  }

  // ---------- the card as an image ----------
  const FONT = "https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,700&display=swap";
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
  // A PNG of the wide card, whichever one the page shows: 3000 by 4000. With `only`, the header, the grades and that one
  // of FIGURES: 2250 by 3801.
  async function png(card, only = null) {
    const layout = only === null ? "wide" : "one", k = only === null ? 2 : 3;
    const [more, logo] = await assets(card.logo), { W, H } = LAYOUTS[layout];
    const text = svg({ ...card, logo, more, layout, only }).replace("<svg ", `<svg width="${W}" height="${H}" `);
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    try {
      const img = new Image();
      await new Promise((done, fail) => { img.onload = done; img.onerror = () => fail(new Error("the card didn't draw")); img.src = url; });
      const c = document.createElement("canvas");
      [c.width, c.height] = [k * W, k * H];
      c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
      return await new Promise((done, fail) => c.toBlob((b) => (b ? done(b) : fail(new Error("no image"))), "image/png"));
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  return { svg, moving, png, GRADES, FIGURES };
})();
