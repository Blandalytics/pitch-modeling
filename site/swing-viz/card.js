/* The Swing Viz card, as one SVG: Swing Models across the top, then a box for each part of the swing. It is laid out as
   the pitcher cards are (blandalytics.com/pitcher-cards): their 1500 by 2000 page, header, ruled boxes with the title in
   a gap in the top edge, and gray labels over large values. */
const Card = (() => {
  const { W: FW, H: FH, TRAITS, FIGURES } = Charts;
  const W = 1500, H = 2000, LEFT = 15, RIGHT = W - 15, MID = W / 2;
  const MODELS_BOX = [278, 504], ROWS = [[550, 1237], [1283, 1970]];
  const SCALE = (RIGHT - MID - 51) / FW; // a figure's size in its box

  const GRADES = ["Contact+", "Power+", "Swing+"]; // the last sums up the other two, as PLV does on the pitcher cards
  const STEPS = ["f", "d", "c", "b", "a", "top"]; // low to high, named for the pitcher cards' letters whose colors these take; top is A+
  const RATES = [ // good: which way helps the hitter
    { name: "Whiff%", good: -1, say: (v) => `${Math.abs(v).toFixed(1)}%` },
    { name: "BAcon", good: 1, say: (v) => (Math.abs(v) / 100).toFixed(3).replace("0.", ".") },
    { name: "HR/BBE", good: 1, say: (v) => `${Math.abs(v).toFixed(1)}%` },
  ];
  // The titles' widths at their size, and the widths of what a callout's value can hold, in em: DM Sans Bold's
  const TITLES = { "Swing Models": 262, "Bat Speed": 193, "Attack Direction": 307, "Attack Angle": 243, "Swing Tilt": 181 };
  const ADVANCE = { 0: 0.694, 1: 0.318, 2: 0.539, 3: 0.567, 4: 0.621, 5: 0.563, 6: 0.593, 7: 0.528, 8: 0.59, 9: 0.593, ".": 0.236, "%": 0.887 };

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const text = (cls, x, y, words, more = "") => `<text class="${cls}" x="${x}" y="${y}"${more}>${esc(words)}</text>`;
  const triangle = (x, y, up) => `<path d="${up ? `M${x} ${y + 11}l13 -22 13 22Z` : `M${x} ${y - 11}l13 22 13 -22Z`}"/>`;

  // A frame open around each title ([middle, title]), with a rule down at each of `splits`. One path, so nothing doubles up.
  function box([y1, y2], titles, splits = []) {
    const gaps = titles.map(([x, s]) => `H${x - TITLES[s] / 2 - 20}M${x + TITLES[s] / 2 + 20} ${y1}`).join("");
    return `<path class="frame" d="M${LEFT} ${y1}${gaps}H${RIGHT}V${y2}H${LEFT}V${y1}${splits.map((x) => `M${x} ${y1}V${y2}`).join("")}"/>`
      + titles.map(([x, s]) => text("title", x, y1 + 14, s)).join("");
  }

  // What one part of the swing adds to each rate, in percentage points. Within EVEN of none either way, it has no side.
  const EVEN = 0.25;
  const effects = (adds) => RATES.map((R, i) => {
    const even = Math.abs(adds[i]) <= EVEN, up = adds[i] > 0;
    return { name: R.name, say: R.say(adds[i]), even, up, side: even ? "" : up === R.good > 0 ? "better" : "worse" };
  });

  function header(h, season) {
    return text("name", 45, 130, h.name, ` id="name" font-size="${Math.min(150, 1230 / [...h.name].length).toFixed(1)}"`)
      + '<image href="wordmark.webp" x="1035" y="97" width="435" height="83.4"/>' + text("bio", 48, 187, `${h.bats}HB - ${season}`, ' id="sub"')
      + '<rect class="band" x="48" y="211" width="44" height="22" rx="4"/>' + text("key", 104, 231, "5th to 95th Percentile")
      + `<g class="better">${triangle(398, 222, true)}</g>` + text("key", 434, 231, "Better")
      + `<g class="worse">${triangle(544, 222, false)}</g>` + text("key", 580, 231, "Worse");
  }

  // grades: each of GRADES' value and which of STEPS it is on
  function models(grades) {
    const [y1, y2] = MODELS_BOX, wide = (RIGHT - LEFT) / 3;
    return `<g class="tip" data-tip="models" role="img" tabindex="0" aria-label="Swing Models: ${grades.map((g, i) => `${GRADES[i]} ${g.value}`).join(", ")}.">`
      + `<rect class="hit" x="${LEFT}" y="${y1}" width="${RIGHT - LEFT}" height="${y2 - y1}"/>`
      + grades.map((g, i) => text("label", LEFT + wide * (i + 0.5), y1 + 73, GRADES[i]) + text(`grade grade-${STEPS[g.step]}`, LEFT + wide * (i + 0.5), y1 + 176, g.value)
        + (i ? `<path class="split" d="M${LEFT + wide * i} ${y1 + 40}V${y2 - 40}"/>` : "")).join("") + "</g>"
      + box(MODELS_BOX, [[MID, "Swing Models"]]);
  }

  function callout(T, adds, x1, y) {
    const list = effects(adds), wide = (RIGHT - MID) / 3;
    const words = list.map((e) => (e.even ? `${e.name} about even` : `${e.name} ${e.up ? "up" : "down"} ${e.say}, ${e.side}`)).join("; ");
    return `<g class="tip" data-tip="callout" data-trait="${T.key}" role="img" tabindex="0" aria-label="${T.name}: ${words}.">`
      + `<rect class="hit" x="${x1}" y="${y - 40}" width="${RIGHT - MID}" height="136"/>` + list.map((e, i) => {
        const cx = x1 + wide * (i + 0.5), w = [...e.say].reduce((n, c) => n + ADVANCE[c], 0) * 42, from = cx - (w + (e.even ? 0 : 36)) / 2;
        return text("label", cx, y, e.name) + `<g class="${e.side}">${e.even ? "" : triangle(from.toFixed(1), y + 41, e.up)}`
          + text("effect", (from + (e.even ? 0 : 36)).toFixed(1), y + 56, e.say) + "</g>";
      }).join("") + "</g>";
  }

  // One part of the swing: its name on the frame, the hitter's value under it, the figure, and what it does. `moving`
  // draws the parts that change with the value, so they can be redrawn on their own.
  const moving = (F, v, { field, lefty, pitch }) => text("value", FW / 2, -18, TRAITS[F.trait].say(v)) + F.draw(v, field, lefty, TRAITS[F.trait], pitch);
  function part(F, i, { v, adds, label, ...how }) {
    const x1 = i % 2 ? MID : LEFT, [y1] = ROWS[i >> 1], T = TRAITS[F.trait];
    return `<g class="tip" data-tip="part" data-trait="${F.trait}" role="img" tabindex="0" aria-label="${esc(label)}">`
      + `<rect class="hit" x="${x1}" y="${y1 - 22}" width="${RIGHT - MID}" height="567"/>`
      + `<g class="figure" transform="translate(${x1 + 25.5} ${y1 + 130}) scale(${SCALE})">${moving(F, v, how)}</g></g>` + callout(T, adds, x1, y1 + 589);
  }

  // `parts` is in FIGURES' order
  function svg({ hitter, season, grades, parts }) {
    return `<svg viewBox="0 0 ${W} ${H}" role="group" aria-label="${esc(hitter.name)}'s ${season} swing"><defs>`
      + '<linearGradient id="ink" x1="0" y1="1" x2="0" y2="0"><stop class="ink0" offset="0"/><stop class="ink1" offset="1"/></linearGradient></defs>'
      + `<rect class="ground" width="${W}" height="${H}"/>` + header(hitter, season) + models(grades)
      + FIGURES.map((F, i) => part(F, i, parts[i])).join("")
      + ROWS.map((row, r) => box(row, [0, 1].map((c) => [(c ? MID + RIGHT : LEFT + MID) / 2, TRAITS[FIGURES[2 * r + c].trait].name]), [MID])).join("") + "</svg>";
  }

  return { svg, moving, GRADES, FIGURES };
})();
