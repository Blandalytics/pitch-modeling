/* The Swing Grades card's figures (card.js draws it). Each one is drawn 360 by 222 from the hitter's own numbers, and every
   angle on it is the true angle.

   Drawings are for a right-handed bat and mirrored for a left-handed one. Shapes go through `flip`, which
   mirrors them; words go through `text`, which mirrors where they sit but not how they read. Bat speed has no
   left or right of its own, so its dial always runs slow to fast, left to right. */
const Charts = (() => {
  const W = 360, H = 222;
  const BAT = 34, SWEET = 28, TAPER = 22; // inches from the knob: the end, the sweet spot Statcast tracks, where the barrel starts
  const BARREL = 1.25, SWEET_R = 1.19, BALL = 1.45; // radii, inches: the barrel end on, the bat at its sweet spot, the ball
  const CAP = 1.25; // half an arrow's width in px, so one that starts at the bat stays outside its outline

  const f = (v) => +v.toFixed(2);
  const rad = (deg) => deg * Math.PI / 180;
  // Screen angles run clockwise from 3 o'clock.
  const polar = (cx, cy, r, deg) => [f(cx + r * Math.cos(rad(deg))), f(cy + r * Math.sin(rad(deg)))];
  const clamp = (v, [lo, hi]) => Math.max(lo, Math.min(hi, v));

  /* Bat outline, knob at 0,0 and barrel along +x, in inches: diameters of a 34 inch bat at each distance from
     the knob, as on the Swing Locations page. */
  const batPath = (() => {
    const s = 34 / 33;
    const at = [[0, 1.84], [0.12, 2], [0.3, 2], [0.65, 1.75], [1, 1.46], [1.6, 1.22], [3 * s, 1.125], [6 * s, 0.9375],
      [12 * s, 0.9375], [15 * s, 1.0625], [18 * s, 1.25], [21 * s, 1.75], [24 * s, 2.125], [27 * s, 2.375], [30 * s, 2.5], [33.6, 2.5]];
    const n = at.length, slope = at.map((_, i) => {
      if (!i || i === n - 1) return 0;
      const [a, b, c] = [at[i - 1], at[i], at[i + 1]], d0 = (b[1] - a[1]) / (b[0] - a[0]), d1 = (c[1] - b[1]) / (c[0] - b[0]);
      return d0 * d1 <= 0 ? 0 : 2 * d0 * d1 / (d0 + d1); // monotone, so the taper never bulges
    });
    const side = (sign) => at.slice(1).map((b, i) => {
      const a = at[i], h = (b[0] - a[0]) / 3;
      return [[a[0] + h, a[1] + slope[i] * h], [b[0] - h, b[1] - slope[i + 1] * h], b].map(([x, d]) => [f(x), sign * d / 2]);
    });
    const p = ([x, y]) => `${x} ${f(y)}`;
    const top = side(-1), bottom = side(1);
    const back = [];
    for (let i = bottom.length - 1; i >= 0; i--) back.push(`C${p(bottom[i][1])} ${p(bottom[i][0])} ${i ? p(bottom[i - 1][2]) : `0 ${at[0][1] / 2}`}`);
    return `M0 ${-at[0][1] / 2}${top.map((c) => `C${c.map(p).join(" ")}`).join("")}Q34 -1.25 34 -0.8V0.8Q34 1.25 33.6 1.25${back.join("")}Z`;
  })();

  // A bat turned `deg`, with the point `from` inches up from the knob at x, y.
  const bat = (cls, x, y, deg, k, from) =>
    `<path class="${cls}" stroke-width="${f(2 / k)}" d="${batPath}" transform="translate(${f(x)} ${f(y)}) rotate(${f(deg)}) scale(${k}) translate(${-from} 0)"/>`;
  const line = (cls, a, b) => `<line class="${cls}" x1="${f(a[0])}" y1="${f(a[1])}" x2="${f(b[0])}" y2="${f(b[1])}"/>`;
  const circle = (cls, x, y, r) => `<circle class="${cls}" cx="${f(x)}" cy="${f(y)}" r="${f(r)}"/>`;
  // A baseball's two seams, for a ball of radius r: arcs that bow in toward the middle, with stitches across them.
  const seams = (x, y, r) => {
    const off = 1.3, bow = 0.9, edge = Math.acos((off * off + bow * bow - 1) / (2 * off * bow)) * 180 / Math.PI; // where an arc meets the ball
    const side = (sign) => {
      const at = (k, a) => [f(sign * r * (off - k * Math.cos(rad(a)))), f(r * k * Math.sin(rad(a)))].join(" ");
      const stitches = [-0.66, -0.33, 0, 0.33, 0.66].map((t) => `M${at(bow - 0.11, t * edge)}L${at(bow + 0.11, t * edge)}`).join("");
      return `<path class="seam" d="M${at(bow, -edge)}A${f(bow * r)} ${f(bow * r)} 0 0 ${sign > 0 ? 0 : 1} ${at(bow, edge)}"/><path class="seam stitch" d="${stitches}"/>`;
    };
    return `<g transform="translate(${f(x)} ${f(y)}) rotate(-20)">${side(-1)}${side(1)}</g>`;
  };
  const ring = (cls, cx, cy, r0, r1, a0, a1) => {
    const big = a1 - a0 > 180 ? 1 : 0, p = (r, a) => polar(cx, cy, r, a).join(" ");
    return `<path class="${cls}" d="M${p(r1, a0)}A${r1} ${r1} 0 ${big} 1 ${p(r1, a1)}L${p(r0, a1)}${r0 ? `A${r0} ${r0} 0 ${big} 0 ${p(r0, a0)}` : ""}Z"/>`;
  };
  const arrow = (cls, a, b) => { // a line with an open head at b
    const deg = Math.atan2(b[1] - a[1], b[0] - a[0]) * 180 / Math.PI, wing = (d) => polar(b[0], b[1], 9, deg + d);
    return line(cls, a, b) + `<path class="${cls}" d="M${wing(152).join(" ")}L${f(b[0])} ${f(b[1])}L${wing(208).join(" ")}"/>`;
  };

  const flip = (lefty, shapes) => lefty ? `<g transform="matrix(-1 0 0 1 ${W} 0)">${shapes}</g>` : shapes;
  const text = (lefty, cls, x, y, anchor, words) => {
    const side = lefty ? { start: "end", end: "start", middle: "middle" }[anchor] : anchor;
    return `<text class="${cls}" x="${f(lefty ? W - x : x)}" y="${f(y)}" text-anchor="${side}">${words}</text>`;
  };

  const TRAITS = [
    {
      key: "bat_speed", name: "Bat Speed", domain: [58, 82],
      say: (v) => `${v.toFixed(1)} mph`, short: (v) => v.toFixed(1),
      about: "How fast the sweet spot of the bat is moving at contact.",
    },
    {
      key: "attack_direction", name: "Attack Direction", domain: [-18, 18], top: -1, // pull is negative, and the high percentiles
      say: (v) => `${Math.abs(v).toFixed(1)}°${Math.abs(v) < 0.05 ? "" : v < 0 ? " Pull" : " Oppo"}`, short: (v) => `${Math.abs(v).toFixed(1)}°`,
      about: "Which way the sweet spot is moving at contact, seen from above. 0° is straight to center field.",
    },
    {
      key: "attack_angle", name: "Attack Angle", domain: [-4, 24],
      say: (v) => `${v.toFixed(1)}°`, short: (v) => `${v.toFixed(1)}°`,
      about: "How steeply the sweet spot is rising at contact. 0° is level.",
    },
    {
      key: "tilt", name: "Swing Tilt", domain: [14, 50],
      say: (v) => `${v.toFixed(1)}°`, short: (v) => `${v.toFixed(1)}°`,
      about: "How far the bat's path is tipped from level, seen from behind the plate.",
    },
  ];

  /* The speed dial: the bat is the needle, turning on its knob, and other hitters are a band on the arc past its
     tip. The barrel leaves a wake over the ground it just covered, brightest at the bat, so it reads as swinging
     toward the faster numbers. */
  function speed(v, { avg, p5, p95 }, _, T) {
    const [cx, cy] = [180, 190], k = 3.96, turn = (s) => 180 + 180 * (clamp(s, T.domain) - T.domain[0]) / (T.domain[1] - T.domain[0]);
    const tick = turn(avg), deg = turn(v), from = Math.max(180, deg - 64), mid = (a) => polar(cx, cy, (TAPER + BAT) / 2 * k, a);
    const [[x1, y1], [x2, y2]] = [mid(from), mid(deg)];
    const wake = deg - from < 1 ? "" : `<linearGradient id="wake" gradientUnits="userSpaceOnUse" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"><stop class="wake0" offset="0"/><stop class="wake1" offset="1"/></linearGradient>`
      + ring("wake", cx, cy, f(TAPER * k), f(BAT * k), from, deg);
    return ring("track", cx, cy, 144, 156, 180, 360) + ring("band", cx, cy, 144, 156, turn(p5), turn(p95))
      + line("avg", polar(cx, cy, 140, tick), polar(cx, cy, 160, tick)) + wake + bat("bat", cx, cy, deg, k, 0)
      + text(false, "note", polar(cx, cy, 166, tick)[0], 24, "middle", `MLB Avg ${T.short(avg)}`)
      + text(false, "axis", cx - 150, cy + 20, "middle", T.domain[0]) + text(false, "axis", cx + 150, cy + 20, "middle", T.domain[1]);
  }

  // From above, center field up: the bat at contact, the way its sweet spot is moving, and the way other hitters' move.
  function direction(v, { avg, p5, p95 }, lefty, T) {
    const [cx, cy] = [212, 169], r = 157, k = 6.3, up = (a) => clamp(a, T.domain) - 90, side = v <= avg ? 1 : -1, high = 108;
    const note = cx + side * (high * Math.tan(rad(side > 0 ? p95 : -p5)) + 9); // beside the band, on the side the hitter isn't
    return flip(lefty, `<path class="faint" d="M${polar(cx, cy, r, -135).join(" ")}A${r} ${r} 0 0 1 ${polar(cx, cy, r, -45).join(" ")}L${cx} ${cy}Z"/>`
      + ring("band", cx, cy, 0, r, up(p5), up(p95)) + line("avg", [cx, cy], polar(cx, cy, r, up(avg)))
      + arrow("path", polar(cx, cy, SWEET_R * k + CAP, up(v)), polar(cx, cy, r, up(v))) + bat("bat", cx, cy, clamp(v, T.domain), k, SWEET))
      + text(lefty, "note", note, cy - high, side > 0 ? "start" : "end", "MLB Avg");
  }

  // From the side, facing the hitter: the pitch comes down to the ball from one side, the bat comes up to it from the
  // other. The bat and ball are end on and to the same scale.
  function angle(v, { avg, p5, p95 }, lefty, T, pitch) {
    const [cx, cy] = [242, 100], turn = (a) => 180 - clamp(a, T.domain), k = 10.6, label = polar(cx, cy, 171, turn(avg));
    const start = polar(cx, cy, 130, turn(v)), end = polar(cx, cy, (BALL + 0.5) * k, turn(v));
    return flip(lefty, line("level", [84, cy], [354, cy]) + ring("track", cx, cy, 151, 163, turn(T.domain[1]), turn(T.domain[0]))
      + ring("band", cx, cy, 151, 163, turn(p95), turn(p5)) + line("avg", polar(cx, cy, 147, turn(avg)), polar(cx, cy, 167, turn(avg)))
      + [96, 64, 32].map((d, i) => circle(`ball ghost${i}`, ...polar(cx, cy, d, -pitch), BALL * k)).join("") + circle("ball", cx, cy, BALL * k) + seams(cx, cy, BALL * k)
      + arrow("path", polar(start[0], start[1], BARREL * k + CAP, -v), end) + circle("bat", ...start, BARREL * k))
      + text(lefty, "axis", 354, cy - 38, "end", "Pitch") + text(lefty, "axis", 354, cy + 28, "end", "Level")
      + text(lefty, "note", label[0], label[1] - 1, "end", "MLB Avg") + text(lefty, "note", label[0], label[1] + 16, "end", T.short(avg));
  }

  // From behind the plate, hands high and barrel low: the bat turns on its knob, down from level.
  function tilt(v, { avg, p5, p95 }, lefty, T) {
    const [cx, cy] = [30, 28], [lo, hi] = T.domain, label = polar(cx, cy, 250, avg);
    return flip(lefty, line("level", [cx, cy], [346, cy]) + ring("track", cx, cy, 226, 238, lo, hi) + ring("band", cx, cy, 226, 238, p5, p95)
      + line("avg", polar(cx, cy, 222, avg), polar(cx, cy, 242, avg)) + bat("bat", cx, cy, clamp(v, T.domain), 6.45, 0))
      + text(lefty, "axis", 346, cy - 9, "end", "Level")
      + text(lefty, "note", label[0], label[1] + 2, "start", "MLB Avg") + text(lefty, "note", label[0], label[1] + 19, "start", T.short(avg));
  }

  // In the card's order: across, then down.
  const FIGURES = [
    { trait: "bat_speed", draw: speed }, { trait: "attack_direction", draw: direction },
    { trait: "attack_angle", draw: angle }, { trait: "tilt", draw: tilt },
  ];

  return { W, H, TRAITS: Object.fromEntries(TRAITS.map((T) => [T.key, T])), FIGURES };
})();
