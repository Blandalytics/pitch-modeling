/* Swing Viz's figures. Each one is drawn 360 by 220 from the hitter's own numbers, and every angle on it is the
   true angle.

   Drawings are for a right-handed bat and mirrored for a left-handed one. Shapes go through `flip`, which
   mirrors them; words go through `text`, which mirrors where they sit but not how they read. Bat speed has no
   left or right of its own, so its dial always runs slow to fast, left to right. */
const Charts = (() => {
  const W = 360, H = 220;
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
    `<path class="${cls}" d="${batPath}" transform="translate(${f(x)} ${f(y)}) rotate(${f(deg)}) scale(${k}) translate(${-from} 0)"/>`;
  const line = (cls, a, b) => `<line class="${cls}" x1="${f(a[0])}" y1="${f(a[1])}" x2="${f(b[0])}" y2="${f(b[1])}"/>`;
  const circle = (cls, x, y, r) => `<circle class="${cls}" cx="${f(x)}" cy="${f(y)}" r="${f(r)}"/>`;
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
    const [cx, cy] = [180, 172], k = 3.8, turn = (s) => 180 + 180 * (clamp(s, T.domain) - T.domain[0]) / (T.domain[1] - T.domain[0]);
    const tick = turn(avg), deg = turn(v), from = Math.max(180, deg - 64), mid = (a) => polar(cx, cy, (TAPER + BAT) / 2 * k, a);
    const [[x1, y1], [x2, y2]] = [mid(from), mid(deg)];
    const wake = deg - from < 1 ? "" : `<linearGradient id="wake" gradientUnits="userSpaceOnUse" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"><stop class="wake0" offset="0"/><stop class="wake1" offset="1"/></linearGradient>`
      + ring("wake", cx, cy, f(TAPER * k), f(BAT * k), from, deg);
    return ring("track", cx, cy, 138, 150, 180, 360) + ring("band", cx, cy, 138, 150, turn(p5), turn(p95))
      + line("avg", polar(cx, cy, 134, tick), polar(cx, cy, 154, tick)) + wake + bat("bat", cx, cy, deg, k, 0)
      + text(false, "note", polar(cx, cy, 160, tick)[0], 11, "middle", `MLB Avg ${T.short(avg)}`)
      + text(false, "axis", cx - 144, cy + 18, "middle", T.domain[0]) + text(false, "axis", cx + 144, cy + 18, "middle", T.domain[1])
      + text(false, "value", cx, 212, "middle", T.say(v));
  }

  // From above, center field up: the bat at contact, the way its sweet spot is moving, and the way other hitters' move.
  function direction(v, { avg, p5, p95 }, lefty, T) {
    const [cx, cy] = [206, 166], r = 126, k = 5.4, up = (a) => clamp(a, T.domain) - 90, side = v <= avg ? 1 : -1;
    const note = cx + side * (side > 0 ? r * Math.tan(rad(p95)) * 0.66 + 10 : -r * Math.tan(rad(p5)) * 0.66 + 10);
    return flip(lefty, `<path class="faint" d="M${polar(cx, cy, r, -135).join(" ")}A${r} ${r} 0 0 1 ${polar(cx, cy, r, -45).join(" ")}L${cx} ${cy}Z"/>`
      + ring("band", cx, cy, 0, r, up(p5), up(p95)) + line("avg", [cx, cy], polar(cx, cy, r, up(avg)))
      + arrow("path", polar(cx, cy, SWEET_R * k + CAP, up(v)), polar(cx, cy, r, up(v))) + bat("bat", cx, cy, clamp(v, T.domain), k, SWEET))
      + text(lefty, "value", polar(cx, cy, r + 14, up(v))[0], 26, "middle", T.say(v)) + text(lefty, "note", note, cy - 82, side > 0 ? "start" : "end", "MLB Avg");
  }

  // From the side, facing the hitter: the pitch comes down to the ball from one side, the bat comes up to it from the
  // other. The bat and ball are end on and to the same scale.
  function angle(v, { avg, p5, p95 }, lefty, T, pitch) {
    const [cx, cy] = [240, 90], turn = (a) => 180 - clamp(a, T.domain), k = 9.4, label = polar(cx, cy, 172, turn(avg));
    const start = polar(cx, cy, 131, turn(v)), end = polar(cx, cy, (BALL + 0.5) * k, turn(v));
    return flip(lefty, line("level", [82, cy], [346, cy]) + ring("track", cx, cy, 150, 162, turn(T.domain[1]), turn(T.domain[0]))
      + ring("band", cx, cy, 150, 162, turn(p95), turn(p5)) + line("avg", polar(cx, cy, 146, turn(avg)), polar(cx, cy, 166, turn(avg)))
      + [84, 56, 28].map((d, i) => circle(`ball ghost${i}`, ...polar(cx, cy, d, -pitch), BALL * k)).join("") + circle("ball", cx, cy, BALL * k)
      + arrow("path", polar(start[0], start[1], BARREL * k + CAP, -v), end) + circle("bat", ...start, BARREL * k))
      + text(lefty, "axis", 346, cy - 34, "end", "Pitch") + text(lefty, "axis", 346, cy + 26, "end", "Level")
      + text(lefty, "note", label[0], label[1] - 2, "end", "MLB Avg") + text(lefty, "note", label[0], label[1] + 15, "end", T.short(avg))
      + text(false, "value", 0, 212, "start", T.say(v));
  }

  // From behind the plate, hands high and barrel low: the bat turns on its knob, down from level.
  function tilt(v, { avg, p5, p95 }, lefty, T) {
    const [cx, cy] = [34, 34], [lo, hi] = T.domain, label = polar(cx, cy, 238, avg);
    return flip(lefty, line("level", [cx, cy], [336, cy]) + ring("track", cx, cy, 214, 226, lo, hi) + ring("band", cx, cy, 214, 226, p5, p95)
      + line("avg", polar(cx, cy, 210, avg), polar(cx, cy, 230, avg)) + bat("bat", cx, cy, clamp(v, T.domain), 6.1, 0))
      + text(lefty, "axis", 336, cy - 8, "end", "Level")
      + text(lefty, "note", label[0], label[1] + 2, "start", "MLB Avg") + text(lefty, "note", label[0], label[1] + 19, "start", T.short(avg))
      + text(false, "value", 0, 212, "start", T.say(v));
  }

  // The card, in order.
  const CARD = [
    { trait: "bat_speed", draw: speed }, { trait: "attack_direction", draw: direction },
    { trait: "attack_angle", draw: angle }, { trait: "tilt", draw: tilt },
  ];

  return { W, H, TRAITS: Object.fromEntries(TRAITS.map((T) => [T.key, T])), CARD };
})();
