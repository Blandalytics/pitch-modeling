/* Swing Viz's figures, three versions of each. Every figure is drawn 360 wide from the hitter's own numbers,
   and every angle on it is the true angle.

   Drawings are for a right-handed bat and mirrored for a left-handed one. Shapes go through `flip`, which
   mirrors them; words go through `text`, which mirrors where they sit but not how they read. Number scales
   with no left or right of their own always run low to high. */
const Charts = (() => {
  const W = 360;
  const BAT = 34, SWEET = 28; // inches from the knob: the end of the bat, and the sweet spot Statcast tracks
  const BARREL = 1.25, BALL = 1.45; // radii, inches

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
  // Two labels down one edge: moved apart, about their middle, when they are closer than `gap`.
  const apart = (a, b, gap) => {
    if (Math.abs(a - b) >= gap) return [a, b];
    const mid = (a + b) / 2, up = a <= b ? -1 : 1;
    return [mid + up * gap / 2, mid - up * gap / 2];
  };

  const TRAITS = [
    {
      key: "bat_speed", name: "Bat Speed", domain: [58, 82], ends: ["", ""],
      say: (v) => `${v.toFixed(1)} mph`, short: (v) => v.toFixed(1),
      about: "How fast the sweet spot of the bat is moving at contact.",
    },
    {
      key: "attack_direction", name: "Attack Direction", domain: [-18, 18], ends: ["Pull", "Oppo"],
      say: (v) => `${Math.abs(v).toFixed(1)}°${Math.abs(v) < 0.05 ? "" : v < 0 ? " Pull" : " Oppo"}`, short: (v) => `${Math.abs(v).toFixed(1)}°`,
      about: "Which way the sweet spot is moving at contact, seen from above. 0° is straight to center field.",
    },
    {
      key: "attack_angle", name: "Attack Angle", domain: [-4, 24], ends: ["", ""],
      say: (v) => `${v.toFixed(1)}°`, short: (v) => `${v.toFixed(1)}°`,
      about: "How steeply the sweet spot is rising at contact. 0° is level.",
    },
    {
      key: "tilt", name: "Swing Tilt", domain: [14, 50], ends: ["", ""],
      say: (v) => `${v.toFixed(1)}°`, short: (v) => `${v.toFixed(1)}°`,
      about: "How far the bat's path is tipped from level, seen from behind the plate.",
    },
  ];
  const GRADES = ["Swing+", "Contact+", "Power+"];
  const GRADE_DOMAIN = [50, 150];

  /* Dial: the bat is the needle. It turns on its knob, and the other hitters are a band on the arc past its tip. */
  const dial = {
    grades: null, // set in the page's own type
    bat_speed(v, { avg, p5, p95 }, _, T) {
      const [cx, cy] = [180, 146], turn = (s) => 180 + 180 * (clamp(s, T.domain) - T.domain[0]) / (T.domain[1] - T.domain[0]);
      const tick = turn(avg);
      return ring("track", cx, cy, 114, 126, 180, 360) + ring("band", cx, cy, 114, 126, turn(p5), turn(p95))
        + line("avg", polar(cx, cy, 110, tick), polar(cx, cy, 130, tick)) + bat("bat", cx, cy, turn(v), 3.1, 0)
        + text(false, "note", polar(cx, cy, 136, tick)[0], 11, "middle", `MLB Avg ${T.short(avg)}`)
        + text(false, "axis", cx - 120, cy + 18, "middle", T.domain[0]) + text(false, "axis", cx + 120, cy + 18, "middle", T.domain[1])
        + text(false, "value", cx, 184, "middle", T.say(v));
    },
    // The bat seen from above, center field up. Level across the page is square to center field.
    attack_direction(v, { avg, p5, p95 }, lefty, T) {
      const [cx, cy] = [24, 102], [lo, hi] = T.domain, beside = (v) => polar(cx, cy, 246, v), label = beside(avg);
      return flip(lefty, ring("track", cx, cy, 222, 234, lo, hi) + ring("band", cx, cy, 222, 234, p5, p95)
        + line("avg", polar(cx, cy, 218, avg), polar(cx, cy, 238, avg)) + bat("bat", cx, cy, clamp(v, T.domain), 6.3, 0)
        + arrow("faint", [cx + 30, 40], [cx + 30, 14]))
        + text(lefty, "axis", cx + 40, 32, "start", "Center Field")
        + text(lefty, "axis", beside(lo)[0], beside(lo)[1] + 8, "start", "Pull") + text(lefty, "axis", beside(hi)[0], beside(hi)[1] + 3, "start", "Oppo")
        + text(lefty, "note", label[0], label[1] - 3, "start", "MLB Avg") + text(lefty, "note", label[0], label[1] + 14, "start", T.short(avg))
        + text(false, "value", 0, 212, "start", T.say(v));
    },
    // From the side, facing the hitter: the pitch comes down to the ball from one side, the bat comes up to it from the other.
    attack_angle(v, { avg, p5, p95 }, lefty, T, pitch) {
      const [cx, cy] = [240, 62], turn = (a) => 180 - clamp(a, T.domain), k = 6.6, label = polar(cx, cy, 168, turn(avg));
      const start = polar(cx, cy, 134, turn(v)), end = polar(cx, cy, (BALL + 0.6) * k, turn(v));
      return flip(lefty, line("level", [84, cy], [344, cy]) + ring("track", cx, cy, 150, 162, turn(T.domain[1]), turn(T.domain[0]))
        + ring("band", cx, cy, 150, 162, turn(p95), turn(p5)) + line("avg", polar(cx, cy, 146, turn(avg)), polar(cx, cy, 166, turn(avg)))
        + line("pitch", polar(cx, cy, 104, -pitch), [cx, cy]) + circle("ball", cx, cy, BALL * k)
        + arrow("path", polar(start[0], start[1], BARREL * k, -v), end) + circle("bat", ...start, BARREL * k))
        + text(lefty, "axis", 344, polar(cx, cy, 104, -pitch)[1] - 10, "end", "Pitch") + text(lefty, "axis", 344, cy + 19, "end", "Level")
        + text(lefty, "note", label[0], label[1] - 2, "end", "MLB Avg") + text(lefty, "note", label[0], label[1] + 15, "end", T.short(avg))
        + text(false, "value", 0, 180, "start", T.say(v));
    },
    // From behind the plate: hands high, barrel low.
    tilt(v, { avg, p5, p95 }, lefty, T) {
      const [cx, cy] = [34, 34], [lo, hi] = T.domain, label = polar(cx, cy, 238, avg);
      return flip(lefty, line("level", [cx, cy], [336, cy]) + ring("track", cx, cy, 214, 226, lo, hi) + ring("band", cx, cy, 214, 226, p5, p95)
        + line("avg", polar(cx, cy, 210, avg), polar(cx, cy, 230, avg)) + bat("bat", cx, cy, clamp(v, T.domain), 6.1, 0))
        + text(lefty, "axis", 336, cy - 8, "end", "Level")
        + text(lefty, "note", label[0], label[1] + 2, "start", "MLB Avg") + text(lefty, "note", label[0], label[1] + 19, "start", T.short(avg))
        + text(false, "value", 0, 212, "start", T.say(v));
    },
  };

  /* Shadow: the moment of contact, to scale. The other hitters are the shadow the picture casts. */
  const shadow = {
    grades(plus, { plus: pool }) {
      const x = (v) => 92 + 214 * (clamp(v, GRADE_DOMAIN) - GRADE_DOMAIN[0]) / (GRADE_DOMAIN[1] - GRADE_DOMAIN[0]);
      return GRADES.map((g, i) => {
        const y = 17 + 34 * i, { p5, p95 } = pool[g];
        return `<text class="name" x="0" y="${y + 5}">${g}</text><rect class="track" x="${x(50)}" y="${y - 6}" width="${x(150) - x(50)}" height="12"/>`
          + `<rect class="band" x="${f(x(p5))}" y="${y - 6}" width="${f(x(p95) - x(p5))}" height="12"/>` + line("avg", [x(100), y - 9], [x(100), y + 9])
          + line("mark", [x(plus[i]), y - 9], [x(plus[i]), y + 9]) + `<text class="point" x="${W}" y="${y + 6}" text-anchor="end">${Math.round(plus[i])}</text>`;
      }).join("");
    },
    // The bat is the ruler, handle slow and barrel fast.
    bat_speed(v, { avg, p5, p95 }, _, T) {
      const k = 9.4, y = 94, x = (s) => 20 + BAT * k * (clamp(s, T.domain) - T.domain[0]) / (T.domain[1] - T.domain[0]);
      const at = x(v), label = Math.max(44, Math.min(316, at));
      return `<rect class="band" x="${f(x(p5))}" y="${y - 34}" width="${f(x(p95) - x(p5))}" height="68"/>` + bat("ghost", 20, y, 0, k, 0)
        + line("avg", [x(avg), y - 34], [x(avg), y + 34]) + line("mark", [at, y - 40], [at, y + 34])
        + text(false, "point", label, y - 50, "middle", T.say(v)) + text(false, "note", x(avg), y + 54, "middle", "MLB Avg")
        + text(false, "axis", x(60), y + 54, "middle", 60) + text(false, "axis", x(80), y + 54, "middle", 80);
    },
    attack_direction(v, { avg, p5, p95 }, lefty, T) {
      const [cx, cy] = [206, 162], r = 124, up = (a) => clamp(a, T.domain) - 90, side = v <= avg ? 1 : -1;
      const note = cx + side * (side > 0 ? r * Math.tan(rad(p95)) * 0.66 + 10 : -r * Math.tan(rad(p5)) * 0.66 + 10);
      return flip(lefty, `<path class="faint" d="M${polar(cx, cy, r, -135).join(" ")}A${r} ${r} 0 0 1 ${polar(cx, cy, r, -45).join(" ")}L${cx} ${cy}Z"/>`
        + ring("band", cx, cy, 0, r, up(p5), up(p95)) + line("avg", [cx, cy], polar(cx, cy, r, up(avg)))
        + bat("bat", cx, cy, clamp(v, T.domain), 5.4, SWEET) + arrow("path", [cx, cy], polar(cx, cy, r, up(v))))
        + text(lefty, "point", polar(cx, cy, r + 14, up(v))[0], 24, "middle", T.say(v)) + text(lefty, "note", note, cy - 82, side > 0 ? "start" : "end", "MLB Avg");
    },
    attack_angle(v, { avg, p5, p95 }, lefty, T, pitch) {
      const [cx, cy] = [234, 84], k = 12.4, near = (BARREL + BALL) * k, far = 148, turn = (a) => 180 - clamp(a, T.domain);
      const steps = Array.from({ length: 13 }, (_, i) => p5 + (p95 - p5) * i / 12);
      const swept = steps.map((a) => `M${polar(cx, cy, near, turn(a)).join(" ")}L${polar(cx, cy, far, turn(a)).join(" ")}`).join("");
      const y = (a) => polar(cx, cy, far + 24, turn(a))[1] + 5, [mine, other] = apart(y(v), y(avg), 21), edge = cx - far - 22;
      return flip(lefty, line("level", [84, cy], [344, cy]) + `<path class="swept" d="${swept}" stroke-width="${2 * BARREL * k}"/>`
        + line("avg", polar(cx, cy, near, turn(avg)), polar(cx, cy, far, turn(avg)))
        + [102, 69, 36].map((d, i) => circle(`ball ghost${i}`, ...polar(cx, cy, d, -pitch), BALL * k)).join("") + circle("ball", cx, cy, BALL * k)
        + line("path", polar(cx, cy, near + BARREL * k, turn(v)), polar(cx, cy, far, turn(v))) + circle("bat", ...polar(cx, cy, near, turn(v)), BARREL * k))
        + text(lefty, "axis", 344, cy - 44, "end", "Pitch") + text(lefty, "axis", 344, cy + 32, "end", "Level")
        + text(lefty, "point", edge, mine, "end", T.say(v)) + text(lefty, "note", edge, other, "end", "MLB Avg");
    },
    tilt(v, { avg, p5, p95 }, lefty, T) {
      const [cx, cy] = [258, 152], k = 5.4, r = SWEET * k + 14, bats = [];
      for (let i = 0; i <= 16; i++) bats.push(bat("", cx, cy, p5 + (p95 - p5) * i / 16, k, SWEET));
      const [mine, other] = apart(clamp(v, T.domain), avg, 8), spot = (a) => polar(cx, cy, r, 180 + a), edge = Math.min(spot(mine)[0], spot(other)[0]);
      return flip(lefty, line("level", [24, cy], [336, cy]) + `<g class="shade">${bats.join("")}</g>`
        + line("avg", polar(cx, cy, SWEET * k, 180 + avg), polar(cx, cy, (BAT - SWEET) * k, avg)) + bat("bat", cx, cy, clamp(v, T.domain), k, SWEET)
        + circle("ball", cx, cy, BALL * k)) + text(lefty, "axis", 24, cy + 19, "start", "Level")
        + text(lefty, "point", edge, spot(mine)[1] + 5, "end", T.say(v)) + text(lefty, "note", edge, spot(other)[1] + 4, "end", "MLB Avg");
    },
  };

  /* Curve: the picture shows this swing alone, and how many hitters swing each way sits under it. */
  const density = (values, domain, points = 96) => {
    const n = values.length, mean = values.reduce((a, b) => a + b) / n, sd = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / n);
    const h = 1.06 * sd * n ** -0.2;
    const at = (x) => values.reduce((a, v) => a + Math.exp(-0.5 * ((x - v) / h) ** 2), 0);
    const grid = Array.from({ length: points + 1 }, (_, i) => domain[0] + (domain[1] - domain[0]) * i / points);
    const ys = grid.map(at), top = Math.max(...ys);
    const read = (x) => { // straight between grid points, so marks sit on the drawn line
      const t = clamp((x - domain[0]) / (domain[1] - domain[0]), [0, 1]) * points, i = Math.min(points - 1, Math.floor(t));
      return (ys[i] + (ys[i + 1] - ys[i]) * (t - i)) / top;
    };
    return { grid, read };
  };
  const hill = (d, domain, box, { p5, p95 }) => {
    const x = (v) => box.x + box.w * (clamp(v, domain) - domain[0]) / (domain[1] - domain[0]), y = (v) => box.y - box.h * d.read(v);
    const trace = (list) => list.map((v) => `${f(x(v))} ${f(y(v))}`).join("L");
    const inside = [p5, ...d.grid.filter((v) => v > p5 && v < p95), p95];
    return { x, y, shape: `<path class="band" d="M${f(x(p5))} ${box.y}L${trace(inside)}L${f(x(p95))} ${box.y}Z"/><path class="curve" d="M${trace(d.grid)}"/>` };
  };
  const onCurve = (h, box, v, avg) => line("avg", [h.x(avg), box.y], [h.x(avg), h.y(avg)]) + line("mark", [h.x(v), box.y], [h.x(v), h.y(v)]) + circle("dot", h.x(v), h.y(v), 5);

  const curve = {
    grades(plus, { plus: pool, curves }) {
      return GRADES.map((g, i) => {
        const box = { x: 126 * i, y: 100, w: 108, h: 44 }, h = hill(curves[g], GRADE_DOMAIN, box, pool[g]);
        return `<text class="name" x="${box.x}" y="14">${g}</text><text class="point" x="${box.x}" y="38">${Math.round(plus[i])}</text>` + h.shape + onCurve(h, box, plus[i], 100);
      }).join("");
    },
    under(v, part, lefty, T, box, d) {
      const h = hill(d, T.domain, box, part), { avg, p5, p95 } = part;
      const label = (at, over, under) => text(lefty, "note", h.x(at), box.y + 18, "middle", over) + text(lefty, "axis", h.x(at), box.y + 34, "middle", under);
      return flip(lefty, h.shape + onCurve(h, box, v, avg)) + label(p5, T.short(p5), "5th") + label(avg, T.short(avg), "MLB Avg") + label(p95, T.short(p95), "95th")
        + (T.ends[0] ? text(lefty, "axis", box.x, box.y + 18, "start", T.ends[0]) + text(lefty, "axis", box.x + box.w, box.y + 18, "end", T.ends[1]) : "");
    },
    bat_speed(v, part, lefty, T, pitch, d) {
      return this.under(v, part, false, T, { x: 12, y: 150, w: 336, h: 128 }, d);
    },
    attack_direction(v, part, lefty, T, pitch, d) {
      const [cx, cy] = [212, 98], k = 4.2, a = clamp(v, T.domain), side = v <= 0 ? 1 : -1;
      return flip(lefty, line("level", [cx, cy], [cx, 8]) + bat("bat", cx, cy, a, k, SWEET) + arrow("path", [cx, cy], polar(cx, cy, 78, a - 90)))
        + text(lefty, "axis", cx + side * 10, 18, side > 0 ? "start" : "end", "Center Field") + this.under(v, part, lefty, T, { x: 12, y: 181, w: 336, h: 50 }, d);
    },
    attack_angle(v, part, lefty, T, pitch, d) {
      const [cx, cy] = [220, 36], k = 7.6, turn = 180 - clamp(v, T.domain), start = polar(cx, cy, 150, turn);
      return flip(lefty, line("level", [60, cy], [336, cy]) + line("pitch", polar(cx, cy, 112, -pitch), [cx, cy]) + circle("ball", cx, cy, BALL * k)
        + arrow("path", polar(cx, cy, 150 - BARREL * k, turn), polar(cx, cy, (BALL + 0.6) * k, turn)) + circle("bat", ...start, BARREL * k))
        + text(lefty, "axis", 336, cy - 22, "end", "Pitch") + text(lefty, "axis", 336, cy + 19, "end", "Level")
        + this.under(v, part, false, T, { x: 12, y: 151, w: 336, h: 50 }, d);
    },
    tilt(v, part, lefty, T, pitch, d) {
      const [cx, cy] = [226, 96], k = 4.2;
      return flip(lefty, line("level", [60, cy], [336, cy]) + bat("bat", cx, cy, clamp(v, T.domain), k, SWEET))
        + text(lefty, "axis", 336, cy + 19, "end", "Level") + this.under(v, part, false, T, { x: 12, y: 181, w: 336, h: 50 }, d);
    },
  };

  return { W, TRAITS, GRADES, GRADE_DOMAIN, density, versions: { dial, shadow, curve } };
})();
