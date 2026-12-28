/* Swing Viz: picks a hitter and draws the three versions of their swing (charts.js) from hitters.json (build.py). */
(async () => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const plain = (s) => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
  const { W, TRAITS, GRADES, GRADE_DOMAIN, density, versions } = Charts;
  const VERSIONS = [["dial", "Dial"], ["shadow", "Shadow"], ["curve", "Curve"]];
  const HEIGHT = { grades: 104, bat_speed: 190, attack_direction: 220, attack_angle: 190, tilt: 220 };
  const RATES = [ // good: which way helps the hitter
    { name: "Whiff%", short: "Whiff", good: -1, say: (v) => `${Math.abs(v).toFixed(1)}%` },
    { name: "BAcon", short: "BAcon", good: 1, say: (v) => (Math.abs(v) / 100).toFixed(3).replace("0.", ".") },
    { name: "HR/BBE", short: "HR/BBE", good: 1, say: (v) => `${Math.abs(v).toFixed(1)}%` },
  ];

  let data;
  try {
    const r = await fetch("hitters.json");
    if (!r.ok) throw new Error(r.status);
    data = await r.json();
  } catch {
    $("status").textContent = "The hitters didn't load. Reload the page to try again.";
    return;
  }
  $("status").hidden = true;

  const fields = Object.keys(data.fields); // the order of each hitter's `is` and `adds`
  const pool = data.hitters.filter((h) => h.swings >= data.pool);
  data.curves = {};
  const sorted = {};
  TRAITS.forEach((T) => { T.i = fields.indexOf(T.key); sorted[T.key] = pool.map((h) => h.is[T.i]); data.curves[T.key] = density(sorted[T.key], T.domain); });
  GRADES.forEach((g, i) => { sorted[g] = pool.map((h) => h.plus[i]); data.curves[g] = density(sorted[g], GRADE_DOMAIN, 60); });
  const ordinal = (n) => `${n}${n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th"}`;
  const percentile = (key, v) => ordinal(Math.max(1, Math.min(99, Math.round(100 * sorted[key].filter((x) => x < v).length / sorted[key].length))));

  // The cards, once. A hitter only changes what is inside them.
  const plot = (id) => `<svg class="plot" data-fig="${id}" viewBox="0 0 ${W} ${HEIGHT[id]}" role="img" tabindex="0"></svg>`;
  $("versions").innerHTML = VERSIONS.map(([v, name]) => `<section class="version" data-version="${v}" aria-label="${name}"><h3>${name}</h3>
    <div class="grades">${versions[v].grades ? plot("grades") : `<dl data-fig="grades" tabindex="0">${GRADES.map((g) => `<div><dt>${g}</dt><dd></dd></div>`).join("")}</dl>`}</div>
    ${TRAITS.map((T) => `<div class="trait" data-trait="${T.key}"><header><h4 data-tip tabindex="0">${T.name}</h4>${v === "curve" ? "<output></output>" : ""}</header>
      ${plot(T.key)}<div class="callout ${{ dial: "columns", shadow: "lines", curve: "inline" }[v]}" data-tip tabindex="0"></div></div>`).join("")}</section>`).join("");
  const cards = VERSIONS.map(([v]) => {
    const el = document.querySelector(`[data-version="${v}"]`);
    return { v, el, grades: el.querySelector('[data-fig="grades"]'), traits: TRAITS.map((T) => el.querySelector(`[data-trait="${T.key}"]`)) };
  });

  // ---------- callouts ----------
  const triangle = (up, cls) => `<svg width="11" height="10" aria-hidden="true"><path class="${cls}" d="${up ? "M0 9 5.5 0 11 9Z" : "M0 1 5.5 10 11 1Z"}"/></svg>`;
  const effects = (adds) => RATES.map((R, i) => {
    const say = R.say(adds[i]), none = !/[1-9]/.test(say), up = adds[i] > 0;
    return { ...R, say, none, up, good: !none && up === R.good > 0 };
  });
  const callouts = {
    dial: (list) => list.map((e) => `<div>${e.name}<b>${e.none ? "" : triangle(e.up, e.good ? "helps" : "hurts")}<span>${e.say}</span></b></div>`).join(""),
    shadow: (list) => [["Adds", list.filter((e) => !e.none && e.up)], ["Drops", list.filter((e) => !e.none && !e.up)]].filter(([, l]) => l.length)
      .map(([verb, l]) => `<span>${verb}</span><div>${l.map((e) => `<span><b class="${e.good ? "good" : "bad"}">${e.say}</b> ${e.short}</span>`).join(", ")}</div>`).join("") || "<span>No Change</span>",
    curve: (list) => list.map((e) => `<span><b class="${e.none ? "" : e.good ? "good" : "bad"}">${e.none ? "" : e.up ? "+" : "−"}${e.say}</b> ${e.short}</span>`).join(""),
  };

  // ---------- drawing ----------
  let hitter, shown, frame, version = "dial";
  function draw({ is, plus }) {
    const lefty = hitter.bats === "L";
    for (const c of cards) {
      const V = versions[c.v];
      if (V.grades) c.grades.innerHTML = V.grades(plus, data);
      else c.grades.querySelectorAll("dd").forEach((d, i) => { d.textContent = Math.round(plus[i]); });
      TRAITS.forEach((T, i) => {
        c.traits[i].querySelector(".plot").innerHTML = V[T.key](is[T.i], data.fields[T.key], lefty, T, -data.pitch, data.curves[T.key]);
        if (c.v === "curve") c.traits[i].querySelector("output").textContent = T.say(is[T.i]);
      });
    }
  }
  function choose(h) {
    const from = shown, still = !from || h.bats !== hitter.bats || matchMedia("(prefers-reduced-motion: reduce)").matches;
    hitter = h;
    $("name").textContent = $("legendName").textContent = h.name;
    $("sub").textContent = `${h.swings.toLocaleString("en-US")} Swings as ${h.bats}HB in ${data.season}`;
    const sides = data.hitters.filter((x) => x.id === h.id).sort((a, b) => (a.bats < b.bats ? -1 : 1));
    $("bats").hidden = sides.length < 2;
    pair($("bats"), sides.map((x) => [x.bats, x.bats === "L" ? "Left" : "Right"]), h.bats, (side) => choose(sides.find((x) => x.bats === side)));
    for (const c of cards) {
      c.grades.setAttribute("aria-label", GRADES.map((g, i) => `${g} ${Math.round(h.plus[i])}`).join(", "));
      TRAITS.forEach((T, i) => {
        const at = data.fields[T.key];
        c.traits[i].querySelector(".plot").setAttribute("aria-label", `${T.name}: ${T.say(h.is[T.i])}. MLB average ${T.say(at.avg)}, 5th to 95th percentile ${T.say(at.p5)} to ${T.say(at.p95)}.`);
        c.traits[i].querySelector(".callout").innerHTML = callouts[c.v](effects(h.adds[T.i]));
      });
    }
    cancelAnimationFrame(frame);
    const to = { is: h.is, plus: h.plus };
    if (still) { shown = to; draw(to); return; }
    const t0 = performance.now(), mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
    const step = (now) => {
      const t = Math.min(1, Math.max(0, (now - t0) / 420)), e = 1 - (1 - t) ** 3;
      shown = t < 1 ? { is: mix(from.is, to.is, e), plus: mix(from.plus, to.plus, e) } : to;
      draw(shown);
      if (t < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
  }

  // ---------- controls ----------
  function pair(el, options, on, pick) {
    el.innerHTML = options.map(([key, name]) => `<button type="button" class="plpd-pair__opt${key === on ? " is-on" : ""}" aria-pressed="${key === on}" data-key="${key}">${name}</button>`).join("");
    el.onclick = (e) => { const b = e.target.closest("button"); if (b && b.dataset.key !== on) { pick(b.dataset.key); el.querySelector(".is-on").focus(); } };
  }
  function show(v) {
    version = v;
    cards.forEach((c) => c.el.classList.toggle("is-on", c.v === v));
    pair($("version"), VERSIONS, v, show);
  }

  const field = $("find"), menu = $("found");
  let hits = [], active = 0;
  const close = () => { menu.hidden = true; field.setAttribute("aria-expanded", "false"); field.removeAttribute("aria-activedescendant"); };
  function mark(i) {
    active = i;
    [...menu.children].forEach((o, j) => { o.classList.toggle("is-active", j === i); if (o.id) o.setAttribute("aria-selected", j === i); });
    const o = menu.children[i];
    if (hits.length && o) { field.setAttribute("aria-activedescendant", o.id); o.scrollIntoView({ block: "nearest" }); }
  }
  function search() {
    const words = plain(field.value).split(/\s+/).filter(Boolean);
    hits = data.hitters.filter((h) => { const s = plain(`${h.name} ${h.team}`); return words.every((w) => s.includes(w)); });
    menu.innerHTML = hits.map((h, i) => `<div class="plpd-autocomplete__option" id="hit${i}" role="option"><span class="plpd-autocomplete__name">${esc(h.name)}</span>`
      + `<span class="plpd-autocomplete__meta">${esc(h.team)}${h.both ? `, ${h.bats}HB` : ""}, ${Math.round(h.plus[0])} Swing+</span></div>`).join("") || '<div class="plpd-autocomplete__empty">No hitters with that name</div>';
    menu.hidden = false;
    field.setAttribute("aria-expanded", "true");
    menu.scrollTop = 0;
    mark(0);
  }
  const take = (h) => { if (h) { choose(h); field.value = ""; close(); field.blur(); } };
  field.addEventListener("focus", search);
  field.addEventListener("input", search);
  field.addEventListener("blur", close);
  field.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); if (menu.hidden) search(); else if (hits.length) mark((active + (e.key === "ArrowDown" ? 1 : hits.length - 1)) % hits.length); }
    else if (e.key === "Enter") take(hits[active]);
    else if (e.key === "Escape") close();
  });
  menu.addEventListener("pointerdown", (e) => e.preventDefault()); // keeps the field focused until the click lands
  menu.addEventListener("click", (e) => { const o = e.target.closest("[role=option]"); if (o) take(hits[+o.id.slice(3)]); });

  // ---------- tooltips ----------
  const tip = $("tip");
  const rows = (list) => `<dl>${list.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`;
  function say(el) {
    const T = TRAITS.find((t) => t.key === el.closest("[data-trait]")?.dataset.trait);
    if (el.matches("h4")) return T.about;
    if (el.matches(".callout")) {
      return `<strong>${T.name}</strong>What this part of the swing does to each rate, next to MLB average on the same pitches. BAcon is 1 minus outs per batted ball, and HR/BBE is home runs per batted ball.`;
    }
    if (!T) return `<strong>${esc(hitter.name)}</strong>` + rows(GRADES.map((g, i) => [g, `${Math.round(hitter.plus[i])}, ${percentile(g, hitter.plus[i])} Percentile`]));
    const at = data.fields[T.key], v = hitter.is[T.i];
    return `<strong>${T.name}</strong>` + rows([[esc(hitter.name), T.say(v)], ["Percentile", percentile(T.key, v)], ["MLB Average", T.say(at.avg)], ["5th Percentile", T.say(at.p5)], ["95th Percentile", T.say(at.p95)]]);
  }
  function open(el, x) {
    tip.innerHTML = say(el);
    tip.hidden = false;
    const r = el.getBoundingClientRect(), t = tip.getBoundingClientRect();
    tip.style.left = `${Math.max(12, Math.min(innerWidth - t.width - 12, (x ?? r.left + r.width / 2) - t.width / 2))}px`;
    tip.style.top = `${r.top - t.height - 8 > 8 ? r.top - t.height - 8 : Math.min(r.bottom + 8, innerHeight - t.height - 8)}px`;
  }
  const target = (e) => e.target.closest?.("[data-tip], [data-fig]");
  document.addEventListener("pointerover", (e) => { const el = target(e); if (el) open(el, e.clientX); else tip.hidden = true; });
  document.addEventListener("focusin", (e) => { const el = target(e); if (el?.matches(":focus-visible")) open(el); });
  document.addEventListener("focusout", () => { tip.hidden = true; });
  document.addEventListener("scroll", () => { tip.hidden = true; }, { passive: true });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") tip.hidden = true; });

  show(version);
  choose(data.hitters.find((h) => h.name === "Yordan Alvarez") || data.hitters[0]);
})();
