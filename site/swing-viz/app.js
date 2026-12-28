/* Swing Viz: picks a hitter and draws their card (card.js, charts.js) from hitters.json (build.py). */
(async () => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const plain = (s) => s.normalize("NFD").toLowerCase().replace(/[^a-z0-9\s]/g, ""); // so accents, curly quotes and dots don't matter
  const { TRAITS } = Charts, { FIGURES, GRADES } = Card;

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
  const at = (T) => fields.indexOf(T.key);
  const grade = (h, g) => h.plus[["Swing+", "Contact+", "Power+"].indexOf(g)]; // the order of `plus`
  const pool = data.hitters.filter((h) => h.swings >= data.pool);
  const others = Object.fromEntries([...Object.values(TRAITS).map((T) => [T.key, pool.map((h) => h.is[at(T)])]), ...GRADES.map((g) => [g, pool.map((h) => grade(h, g))])]);
  const ordinal = (n) => `${n}${n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th"}`;
  const below = (key, v, top = 1) => others[key].filter((x) => x * top < v * top).length / others[key].length;
  const percentile = (key, v, top) => ordinal(Math.max(1, Math.min(99, Math.round(100 * below(key, v, top)))));
  // The color of a plus grade is its letter's on the pitcher cards. Those cards give each letter a set share of the
  // season's pitches (tools/pitcher_card/grade_cuts.py, TARGET); this gives it that share of the season's swings.
  const SHARES = [6.2, 22.4, 45, 77.1, 96.6]; // percent at or below the top of F, D, C, B and A; the rest are A+
  const cuts = Object.fromEntries(GRADES.map((g) => {
    const by = [...data.hitters].sort((a, b) => grade(a, g) - grade(b, g)), all = by.reduce((n, h) => n + h.swings, 0);
    let sum = 0;
    const share = by.map((h) => 100 * (sum += h.swings) / all);
    return [g, SHARES.map((s) => grade(by[share.findIndex((x) => x >= s)], g))];
  }));
  const step = (g, v) => cuts[g].filter((cut) => cut < v).length;
  const ends = (T) => { const { p5, p95 } = data.fields[T.key]; return (T.top === -1 ? [p95, p5] : [p5, p95]).map(T.say); }; // the 5th and 95th percentiles

  // ---------- drawing ----------
  let hitter, shown, frame;
  const how = (T) => ({ field: data.fields[T.key], lefty: hitter.bats === "L", pitch: -data.pitch });
  function draw(is) {
    $("card").querySelectorAll(".figure").forEach((g, i) => { g.innerHTML = Card.moving(FIGURES[i], is[i], how(TRAITS[FIGURES[i].trait])); });
  }
  function choose(h) {
    const same = hitter && hitter.bats === h.bats, to = FIGURES.map((F) => h.is[at(TRAITS[F.trait])]);
    hitter = h;
    const sides = data.hitters.filter((x) => x.id === h.id).sort((a, b) => (a.bats < b.bats ? -1 : 1));
    $("bats").hidden = sides.length < 2;
    pair($("bats"), sides.map((x) => [x.bats, x.bats === "L" ? "Left" : "Right"]), h.bats, (side) => choose(sides.find((x) => x.bats === side)));
    $("card").innerHTML = Card.svg({
      hitter: h, season: data.season, grades: GRADES.map((g) => ({ value: Math.round(grade(h, g)), step: step(g, grade(h, g)) })),
      parts: FIGURES.map((F, i) => {
        const T = TRAITS[F.trait], [low, high] = ends(T);
        return { ...how(T), v: to[i], adds: h.adds[at(T)], label: `${T.name}: ${T.say(to[i])}. ${percentile(T.key, to[i], T.top)} percentile. MLB average ${T.say(data.fields[T.key].avg)}, 5th to 95th percentile ${low} to ${high}.` };
      }),
    });
    $("card").hidden = false;
    cancelAnimationFrame(frame);
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { shown = to; return; }
    // The speed needle always swings up from the slow end. The rest move over from the last hitter on this side.
    const from = same ? [...shown] : [...to];
    from[FIGURES.findIndex((F) => F.trait === "bat_speed")] = TRAITS.bat_speed.domain[0];
    const t0 = performance.now(), move = (now) => {
      const t = Math.min(1, Math.max(0, (now - t0) / 650)), e = 1 - (1 - t) ** 3;
      shown = t < 1 ? from.map((v, i) => v + (to[i] - v) * e) : to;
      draw(shown);
      if (t < 1) frame = requestAnimationFrame(move);
    };
    move(t0);
  }

  // ---------- controls ----------
  function pair(el, options, on, pick) {
    el.innerHTML = options.map(([key, name]) => `<button type="button" class="plpd-pair__opt${key === on ? " is-on" : ""}" aria-pressed="${key === on}" data-key="${key}">${name}</button>`).join("");
    el.onclick = (e) => { const b = e.target.closest("button"); if (b && b.dataset.key !== on) { pick(b.dataset.key); el.querySelector(".is-on").focus(); } };
  }
  const field = $("find"), menu = $("found");
  let hits = [], active = 0, settling = false; // settling: a click on the list left the mouse over the card, where it asked for nothing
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
  field.addEventListener("click", () => { if (menu.hidden) search(); });
  // Not on the field's blur: an iPhone blurs it as a tap on the list lands, and the list has to still be there.
  for (const type of ["pointerdown", "focusin"]) document.addEventListener(type, (e) => { if (!e.target.closest?.(".plpd-autocomplete")) close(); });
  field.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); if (menu.hidden) search(); else if (hits.length) mark((active + (e.key === "ArrowDown" ? 1 : hits.length - 1)) % hits.length); }
    else if (e.key === "Enter") take(hits[active]);
    else if (e.key === "Escape") close();
  });
  menu.addEventListener("mousedown", (e) => e.preventDefault()); // so the arrow keys still work after a click on the scrollbar
  menu.addEventListener("click", (e) => { const o = e.target.closest("[role=option]"); if (o) { take(hits[+o.id.slice(3)]); settling = e.pointerType === "mouse"; } });

  // ---------- tooltips ----------
  const tip = $("tip");
  const rows = (list) => `<dl>${list.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`;
  function say(el) {
    const T = TRAITS[el.dataset.trait];
    if (el.dataset.tip === "models") {
      return `<strong>${esc(hitter.name)}</strong>` + rows(GRADES.map((g) => [g, `${Math.round(grade(hitter, g))}, ${percentile(g, grade(hitter, g))} Percentile`]));
    }
    if (el.dataset.tip === "callout") {
      return `<strong>${T.name}</strong>What this part of the swing does to each rate, next to MLB average on the same pitches. BAcon is 1 minus outs per batted ball, and HR/BBE is home runs per batted ball. White is within 0.25% or .0025 of no change.`;
    }
    const v = hitter.is[at(T)], [low, high] = ends(T);
    return `<strong>${T.name}</strong><p>${T.about}</p>` + rows([[esc(hitter.name), T.say(v)], ["Percentile", percentile(T.key, v, T.top)], ["MLB Average", T.say(data.fields[T.key].avg)], ["5th Percentile", low], ["95th Percentile", high]]);
  }
  function open(el, x) {
    tip.innerHTML = say(el);
    tip.hidden = false;
    const r = el.getBoundingClientRect(), t = tip.getBoundingClientRect();
    tip.style.left = `${Math.max(12, Math.min(innerWidth - t.width - 12, (x ?? r.left + r.width / 2) - t.width / 2))}px`;
    tip.style.top = `${r.top - t.height - 8 > 8 ? r.top - t.height - 8 : Math.min(r.bottom + 8, innerHeight - t.height - 8)}px`;
  }
  const target = (e) => e.target.closest?.("[data-tip]");
  const point = (e) => { const el = target(e); if (el && !settling) open(el, e.clientX); else tip.hidden = true; };
  document.addEventListener("pointerover", point);
  document.addEventListener("pointermove", (e) => { if (settling) { settling = false; point(e); } });
  document.addEventListener("focusin", (e) => { const el = target(e); if (el?.matches(":focus-visible")) open(el); });
  document.addEventListener("focusout", () => { tip.hidden = true; });
  document.addEventListener("scroll", () => { tip.hidden = true; }, { passive: true });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") tip.hidden = true; });

  choose(data.hitters.find((h) => h.name === "Yordan Alvarez") || data.hitters[0]);
})();
