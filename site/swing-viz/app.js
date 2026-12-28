/* Swing Viz: picks a hitter and draws their swing (charts.js) from hitters.json (build.py). */
(async () => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const plain = (s) => s.normalize("NFD").toLowerCase().replace(/[^a-z0-9\s]/g, ""); // so accents, curly quotes and dots don't matter
  const { W, H, TRAITS, CARD } = Charts;
  const GRADES = ["Swing+", "Contact+", "Power+"];
  const RATES = [ // good: which way helps the hitter
    { name: "Whiff%", good: -1, say: (v) => `${Math.abs(v).toFixed(1)}%` },
    { name: "BAcon", good: 1, say: (v) => (Math.abs(v) / 100).toFixed(3).replace("0.", ".") },
    { name: "HR/BBE", good: 1, say: (v) => `${Math.abs(v).toFixed(1)}%` },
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
  const at = (T) => fields.indexOf(T.key);
  const pool = data.hitters.filter((h) => h.swings >= data.pool);
  const others = Object.fromEntries([...Object.values(TRAITS).map((T) => [T.key, pool.map((h) => h.is[at(T)])]), ...GRADES.map((g, i) => [g, pool.map((h) => h.plus[i])])]);
  const ordinal = (n) => `${n}${n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th"}`;
  const percentile = (key, v, top = 1) => ordinal(Math.max(1, Math.min(99, Math.round(100 * others[key].filter((x) => x * top < v * top).length / others[key].length))));
  const ends = (T) => { const { p5, p95 } = data.fields[T.key]; return (T.top === -1 ? [p95, p5] : [p5, p95]).map(T.say); }; // the 5th and 95th percentiles

  // The card, once. A hitter only changes what is inside it.
  $("card").hidden = false;
  $("grades").innerHTML = GRADES.map((g) => `<div><dt>${g}</dt><dd></dd></div>`).join("");
  $("traits").innerHTML = CARD.map((F) => `<section class="trait" data-trait="${F.trait}"><header><h3 data-tip tabindex="0">${TRAITS[F.trait].name}</h3></header>
    <svg class="plot" viewBox="0 0 ${W} ${H}" role="img" tabindex="0"></svg><div class="callout" role="group" data-tip tabindex="0"></div></section>`).join("");
  const cells = [...$("traits").children].map((el, i) => ({ ...CARD[i], T: TRAITS[CARD[i].trait], plot: el.querySelector(".plot"), callout: el.querySelector(".callout") }));

  const triangle = (up) => `<svg width="13" height="11" aria-hidden="true"><path d="${up ? "M0 10.5 6.5 0 13 10.5Z" : "M0 0.5 6.5 11 13 0.5Z"}"/></svg>`;
  function callout(el, name, adds) {
    const list = RATES.map((R, i) => {
      const say = R.say(adds[i]), none = !/[1-9]/.test(say), up = adds[i] > 0;
      return { name: R.name, say, none, up, side: none ? "" : up === R.good > 0 ? "better" : "worse" };
    });
    el.innerHTML = list.map((e) => `<div>${e.name}<b class="${e.side}">${e.none ? "" : triangle(e.up)}${e.say}</b></div>`).join("");
    el.setAttribute("aria-label", `${name}: ${list.map((e) => (e.none ? `no change in ${e.name}` : `${e.name} ${e.up ? "up" : "down"} ${e.say}, ${e.side}`)).join("; ")}.`);
  }

  // ---------- drawing ----------
  let hitter, shown, frame;
  function draw({ is, plus }) {
    $("grades").querySelectorAll("dd").forEach((d, i) => { d.textContent = Math.round(plus[i]); });
    for (const { T, draw: figure, plot } of cells) plot.innerHTML = figure(is[at(T)], data.fields[T.key], hitter.bats === "L", T, -data.pitch);
  }
  function choose(h) {
    const same = hitter && hitter.bats === h.bats, to = { is: h.is, plus: h.plus };
    hitter = h;
    $("name").textContent = $("legendName").textContent = h.name;
    $("sub").textContent = `${h.swings.toLocaleString("en-US")} Swings as ${h.bats}HB in ${data.season}`;
    const sides = data.hitters.filter((x) => x.id === h.id).sort((a, b) => (a.bats < b.bats ? -1 : 1));
    $("bats").hidden = sides.length < 2;
    pair($("bats"), sides.map((x) => [x.bats, x.bats === "L" ? "Left" : "Right"]), h.bats, (side) => choose(sides.find((x) => x.bats === side)));
    $("grades").setAttribute("aria-label", GRADES.map((g, i) => `${g} ${Math.round(h.plus[i])}`).join(", "));
    for (const { T, plot, callout: el } of cells) {
      const [low, high] = ends(T);
      plot.setAttribute("aria-label", `${T.name}: ${T.say(h.is[at(T)])}. ${percentile(T.key, h.is[at(T)], T.top)} percentile. MLB average ${T.say(data.fields[T.key].avg)}, 5th to 95th percentile ${low} to ${high}.`);
      callout(el, T.name, h.adds[at(T)]);
    }
    cancelAnimationFrame(frame);
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { shown = to; draw(to); return; }
    // The speed needle always swings up from the slow end. The rest move over from the last hitter on this side.
    const from = same ? { is: [...shown.is], plus: shown.plus } : { is: [...h.is], plus: h.plus };
    from.is[at(TRAITS.bat_speed)] = TRAITS.bat_speed.domain[0];
    const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t), t0 = performance.now();
    const step = (now) => {
      const t = Math.min(1, Math.max(0, (now - t0) / 650)), e = 1 - (1 - t) ** 3;
      shown = t < 1 ? { is: mix(from.is, to.is, e), plus: mix(from.plus, to.plus, e) } : to;
      draw(shown);
      if (t < 1) frame = requestAnimationFrame(step);
    };
    step(t0);
  }

  // ---------- controls ----------
  function pair(el, options, on, pick) {
    el.innerHTML = options.map(([key, name]) => `<button type="button" class="plpd-pair__opt${key === on ? " is-on" : ""}" aria-pressed="${key === on}" data-key="${key}">${name}</button>`).join("");
    el.onclick = (e) => { const b = e.target.closest("button"); if (b && b.dataset.key !== on) { pick(b.dataset.key); el.querySelector(".is-on").focus(); } };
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
  field.addEventListener("click", () => { if (menu.hidden) search(); });
  // Not on the field's blur: an iPhone blurs it as a tap on the list lands, and the list has to still be there.
  for (const type of ["pointerdown", "focusin"]) document.addEventListener(type, (e) => { if (!e.target.closest?.(".plpd-autocomplete")) close(); });
  field.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); if (menu.hidden) search(); else if (hits.length) mark((active + (e.key === "ArrowDown" ? 1 : hits.length - 1)) % hits.length); }
    else if (e.key === "Enter") take(hits[active]);
    else if (e.key === "Escape") close();
  });
  menu.addEventListener("mousedown", (e) => e.preventDefault()); // so the arrow keys still work after a click on the scrollbar
  menu.addEventListener("click", (e) => { const o = e.target.closest("[role=option]"); if (o) take(hits[+o.id.slice(3)]); });

  // ---------- tooltips ----------
  const tip = $("tip");
  const rows = (list) => `<dl>${list.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`;
  function say(el) {
    const T = TRAITS[el.closest("[data-trait]")?.dataset.trait];
    if (el.matches("h3")) return T.about;
    if (el.matches(".callout")) {
      return `<strong>${T.name}</strong>What this part of the swing does to each rate, next to MLB average on the same pitches. BAcon is 1 minus outs per batted ball, and HR/BBE is home runs per batted ball.`;
    }
    if (!T) return `<strong>${esc(hitter.name)}</strong>` + rows(GRADES.map((g, i) => [g, `${Math.round(hitter.plus[i])}, ${percentile(g, hitter.plus[i])} Percentile`]));
    const v = hitter.is[at(T)], [low, high] = ends(T);
    return `<strong>${T.name}</strong>` + rows([[esc(hitter.name), T.say(v)], ["Percentile", percentile(T.key, v, T.top)], ["MLB Average", T.say(data.fields[T.key].avg)], ["5th Percentile", low], ["95th Percentile", high]]);
  }
  function open(el, x) {
    tip.innerHTML = say(el);
    tip.hidden = false;
    const r = el.getBoundingClientRect(), t = tip.getBoundingClientRect();
    tip.style.left = `${Math.max(12, Math.min(innerWidth - t.width - 12, (x ?? r.left + r.width / 2) - t.width / 2))}px`;
    tip.style.top = `${r.top - t.height - 8 > 8 ? r.top - t.height - 8 : Math.min(r.bottom + 8, innerHeight - t.height - 8)}px`;
  }
  const target = (e) => e.target.closest?.("[data-tip], .plot, .grades");
  document.addEventListener("pointerover", (e) => { const el = target(e); if (el) open(el, e.clientX); else tip.hidden = true; });
  document.addEventListener("focusin", (e) => { const el = target(e); if (el?.matches(":focus-visible")) open(el); });
  document.addEventListener("focusout", () => { tip.hidden = true; });
  document.addEventListener("scroll", () => { tip.hidden = true; }, { passive: true });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") tip.hidden = true; });

  choose(data.hitters.find((h) => h.name === "Yordan Alvarez") || data.hitters[0]);
})();
