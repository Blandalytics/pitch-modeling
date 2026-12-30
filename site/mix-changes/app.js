// Mix Changes page: every pitch mix change pitch_mix.py found, with filters, beside the chart of the pitcher picked
// (chart.js). Data, from build.py (Blandalytics/pitch-modeling, site/mix-changes): the bucket's mix-changes/index.json
// (read at an hourly ?v=) has the changes and who is in each season, and a pitcher's own pitches and line are a record of
// <season>.bin, about 2 KB, read with a Range request at ?v=<the season's v>.
// The URL holds the state: #<season>/<MLBAM id>, and ?season=, ?team=, ?month=, ?role=, ?from=, ?min=, ?moves= when they
// aren't the defaults
(function () {
  "use strict";
  // ?data=<url> swaps in a local build, on a local server only
  const LOCAL = /^(localhost|127\.0\.0\.1)$/.test(location.hostname);
  const BASE = ((LOCAL && new URLSearchParams(location.search).get("data")) || `${location.origin}/data/`) + "mix-changes/";
  const LOGO = "wordmark.webp", SWAP = 10; // points each way, to be a swap
  const $ = (id) => document.getElementById(id);
  const { COLOR, day, short } = MixChart;

  let index = null, rows = [], shown = null, seq = 0, sortBy = "since", flipped = false;
  const cache = {}, seasonsOf = new Map(); // id -> [season], latest first
  const F = { season: "", team: "", month: "", role: "", from: "", min: "", moves: [] };

  // ---- helpers ----------------------------------------------------------------------------------
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const plain = (s) => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/[^a-z0-9 ]/g, "").replace(/\s+/g, " ").trim();
  const thousands = (n) => Number(n).toLocaleString("en-US");
  const plural = (n, word) => `${thousands(n)} ${word}${n === 1 ? "" : "s"}`;
  const lastName = (name) => plain(name.replace(/\s+(Jr\.|Sr\.|II|III|IV)$/, "")).split(" ").slice(-1)[0];
  const signed = (v) => `${v > 0 ? "+" : v < 0 ? "\u2212" : ""}${Math.abs(v)}`;
  const nameOf = (id) => index.names[id];
  function answer(r) {
    if (!r.ok) throw Object.assign(new Error(`${r.status} ${r.url}`), { status: r.status });
    return r;
  }
  function setStatus(text, err) { const s = $("status"); s.textContent = text; s.hidden = !text; s.classList.toggle("err", !!err); }
  function failed(err) {
    console.error(err);
    setStatus(err.status === 401 ? "Your sign-in has expired. Reload the page to sign in again."
      : "Couldn't load the pitch mix data. Try again in a moment.", true);
  }

  // ---- the data -----------------------------------------------------------------------------------
  function parse(ix) {
    index = ix;
    const T = ix.types.length;
    rows = ix.changes.map((values, i) => {
      const r = Object.fromEntries(ix.columns.map((c, j) => [c, values[j]]));
      const was = new Array(T).fill(0), use = new Array(T).fill(0);
      for (const [t, a, b] of r.usage) { was[t] = a; use[t] = b; } // tenths of a percent, as the differences are
      const step = was.map((a, t) => use[t] - a);
      const order = step.map((_, t) => t).sort((a, b) => Math.abs(step[b]) - Math.abs(step[a]));
      return { ...r, i, name: nameOf(r.id), was, use, step, top: order.slice(0, 3).filter((t) => Math.abs(step[t]) >= 50) };
    });
    ix.seasons.forEach((s) => {
      let at = 0;
      s.at = new Map(s.ids.map((id, i) => { const from = at; at += s.sizes[i]; return [id, [from, s.sizes[i]]]; }));
      s.ids.forEach((id) => { if (!seasonsOf.has(id)) seasonsOf.set(id, []); seasonsOf.get(id).push(s.season); });
    });
  }
  // a pitcher-season's record, as chart.js reads it
  function load(season, id) {
    const s = index.seasons.find((x) => x.season === season), [from, size] = s.at.get(id), key = `${season}/${id}`;
    cache[key] ||= fetch(`${BASE}${season}.bin?v=${s.v}`, { headers: { Range: `bytes=${from}-${from + size - 1}` } })
      .then(async (r) => {
        const data = await answer(r).arrayBuffer(), part = r.status === 206 ? data : data.slice(from, from + size); // a 200 is the whole file
        return MixChart.read({ ...JSON.parse(new TextDecoder().decode(part)), id, season, name: nameOf(id) }, index.types, index.step);
      }).catch((e) => { delete cache[key]; throw e; });
    return cache[key];
  }

  // ---- the filters ----------------------------------------------------------------------------------
  const ROLES = [["", "All"], ["1", "Starters"], ["0", "Relievers"]], FROMS = [["", "Either"], ["1", "Last Season"], ["0", "Same Season"]];
  const WAYS = [["up", "Up By"], ["down", "Down By"], ["added", "Added, At Least"], ["dropped", "Dropped, From"]]; // added and dropped: from or to under 3%
  const RARE = 30, MOVES = 3;
  const month = (r) => Math.max(4, +r.date.slice(0, 2)); // March's few days go with April, and October's with September
  const monthOf = (r) => String(Math.min(9, month(r)));
  function moved(r, { t, way, by }) {
    const a = r.was[t], b = r.use[t], need = 10 * by;
    if (way === "up") return b - a >= need;
    if (way === "down") return a - b >= need;
    if (way === "added") return a < RARE && b >= need;
    return b < RARE && a >= need;
  }
  const passes = (r, season = F.season) => (!season || String(r.season) === season) && (!F.team || r.team === F.team)
    && (!F.month || monthOf(r) === F.month) && (!F.role || String(r.starter) === F.role) && (!F.from || String(r.last) === F.from)
    && (F.min === "" || r.since >= 10 * F.min) && F.moves.every((m) => m.t === null || moved(r, m));
  const latest = () => String(index.seasons[0].season);
  const usual = () => F.season === latest() && !F.team && !F.month && !F.role && !F.from && F.min === "" && !F.moves.some((m) => m.t !== null);

  // the pitcher charted first, by Changed From: Joey Cantillo, or Emerson Hancock for Last Season. The top row stands in
  // when the other filters leave that pitcher out
  const FIRST = { "": 676282, 0: 676282, 1: 676106 };
  const preset = () => { const list = listed(); return list.find((r) => r.id === FIRST[F.from]) || list[0]; };
  // a new Changed From moves the chart on to its own first pitcher, unless the visitor has opened someone else
  function follow(change) {
    const was = preset(), still = was && shown && was.id === shown.id && was.season === shown.season;
    change();
    const now = preset();
    if (still && now && (now.id !== shown.id || now.season !== shown.season)) choose(now.season, now.id, false);
  }

  function chips(box, items, on) {
    box.innerHTML = items.map(([k, label]) => `<button type="button" class="plpd-chip" data-key="${k}" aria-pressed="${k === on}">${label}</button>`).join("");
  }
  const options = (items, on) => items.map(([k, label]) => `<option value="${esc(k)}"${String(k) === String(on) ? " selected" : ""}>${esc(label)}</option>`).join("");
  // the pitches in any row, most often in one first
  let kinds = [];
  function drawMoves() {
    if (!F.moves.length) F.moves.push({ t: null, way: "up", by: SWAP });
    $("moves").innerHTML = F.moves.map((m, i) => `<div class="move" data-i="${i}">`
      + `<select class="plpd-filter-dropdown" data-part="t" aria-label="Pitch ${i + 1}">${options([["", "Any Pitch"], ...kinds.map((t) => [t, index.types[t][1]])], m.t ?? "")}</select>`
      + (m.t === null ? "" : `<select class="plpd-filter-dropdown" data-part="way" aria-label="How pitch ${i + 1} moved">${options(WAYS, m.way)}</select>`
        + `<input class="num" data-part="by" type="number" min="1" max="100" step="1" inputmode="numeric" value="${m.by}" aria-label="Points for pitch ${i + 1}"> ${m.way === "up" || m.way === "down" ? "Points" : "% Usage"}`
        + `<button class="plpd-btn plpd-btn--icon" data-part="remove" type="button" aria-label="Remove pitch ${i + 1}">✕</button>`) + "</div>").join("")
      + (F.moves.length < MOVES && F.moves.at(-1).t !== null ? '<button class="plpd-btn" data-part="add" type="button">Add a Pitch</button>' : "");
  }
  function drawFilters() {
    const teams = [...new Set(rows.map((r) => r.team))].sort();
    $("season").innerHTML = options([["", "All Seasons"], ...index.seasons.map((s) => [s.season, s.season])], F.season);
    $("team").innerHTML = options([["", "All Teams"], ...teams.map((t) => [t, t])], F.team);
    $("month").innerHTML = options([["", "Any Month"], ["4", "March and April"], ["5", "May"], ["6", "June"], ["7", "July"], ["8", "August"], ["9", "September On"]], F.month);
    $("min").value = F.min;
    chips($("role"), ROLES, F.role);
    chips($("from"), FROMS, F.from);
    drawMoves();
  }
  function changed() { drawTable(); drawTotals(); $("reset").hidden = usual(); writeUrl(); }
  for (const id of ["season", "team", "month"]) $(id).addEventListener("change", () => { F[id] = $(id).value; changed(); });
  let timer = 0;
  const later = (act) => { clearTimeout(timer); timer = setTimeout(act, 250); };
  const number = (el) => { const v = parseFloat(el.value); return isFinite(v) && v >= 0 ? v : null; };
  $("min").addEventListener("input", () => later(() => { F.min = number($("min")) ?? ""; changed(); }));
  for (const id of ["role", "from"]) $(id).addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (!b) return;
    if (id === "from") follow(() => { F.from = b.dataset.key; }); else F[id] = b.dataset.key;
    chips($(id), id === "role" ? ROLES : FROMS, F[id]);
    $(id).querySelector(`[data-key="${F[id]}"]`).focus({ preventScroll: true }); // the chips are rebuilt
    changed();
  });
  const part = (ev) => { const el = ev.target.closest("[data-part]"), box = ev.target.closest(".move"); return el && [el, el.dataset.part, box ? +box.dataset.i : -1]; };
  $("moves").addEventListener("change", (ev) => {
    const [el, name, i] = part(ev) || [];
    if (name !== "t" && name !== "way") return;
    F.moves[i][name] = name === "t" ? (el.value === "" ? null : +el.value) : el.value;
    drawMoves();
    $("moves").querySelector(`[data-i="${i}"] [data-part="${name}"]`).focus({ preventScroll: true });
    changed();
  });
  $("moves").addEventListener("input", (ev) => {
    const [el, name, i] = part(ev) || [];
    if (name === "by") later(() => { if (F.moves[i]) { F.moves[i].by = number(el) || SWAP; changed(); } });
  });
  $("moves").addEventListener("click", (ev) => {
    const [, name, i] = part(ev) || [];
    if (name === "add") F.moves.push({ t: null, way: "up", by: SWAP }); else if (name === "remove") F.moves.splice(i, 1); else return;
    drawMoves();
    [...$("moves").querySelectorAll('[data-part="t"]')].at(-1).focus({ preventScroll: true });
    changed();
  });
  $("reset").addEventListener("click", () => {
    follow(() => Object.assign(F, { season: latest(), team: "", month: "", role: "", from: "", min: "", moves: [] }));
    drawFilters();
    changed();
    $("season").focus({ preventScroll: true });
  });

  // ---- the table ------------------------------------------------------------------------------------
  const COLUMNS = [
    { key: "name", label: "Pitcher", get: (r) => `${lastName(r.name)} ${plain(r.name)}`, low: true },
    { key: "date", label: "Flagged", get: (r) => `${r.season}${r.date}`, title: "The outing with enough evidence of a change" },
    { key: "since", label: "Mix Moved", get: (r) => r.since, cls: "n", title: "The share of pitches that went to a different type, from the mix before the change to the mix since" },
  ];
  const table = $("table"), wrap = $("wrap");
  function listed() {
    const c = COLUMNS.find((x) => x.key === sortBy), way = !!c.low !== flipped ? 1 : -1;
    return rows.filter((r) => passes(r)).map((r) => [c.get(r), r])
      .sort(([a, x], [b, y]) => way * (typeof a === "string" ? a.localeCompare(b) : a - b) || x.i - y.i).map(([, r]) => r);
  }
  const say = (r) => r.top.map((t) => `<span><b style="color:${COLOR[index.types[t][0]]};font-weight:600">${esc(index.types[t][1])}</b> ${Math.round(r.was[t] / 10)}% <i>to</i> ${Math.round(r.use[t] / 10)}%</span>`).join("");
  function drawTable() {
    const list = listed(), people = new Set(list.map((r) => r.id)).size;
    $("count").textContent = list.length ? `${plural(list.length, "Change")} by ${plural(people, "Pitcher")}` : "No Changes";
    if (!list.length) { table.innerHTML = '<tbody><tr><td class="none">No changes match these filters. Any pitcher can still be charted.</td></tr></tbody>'; return; }
    table.innerHTML = `<thead><tr>${COLUMNS.map((c) => `<th scope="col" class="${c.cls || ""}" aria-sort="${sortBy === c.key ? (!!c.low !== flipped ? "ascending" : "descending") : "none"}"${c.title ? ` title="${c.title}"` : ""}><button type="button" data-sort="${c.key}">${c.label}</button></th>`).join("")}`
      + '<th scope="col">Biggest Changes</th></tr></thead><tbody>'
      + list.map((r) => `<tr data-row="${r.i}"><td><a href="#${r.season}/${r.id}">${esc(r.name)}</a><span class="meta">${esc(r.team)} ${r.starter ? "Starter" : "Reliever"}</span></td>`
        + `<td>${short(r.date)}/${r.season}<span class="meta">From ${r.last ? r.season - 1 : `Earlier in ${r.season}`}</span></td>`
        + `<td class="n">${Math.round(r.since / 10)}%</td><td class="moved">${say(r)}</td></tr>`).join("") + "</tbody>";
    markRows();
  }
  function markRows(scroll) {
    let first = null;
    table.querySelectorAll("tr[data-row]").forEach((tr) => {
      const r = rows[+tr.dataset.row], on = !!shown && r.id === shown.id && r.season === shown.season;
      tr.classList.toggle("on", on);
      if (on) first ||= tr;
    });
    if (!scroll || !first) return; // into the table's own box, never the page
    const over = table.tHead.offsetHeight, top = first.offsetTop, bottom = top + first.offsetHeight;
    if (top - over < wrap.scrollTop) wrap.scrollTop = top - over;
    else if (bottom > wrap.scrollTop + wrap.clientHeight) wrap.scrollTop = bottom - wrap.clientHeight;
  }
  table.addEventListener("click", (ev) => {
    const b = ev.target.closest("button[data-sort]");
    if (b) {
      flipped = sortBy === b.dataset.sort && !flipped;
      sortBy = b.dataset.sort;
      wrap.scrollTop = 0;
      drawTable();
      table.querySelector(`[data-sort="${sortBy}"]`).focus({ preventScroll: true });
      return;
    }
    // a click anywhere in a row opens that pitcher; with a modifier the name's link opens a new tab as usual, and a drag
    // that selects text isn't a click
    const tr = ev.target.closest("tr[data-row]");
    if (!tr || ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
    if (!ev.target.closest("a") && String(window.getSelection()).trim()) return;
    ev.preventDefault();
    const r = rows[+tr.dataset.row];
    choose(r.season, r.id).then(() => {
      const box = card.getBoundingClientRect(), seen = Math.min(box.bottom, innerHeight) - Math.max(box.top, 0);
      if (seen < Math.min(box.height, innerHeight) / 2) document.querySelector(".stage").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    });
  });

  // ---- the totals -------------------------------------------------------------------------------------
  const bar = (label, n, most, more = "", tag = "div", cls = "") => `<${tag} class="bar${cls}"${more}><span>${label}</span><span class="fill" style="width:${(100 * n) / Math.max(1, most)}%"></span><span class="total">${thousands(n)}</span></${tag}>`;
  function drawTotals() {
    const every = index.seasons.map((s) => [String(s.season), rows.filter((r) => passes(r, String(s.season))).length]).reverse(), most = Math.max(...every.map((x) => x[1]));
    $("bySeason").innerHTML = every.map(([s, n]) => bar(s, n, most, "", "div", F.season && F.season !== s ? " off" : "")).join("");
    const swaps = new Map();
    for (const r of rows) if (passes(r)) {
      const down = [], up = [];
      r.step.forEach((v, t) => { if (v <= -10 * SWAP) down.push(t); else if (v >= 10 * SWAP) up.push(t); });
      for (const a of down) for (const b of up) swaps.set(`${a}-${b}`, (swaps.get(`${a}-${b}`) || 0) + 1);
    }
    const best = [...swaps].sort((a, b) => b[1] - a[1]).slice(0, 8), name = (t) => esc(index.types[t][1]);
    $("swaps").innerHTML = best.map(([k, n]) => { const [a, b] = k.split("-"); return bar(`${name(a)} to ${name(b)}`, n, best[0][1], ` type="button" data-swap="${k}"`, "button"); }).join("") || "<p>None with these filters.</p>";
  }
  $("swaps").addEventListener("click", (ev) => {
    const b = ev.target.closest("[data-swap]");
    if (!b) return;
    const [down, up] = b.dataset.swap.split("-").map(Number);
    F.moves = [{ t: down, way: "down", by: SWAP }, { t: up, way: "up", by: SWAP }];
    drawMoves();
    changed();
    $("count").scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  });

  // ---- the chart --------------------------------------------------------------------------------------
  const card = $("card"), empty = $("empty"), png = $("png"), yearSel = $("year");
  let layout = "", drawn = null;
  const fit = () => (card.clientWidth < 360 ? "narrow" : card.clientWidth < 838 ? "tall" : "wide"); // no text under 12px in any
  function put() { layout = fit(); drawn = MixChart.svg(shown, { layout, logo: LOGO, line: index.line / 10 }); card.innerHTML = drawn.markup; }
  new ResizeObserver(() => { if (shown && card.clientWidth && fit() !== layout) put(); }).observe(card);
  async function choose(season, id, scroll = true) { // scroll the table to the pitcher
    const mine = ++seq, years = seasonsOf.get(id);
    if (!years) { none("That pitcher hasn't thrown 200 pitches in a season here."); return; }
    if (!years.includes(season)) season = years[0];
    card.classList.add("wait");
    let doc;
    try { doc = await load(season, id); } catch (e) { if (mine === seq) { card.classList.remove("wait"); failed(e); } return; }
    if (mine !== seq) return;
    setStatus("");
    shown = doc;
    card.classList.remove("wait");
    card.hidden = false;
    empty.hidden = true;
    png.disabled = false;
    yearSel.innerHTML = options(years.map((y) => [y, y]), season);
    yearSel.disabled = years.length < 2;
    put();
    showPicked();
    markRows(scroll);
    writeUrl();
  }
  function none(why) {
    shown = null;
    card.hidden = png.disabled = yearSel.disabled = true;
    yearSel.innerHTML = "";
    empty.hidden = false;
    empty.textContent = why;
    showPicked();
    markRows();
  }
  yearSel.addEventListener("change", () => choose(+yearSel.value, shown.id));

  // ---- the chart's tooltip: the pitch under the pointer, on either plot ------------------------------------
  const tip = $("tip");
  const pairs = (list) => `<dl>${list.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`;
  function hover(ev) {
    const el = ev.target.closest?.("[data-plot]"), over = card.querySelector(".over");
    if (!el || !shown) { tip.hidden = true; if (over) over.innerHTML = ""; return; }
    const kind = el.dataset.plot, r = el.getBoundingClientRect(), box = drawn.boxes[kind];
    const pitch = Math.max(1, Math.min(shown.n, ((ev.clientX - r.left) / r.width) * drawn.end));
    const near = (list) => list.reduce((a, b) => (Math.abs(b[0] - pitch) < Math.abs(a[0] - pitch) ? b : a));
    const list = kind === "line" ? shown.lines.flat() : shown.rolling;
    if (!list.length) return;
    const [at, value] = near(list), x = box[0] + ((box[2] - box[0]) * at) / drawn.end, game = shown.outing(Math.max(1, at));
    over.innerHTML = `<line class="cross" x1="${x}" x2="${x}" y1="${box[1]}" y2="${box[3]}"/>`;
    tip.innerHTML = `<strong>${day(shown.date(game))}, Pitch ${thousands(at)}</strong>` + pairs(kind === "line" ? [["Difference", `${value.toFixed(1)}%`]]
      : shown.charted.map((t, i) => [i, t]).sort((a, b) => value[b[0]] - value[a[0]]).map(([i, t]) => [`<i style="background:${COLOR[index.types[t][0]]}"></i>${esc(index.types[t][1])}`, `${value[i].toFixed(0)}%`]));
    tip.hidden = false;
    const t = tip.getBoundingClientRect(), px = r.left + (r.width * at) / drawn.end;
    tip.style.left = `${Math.max(12, Math.min(innerWidth - t.width - 12, px + 14 + t.width > innerWidth - 12 ? px - t.width - 14 : px + 14))}px`;
    tip.style.top = `${Math.max(8, Math.min(innerHeight - t.height - 8, ev.clientY - t.height / 2))}px`;
  }
  card.addEventListener("pointermove", hover);
  card.addEventListener("pointerdown", hover);
  const off = () => { tip.hidden = true; const o = card.querySelector(".over"); if (o) o.innerHTML = ""; };
  card.addEventListener("pointerleave", off);
  document.addEventListener("scroll", off, { passive: true });

  // ---- the pitcher box: everyone with a chart, whatever the filters. Full-name starts, then last-name starts, then
  // anything containing it or an MLBAM id starting with it ----------------------------------------------------
  const playerQ = $("playerQ"), menu = $("playerList");
  let people = [], hits = [], active = -1;
  function showPicked() { if (document.activeElement !== playerQ) playerQ.value = shown ? shown.name : ""; }
  function close() {
    menu.hidden = true;
    playerQ.setAttribute("aria-expanded", "false");
    playerQ.removeAttribute("aria-activedescendant");
  }
  function mark(i, scroll) {
    active = i;
    [...menu.children].forEach((o, j) => { o.classList.toggle("active", j === i); if (o.id) o.setAttribute("aria-selected", j === i); });
    if (!hits.length) return;
    playerQ.setAttribute("aria-activedescendant", menu.children[i].id);
    if (scroll) menu.children[i].scrollIntoView({ block: "nearest" });
  }
  function search() {
    const q = plain(playerQ.value), rank = (p) => {
      if (!q || p.full.startsWith(q)) return 0;
      if (p.full.slice(p.full.indexOf(" ") + 1).startsWith(q)) return 1;
      return p.full.includes(q) || String(p.id).startsWith(q) ? 2 : 3;
    };
    hits = people.map((p) => [rank(p), p]).filter(([r]) => r < 3).sort((a, b) => a[0] - b[0] || a[1].by.localeCompare(b[1].by)).slice(0, 60).map(([, p]) => p);
    menu.innerHTML = hits.map((p, i) => `<li role="option" id="pitcher-${i}"><span>${esc(p.name)}</span><small>${p.years}, ${p.changes ? plural(p.changes, "Change") : "No Changes"}</small></li>`).join("")
      || '<li class="none">No pitchers with that name</li>';
    menu.hidden = false;
    menu.scrollTop = 0;
    playerQ.setAttribute("aria-expanded", "true");
    mark(0);
  }
  function start() { if (shown && playerQ.value === shown.name) playerQ.value = ""; search(); }
  function take(p) {
    close();
    playerQ.blur();
    if (p) choose(+F.season || seasonsOf.get(p.id)[0], p.id); else showPicked();
  }
  playerQ.addEventListener("focus", start);
  playerQ.addEventListener("click", () => { if (menu.hidden) start(); });
  playerQ.addEventListener("input", search);
  // Closed by a press or a focus elsewhere and not by the box's blur: an iPhone blurs it as a tap on the list lands,
  // and the list has to still be there.
  for (const type of ["pointerdown", "focusin"]) document.addEventListener(type, (ev) => {
    if (!menu.hidden && !ev.target.closest?.(".plpd-autocomplete")) { close(); if (document.activeElement !== playerQ) showPicked(); }
  });
  playerQ.addEventListener("blur", () => { if (menu.hidden) showPicked(); else setTimeout(() => { if (menu.hidden) showPicked(); }, 0); });
  playerQ.addEventListener("keydown", (ev) => {
    const move = ev.key === "ArrowDown" ? 1 : ev.key === "ArrowUp" ? -1 : 0;
    if (ev.key === "Escape") take(null);
    else if (move) { ev.preventDefault(); if (menu.hidden) search(); else if (hits.length) mark((active + move + hits.length) % hits.length, true); }
    else if (ev.key === "Enter" && !menu.hidden && hits.length) { ev.preventDefault(); take(hits[active]); }
  });
  menu.addEventListener("mousedown", (ev) => ev.preventDefault()); // so the arrow keys still work after a click on the scrollbar
  menu.addEventListener("click", (ev) => { const li = ev.target.closest("[role=option]"); if (li) take(hits[+li.id.slice(8)]); });

  // ---- the link -----------------------------------------------------------------------------------------
  // a pitch filter is <code>.<way>.<points>, and several are joined by commas; season=all is every season
  function writeUrl() {
    const q = new URLSearchParams(location.search), moves = F.moves.filter((m) => m.t !== null).map((m) => `${index.types[m.t][0]}.${m.way}.${m.by}`).join(",");
    for (const [k, v] of [["season", F.season === latest() ? "" : F.season || "all"], ...["team", "month", "role", "from", "min"].map((k) => [k, String(F[k])]), ["moves", moves]]) if (v === "") q.delete(k); else q.set(k, v);
    const s = q.toString();
    history.replaceState(null, "", location.pathname + (s ? `?${s}` : "") + (shown ? `#${shown.season}/${shown.id}` : ""));
    document.title = shown ? `${shown.name}, ${shown.season} | Mix Changes` : "Mix Changes";
  }
  function readUrl() {
    const q = new URLSearchParams(location.search), get = (k, ok) => { const v = q.get(k) || ""; return ok(v) ? v : ""; };
    F.season = q.get("season") === "all" ? "" : index.seasons.some((s) => String(s.season) === q.get("season")) ? q.get("season") : latest();
    F.team = get("team", (v) => rows.some((r) => r.team === v));
    F.month = get("month", (v) => /^[4-9]$/.test(v));
    F.role = get("role", (v) => /^[01]$/.test(v));
    F.from = get("from", (v) => /^[01]$/.test(v));
    F.min = get("min", (v) => /^\d+(\.\d+)?$/.test(v));
    if (F.min !== "") F.min = +F.min;
    F.moves = (q.get("moves") || "").split(",").map((s) => s.split(".")).filter(([c, way, by]) => index.types.some((t) => t[0] === c) && WAYS.some((w) => w[0] === way) && +by > 0)
      .slice(0, MOVES).map(([c, way, by]) => ({ t: index.types.findIndex((t) => t[0] === c), way, by: +by }));
  }
  function readHash() { const [season, id] = location.hash.slice(1).split("/"); return { season: +season || null, id: +id || null }; }
  window.addEventListener("hashchange", () => {
    const h = index && readHash();
    if (h?.id && (h.season !== shown?.season || h.id !== shown?.id)) choose(h.season, h.id);
  });

  // ---- Share image ----------------------------------------------------------------------------------------
  let file = ""; // named as it is drawn: the visitor may open another pitcher before it is saved
  ShareImage.image(png, () => {
    file = [...plain(shown.name).split(" ").map((w) => w[0].toUpperCase() + w.slice(1)), shown.season, "Mix_Changes"].join("_") + ".png";
    return MixChart.png(shown, { logo: LOGO, line: index.line / 10 });
  }, () => file);

  // ---- start ------------------------------------------------------------------------------------------------
  fetch(`${BASE}index.json?v=${Math.floor(Date.now() / 3.6e6)}`).then((r) => answer(r).json()).then((ix) => {
    parse(ix);
    const uses = new Map(), count = new Map();
    rows.forEach((r) => { r.usage.forEach(([t]) => uses.set(t, (uses.get(t) || 0) + 1)); count.set(r.id, (count.get(r.id) || 0) + 1); });
    kinds = [...uses].sort((a, b) => b[1] - a[1]).map(([t]) => t);
    people = [...seasonsOf].map(([id, years]) => ({ id, name: nameOf(id), full: plain(nameOf(id)), by: lastName(nameOf(id)), changes: count.get(id) || 0,
      years: years.length > 1 ? `${years.at(-1)}\u2013${String(years[0]).slice(2)}` : String(years[0]) }));
    const [first, last] = [ix.seasons.at(-1), ix.seasons[0]];
    $("who").textContent = `Every pitcher with at least ${ix.window} pitches in a regular season, ${first.season} to ${last.season}. ${last.season} is through ${day(last.through.slice(5).replace("-", ""))}.`;
    readUrl();
    drawFilters();
    for (const id of ["season", "team", "month", "min"]) $(id).disabled = false;
    $("split").hidden = $("totals").hidden = false;
    setStatus("");
    const h = readHash(), top = preset() || rows[0];
    drawTable();
    drawTotals();
    $("reset").hidden = usual();
    return h.id ? choose(h.season, h.id) : choose(top.season, top.id, false);
  }).catch(failed);
})();
