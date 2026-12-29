// Swing Grades page: a leaderboard of hitters' grades and predicted outcomes beside the card of the one picked (card.js,
// charts.js). Data, from build.py (Blandalytics/pitch-modeling, site/swing-grades): the bucket's swing-grades/index.json
// (read at an hourly ?v=) lists the seasons, and <season>.json, read at ?v=<index v>, has every hitter of one.
// A switch hitter is two hitters here, one for each side of the plate.
// The URL holds the state: #<season>/<MLBAM id>/<L|R>, and ?team=, ?bats= and ?min= when they aren't the defaults
(function () {
  "use strict";
  // ?data=<url> swaps in a local build, on a local server only
  const LOCAL = /^(localhost|127\.0\.0\.1)$/.test(location.hostname);
  const BASE = ((LOCAL && new URLSearchParams(location.search).get("data")) || `${location.origin}/data/`) + "swing-grades/";
  const LOGO = "wordmark.webp";
  const $ = (id) => document.getElementById(id);
  const { TRAITS } = Charts, { FIGURES } = Card;

  // the leaderboard's columns: key, label, title. `good` is which way helps the hitter, and so which way sorts first
  const GRADES = [
    { key: "swing", name: "Swing+", title: "Contact, Power and Bat-to-Ball added together, in runs" },
    { key: "contact", name: "Contact+", title: "The value of whiffing and fouling less" },
    { key: "power", name: "Power+", title: "The value of what a ball in play becomes" },
    { key: "hr_power", name: "HR Power+", title: "The home run part of Power+" },
    { key: "bat_to_ball", name: "Bat-to-Ball+", title: "The value of meeting the ball, and squarely, over what the bat's path usually does" },
  ].map((c) => ({ ...c, good: 1 }));
  const share = (v) => `${(v / 10).toFixed(1)}%`, average = (v) => (v / 1000).toFixed(3).replace(/^0/, "");
  const SWINGS = [
    { key: "whiff", name: "Whiff%", title: "Whiffs per swing", good: -1 },
    { key: "foul", name: "Foul%", title: "Fouls per swing", good: 0 },
    { key: "in_play", name: "In Play%", title: "Balls in play per swing", good: 1 },
  ].map((c) => ({ ...c, say: share }));
  const BATTED = [
    { key: "bacon", name: "BAcon", title: "1 minus outs per batted ball", say: average },
    { key: "single", name: "1B%", title: "Singles per batted ball" },
    { key: "double", name: "2B%", title: "Doubles per batted ball" },
    { key: "triple", name: "3B%", title: "Triples per batted ball" },
    { key: "home_run", name: "HR/BBE", title: "Home runs per batted ball" },
  ].map((c) => ({ say: share, good: 1, ...c }));
  const COLUMNS = [...GRADES, ...SWINGS, ...BATTED];
  const FIGURED = COLUMNS.map((c) => c.key); // what the season's file has a number for, by hitter
  const gradeOf = (name) => GRADES.find((g) => g.name === name).key;

  let index = null, data = null, hitter = null, seq = 0;
  let team = "", bats = "", sortBy = "swing", flipped = false;
  const cache = {};

  // ---- helpers ----------------------------------------------------------------------------------
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const plain = (s) => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/[^a-z0-9 ]/g, "").replace(/\s+/g, " ").trim();
  const thousands = (n) => Number(n).toLocaleString("en-US");
  const ordinal = (n) => `${n}${n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th"}`;
  const lastName = (name) => plain(name.replace(/\s+(Jr\.|Sr\.|II|III|IV)$/, "")).split(" ").slice(-1)[0];
  function answer(r) {
    if (!r.ok) throw Object.assign(new Error(`${r.status} ${r.url}`), { status: r.status });
    return r;
  }
  function setStatus(text, err) { const s = $("status"); s.textContent = text; s.hidden = !text; s.classList.toggle("err", !!err); }
  function failed(err) {
    console.error(err);
    setStatus(err.status === 401 ? "Your sign-in has expired. Reload the page to sign in again."
      : "Couldn't load the hitter data. Try again in a moment.", true);
  }

  // ---- a season -----------------------------------------------------------------------------------
  // the file's columns -> a row a hitter, in Swing+ order, and what the season is compared with
  function parse(doc) {
    const c = doc.hitters, parts = Object.keys(doc.fields);
    const rows = c.id.map((id, i) => ({
      i, id, name: c.name[i], team: c.team[i], bats: c.bats[i], both: c.both[i] === "1", swings: c.swings[i],
      is: Object.fromEntries(parts.map((p) => [p, c[p][i] / 10])),
      adds: Object.fromEntries(parts.map((p, k) => [p, [0, 1, 2].map((q) => c.adds[3 * k + q][i])])),
      ...Object.fromEntries(FIGURED.map((key) => [key, c[key][i]])),
    }));
    const pool = rows.filter((h) => h.swings >= doc.pool);
    const sorted = (get) => pool.map(get).sort((a, b) => a - b);
    const others = Object.fromEntries([...parts.map((p) => [p, sorted((h) => h.is[p])]), ...FIGURED.map((key) => [key, sorted((h) => h[key])])]);
    return { ...doc, rows, others };
  }
  function load(season) {
    cache[season] ||= fetch(`${BASE}${season}.json?v=${index.v}`).then((r) => answer(r).json()).then(parse)
      .catch((e) => { delete cache[season]; throw e; });
    return cache[season];
  }
  const below = (key, v, top = 1) => { const o = data.others[key]; return o.filter((x) => x * top < v * top).length / o.length; };
  const percentile = (key, v, top) => ordinal(Math.max(1, Math.min(99, Math.round(100 * below(key, v, top)))));

  // ---- colors -------------------------------------------------------------------------------------
  // a plus grade's, on the pitcher cards' scale from cyan to gold, by the number as printed
  const CUTS = [77.5, 92.5, 107.5, 122.5, 130], LETTERS = ["f", "d", "c", "b", "a", "top"];
  const step = (v) => CUTS.filter((cut) => v >= cut).length;
  // an outcome's: under the 10th percentile of hitters with enough swings, the 30th, the 70th, the 90th, and over
  const HEAT = ["worst", "poor", "", "good", "best"];
  const heat = (c, v) => (c.good ? HEAT[[0.1, 0.3, 0.7, 0.9].filter((cut) => below(c.key, v, c.good) >= cut).length] : "");

  // ---- the card -----------------------------------------------------------------------------------
  const card = $("card"), empty = $("empty"), png = $("png");
  let shown = null, frame = 0, layout = "";
  const ends = (T) => { const { p5, p95 } = data.fields[T.key]; return (T.top === -1 ? [p95, p5] : [p5, p95]).map(T.say); }; // the 5th and 95th percentiles
  const how = (T, h) => ({ field: data.fields[T.key], lefty: h.bats === "L", pitch: -data.pitch });
  const values = (h) => FIGURES.map((F) => h.is[F.trait]);
  const contents = (h) => ({
    hitter: h, season: data.season, logo: LOGO,
    grades: Card.GRADES.map((g) => { const v = h[gradeOf(g)]; return { value: v, step: step(v) }; }),
    parts: FIGURES.map((F) => {
      const T = TRAITS[F.trait], v = h.is[T.key], [low, high] = ends(T);
      return { ...how(T, h), v, adds: h.adds[T.key], label: `${T.name}: ${T.say(v)}. ${percentile(T.key, v, T.top)} percentile. MLB average ${T.say(data.fields[T.key].avg)}, 90% of hitters ${low} to ${high}.` };
    }),
  });
  const fit = () => ($("stage").clientWidth < 600 ? "tall" : "wide"); // no text under 12px in either
  function draw(is) {
    card.querySelectorAll(".figure").forEach((g, i) => { g.innerHTML = Card.moving(FIGURES[i], is[i], how(TRAITS[FIGURES[i].trait], hitter)); });
  }
  function put() { layout = fit(); card.innerHTML = Card.svg({ ...contents(hitter), layout }); }
  function show(from) {  // from: the hitter shown before
    const to = values(hitter), last = shown;
    cancelAnimationFrame(frame);
    put();
    shown = to;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    // The speed needle always swings up from the slow end. The rest move over from the last hitter on this side.
    const start = from && last && from.bats === hitter.bats ? [...last] : [...to];
    start[FIGURES.findIndex((F) => F.trait === "bat_speed")] = TRAITS.bat_speed.domain[0];
    const t0 = performance.now(), move = (now) => {
      const t = Math.min(1, Math.max(0, (now - t0) / 650)), e = 1 - (1 - t) ** 3;
      shown = t < 1 ? start.map((v, i) => v + (to[i] - v) * e) : to;
      draw(shown);
      if (t < 1) frame = requestAnimationFrame(move);
    };
    move(t0);
  }
  new ResizeObserver(() => { if (hitter && $("stage").clientWidth && fit() !== layout) { cancelAnimationFrame(frame); shown = values(hitter); put(); } }).observe($("stage"));

  // ---- the link ------------------------------------------------------------------------------------
  function writeUrl() {
    const q = new URLSearchParams(location.search);
    for (const [k, v] of [["team", team], ["bats", bats], ["min", minSwings() === data.pool ? "" : minSwings()]]) if (v === "") q.delete(k); else q.set(k, v);
    const s = q.toString(), h = hitter ? `#${data.season}/${hitter.id}/${hitter.bats}` : `#${data.season}`;
    history.replaceState(null, "", location.pathname + (s ? `?${s}` : "") + h);
    document.title = hitter ? `${hitter.name}, ${data.season} | Swing Grades` : "Swing Grades";
  }
  function readHash() {
    const [season, id, side] = location.hash.slice(1).split("/");
    return { season: +season || null, id: +id || null, side: /^[LR]$/.test(side || "") ? side : null };
  }

  // ---- state changes --------------------------------------------------------------------------------
  const seasonSel = $("season"), teamSel = $("team"), minIn = $("min"), batsBox = $("bats"), sideBox = $("side");
  function chips(box, items, on) {
    box.innerHTML = items.map(([k, label]) => `<button type="button" class="plpd-chip" data-key="${k}" aria-pressed="${k === on}">${label}</button>`).join("");
  }
  const sidesOf = (id) => data.rows.filter((h) => h.id === id).sort((a, b) => b.swings - a.swings);
  // the hitter on the card. Null, with a reason, when the one asked for has no card this season
  function choose(h, why) {
    const from = hitter;
    hitter = h;
    card.hidden = png.disabled = !h;
    empty.hidden = !!h;
    empty.textContent = h ? "" : why;
    const sides = h ? sidesOf(h.id) : [];
    $("sideField").hidden = sides.length < 2;
    chips(sideBox, [["L", "Left"], ["R", "Right"]], h?.bats);
    showPicked();
    if (h) show(from); else { cancelAnimationFrame(frame); shown = null; }
    markRow(); // after the card, whose height the board takes
    writeUrl();
  }
  async function open({ season, id, side, min = null }) {
    const mine = ++seq, years = index.seasons.map((s) => s.season);
    if (!years.includes(season)) season = years[0];
    seasonSel.value = String(season);
    let doc;
    try { doc = await load(season); } catch (e) { if (mine === seq) { failed(e); if (data) seasonSel.value = data.season; } return; }
    if (mine !== seq) return;
    const fresh = data !== doc, typed = data && minSwings() !== data.pool ? minSwings() : null; // a minimum of the visitor's own stays
    data = doc;
    if (fresh) {
      const teams = [...new Set(data.rows.map((h) => h.team))].sort();
      if (!teams.includes(team)) team = "";
      teamSel.innerHTML = `<option value="">All Teams</option>${teams.map((t) => `<option>${esc(t)}</option>`).join("")}`;
      teamSel.value = team;
      minIn.value = min ?? typed ?? data.pool;
      minIn.min = index.listed;
      $("who").textContent = `Hitters with at least ${index.listed} tracked swings from one side of the plate in a season, and tracking on at least half of all their swings. A switch hitter is graded once for each side. `
        + `The leaderboard starts at ${thousands(data.pool)} swings, and percentiles compare a hitter with others who have that many.`;
    }
    setStatus("");
    $("split").hidden = false;
    for (const el of [seasonSel, teamSel, minIn, playerQ]) el.disabled = false;
    drawBoard();
    const his = id ? sidesOf(id) : [];
    if (id && !his.length) { choose(null, `That hitter has no ${season} card. It takes ${index.listed} tracked swings from one side of the plate.`); return; }
    choose(his.find((h) => h.bats === side) || his[0] || listed()[0] || data.rows[0]);
  }
  seasonSel.addEventListener("change", () => open({ season: +seasonSel.value, id: hitter?.id, side: hitter?.bats }));
  teamSel.addEventListener("change", () => { team = teamSel.value; drawBoard(); writeUrl(); });
  let minTimer = 0;
  minIn.addEventListener("input", () => { clearTimeout(minTimer); minTimer = setTimeout(() => { drawBoard(); writeUrl(); }, 250); });
  const BATS = [["", "All"], ["L", "Left"], ["R", "Right"], ["S", "Switch"]];
  // the chips are rebuilt on every change, so the one pressed is given the focus back
  const onChip = (box, act) => box.addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (!b) return;
    act(b.dataset.key);
    box.querySelector(`[data-key="${b.dataset.key}"]`)?.focus({ preventScroll: true });
  });
  onChip(batsBox, (k) => { bats = k; chips(batsBox, BATS, bats); drawBoard(); writeUrl(); });
  onChip(sideBox, (k) => { const h = sidesOf(hitter.id).find((x) => x.bats === k); if (h && h !== hitter) choose(h); });

  // ---- the leaderboard, laid out as the pitcher cards' grades table -----------------------------------
  const boardBox = $("boardBox"), table = $("boardTable"), wrap = table.parentNode;
  let rowShown = null;
  function minSwings() {
    const n = parseInt(minIn.value, 10);
    return isFinite(n) && n >= 0 ? n : data.pool;
  }
  const passes = (h) => h.swings >= minSwings() && (!team || h.team === team) && (!bats || (bats === "S" ? h.both : h.bats === bats));
  // the hitters the filters let through, best first by the column picked (names from A, swings from the most), then by Swing+
  function listed() {
    const col = COLUMNS.find((c) => c.key === sortBy), way = col?.good === -1 ? 1 : -1;
    const key = (h) => (sortBy === "who" ? `${lastName(h.name)} ${plain(h.name)}` : h[sortBy]);
    return data.rows.filter(passes).map((h) => [key(h), h])
      .sort(([a, x], [b, y]) => (typeof a === "string" ? a.localeCompare(b) : way * (a - b)) || x.i - y.i).map(([, h]) => h);
  }
  function head(key, label, cls = "", title = "") {
    const low = key === "who" || COLUMNS.find((c) => c.key === key)?.good === -1; // the lowest is first until flipped
    const sort = sortBy === key ? (low !== flipped ? "ascending" : "descending") : "none";
    return `<th scope="col" class="${cls}" aria-sort="${sort}"${title ? ` title="${esc(title)}"` : ""}><button type="button" data-sort="${key}">${label.replace(/^HR (?=Power)|^Bat-to-(?=Ball)/, "$&<br>")}</button></th>`;
  }
  function drawBoard() {
    const list = listed(), n = list.length, min = minSwings();
    $("boardSum").innerHTML = `Leaderboard <span class="n">${thousands(n)} hitter${n === 1 ? "" : "s"} with ${thousands(min)}+ swings</span>`;
    rowShown = null;
    if (!n) {
      table.innerHTML = `<tbody><tr><td class="none">No ${data.season} hitters match these filters.</td></tr></tbody>`;
      return;
    }
    const first = (cols, i) => (i ? "" : "first"), rows = list.map((h, k) => [k + 1, h]);
    if (flipped) rows.reverse();
    const top = wrap.scrollTop, left = wrap.scrollLeft;
    table.innerHTML = `<thead><tr class="group"><th></th><th class="who"></th><th></th><th colspan="${GRADES.length}" class="first">Grades</th>`
      + `<th colspan="${SWINGS.length}" class="first">Predicted per Swing</th><th colspan="${BATTED.length}" class="first">Predicted per Batted Ball</th></tr>`
      + `<tr class="cols"><th scope="col" class="rk">#</th>${head("who", "Hitter", "who")}${head("swings", "Swings", "", "Tracked swings from this side of the plate")}`
      + [GRADES, SWINGS, BATTED].map((cols) => cols.map((c, i) => head(c.key, c.name, first(cols, i), c.title)).join("")).join("") + "</tr></thead><tbody>"
      + rows.map(([k, h]) => `<tr data-row="${h.i}"><td class="rk">${k}</td><td class="who"><a href="#${data.season}/${h.id}/${h.bats}">${esc(h.name)}</a><span class="meta">${esc(h.team)} ${h.bats}HB</span></td>`
        + `<td>${thousands(h.swings)}</td>` + GRADES.map((c, i) => `<td class="g grade-${LETTERS[step(h[c.key])]} ${first(GRADES, i)}">${h[c.key]}</td>`).join("")
        + [SWINGS, BATTED].map((cols) => cols.map((c, i) => `<td class="${heat(c, h[c.key])} ${first(cols, i)}">${c.say(h[c.key])}</td>`).join("")).join("") + "</tr>").join("") + "</tbody>";
    wrap.scrollTop = top; wrap.scrollLeft = left;
    markRow();
  }
  // the hitter on the card: their row marked, and scrolled into the table's own box (never the page)
  function markRow() {
    table.querySelector("tr.on")?.classList.remove("on");
    const tr = hitter && table.querySelector(`tr[data-row="${hitter.i}"]`);
    if (!tr) { rowShown = null; return; }
    tr.classList.add("on");
    if (rowShown === hitter || !boardBox.open) return;
    rowShown = hitter;
    const over = table.tHead.offsetHeight, top = tr.offsetTop, bottom = top + tr.offsetHeight;
    if (top - over < wrap.scrollTop) wrap.scrollTop = top - over;
    else if (bottom > wrap.scrollTop + wrap.clientHeight) wrap.scrollTop = bottom - wrap.clientHeight;
  }
  table.addEventListener("click", (ev) => {
    const b = ev.target.closest("button[data-sort]");
    if (b) {
      const key = b.dataset.sort;
      flipped = sortBy === key && !flipped;
      sortBy = key;
      wrap.scrollTop = 0;
      drawBoard();
      table.querySelector(`[data-sort="${key}"]`)?.focus({ preventScroll: true });
      return;
    }
    // a click anywhere in a row opens that hitter; with a modifier the name's link opens a new tab as usual, and a drag
    // that selects text isn't a click
    const tr = ev.target.closest("tr[data-row]");
    if (!tr || ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
    if (!ev.target.closest("a") && String(window.getSelection()).trim()) return;
    ev.preventDefault();
    rowShown = data.rows[+tr.dataset.row];  // already in view
    choose(rowShown);
    const r = card.getBoundingClientRect(), seen = Math.min(r.bottom, innerHeight) - Math.max(r.top, 0);
    if (seen < Math.min(r.height, innerHeight) / 2) card.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  });
  const OPEN_KEY = "swing-grades-board";  // folded or not, remembered as on the cards
  try { if (localStorage.getItem(OPEN_KEY) === "0") boardBox.open = false; } catch { /* no storage: open */ }
  boardBox.addEventListener("toggle", () => {
    try { localStorage.setItem(OPEN_KEY, boardBox.open ? "1" : "0"); } catch { /* not remembered */ }
    if (data) markRow();
  });

  // ---- the hitter box: every hitter this season, whatever the filters. Full-name starts, then last-name starts, then
  // anything containing it or an MLBAM id starting with it, by Swing+ within each ------------------------
  const playerQ = $("playerQ"), menu = $("playerList");
  let hits = [], active = -1, settling = false; // settling: a click on the list left the mouse over the card, where it asked for nothing
  function showPicked() { if (document.activeElement !== playerQ) playerQ.value = hitter ? hitter.name : ""; }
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
    const q = plain(playerQ.value), rank = (h) => {
      const full = plain(h.name);
      return !q || full.startsWith(q) ? 0 : full.slice(full.indexOf(" ") + 1).startsWith(q) ? 1 : full.includes(q) || String(h.id).startsWith(q) ? 2 : 3;
    };
    hits = data.rows.map((h) => [rank(h), h]).filter(([r]) => r < 3).sort((a, b) => a[0] - b[0] || a[1].i - b[1].i).map(([, h]) => h);
    menu.innerHTML = hits.map((h, i) => `<li role="option" id="hitter-${i}"><span>${esc(h.name)}</span><small>${esc(h.team)} ${h.bats}HB, ${h.swing} Swing+</small></li>`).join("")
      || `<li class="none">No ${data.season} hitters with that name</li>`;
    menu.hidden = false;
    menu.scrollTop = 0;
    playerQ.setAttribute("aria-expanded", "true");
    mark(0);
  }
  function start() { if (hitter && playerQ.value === hitter.name) playerQ.value = ""; search(); }
  function take(h) {
    close();
    playerQ.blur();
    if (h) choose(h); else showPicked();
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
  menu.addEventListener("click", (ev) => {
    const li = ev.target.closest("[role=option]");
    if (li) { take(hits[+li.id.slice(7)]); settling = ev.pointerType === "mouse"; }
  });

  // ---- the card's tooltips -------------------------------------------------------------------------------
  const tip = $("tip");
  const pairs = (list) => `<dl>${list.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`;
  function words(el) {
    const T = TRAITS[el.dataset.trait];
    if (el.dataset.tip === "models") {
      return `<strong>${esc(hitter.name)}</strong>` + pairs(["Contact+", "Power+", "HR Power+", "Bat-to-Ball+", "Swing+"].map((g) => { const k = gradeOf(g); return [g, `${hitter[k]}, ${percentile(k, hitter[k])} Percentile`]; }));
    }
    if (el.dataset.tip === "callout") {
      return `<strong>${T.name}</strong>What this part of the swing does to each rate, next to MLB average on the same pitches. BAcon is 1 minus outs per batted ball, and HR/BBE is home runs per batted ball. White is within 0.25% or .0025 of no change.`;
    }
    const v = hitter.is[T.key], [low, high] = ends(T);
    return `<strong>${T.name}</strong><p>${T.about}</p>` + pairs([[esc(hitter.name), T.say(v)], ["Percentile", percentile(T.key, v, T.top)], ["MLB Average", T.say(data.fields[T.key].avg)], ["5th Percentile", low], ["95th Percentile", high]]);
  }
  function openTip(el, x) {
    tip.innerHTML = words(el);
    tip.hidden = false;
    const r = el.getBoundingClientRect(), t = tip.getBoundingClientRect();
    tip.style.left = `${Math.max(12, Math.min(innerWidth - t.width - 12, (x ?? r.left + r.width / 2) - t.width / 2))}px`;
    tip.style.top = `${r.top - t.height - 8 > 8 ? r.top - t.height - 8 : Math.min(r.bottom + 8, innerHeight - t.height - 8)}px`;
  }
  const target = (ev) => ev.target.closest?.("[data-tip]");
  const point = (ev) => { const el = target(ev); if (el && !settling) openTip(el, ev.clientX); else tip.hidden = true; };
  document.addEventListener("pointerover", point);
  document.addEventListener("pointermove", (ev) => { if (settling) { settling = false; point(ev); } });
  document.addEventListener("focusin", (ev) => { const el = target(ev); if (el?.matches(":focus-visible")) openTip(el); });
  document.addEventListener("focusout", () => { tip.hidden = true; });
  document.addEventListener("scroll", () => { tip.hidden = true; }, { passive: true });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") tip.hidden = true; });

  // ---- Share image: the whole card, or its header and grades with one of the charts ---------------------------
  const picture = (F, i = null) => { // named as it is drawn: the visitor may open another hitter before it is saved
    let name = "";
    return {
      draw() {
        name = [...plain(hitter.name).split(" ").map((w) => w[0].toUpperCase() + w.slice(1)), data.season, `${hitter.bats}HB`, ...(F ? TRAITS[F.trait].name : "Swing Grades").split(" ")].join("_") + ".png";
        return Card.png(contents(hitter), i);
      },
      name: () => name,
    };
  };
  const whole = picture();
  ShareImage.attach(png, [
    { heading: "Full Card" }, { copy: whole.draw, name: whole.name }, { download: whole.draw, name: whole.name },
    { heading: "Grades and One Chart" },
    ...FIGURES.map((F, i) => { const p = picture(F, i); return { copy: p.draw, name: p.name, label: `Copy ${TRAITS[F.trait].name}` }; }),
  ]);

  // ---- start --------------------------------------------------------------------------------------------------
  window.addEventListener("hashchange", () => {
    const h = index && readHash();
    if (h && (h.season !== data?.season || h.id !== hitter?.id || (h.side && h.side !== hitter?.bats))) open({ ...h, season: h.season || data?.season });
  });
  // FIGURED is in the address so that a browser doesn't pair this page with an index it kept from before a grade was added
  fetch(`${BASE}index.json?v=${FIGURED.length}-${Math.floor(Date.now() / 3.6e6)}`).then((r) => answer(r).json()).then((ix) => {
    index = ix;
    seasonSel.innerHTML = ix.seasons.map((s) => `<option>${s.season}</option>`).join("");
    const q = new URLSearchParams(location.search), min = parseInt(q.get("min"), 10);
    team = q.get("team") || "";
    bats = BATS.some(([k]) => k === q.get("bats")) ? q.get("bats") : "";
    chips(batsBox, BATS, bats);
    return open({ ...readHash(), min: isFinite(min) && min >= 0 ? min : null });
  }).catch(failed);
})();
