// Hitter Heatmaps page: a hitter's four maps for a season, together or one at a time, a side at a time
// for a switch hitter. Data, from build.py (Blandalytics/pitch-modeling, site/hitter-heatmaps): the bucket's
// hitter-heatmaps/index.json (read at an hourly ?v=) lists every season's hitters, and a chart is one
// record of <season>.bin, under 1 KB, read with a Range request at ?v=<index v>.
// The leaderboard beside it is leaders-<season>.json, a row per hitter.
// The URL hash holds the state: #<season>/<player>/<L|R>/<all or a value>, e.g. #2026/665742/L/all
(function () {
  "use strict";
  // ?data=<url> swaps in a local build, on a local server only
  const LOCAL = /^(localhost|127\.0\.0\.1)$/.test(location.hostname);
  const BASE = ((LOCAL && new URLSearchParams(location.search).get("data")) || `${location.origin}/data/`) + "hitter-heatmaps/";
  const H = window.HitterHeatmaps;
  const $ = (id) => document.getElementById(id);
  const playerQ = $("playerQ"), playerList = $("playerList"), seasonSel = $("season"), valueBox = $("value"), batsBox = $("bats");
  const status = $("status"), results = $("results"), fig = $("fig"), figure = $("figure"), png = $("png");
  const ALL = "all";
  const ABOUT = {
    all: "Each map is the hitter against what MLB hitters would be expected to do with the same pitches. Red is where they swing more (Aggression) or gain runs (the other three), blue where they swing less or lose runs.",
    aggression: "Swings against how often these pitches are expected to be swung at. Red is where the hitter swings more, blue where they swing less. Neither is good or bad on its own.",
    decisions: "The value of choosing to swing or take, against what the pitch was expected to be worth. Red is where those choices gain runs, blue where they cost them.",
    contact: "What the hitter's swings turn into (whiffs, fouls and balls in play), against a typical swing at the same pitch. Red is where they gain runs, blue where they cost them.",
    power: "How hard and at what angles the hitter's batted balls are hit, against a typical ball in play on the same pitch. Red is where they gain runs, blue where they cost them.",
  };

  let index = null, roster = [], byId = {}, shown = null, seq = 0;
  let state = { season: null, player: null, side: null, value: ALL };
  const cache = {};

  // ---- helpers ----------------------------------------------------------------------------------
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const thousands = (n) => Number(n).toLocaleString("en-US");
  const seen = (e) => Object.values(e.sides).reduce((a, [, n]) => a + n, 0);
  const isValue = (v) => v === ALL || H.VALUES.some((x) => x.key === v);
  function answer(r) {
    if (!r.ok) throw Object.assign(new Error(`${r.status} ${r.url}`), { status: r.status });
    return r;
  }
  // a season's hitters, most pitches first: {id, name, sides: {L: [row in the .bin, pitches]}}, the side
  // batted from most first
  function rosterOf(season) {
    const [ids, sides, pitches] = index.seasons[season], by = new Map();
    ids.forEach((id, row) => {
      if (!by.has(id)) by.set(id, { id, name: index.names[id], sides: [] });
      by.get(id).sides.push([sides[row], [row, pitches[row]]]);
    });
    return [...by.values()].map((e) => ({ ...e, sides: Object.fromEntries(e.sides.sort((a, b) => b[1][1] - a[1][1])) }))
      .sort((a, b) => seen(b) - seen(a));
  }
  function record(season, row) {
    const key = `${season}/${row}`, from = row * index.size;
    if (!cache[key]) {
      cache[key] = fetch(`${BASE}${season}.bin?v=${index.v}`, { headers: { Range: `bytes=${from}-${from + index.size - 1}` } })
        .then((r) => answer(r).arrayBuffer().then((b) => (r.status === 206 ? b : b.slice(from, from + index.size))))  // 200: all of it
        .then((b) => {
          if (b.byteLength !== index.size) throw new Error(`${key}: ${b.byteLength} bytes`);
          return H.parse(b);
        }).catch((e) => { delete cache[key]; throw e; });
    }
    return cache[key];
  }
  function setStatus(text, err) { status.textContent = text; status.hidden = !text; status.classList.toggle("err", !!err); }
  function failed(err) {
    console.error(err);
    setStatus(err.status === 401 ? "Your sign-in has expired. Reload the page to sign in again."
      : "Couldn't load the hitter data. Try again in a moment.", true);
  }

  // ---- the link ---------------------------------------------------------------------------------
  function writeHash() {
    const h = `#${state.season}/${state.player}/${state.side}/${state.value}`;
    if (location.hash !== h) history.replaceState(null, "", location.pathname + location.search + h);
  }
  function readHash() {
    const [season, player, side, value] = location.hash.slice(1).split("/");
    if (!season) return null;
    return { season: +season || null, player: +player || null, side: /^[LR]$/.test(side || "") ? side : null, value: isValue(value) ? value : null };
  }

  // ---- drawing ----------------------------------------------------------------------------------
  const sheet = (s) => [s.all.slice(0, 2), s.all.slice(2)];
  function drawShown() {
    const w = Math.round(figure.clientWidth);
    if (shown && w) return H.render(fig, { ...shown, charts: shown.i < 0 ? sheet(shown) : [[shown.all[shown.i]]] }, w, Math.max(1, window.devicePixelRatio || 1));
    return null;
  }
  let drawnAt = 0;
  new ResizeObserver(() => {
    const w = Math.round(figure.clientWidth);
    if (w && w !== drawnAt) { drawnAt = w; drawShown(); }
  }).observe(figure);

  function chips(box, name, items, on) {
    box.innerHTML = items.map(([k, label]) =>
      `<button type="button" class="plpd-chip" data-${name}="${k}" aria-pressed="${k === on}">${esc(label)}</button>`).join("");
  }

  // ---- state changes ----------------------------------------------------------------------------
  async function go(change) {
    const mine = ++seq;
    state = { ...state, ...change };
    const seasons = Object.keys(index.seasons).map(Number).sort((a, b) => b - a);
    if (!seasons.includes(state.season)) state.season = seasons[0];
    seasonSel.innerHTML = seasons.map((s) => `<option value="${s}">${s}</option>`).join("");
    seasonSel.value = String(state.season);
    seasonSel.disabled = seasons.length < 2;
    chips(valueBox, "value", [[ALL, "All"], ...H.VALUES.map((v) => [v.key, v.name])], state.value);
    try {
      roster = rosterOf(state.season);
      byId = Object.fromEntries(roster.map((e) => [e.id, e]));
      showBoard();
      playerQ.disabled = false;
      const e = byId[state.player];
      if (!e) {  // a hitter without a map that season: say so rather than show someone else
        shown = null; results.hidden = true; png.disabled = true; $("batsField").hidden = true;
        committed = true; playerQ.value = "";
        setStatus(`That hitter has no ${state.season} map: it takes ${index.min} pitches seen from one side of the plate. Pick another hitter or season.`);
        return;
      }
      const sides = Object.keys(e.sides);
      if (!sides.includes(state.side)) state.side = sides[0];
      const [row, n] = e.sides[state.side], doc = await record(state.season, row);
      if (mine !== seq) return;
      writeHash();
      markBoardRow();
      showPicked(e);
      $("batsField").hidden = sides.length < 2;
      chips(batsBox, "side", [["L", "Left"], ["R", "Right"]].filter(([s]) => sides.includes(s)), state.side);
      const i = H.VALUES.findIndex((v) => v.key === state.value), what = H.VALUES[i];
      shown = { name: e.name, season: state.season, side: state.side, zone: doc.zone,
        all: H.VALUES.map((v, k) => ({ value: v.key, total: doc.total[k], map: doc.maps[k] })), i };
      $("aboutTitle").textContent = what ? what.name : "All Four Maps";
      $("aboutText").textContent = ABOUT[state.value];
      $("vals").innerHTML = H.VALUES.map((v, k) => `<div class="val${k === i ? " on" : ""}"><span>${v.name}</span>`
        + `<b>${H.signed(doc.total[k], v.digits)}</b><i>${v.unit} per 100 pitches</i></div>`).join("");
      $("sample").textContent = `${thousands(n)} pitches seen${sides.length > 1 ? ` batting ${state.side === "L" ? "left" : "right"}` : ""} in ${state.season}. `
        + "Everything is against MLB average, which is 0.";
      fig.setAttribute("aria-label", `${e.name}'s ${state.season} ${what ? `${what.name} map` : "heatmaps"} as a ${state.side === "L" ? "left" : "right"}-handed batter: `
        + H.VALUES.filter((v) => !what || v === what).map((v) => `${v.name} ${H.signed(doc.total[H.VALUES.indexOf(v)], v.digits)} ${v.unit.toLowerCase()}`).join(", ")
        + ` per 100 pitches, over ${thousands(n)} pitches`);
      setStatus("");
      results.hidden = false;
      png.disabled = false;
      drawnAt = Math.round(figure.clientWidth);
      await drawShown();
    } catch (err) {
      if (mine === seq) failed(err);
    }
  }
  seasonSel.addEventListener("change", () => go({ season: +seasonSel.value }));
  // the chips are rebuilt on every change, so the one pressed is given the focus back
  function onChip(box, name) {
    box.addEventListener("click", (ev) => {
      const b = ev.target.closest(`button[data-${name}]`);
      if (!b) return;
      const v = b.dataset[name];
      go({ [name]: v }).then(() => { if (document.activeElement === document.body) box.querySelector(`[data-${name}="${v}"]`)?.focus({ preventScroll: true }); });
    });
  }
  onChip(valueBox, "value");
  onChip(batsBox, "side");

  // ---- the leaderboard, laid out as the pitcher cards' grades table. Every hitter with the minimum pitches, both sides of a
  // switch hitter together, by Process: the three values in runs, added up. Colored on the maps' blue
  // and red, white at 0 and full color at FULL, about the 95th percentile of a regular. ----
  const board = $("board"), boardTable = $("boardTable"), boardMin = $("boardMin"), boardBox = $("boardBox"), BOARD_MIN = 1000;
  const COLUMNS = [  // key, label, digits, full color, title
    ["process", "Process", 2, 1.2, "Decisions, Contact and Power added together, in runs per 100 pitches"],
    ["decisions", "Decisions", 2, 0.6, "Runs per 100 pitches"],
    ["contact", "Contact", 2, 0.7, "Runs per 100 pitches"],
    ["power", "Power", 2, 1.2, "Runs per 100 pitches"],
    ["aggression", "Aggression", 1, 8.5, "Swings per 100 pitches, not part of Process"],
  ];
  const tables = {};
  let boardSeason = null, sortBy = "process", sortAsc = false, rowShown = null;
  function leaders(season) {
    if (!tables[season]) {
      tables[season] = fetch(`${BASE}leaders-${season}.json?v=${index.v}`).then((r) => answer(r).json())
        .then(([ids, n, a, d, c, p]) => ids.map((id, i) => ({
          id, name: index.names[id], n: n[i], aggression: a[i] / 10, decisions: d[i] / 100, contact: c[i] / 100, power: p[i] / 100,
          process: (d[i] + c[i] + p[i]) / 100,
        }))).catch((e) => { delete tables[season]; throw e; });
    }
    return tables[season];
  }
  function showBoard() {
    const season = state.season;
    if (boardSeason === season) return;
    boardSeason = season;
    leaders(season).then((rows) => { if (boardSeason === season) drawBoard(rows); })
      .catch((err) => { console.error(err); if (boardSeason === season) { board.hidden = true; boardSeason = null; } });
  }
  function minPitches() {
    const n = parseInt(boardMin.value, 10);
    return isFinite(n) && n >= 0 ? n : BOARD_MIN;
  }
  const lastName = (name) => normalize(name.replace(/\s+(Jr\.|Sr\.|II|III|IV)$/, "")).split(" ").slice(-1)[0];
  function cell(v, digits, full, cls) {
    const t = Math.min(1, Math.abs(v) / full), to = v < 0 ? [152, 179, 222] : [240, 138, 138];
    return `<td class="x ${cls}" style="color:rgb(${to.map((x) => Math.round(255 + (x - 255) * t))})">${H.signed(v, digits)}</td>`;
  }
  function drawBoard(all) {
    const min = minPitches(), season = boardSeason, rows = all.filter((e) => e.n >= min);
    $("boardSum").innerHTML = `Leaderboard <span class="n">· ${rows.length} hitter${rows.length === 1 ? "" : "s"} with ${thousands(min)}+ pitches · per 100 pitches</span>`;
    board.hidden = false;
    rowShown = null;
    if (!rows.length) {
      boardTable.innerHTML = `<tbody><tr><td class="none">No ${season} hitters with ${thousands(min)}+ pitches seen.</td></tr></tbody>`;
      return;
    }
    const rank = new Map(rows.slice().sort((a, b) => b.process - a.process).map((e, i) => [e.id, i + 1]));
    const key = (e) => (sortBy === "who" ? `${lastName(e.name)} ${e.name}` : e[sortBy]);
    const list = rows.map((e) => [key(e), e]).sort(([a, x], [b, y]) => {
      const c = typeof a === "string" ? a.localeCompare(b) : a - b;
      return (sortAsc ? c : -c) || rank.get(x.id) - rank.get(y.id);
    }).map(([, e]) => e);
    const head = (col, label, cls = "", title = "") =>
      `<th scope="col" class="${cls}" aria-sort="${sortBy === col ? (sortAsc ? "ascending" : "descending") : "none"}"${title ? ` title="${esc(title)}"` : ""}>`
      + `<button type="button" data-sort="${col}">${label}</button></th>`;
    const edge = (k) => (k === "process" || k === "aggression" ? "first" : "");
    const bats = (e) => { const s = Object.keys(byId[e.id].sides); return s.length > 1 ? "S" : s[0]; };
    const wrap = boardTable.parentNode, top = wrap.scrollTop, left = wrap.scrollLeft;
    boardTable.innerHTML = `<thead><tr><th scope="col" class="rk">#</th>${head("who", "Hitter", "who")}${head("n", "Pitches", "", "Pitches seen")}`
      + COLUMNS.map(([k, label, , , title]) => head(k, label, edge(k), title)).join("") + "</tr></thead><tbody>"
      + list.map((e) => `<tr data-id="${e.id}"><td class="rk">${rank.get(e.id)}</td>`
        + `<td class="who"><a href="#${season}/${e.id}">${esc(e.name)}</a><span class="meta">${bats(e)}</span></td><td>${thousands(e.n)}</td>`
        + COLUMNS.map(([k, , digits, full]) => cell(e[k], digits, full, edge(k))).join("") + "</tr>").join("") + "</tbody>";
    wrap.scrollTop = top; wrap.scrollLeft = left;
    markBoardRow();
  }
  // the hitter on show: their row marked, and scrolled into the table's own box (never the page)
  function markBoardRow() {
    const wrap = boardTable.parentNode, tr = boardTable.querySelector(`tr[data-id="${state.player}"]`);
    boardTable.querySelector("tr.on")?.classList.remove("on");
    if (!tr) { rowShown = null; return; }
    tr.classList.add("on");
    if (rowShown === state.player) return;
    rowShown = state.player;
    if (!boardBox.open) { rowShown = null; return; }
    const headH = boardTable.tHead.offsetHeight, top = tr.offsetTop, bottom = top + tr.offsetHeight;
    if (top - headH < wrap.scrollTop) wrap.scrollTop = top - headH;
    else if (bottom > wrap.scrollTop + wrap.clientHeight) wrap.scrollTop = bottom - wrap.clientHeight;
  }
  const redraw = () => leaders(state.season).then(drawBoard).catch(failed);
  boardTable.addEventListener("click", (ev) => {
    const b = ev.target.closest("button[data-sort]");
    if (b) {
      const col = b.dataset.sort;
      if (sortBy === col) sortAsc = !sortAsc;
      else { sortBy = col; sortAsc = col === "who"; }   // names A-Z, numbers highest first
      redraw().then(() => boardTable.querySelector(`[data-sort="${col}"]`)?.focus({ preventScroll: true }));
      return;
    }
    // a click anywhere in a row opens that hitter above; with a modifier the name's link opens a new
    // tab as usual, and a drag that selects text isn't a click
    const tr = ev.target.closest("tr[data-id]");
    if (!tr || ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
    if (!ev.target.closest("a") && String(window.getSelection()).trim()) return;
    ev.preventDefault();
    rowShown = +tr.dataset.id;  // already in view
    go({ player: rowShown, side: null }).then(() => {
      const r = figure.getBoundingClientRect();
      if (Math.min(r.bottom, window.innerHeight) - Math.max(r.top, 0) < Math.min(r.height, window.innerHeight) / 2) figure.scrollIntoView({ behavior: "smooth" });
    });
  });
  const OPEN_KEY = "hitter-heatmaps-board";  // folded or not, remembered as on the cards
  try { if (localStorage.getItem(OPEN_KEY) === "0") boardBox.open = false; } catch { /* no storage: open */ }
  boardBox.addEventListener("toggle", () => {
    try { localStorage.setItem(OPEN_KEY, boardBox.open ? "1" : "0"); } catch { /* not remembered */ }
    if (boardBox.open && boardTable.tHead) markBoardRow();
  });
  let minTimer = null;
  boardMin.addEventListener("input", () => { clearTimeout(minTimer); minTimer = setTimeout(redraw, 250); });

  // ---- the hitter box: full-name starts, then last-name starts, then anything containing it or an
  // MLBAM id starting with it, most pitches first within each (swing-locations' name entry) -------
  let suggested = [], active = -1, committed = false;
  const normalize = (t) => t.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/[^a-z0-9 ]/g, "").replace(/\s+/g, " ").trim();
  function showPicked(e) {
    if (document.activeElement === playerQ && !committed) return;
    playerQ.value = e ? e.name : "";
    committed = true;
  }
  function suggestions(query) {
    const q = normalize(query);
    if (!q) return roster.slice();
    const rank = (e) => {
      const full = normalize(e.name), last = full.slice(full.indexOf(" ") + 1);
      return full.startsWith(q) ? 0 : last.startsWith(q) ? 1 : full.includes(q) || String(e.id).startsWith(q) ? 2 : 3;
    };
    return roster.map((e) => [rank(e), e]).filter(([r]) => r < 3).sort((a, b) => a[0] - b[0]).map(([, e]) => e);
  }
  function showSuggestions() {
    suggested = suggestions(playerQ.value);
    active = -1;
    playerList.innerHTML = suggested.map((e, i) => {
      const sides = Object.keys(e.sides), note = `${sides.length > 1 ? "Both sides" : `Bats ${sides[0]}`} - ${thousands(seen(e))} pitches`;
      return `<li role="option" id="hitter-${i}" data-index="${i}" aria-selected="${e.id === state.player}"><span>${esc(e.name)}</span><small>${note}</small></li>`;
    }).join("");
    playerList.hidden = !suggested.length;
    playerQ.setAttribute("aria-expanded", String(!!suggested.length));
  }
  function hideSuggestions() {
    playerList.hidden = true;
    playerQ.setAttribute("aria-expanded", "false");
    playerQ.removeAttribute("aria-activedescendant");
    suggested = []; active = -1;
  }
  function setActive(i, scroll) {
    if (active >= 0 && playerList.children[active]) playerList.children[active].classList.remove("active");
    active = i;
    const li = playerList.children[i];
    li.classList.add("active");
    playerQ.setAttribute("aria-activedescendant", li.id);
    if (scroll) li.scrollIntoView({ block: "nearest" });
  }
  function startSearch() {
    if (committed) { playerQ.value = ""; committed = false; }
    showSuggestions();
  }
  function pick(e) {
    hideSuggestions();
    committed = true;
    playerQ.value = e.name;
    playerQ.blur();
    go({ player: e.id, side: null });
  }
  playerQ.addEventListener("input", () => { committed = false; showSuggestions(); });
  playerQ.addEventListener("focus", startSearch);
  playerQ.addEventListener("click", () => { if (playerList.hidden) startSearch(); });
  playerQ.addEventListener("blur", () => setTimeout(() => {
    if (document.activeElement === playerQ) return;
    hideSuggestions();
    if (!committed) { committed = true; playerQ.value = byId[state.player] ? byId[state.player].name : ""; }
  }, 150));
  playerQ.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") { hideSuggestions(); playerQ.blur(); return; }
    const move = ev.key === "ArrowDown" ? 1 : ev.key === "ArrowUp" ? -1 : 0;
    if (move) {
      ev.preventDefault();
      if (playerList.hidden) showSuggestions();
      const n = suggested.length;
      if (n) setActive(active < 0 ? (move > 0 ? 0 : n - 1) : (active + move + n) % n, true);
    } else if (ev.key === "Enter" && !playerList.hidden) {
      ev.preventDefault();
      if (suggested.length) pick(suggested[Math.max(active, 0)]);
    }
  });
  playerList.addEventListener("pointerdown", (ev) => { if (ev.pointerType === "mouse") ev.preventDefault(); });
  playerList.addEventListener("click", (ev) => {
    const li = ev.target.closest("li");
    if (li) pick(suggested[+li.dataset.index]);
  });
  playerList.addEventListener("pointermove", (ev) => {
    const li = ev.target.closest("li");
    if (li && +li.dataset.index !== active) setActive(+li.dataset.index);
  });

  // ---- Share image: all four maps on one sheet, the Python's, 2264 px wide -----------------------
  let sharedName = "Hitter_Heatmap.png";
  ShareImage.image(png, async () => {
    if (!shown) throw new Error("no chart");
    const s = shown, c = document.createElement("canvas");
    sharedName = [normalize(s.name).replace(/ /g, "_"), s.season, `${s.side}HB`].join("_") + ".png";
    await H.render(c, { ...s, charts: sheet(s) }, H.SHEET, 2);
    return new Promise((res, rej) => c.toBlob((b) => (b ? res(b) : rej(new Error("no image"))), "image/png"));
  }, () => sharedName);

  // ---- start ------------------------------------------------------------------------------------
  const from = (h, d) => ({ season: h.season || d.season, player: h.player || d.player, side: h.side || null, value: h.value || state.value });
  window.addEventListener("hashchange", () => {
    const h = index && readHash();
    if (h) go(from(h, state));
  });
  fetch(`${BASE}index.json?v=${Math.floor(Date.now() / 3.6e6)}`).then((r) => {
    return answer(r).json();
  }).then((ix) => { index = ix; return go(from(readHash() || {}, ix.default)); }).catch(failed);
})();
