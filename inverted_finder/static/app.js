"use strict";

// The page's whole state (scan, filters, sort, page, selected pair) lives in
// the address, so a reload or a bookmarked link shows the same table. Only
// the latest request's answer is ever drawn, so quick typing cannot let an
// older, slower answer overwrite a newer one.

const MODES = {
  inverse: {
    label: "Inverse pairs",
    tickers: ["ticker_a", "ticker_b"],
    measure: { label: "min |corr|", param: (value) => ["max.corr", String(-value)] },
    stable: "stable: negative in the ranking window and in the window before (a coin flip by chance; read sidak and the size of prior)",
    columns: [
      ["ticker_a", "A", "text"], ["ticker_b", "B", "text"],
      ["corr", "corr", "signed"], ["corr_prior", "prior", "signed"],
      ["stable", "stab", "bool"], ["n", "n", "int"], ["t_stat", "t", "signed2"],
      ["p_value", "p_val", "p"], ["significant_sidak", "sidak", "bool"],
      ["corr_first_half", "half1", "signed"], ["corr_second_half", "half2", "signed"],
      ["ret_a_recent", "ret_A", "pct"], ["ret_b_recent", "ret_B", "pct"],
    ],
    detail: [
      "ticker_a", "ticker_b", "corr", "corr_prior", "n", "t_stat", "p_value", "significant_sidak",
      "stable", "corr_first_half", "corr_second_half", "ret_a_recent", "ret_b_recent", "qualifying",
    ],
  },
  lagged: {
    label: "Delayed pairs",
    tickers: ["leader", "follower"],
    measure: { label: "min strength", param: (value) => ["min.strength", String(value)] },
    stable: "stable: non-zero strength with the same sign in the window before (a coin flip by chance)",
    lag: true,
    columns: [
      ["leader", "leader", "text"], ["follower", "follower", "text"], ["lag_days", "days", "int"],
      ["strength", "strength", "dec"], ["corr_lag", "corr", "signed"], ["corr_lag_rank", "rank", "signed"],
      ["same_day", "day0", "signed"], ["reverse", "revrs", "signed"], ["prior", "prior", "signed"],
      ["stable", "stab", "bool"], ["sign_flip", "flip", "bool"], ["n", "n", "int"],
      ["t_stat", "t", "signed2"], ["p_value", "p_val", "p"], ["significant_sidak", "sidak", "bool"],
      ["ret_leader_recent", "ret leader", "pct"], ["ret_follower_recent", "ret follower", "pct"],
    ],
    detail: [
      "leader", "follower", "lag_days", "strength", "corr_lag", "corr_lag_rank",
      "corr_same_day", "corr_same_day_rank", "corr_reverse", "corr_reverse_rank",
      "corr_lag_prior", "corr_lag_prior_rank", "same_day", "reverse", "prior",
      "stable", "sign_flip", "n", "t_stat", "p_value", "significant_sidak",
      "ret_leader_recent", "ret_follower_recent", "qualifying",
    ],
  },
};

const LABELS = {
  ticker_a: "ticker A", ticker_b: "ticker B",
  corr: "correlation in the ranking window", corr_prior: "correlation in the window before",
  stable: "stable", n: "returns the two tickers share", t_stat: "t statistic",
  p_value: "p value, two-sided", significant_sidak: "significant after the Sidak correction",
  corr_first_half: "correlation over the first half of the window",
  corr_second_half: "correlation over the second half of the window",
  ret_a_recent: "recent return of A", ret_b_recent: "recent return of B",
  leader: "leader", follower: "follower", lag_days: "delay, in trading days",
  strength: "strength: the weaker of the Pearson and the rank correlation",
  corr_lag: "Pearson correlation at that delay", corr_lag_rank: "rank (Spearman) correlation at that delay",
  corr_same_day: "Pearson correlation, same day", corr_same_day_rank: "rank correlation, same day",
  corr_reverse: "Pearson correlation, the other direction at the same delay",
  corr_reverse_rank: "rank correlation, the other direction at the same delay",
  corr_lag_prior: "Pearson correlation at that delay, window before",
  corr_lag_prior_rank: "rank correlation at that delay, window before",
  sign_flip: "same-day and delayed correlations have opposite signs",
  ret_leader_recent: "recent return of the leader", ret_follower_recent: "recent return of the follower",
  same_day: "strength of the same-day link", reverse: "strength of the other direction at the same delay",
  prior: "strength at that delay, window before", qualifying: "kept by the run's own filters",
};

// How the detail panel prints each column, by kind.
const KINDS = {
  text: ["ticker_a", "ticker_b", "leader", "follower"],
  int: ["n", "lag_days"],
  bool: ["stable", "sign_flip", "significant_sidak", "qualifying"],
  p: ["p_value"],
  pct: ["ret_a_recent", "ret_b_recent", "ret_leader_recent", "ret_follower_recent"],
  signed2: ["t_stat"],
};

// [name in the address, checkbox id, column, value sent]: the last one asks for the opposite.
const FLAGS = [
  ["stable", "flag-stable", "stable", "1"],
  ["significant", "flag-significant", "significant_sidak", "1"],
  ["notflip", "flag-notflip", "sign_flip", "0"],
];
const PAGE = 100;

const $ = (selector) => document.querySelector(selector);
const state = readState();
let scans = [];
let current = null;
let sequence = 0;
let typing;

function readState() {
  const params = new URLSearchParams(location.hash.slice(1));
  return {
    scan: params.get("scan") || "",
    q: params.get("q") || "",
    min: params.get("min") || "",
    all: params.get("all") === "1",
    flags: params.get("flags") || "",
    lag: params.get("lag") || "",
    sort: params.get("sort") || "",
    order: params.get("order") === "desc" ? "desc" : "asc",
    offset: pageOffset(params.get("offset")),
    row: params.get("row") || "",
  };
}

function pageOffset(value) {
  const number = Number(value);
  return Number.isFinite(number) && number > 0 ? Math.floor(number / PAGE) * PAGE : 0;  // pages start where they should
}

function writeState() {
  const params = new URLSearchParams();
  const put = (key, value) => {
    if (value !== "" && value !== false) params.set(key, value);
  };
  put("scan", state.scan);
  put("q", state.q);
  put("min", state.min);
  put("all", state.all ? "1" : "");
  put("flags", state.flags);
  put("lag", state.lag);
  put("sort", state.sort);
  put("order", state.order === "desc" ? "desc" : "");
  put("offset", state.offset ? String(state.offset) : "");
  put("row", state.row);
  const hash = params.toString();
  history.replaceState(null, "", hash ? `#${hash}` : location.pathname);
}

function resetFilters() {
  Object.assign(state, { q: "", min: "", all: false, flags: "", lag: "", sort: "", order: "asc", offset: 0, row: "" });
}

function update() {
  writeState();
  load();
}

async function getJson(url) {
  const response = await fetch(url, { cache: "no-store" });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || response.statusText);
  return payload;
}

function kindOf(key) {
  return Object.keys(KINDS).find((kind) => KINDS[kind].includes(key)) || "signed";
}

// --- start up and switching scans -------------------------------------------

async function start() {
  try {
    scans = await getJson("/api/scans");
  } catch (error) {
    showStatus(`Could not list the scans: ${error.message}`);
    return;
  }
  const picker = $("#scan");
  for (const entry of scans) {
    const option = document.createElement("option");
    option.value = entry.name;
    option.textContent = `${MODES[entry.mode].label}: ${entry.name} (${when(entry.generated_at)})`;
    picker.appendChild(option);
  }
  if (!scans.length) {
    $(".toolbar").classList.add("hidden");
    $(".pager").classList.add("hidden");
    showStatus("No scan found in the data folder. Run `python run_scan.py` (or `python run_scan.py --mode lagged`), then reload this page.");
    return;
  }
  if (!scans.some((entry) => entry.name === state.scan)) {
    state.scan = scans[0].name;
    resetFilters();
  }
  bind();
  await show();
}

async function show() {
  if (!scans.some((entry) => entry.name === state.scan)) {  // an edited address can name a scan that is not there
    state.scan = scans[0].name;
    resetFilters();
  }
  current = scans.find((entry) => entry.name === state.scan);
  forgetForeignState();
  $("#scan").value = state.scan;
  renderInfo();
  syncControls();
  writeState();
  await load();
}

function longestLag() {
  return Number((current.meta.settings || {}).max_lag) || 5;  // what the scan's own --max-lag allowed
}

function forgetForeignState() {
  // an edited or stale address can carry a lag, a flag or a sort column that this scan does not have
  const spec = MODES[current.mode];
  if (Number(state.lag) > longestLag()) state.lag = "";
  if (!spec.lag) {
    state.lag = "";
    state.flags = state.flags.split(",").filter((flag) => flag !== "notflip").join(",");
  }
  if (state.sort && !spec.columns.some(([key]) => key === state.sort)) state.sort = "";
}

function bind() {
  $("#scan").addEventListener("change", (event) => {
    state.scan = event.target.value;
    resetFilters();
    show();
  });
  $("#qualifying").addEventListener("change", (event) => {
    state.all = !event.target.checked;
    state.offset = 0;
    update();
  });
  $("#search").addEventListener("input", (event) => {
    clearTimeout(typing);
    typing = setTimeout(() => {
      state.q = event.target.value.trim();
      state.offset = 0;
      update();
    }, 200);
  });
  $("#minimum").addEventListener("change", (event) => {
    state.min = event.target.value.trim();
    state.offset = 0;
    update();
  });
  for (const [, id] of FLAGS) {
    $(`#${id}`).addEventListener("change", () => {
      state.flags = FLAGS.filter(([, other]) => $(`#${other}`).checked).map(([name]) => name).join(",");
      state.offset = 0;
      update();
    });
  }
  $("#lag").addEventListener("change", (event) => {
    state.lag = event.target.value;
    state.offset = 0;
    update();
  });
  $("#reset").addEventListener("click", () => {
    resetFilters();
    show();
  });
  $("#pairs").querySelector("thead").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-key]");
    if (!button) return;
    const key = button.dataset.key;
    if (state.sort === key) {
      state.order = state.order === "asc" ? "desc" : "asc";
    } else {
      state.sort = key;
      state.order = kindOf(key) === "text" ? "asc" : "desc";
    }
    state.offset = 0;
    update();
  });
  $("#previous").addEventListener("click", () => {
    state.offset = Math.max(0, state.offset - PAGE);
    update();
  });
  $("#next").addEventListener("click", () => {
    state.offset = state.offset + PAGE;
    update();
  });
  window.addEventListener("hashchange", () => {
    Object.assign(state, readState());
    show();
  });
}

function syncControls() {
  const spec = MODES[current.mode];
  const lagged = Boolean(spec.lag);
  $("#lag-label").classList.toggle("hidden", !lagged);
  $("#flag-notflip").closest("label").classList.toggle("hidden", !lagged);
  $("#minimum-label").firstChild.nodeValue = `${spec.measure.label} `;
  $("#qualifying").checked = !state.all;
  $("#search").value = state.q;
  $("#minimum").value = state.min;
  $("#minimum").placeholder = "any";
  fillLagMenu(longestLag());
  $("#lag").value = state.lag;
  const flags = state.flags.split(",").filter(Boolean);
  for (const [flag, id] of FLAGS) $(`#${id}`).checked = flags.includes(flag);
}

function fillLagMenu(longest) {
  const menu = $("#lag");
  menu.replaceChildren();
  const any = document.createElement("option");
  any.textContent = "any";
  menu.appendChild(any);
  for (let days = 1; days <= longest; days += 1) {
    const option = document.createElement("option");
    option.value = String(days);
    option.textContent = `${days} day${days === 1 ? "" : "s"}`;
    menu.appendChild(option);
  }
  menu.value = state.lag;
}

// --- the scan's own line -----------------------------------------------------

function renderInfo() {
  const meta = current.meta || {};
  const spec = MODES[current.mode];
  const settings = meta.settings || {};
  const ranking = (meta.windows || {}).ranking || {};
  const prior = (meta.windows || {}).prior || {};
  const tested = meta.tested || {};
  const prices = meta.prices || {};
  const info = $("#info");
  info.replaceChildren();

  const heading = document.createElement("p");
  heading.append(`${spec.label} · universe ${settings.universe || "?"} · run ${when(meta.generated_at)}`);
  if (prices.last_bar_forming) heading.append(" ", warning("the last bar is today's, still forming"));
  if ((prices.missing_days || []).length) {
    heading.append(" ", warning(`no prices for ${prices.missing_days.length} business day(s) ending ${prices.missing_days.at(-1)}`));
  }
  info.appendChild(heading);

  const windows = document.createElement("p");
  windows.textContent = `Ranking window ${ranking.start || "?"} to ${ranking.end || "?"} (${ranking.returns ?? "?"} daily returns)`
    + ` · window before ${prior.returns ? `${prior.start} to ${prior.end} (${prior.returns})` : "none"}`;
  info.appendChild(windows);

  const counts = document.createElement("p");
  let text = `${formatInt(tested.count)} ${tested.unit || "pairs"} across ${formatInt(tested.retained_tickers)} tickers`;
  if ((tested.excluded_tickers || []).length) {
    text += ` (excluded, too few returns: ${tested.excluded_tickers.join(", ")})`;
  }
  text += ` · ${formatInt(meta.qualifying)} kept by the run's filters`
    + ` · ${formatInt(meta.significant)} significant after Sidak (p < ${formatNumber(meta.sidak_alpha)})`;
  if (meta.chance != null) text += ` · about ${Math.round(meta.chance)} would pass by chance, with no timing link`;
  counts.textContent = text;
  info.appendChild(counts);

  const legend = document.createElement("p");
  legend.textContent = `${spec.stable}. Results are statistics, not advice.`;
  info.appendChild(legend);
}

function warning(text) {
  const mark = document.createElement("span");
  mark.className = "warning";
  mark.textContent = text;
  return mark;
}

// --- the table ---------------------------------------------------------------

function pairKey(row) {
  const [first, second] = MODES[current.mode].tickers;
  return `${row[first]}|${row[second]}`;
}

function query() {
  const params = new URLSearchParams({ scan: state.scan, limit: String(PAGE), offset: String(state.offset) });
  if (!state.all) params.set("flag.qualifying", "1");
  if (state.q) params.set("q", state.q);
  if (Number(state.min) > 0) {  // nothing typed: no minimum, not even the run's own
    const [key, value] = MODES[current.mode].measure.param(Number(state.min));
    params.set(key, value);
  }
  const flags = state.flags.split(",").filter(Boolean);
  for (const [flag, , column, wanted] of FLAGS) {
    if (flags.includes(flag)) params.set(`flag.${column}`, wanted);
  }
  if (state.lag) params.set("eq.lag_days", state.lag);
  if (state.sort) {
    params.set("sort", state.sort);
    params.set("order", state.order);
  }
  return params;
}

async function load() {
  const ticket = ++sequence;
  try {
    const page = await getJson(`/api/pairs?${query()}`);
    if (ticket !== sequence) return;
    if (page.total && page.offset >= page.total) {  // a page the scan no longer has: a new run left fewer pairs
      state.offset = Math.floor((page.total - 1) / PAGE) * PAGE;
      writeState();
      return load();
    }
    renderTable(page.rows);
    renderStatus(page);
    await restoreSelection();
  } catch (error) {
    if (ticket === sequence) showStatus(`Could not load the pairs: ${error.message}`);
  }
}

function renderTable(rows) {
  const spec = MODES[current.mode];
  const recent = (current.meta.settings || {}).recent;
  const heading = document.createElement("tr");
  for (const [key, label, format] of spec.columns) {
    const cell = document.createElement("th");
    cell.scope = "col";
    if (format !== "text") cell.className = "number";
    cell.setAttribute("aria-sort", state.sort === key ? (state.order === "asc" ? "ascending" : "descending") : "none");
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.key = key;
    button.textContent = key.startsWith("ret_") && recent ? `${label}(${recent}d)` : label;
    button.title = `Sort by ${LABELS[key] || label}`;
    button.setAttribute("aria-pressed", String(state.sort === key));
    cell.appendChild(button);
    heading.appendChild(cell);
  }

  const body = $("#pairs").querySelector("tbody");
  const fragment = document.createDocumentFragment();
  for (const row of rows) {
    const tr = document.createElement("tr");
    tr.tabIndex = 0;
    tr._row = row;
    tr.dataset.pair = pairKey(row);
    tr.classList.toggle("selected", tr.dataset.pair === state.row);
    for (const [key, , format] of spec.columns) {
      const cell = document.createElement("td");
      cell.textContent = formatValue(row[key], format);
      if (format !== "text") cell.className = "number";
      if (format === "bool" && row[key] === true) cell.classList.add("bool-yes");
      tr.appendChild(cell);
    }
    tr.addEventListener("click", () => selectRow(row));
    tr.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        selectRow(row);
      }
    });
    fragment.appendChild(tr);
  }
  $("#pairs").querySelector("thead").replaceChildren(heading);
  body.replaceChildren(fragment);
}

function renderStatus(page) {
  const from = page.total ? page.offset + 1 : 0;
  const to = Math.min(page.offset + page.rows.length, page.total);
  const pages = Math.max(1, Math.ceil(page.total / PAGE));
  const sorted = state.sort
    ? ` · sorted by ${LABELS[state.sort] || state.sort}, ${state.order === "asc" ? "ascending" : "descending"}`
    : " · in the scan's order";
  showStatus(`${formatInt(page.total)} pair${page.total === 1 ? "" : "s"} out of ${formatInt(current.pairs)} tested`
    + sorted + ` · showing ${formatInt(from)} to ${formatInt(to)} · page ${Math.floor(page.offset / PAGE) + 1} of ${formatInt(pages)}`);
  $("#previous").disabled = page.offset <= 0;
  $("#next").disabled = to >= page.total;
}

function showStatus(text) {
  $("#status").textContent = text;
}

function selectRow(row) {
  state.row = pairKey(row);
  writeState();
  for (const tr of $("#pairs").querySelectorAll("tbody tr")) {
    tr.classList.toggle("selected", tr.dataset.pair === state.row);
  }
  renderDetail(row);
  const panel = $("#detail");
  if (panel.getBoundingClientRect().top >= innerHeight) {  // stacked below the table in a narrow window
    panel.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

async function restoreSelection() {
  if (!state.row) {
    renderDetail(null);
    return;
  }
  const shown = $("#pairs").querySelector(`tr[data-pair="${CSS.escape(state.row)}"]`);
  if (shown) {
    renderDetail(shown._row);
    return;
  }
  const wanted = state.row, ticket = sequence;
  try {  // the selected pair is on another page: look it up exactly, not by a ticker a short name would flood
    const [first, second] = wanted.split("|");
    const [a, b] = MODES[current.mode].tickers;
    const params = new URLSearchParams({ scan: state.scan, [`eq.${a}`]: first, [`eq.${b}`]: second, limit: "1" });
    const page = await getJson(`/api/pairs?${params}`);
    if (ticket !== sequence || state.row !== wanted) return;  // a newer list or click has taken over
    renderDetail(page.rows[0] || null);
  } catch (error) {
    if (ticket === sequence && state.row === wanted) renderDetail(null);
  }
}

// --- the detail panel --------------------------------------------------------

function renderDetail(row) {
  const panel = $("#detail");
  panel.replaceChildren();
  panel._row = row || null;
  if (!row) {
    const placeholder = document.createElement("p");
    placeholder.className = "placeholder";
    placeholder.textContent = "Click a row to see its details.";
    panel.appendChild(placeholder);
    return;
  }
  const spec = MODES[current.mode];
  const [first, second] = spec.tickers;
  const title = document.createElement("h2");
  const delay = row.lag_days ? ` · ${row.lag_days} day${row.lag_days === 1 ? "" : "s"} later` : "";
  title.textContent = `${row[first]} ${current.mode === "lagged" ? "leads" : "against"} ${row[second]}${delay}`;
  panel.appendChild(title);

  if (current.has_closes) {
    const charts = document.createElement("div");
    charts.className = "charts";
    const loading = document.createElement("p");
    loading.className = "placeholder";
    loading.textContent = "Drawing\u2026";
    charts.appendChild(loading);
    panel.appendChild(charts);
    loadChart(row, charts);
  } else {
    const note = document.createElement("p");
    note.className = "note";
    note.textContent = "Prices were not saved with this scan, so there is nothing to draw. Run the scan again to keep them.";
    panel.appendChild(note);
  }

  const list = document.createElement("dl");
  for (const key of spec.detail) {
    const term = document.createElement("dt");
    term.textContent = LABELS[key] || key;
    const value = document.createElement("dd");
    value.textContent = formatValue(row[key], kindOf(key));
    list.append(term, value);
  }
  panel.appendChild(list);
}

// --- the charts: the returns the scan correlated, then the prices ------------

let chartTicket = 0;

async function loadChart(row, container) {
  const ticket = ++chartTicket;
  const spec = MODES[current.mode];
  const [first, second] = spec.tickers;
  const params = new URLSearchParams({
    scan: state.scan, first: row[first], second: row[second], lag: String(row.lag_days || 0),
  });
  try {
    const chart = await getJson(`/api/chart?${params}`);
    if (ticket !== chartTicket) return;  // another pair was clicked meanwhile
    const toggle = document.createElement("label");
    toggle.className = "check";
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = true;
    box.addEventListener("change", () => {
      const prices = container.querySelector(".prices");
      prices.replaceWith(drawPrices(chart, box.checked));
    });
    toggle.append(box, " show the scan's market");
    container.replaceChildren(drawScatter(chart), drawPrices(chart, true), toggle);
  } catch (error) {
    if (ticket !== chartTicket) return;
    const note = document.createElement("p");
    note.className = "note";
    note.textContent = `Could not draw the pair: ${error.message}`;
    container.replaceChildren(note);
  }
}

const SVG = "http://www.w3.org/2000/svg";
const POINT_STYLE = {
  before: { fill: "var(--muted)", r: 2, opacity: 0.45 },
  prior: { fill: "var(--prior-point)", r: 2.6, opacity: 0.85 },
  ranking: { fill: "var(--leader)", r: 2.8, opacity: 0.85 },
};

function svgElement(tag, attributes, text) {
  const element = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes || {})) element.setAttribute(name, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

function figure(className, caption, label) {
  const element = document.createElement("figure");
  element.className = className;
  const title = document.createElement("figcaption");
  title.textContent = caption;
  const svg = svgElement("svg", { role: "img", "aria-label": label });
  element.append(title, svg);
  return [element, svg];
}

function drawScatter(chart) {
  const lag = chart.lag_days;
  const width = 340, height = 300;
  const margin = { left: 46, right: 10, top: 20, bottom: 36 };
  // Each axis reaches to the bulk of its own returns (10% above their 98th
  // percentile, rounded up to a whole percent), so one wild day cannot
  // squeeze the rest into a line; the few points beyond it are drawn hollow
  // on the edge.
  const reachOf = (values) => {
    if (!values.length) return 0.05;
    const magnitudes = values.map(Math.abs).sort((a, b) => a - b);
    const inner = magnitudes[Math.floor(0.98 * (magnitudes.length - 1))];
    return Math.max(0.01, Math.ceil(inner * 1.1 * 100) / 100);
  };
  const reachX = reachOf(chart.returns.map(([x]) => x));
  const reachY = reachOf(chart.returns.map(([, y]) => y));
  const clamp = (value, reach) => Math.max(-reach, Math.min(reach, value));
  const x = (value) => margin.left + ((clamp(value, reachX) + reachX) / (2 * reachX)) * (width - margin.left - margin.right);
  const y = (value) => height - margin.bottom - ((clamp(value, reachY) + reachY) / (2 * reachY)) * (height - margin.top - margin.bottom);
  const when = lag
    ? `${chart.first}'s return ${lag} day${lag === 1 ? "" : "s"} earlier against ${chart.second}'s return`
    : `${chart.first}'s and ${chart.second}'s returns on the same day`;
  const counts = { before: 0, prior: 0, ranking: 0 };
  let beyond = 0;
  for (const [a, b, label] of chart.returns) {
    counts[label] += 1;
    if (Math.abs(a) > reachX || Math.abs(b) > reachY) beyond += 1;
  }
  const [element, svg] = figure("scatter", `Daily returns: ${when}. Each point is one day.`, `Scatter of daily returns: ${when}`);

  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.appendChild(svgElement("line", { x1: x(0), x2: x(0), y1: margin.top, y2: height - margin.bottom, class: "axis" }));
  svg.appendChild(svgElement("line", { x1: margin.left, x2: width - margin.right, y1: y(0), y2: y(0), class: "axis" }));
  for (const value of [-reachX, 0, reachX]) {
    svg.appendChild(svgElement("text", { x: x(value), y: height - margin.bottom + 14, class: value === 0 ? "tick x zero" : "tick x" }, percent(value)));
  }
  for (const value of [-reachY, 0, reachY]) {
    svg.appendChild(svgElement("text", { x: margin.left - 6, y: y(value) + 4, class: value === 0 ? "tick y zero" : "tick y" }, percent(value)));
  }
  svg.appendChild(svgElement("text", { x: width - margin.right, y: height - 4, class: "axis-title x" }, chart.first));
  svg.appendChild(svgElement("text", { x: 4, y: 10, class: "axis-title y" }, chart.second));
  for (const window of ["before", "prior", "ranking"]) {  // the points the scan ranked are drawn last, on top
    const group = svgElement("g", { fill: POINT_STYLE[window].fill, opacity: POINT_STYLE[window].opacity });
    for (const [a, b, label] of chart.returns) {
      if (label !== window) continue;
      const point = svgElement("circle", { cx: x(a).toFixed(1), cy: y(b).toFixed(1), r: POINT_STYLE[window].r });
      if (Math.abs(a) > reachX || Math.abs(b) > reachY) {
        point.setAttribute("fill", "none");
        point.setAttribute("stroke", POINT_STYLE[window].fill);
        point.setAttribute("stroke-width", 1.3);
      }
      group.appendChild(point);
    }
    svg.appendChild(group);
  }
  const legend = document.createElement("p");
  legend.className = "legend";
  const items = [["ranking", `ranking window (${counts.ranking})`], ["prior", `window before (${counts.prior})`], ["before", `earlier (${counts.before})`]];
  for (const [window, label] of items) {
    const item = document.createElement("span");
    item.style.background = POINT_STYLE[window].fill;
    legend.append(item, `${label}  `);
  }
  if (beyond) legend.append(`· ${beyond} beyond the axes, drawn hollow on the edge`);
  element.appendChild(legend);
  return element;
}

function drawPrices(chart, showMarket) {
  const width = 340, height = 200;
  const margin = { left: 42, right: 8, top: 8, bottom: 18 };
  const series = [["first", "var(--leader)", ""], ["second", "var(--follower)", ""]];
  if (showMarket) series.push(["market", "var(--market)", "4 3"]);
  const values = series.flatMap(([key]) => chart.prices[key]);
  let low = Math.min(...values), high = Math.max(...values);
  const padding = (high - low) * 0.05 || 1;
  low -= padding;
  high += padding;
  const count = chart.dates.length;
  const span = Math.max(1, count - 1);  // a single date would divide by zero
  const x = (index) => margin.left + (index / span) * (width - margin.left - margin.right);
  const y = (value) => height - margin.bottom - ((value - low) / (high - low)) * (height - margin.top - margin.bottom);
  const [element, svg] = figure("prices", `Adjusted closes from the scan, both at 100 on ${chart.dates[0]}.`, `Adjusted closes of ${chart.first} and ${chart.second} from ${chart.dates[0]} to ${chart.dates[count - 1]}, rebased to 100`);

  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const onOrAfter = (date) => chart.dates.findIndex((day) => day >= date);
  const rankingAt = onOrAfter(chart.windows.ranking_start);
  const priorAt = chart.windows.prior_start ? onOrAfter(chart.windows.prior_start) : null;
  if (priorAt !== null && priorAt >= 0 && rankingAt >= 0) {
    svg.appendChild(svgElement("rect", { x: x(priorAt), y: margin.top, width: x(rankingAt) - x(priorAt), height: height - margin.top - margin.bottom, fill: "var(--prior)" }));
  }
  if (rankingAt >= 0) {
    svg.appendChild(svgElement("line", { x1: x(rankingAt), x2: x(rankingAt), y1: margin.top, y2: height - margin.bottom, class: "window" }));
    svg.appendChild(svgElement("text", { x: x(rankingAt) + 4, y: margin.top + 10, class: "window-label" }, "ranking window"));
  }
  for (const [key, stroke, dash] of series) {
    const points = chart.prices[key].map((value, index) => `${x(index).toFixed(1)},${y(value).toFixed(1)}`).join(" ");
    const line = svgElement("polyline", { points, fill: "none", stroke, "stroke-width": 1.5 });
    if (dash) line.setAttribute("stroke-dasharray", dash);
    svg.appendChild(line);
  }
  svg.appendChild(svgElement("text", { x: margin.left - 6, y: y(high) + 10, class: "tick y" }, Math.round(high)));
  svg.appendChild(svgElement("text", { x: margin.left - 6, y: y(low) - 4, class: "tick y" }, Math.round(low)));
  svg.appendChild(svgElement("text", { x: margin.left, y: height - 4, class: "tick date" }, chart.dates[0]));
  svg.appendChild(svgElement("text", { x: width - margin.right, y: height - 4, class: "tick date end" }, chart.dates[count - 1]));
  const legend = document.createElement("p");
  legend.className = "legend";
  for (const [label, color] of [[chart.first, "var(--leader)"], [chart.second, "var(--follower)"], ["scan's market", "var(--market)"]]) {
    const item = document.createElement("span");
    item.style.background = color;
    legend.append(item, `${label}  `);
  }
  element.appendChild(legend);
  return element;
}

function percent(value) {
  return `${value > 0 ? "+" : ""}${Math.round(value * 100)}%`;
}

// --- formatting --------------------------------------------------------------

function formatValue(value, format) {
  if (value === null || value === undefined || Number.isNaN(value)) return "–";
  switch (format) {
    case "text": return String(value);
    case "int": return String(value);
    case "bool": return value ? "yes" : "no";
    case "signed": return signed(value, 3);
    case "signed2": return signed(value, 2);
    case "dec": return value.toFixed(3);
    case "p": return formatNumber(value);
    case "pct": return `${value >= 0 ? "+" : "-"}${(Math.abs(value) * 100).toFixed(1)}%`;
    default: return String(value);
  }
}

function signed(value, digits) {
  const rounded = Math.abs(value).toFixed(digits);
  return Number(rounded) === 0 ? (0).toFixed(digits) : `${value > 0 ? "+" : "-"}${rounded}`;
}

function formatInt(value) {
  return Number.isFinite(value) ? value.toLocaleString("en-US") : String(value ?? "?");
}

function formatNumber(value) {
  return typeof value === "number" && Number.isFinite(value) ? value.toExponential(1) : "?";
}

function when(iso) {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? String(iso ?? "?") : date.toLocaleString("en-US");
}

start();
