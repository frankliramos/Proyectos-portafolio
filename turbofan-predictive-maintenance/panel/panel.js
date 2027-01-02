function panel(ui) {
  const { main, $, $$, t, nf, esc, memory } = ui;
  const STEP = 24, BAND = 10, ROWS = 100, SIDE = ["sensor_4", "sensor_11"];
  const COLOR = { critical: "#ec846c", warning: "#f0ca74", ok: "#78cbc8", none: "#c9d3d6" }, STATES = Object.keys(COLOR);
  const BLADES = Array.from({ length: 14 }, (_, i) => `<path d="M23.2 20Q21.6 13.5 25.2 8.2L28 9Q25.2 14 25.2 20Z" transform="rotate(${(i * 360 / 14).toFixed(1)} 24 24)"/>`).join("");
  const rotor = (v, full) => `<svg viewBox="0 0 48 48" aria-hidden="true"><circle class="ring" cx="24" cy="24" r="20"/><circle class="arc" cx="24" cy="24" r="20" style="--d:${(125.66 * Math.min(1, (v ?? 0) / full || 0)).toFixed(1)}"/><g class="fan">${BLADES}<circle cx="24" cy="24" r="4.6"/></g></svg>`;
  const label = c => c.startsWith("sensor_") ? t("sensor", { n: c.slice(7) }) : c.startsWith("op_setting_") ? t("setting", { n: c.slice(11) }) : c;
  const cycles = v => v == null ? "–" : nf(v, 1);
  const signed = v => v == null ? "–" : (v > 0 ? "+" : "") + nf(v, 1);
  const today = () => new Date().toISOString().slice(0, 10).replaceAll("-", "");

  let fleet = [], max = 1, lists, list = [], shown = 0, drawn = null, sideCharts = [], moreCharts = [], histogram;
  /* memory conserva lo elegido al cambiar de idioma */
  const S = memory.state ??= { sel: null, tab: null, critical: null, warning: null, sensors: null, from: null, to: null, rows: 10, filter: "all", open: false };
  const series = memory.series ??= new Map();
  const state = v => v == null ? "none" : v < S.critical ? "critical" : v < S.warning ? "warning" : "ok";
  const full = s => ({ critical: S.critical, warning: S.warning })[s] || max;

  main.innerHTML = `<section class="engines">
    <div class="head"><h1></h1><div class="split" aria-hidden="true"></div>
      <div class="pickers"><div class="tally" role="group" aria-label="${t("states")}"></div>
        <label class="seek"><span>${t("search")}</span><input class="field" type="search" inputmode="numeric" autocomplete="off" placeholder="${t("number")}"></label></div></div>
    <div class="fleetbox" style="--i:1"><div class="row between"><h2 class="lead" aria-live="polite"></h2><span class="note shown"></span></div>
      <div class="fleet"></div><button class="btn load"></button><p class="note scale-note"></p></div>
    <div class="glass side" style="--i:2"><div class="unit"><div class="bigfan"></div><div><div class="tag"></div><div class="big"></div><div class="note left"></div></div></div>
      <dl class="facts"></dl><div class="series"></div></div>
  </section>
  <section class="extra">
    <details class="glass wide"><summary></summary><div class="explore">
      <div class="chips" role="group" aria-label="${t("choose")}"></div>
      <div class="row"><label class="row">${t("cycles_from")} <input class="field from" type="number" min="1"></label><label class="row">${t("cycles_to")} <input class="field to" type="number" min="1"></label><button class="btn whole">${t("all_cycles")}</button></div>
      <div class="multiples"></div>
      <h2>${t("stats")}</h2><div class="scroll stats" tabindex="0" role="region" aria-label="${t("stats")}"></div>
      <div class="row between"><h2>${t("rows")}</h2><div class="row">${ui.seg("rows", t("rows"), [[10, t("last", { n: 10 })], [50, t("last", { n: 50 })], [0, t("everything")]], S.rows)}<button class="btn save">${t("download")}</button></div></div>
      <div class="scroll raw" tabindex="0" role="region" aria-label="${t("rows")}"></div></div></details>
    <div class="glass"><h2>${t("spread")}</h2><p class="note">${t("spread_note", { n: BAND })}</p><div class="chart spread"></div>
      <div class="limits"><label><span class="row between"><span class="tag critical">${t("critical_below")}</span><output></output></span><input type="range" data-limit="critical" min="0" max="200" step="5"></label>
        <label><span class="row between"><span class="tag warning">${t("warning_below")}</span><output></output></span><input type="range" data-limit="warning" min="0" max="300" step="5"></label></div></div>
    <div class="glass everyone"><div class="row between"><h2>${t("all_engines")}</h2><button class="btn save-all">${t("download")}</button></div>
      <div class="filters"></div><div class="scroll" tabindex="0" role="region" aria-label="${t("all_engines")}"><table><thead><tr><th>${t("col_engine")}</th><th class="num">${t("col_rul")}</th><th class="num">${t("col_real")}</th><th>${t("col_state")}</th></tr></thead><tbody></tbody></table></div><p class="note total"></p></div>
    <div class="glass wide"><h2>${t("test_results")}</h2><p class="results"></p><p class="note test_scope"></p></div>
    <div class="glass wide"><h2>${t("help")}</h2><div class="help">${["read", "compare", "limits"].map(k => `<div><h3>${t("help_" + k)}</h3><p>${t(`help_${k}_text`)}</p></div>`).join("")}</div>
      <div class="row between about"><p class="note">${t("model")} <a class="card" target="_blank" rel="noopener">${t("model_card")}</a></p><button class="btn again">${t("recompute")}</button></div></div>
  </section>`;
  const box = $(".fleet"), side = $(".side"), load = $(".load"), input = $(".seek input"), details = $("details");

  /* ---- Lista de motores ---- */
  /* Solo se pinta un tramo: la lista puede tener cientos de motores */
  function more(focus) {
    const from = shown; shown = Math.min(list.length, shown + STEP);
    box.insertAdjacentHTML("beforeend", list.slice(from, shown).map(f => { const s = state(f.rul); return `<button class="eng ${s}" data-id="${f.id}" aria-pressed="${f.id === S.sel}" aria-label="${esc(t("engine_label", { id: f.id, v: cycles(f.rul), state: t(s) }))}">${rotor(f.rul, full(s))}<span><b>${cycles(f.rul)}</b><small>${t("engine", { id: f.id })}</small></span></button>`; }).join(""));
    const rest = list.length - shown;
    $(".shown").textContent = rest ? t("of", { n: nf(shown), total: nf(list.length) }) : "";
    load.hidden = !rest; load.textContent = t("more", { n: Math.min(STEP, rest) });
    if (focus) box.children[from].focus({ preventScroll: true });
  }
  /* La lista sale del estado elegido o, si se escribe un número, de toda la flota */
  function showList(keep) {
    const q = input.value, own = String(+q);
    list = q ? fleet.filter(f => String(f.id).startsWith(own)).sort((a, b) => a.id - b.id) : lists[S.tab];
    ui.press($$(".tally button"), b => !q && b.dataset.s === S.tab);
    $(".lead").textContent = !q ? t("list_" + S.tab) : t(list.length ? "list_search" : "list_empty", { q: own });
    $(".scale-note").textContent = !list.length || S.tab === "none" && !q ? "" : q ? t("ring_mixed") : t(S.tab === "ok" ? "ring_max" : "ring", { n: nf(full(S.tab), S.tab === "ok" ? 1 : 0) });
    box.innerHTML = ""; shown = 0;
    if (list.length && !(keep && fleet.some(f => f.id === S.sel))) pick(list[0].id);
    more();
  }
  function classify() {
    lists = Object.fromEntries(STATES.map(s => [s, []]));
    [...fleet].sort((a, b) => (a.rul ?? Infinity) - (b.rul ?? Infinity) || a.id - b.id).forEach(f => lists[state(f.rul)].push(f));
    const urgent = lists.critical, seen = STATES.filter(s => s !== "none" || lists.none.length);
    if (!lists[S.tab]?.length) S.tab = STATES.find(s => lists[s].length);
    $("h1").textContent = t(!urgent.length ? "title_none" : urgent.length === 1 ? "title_one" : "title_many", { n: nf(urgent.length), total: nf(fleet.length), limit: S.critical, id: urgent[0]?.id });
    $(".split").innerHTML = seen.filter(s => lists[s].length).map(s => `<i class="tag ${s}" style="flex-grow:${lists[s].length}"></i>`).join("");
    $(".tally").innerHTML = seen.map(s => `<button data-s="${s}"${lists[s].length ? "" : " disabled"}><span class="tag ${s}">${t(s)}</span><b>${nf(lists[s].length)}</b><span class="note">${t("range_" + s, { a: S.critical, b: S.warning })}</span></button>`).join("");
    $$(".tally button").forEach(b => b.onclick = () => { S.tab = b.dataset.s; input.value = ""; showList(); });
    $$("[data-limit]").forEach(r => { r.value = S[r.dataset.limit]; r.closest("label").querySelector("output").textContent = S[r.dataset.limit]; });
    drawSpread(); drawTable();
  }

  /* ---- Motor elegido ---- */
  function pick(id) {
    S.sel = id; S.from = S.to = null;
    drawUnit();
    if (!series.has(id)) ui.send("engine", id);
  }
  function drawUnit() {
    const f = fleet.find(x => x.id === S.sel), s = state(f.rul);
    ui.press($$(".eng", box), c => +c.dataset.id === S.sel);
    $(".bigfan").className = "bigfan " + s; $(".bigfan").innerHTML = rotor(f.rul, full(s));
    $(".tag", side).className = "tag " + s; $(".tag", side).textContent = t(s);
    if (f.rul == null) { cancelAnimationFrame($(".big").frame); $(".big").textContent = "–"; } else ui.count($(".big"), f.rul, v => nf(v, 1));
    $(".left").textContent = t("left", { id: f.id });
    $(".facts").innerHTML = [["current", nf(f.cycle)], ...(f.real == null ? [] : [["reference", nf(f.real)], ["difference", signed(f.rul == null ? null : f.rul - f.real)]])].map(([k, v]) => `<dt>${t(k)}</dt><dd>${v}</dd>`).join("");
    $("summary").textContent = t("explore", { id: f.id });
    drawSeries(s);
  }
  function line(el, x, y, color, digits) {
    const span = Math.max(...y) - Math.min(...y), ticks = Math.min(digits, span >= 5 ? 0 : span >= 1 ? 1 : 3);
    return ui.chart(el, {
    grid: { left: 54, right: 8, top: 10, bottom: 20 },
    tooltip: { trigger: "axis", formatter: p => `${t("cycle")} ${p[0].value[0]}<br><b>${nf(p[0].value[1], digits)}</b>` },
    xAxis: ui.axis({ type: "value", min: x[0], max: x.at(-1), splitLine: { show: false }, splitNumber: 4, axisLabel: { color: ui.INK, fontSize: 12, showMaxLabel: false } }),
    yAxis: ui.axis({ type: "value", scale: true, splitNumber: 2, axisLine: { show: false }, axisLabel: { color: ui.INK, fontSize: 12, formatter: v => nf(v, ticks) } }),
    series: [{ type: "line", data: x.map((c, i) => [c, y[i]]), showSymbol: x.length < 2, symbolSize: 8, lineStyle: { color, width: 2 }, itemStyle: { color }, animationDuration: 900 }],
    });
  }
  const digits = values => Math.min(4, Math.max(...values.slice(0, 40).map(v => String(v).split(".")[1]?.length || 0)));
  function drawSeries(s) {
    const E = series.get(S.sel), zone = $(".series");
    side.classList.toggle("waiting", !E);
    if (!E) return;                     // se conservan las gráficas anteriores, atenuadas, hasta que lleguen los datos
    const mark = S.sel + s;
    if (drawn !== mark) {
      drawn = mark; ui.drop(sideCharts);
      const own = SIDE.filter(c => E.columns[c]);
      zone.innerHTML = own.map(c => `<div class="row between"><h2>${label(c)}</h2><span class="note">${t("at_cycle", { v: nf(E.columns[c].at(-1), digits(E.columns[c])), c: E.cycle.at(-1) })}</span></div><div class="chart sens"></div>`).join("");
      sideCharts = $$(".sens", zone).map((el, i) => line(el, E.cycle, E.columns[own[i]], COLOR[s], digits(E.columns[own[i]])));
      ui.connect(sideCharts);
    }
    if (details.open) drawExplore();
  }

  /* ---- Explorador de sensores ---- */
  function window_() {
    const E = series.get(S.sel), last = E.cycle.at(-1), a = S.from ?? E.cycle[0], b = S.to ?? last;
    return { E, a, b, keep: E.cycle.map((c, i) => c >= a && c <= b ? i : -1).filter(i => i >= 0) };
  }
  function drawExplore() {
    if (!series.has(S.sel)) return;
    const { E, a, b, keep } = window_(), all = Object.keys(E.columns).filter(c => c.startsWith("sensor")), color = COLOR[state(fleet.find(f => f.id === S.sel).rul)];
    S.sensors ??= ["sensor_4", "sensor_11", "sensor_12"].filter(c => all.includes(c));
    $(".chips").innerHTML = all.map(c => `<button data-c="${c}" aria-pressed="${S.sensors.includes(c)}">${label(c)}</button>`).join("");
    $$(".chips button").forEach(x => x.onclick = () => { const c = x.dataset.c; S.sensors = all.filter(k => k === c ? !S.sensors.includes(k) : S.sensors.includes(k)); drawExplore(); $(`[data-c=${c}]`).focus({ preventScroll: true }); });
    $(".from").value = a; $(".to").value = b; $(".from").max = $(".to").max = E.cycle.at(-1);
    ui.drop(moreCharts); moreCharts = [];
    const zone = $(".multiples"), warn = !keep.length ? "no_cycles" : !S.sensors.length ? "choose_one" : null;
    zone.innerHTML = warn ? `<p>${t(warn)}</p>` : S.sensors.map(c => `<div><h3>${label(c)}</h3><div class="chart sens"></div></div>`).join("");
    const at = c => keep.map(i => E.columns[c][i]);
    if (!warn) { const x = keep.map(i => E.cycle[i]); moreCharts = $$(".sens", zone).map((el, i) => line(el, x, at(S.sensors[i]), color, digits(at(S.sensors[i])))); ui.connect(moreCharts); }
    $(".stats").innerHTML = warn ? "" : `<table><thead><tr><th>${t("choose")}</th>${["count", "mean", "std", "min"].map(k => `<th class="num">${t(k)}</th>`).join("")}<th class="num">25 %</th><th class="num">50 %</th><th class="num">75 %</th><th class="num">${t("max")}</th></tr></thead><tbody>${S.sensors.map(c => {
      const v = at(c).sort((p, q) => p - q), n = v.length, mean = v.reduce((p, q) => p + q, 0) / n, d = digits(v);
      const quantile = p => { const i = (n - 1) * p, k = Math.floor(i); return v[k] + ((v[k + 1] ?? v[k]) - v[k]) * (i - k); };
      const std = n > 1 ? Math.sqrt(v.reduce((p, q) => p + (q - mean) ** 2, 0) / (n - 1)) : null;
      return `<tr><td>${label(c)}</td><td class="num">${nf(n)}</td>${[mean, std, v[0], quantile(.25), quantile(.5), quantile(.75), v[n - 1]].map(x => `<td class="num">${x == null ? "–" : nf(x, d + 1)}</td>`).join("")}</tr>`;
    }).join("")}</tbody></table>`;
    const names = Object.keys(E.columns), rows = S.rows ? keep.slice(-S.rows) : keep;
    $(".raw").innerHTML = `<table><thead><tr><th class="num">${t("cycle")}</th>${names.map(c => `<th class="num">${label(c)}</th>`).join("")}</tr></thead><tbody>${rows.map(i => `<tr><td class="num">${E.cycle[i]}</td>${names.map(c => `<td class="num">${nf(E.columns[c][i], digits([E.columns[c][i]]))}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
    $(".save").onclick = () => ui.csv(`motor_${S.sel}_data_${today()}.csv`, [["id", "cycle", ...names], ...rows.map(i => [S.sel, E.cycle[i], ...names.map(c => E.columns[c][i])])]);
  }

  /* ---- Distribución y tabla de la flota ---- */
  function drawSpread() {
    const values = fleet.filter(f => f.rul != null).map(f => f.rul), bands = Array(Math.floor(max / BAND) + 1).fill(0);
    values.forEach(v => bands[Math.floor(v / BAND)]++);
    const edge = (v, s) => ({ xAxis: v, lineStyle: { color: COLOR[s], type: "dashed", width: 2 }, label: { show: false } }), end = bands.length * BAND;
    histogram ??= ui.chart($(".spread"), {});
    histogram.setOption({
      grid: { left: 34, right: 12, top: 14, bottom: 26 },
      tooltip: { formatter: p => p.componentType === "series" ? `${t("spread_tip", { a: p.value[0] - BAND / 2, b: p.value[0] + BAND / 2 })}<br><b>${t("engines", { n: nf(p.value[1]) })}</b>` : "" },
      xAxis: ui.axis({ type: "value", min: 0, max: end, interval: end > 200 ? 50 : 20, splitLine: { show: false }, axisLabel: { color: ui.INK, fontSize: 12, showMaxLabel: false } }), yAxis: ui.axis({ type: "value", minInterval: 1, splitNumber: 3, axisLine: { show: false } }),
      series: [{ type: "bar", barWidth: "88%", data: bands.map((n, i) => ({ value: [(i + .5) * BAND, n], itemStyle: { color: COLOR[state((i + .5) * BAND)], borderRadius: [4, 4, 0, 0] } })),
        markLine: { silent: true, symbol: "none", animation: false, data: [edge(S.critical, "critical"), edge(S.warning, "warning")].filter(m => m.xAxis <= end) } }],
    });
  }
  const filtered = () => STATES.filter(s => S.filter === "all" || S.filter === s).flatMap(s => lists[s]);
  function drawTable() {
    if (S.filter !== "all" && !lists[S.filter].length) S.filter = "all";
    $(".filters").innerHTML = ui.seg("filter", t("col_state"), [["all", t("all_states")], ...STATES.filter(s => lists[s].length).map(s => [s, t(s)])], S.filter);
    ui.onSeg("filter", v => { S.filter = v; drawRows(); });
    drawRows();
  }
  function drawRows() {
    const rows = filtered();
    $(".everyone tbody").innerHTML = rows.slice(0, ROWS).map(f => `<tr><td><button class="jump" data-id="${f.id}">${t("engine", { id: f.id })}</button></td><td class="num">${cycles(f.rul)}</td><td class="num">${f.real == null ? "–" : nf(f.real)}</td><td><span class="tag ${state(f.rul)}">${t(state(f.rul))}</span></td></tr>`).join("");
    $(".total").textContent = t("showing", { n: nf(Math.min(ROWS, rows.length)), total: nf(fleet.length) });
  }

  /* ---- Controles ---- */
  load.onclick = () => more(true);
  input.oninput = () => { input.value = input.value.replace(/\D/g, ""); showList(); };
  box.onclick = e => { const c = e.target.closest(".eng"); if (!c) return; pick(+c.dataset.id); if (innerWidth <= 1060) ui.reveal(side); };
  $(".everyone tbody").onclick = e => { const b = e.target.closest(".jump"); if (!b) return; input.value = ""; const id = +b.dataset.id; S.tab = state(fleet.find(f => f.id === id).rul); pick(id); showList(true); ui.reveal($("h1"), "center"); };
  $$("[data-limit]").forEach(r => r.oninput = () => {
    S[r.dataset.limit] = +r.value;
    if (S.critical > S.warning) S[r.dataset.limit === "critical" ? "warning" : "critical"] = +r.value;
    classify(); showList(true); drawUnit();
  });
  details.open = S.open;
  details.ontoggle = () => { S.open = details.open; if (details.open) drawExplore(); };
  $(".from").onchange = e => { S.from = +e.target.value || null; drawExplore(); };
  $(".to").onchange = e => { S.to = +e.target.value || null; drawExplore(); };
  $(".whole").onclick = () => { S.from = S.to = null; drawExplore(); };
  ui.onSeg("rows", v => { S.rows = +v; drawExplore(); });
  $(".save-all").onclick = () => ui.csv(`rul_predictions_${today()}.csv`, [[t("col_engine"), t("col_rul"), t("col_real"), t("col_state")], ...filtered().map(f => [f.id, f.rul, f.real, t(state(f.rul))])]);
  $(".again").onclick = e => { e.target.disabled = true; e.target.textContent = t("computing"); ui.trigger("recompute"); };

  return data => {
    const first = !lists, before = JSON.stringify(fleet);
    fleet = data.fleet;
    const { mae, rmse, r2, n_engines } = data.metrics;
    $(".results").textContent = t("test_metrics", { mae: nf(mae, 2), rmse: nf(rmse, 2), r2: nf(r2, 2) });
    $(".test_scope").textContent = t("test_scope", { n: nf(n_engines) });
    S.critical ??= data.thresholds.critical; S.warning ??= data.thresholds.warning;
    max = Math.max(1, ...fleet.map(f => f.rul ?? 0));
    if (data.series) series.set(data.series.id, data.series);
    $(".card").href = data.card;
    $(".again").disabled = false; $(".again").textContent = t("recompute");
    if (first || JSON.stringify(fleet) !== before) { S.sel ??= data.series?.id ?? null; classify(); showList(S.sel != null); }
    if (first || data.series?.id === S.sel) drawUnit();
    if (!series.has(S.sel)) ui.send("engine", S.sel);
  };
}
