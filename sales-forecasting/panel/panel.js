function panel(ui) {
  const { main, $, $$, t, nf, pct, esc, count, memory } = ui;
  main.innerHTML = "";
  const state = memory.filters ??= { store: "", family: "" };
  const percent = n => n == null ? "–" : pct(n, 1);
  const signed = n => (n > 0 ? "+" : "") + nf(n, 1);
  const familyName = f => t("f" + f) === "f" + f ? f : t("f" + f);
  const day = d => new Date(d + "T00:00:00").toLocaleDateString(main.closest(".app").lang, { day: "numeric", month: "short" });
  const figure = (key, text) => `<div><b class="big" data-f="${key}"></b><span>${text}</span></div>`;

  return function update({ rmsle, wape, groups, dates }) {
    if ($("section")) return;
    const global = `RMSLE ${nf(rmsle, 2)} · WAPE ${percent(wape)}`;
    const features = `<div class="glass"><h2>${t("model")}</h2>
        <ul>${["oil", "transactions", "history", "calendar"].map(k => `<li>${t(k)}</li>`).join("")}</ul>
        <p class="note">${t("training")}</p></div>`;
    if (!groups) {
      main.insertAdjacentHTML("afterbegin", `<section class="results">
        <div><h1>${t("headline", { error: percent(wape) })}</h1><p class="sub">${t("scope")}</p><p class="warn">${t("missing")}</p></div>
        <div class="whole" style="--i:1"><div class="row between"><b>${t("share", { error: percent(wape) })}</b><span class="note">${t("sold")}</span></div>
          <div class="part" aria-hidden="true"><i style="width:${wape}%"></i></div></div>
        <div class="figs" style="--i:2">${[[nf(rmsle, 2), "RMSLE"], [nf(54), t("stores")], [nf(33), t("families")], [nf(26730), t("forecasts")]]
          .map(([value, text]) => `<div><b class="big">${value}</b><span>${text}</span></div>`).join("")}</div>
        <div class="details" style="--i:3"><div class="glass"><h2>${t("measure")}</h2><p>${t("wapeOnly")}</p><p>${t("rmsle")}</p></div>${features}</div></section>`);
      return;
    }
    const stores = [...new Set(groups.map(g => String(g.store)))];
    const families = [...new Set(groups.map(g => g.family))].sort((a, b) => familyName(a).localeCompare(familyName(b)));
    const sum = (rows, fn) => rows.reduce((s, r) => s + fn(r), 0);
    const error = (rows, total) => total ? 100 * sum(rows, r => Math.abs(r[1] - r[2])) / total : null;
    const errors = new Map(groups.map(g => [g.store + "/" + g.family, error(g.days, sum(g.days, r => r[1]))]));
    const values = [...errors.values()].filter(v => v != null);
    const lo = Math.min(...values), hi = Math.max(...values);
    function cell(s, f) {
      const value = errors.get(s + "/" + f);
      if (value === undefined) return "<td>–</td>";
      const h = value == null ? 0 : (value - lo) / (hi - lo || 1);
      const label = `${t("store")} ${s}, ${familyName(f)}, ${percent(value)}`;
      return `<td><button data-s="${s}" data-f="${esc(f)}" aria-label="${esc(label)}"
        style="--h:${8 + 92 * h}%;--t:${h > .42 ? "#1b1b1b" : "#fff"}">${value == null ? "–" : nf(value, 1)}</button></td>`;
    }
    function picker(key, options, label) {
      return `<label>${t(key)}<select class="field" name="${key}"><option value="">${t("all")}</option>
        ${options.map(v => `<option value="${esc(v)}">${esc(label(v))}</option>`).join("")}</select></label>`;
    }
    main.insertAdjacentHTML("afterbegin", `<section class="forecast">
      <div class="head"><div><h1 aria-live="polite"></h1>
        <p class="sub"><b class="selection"></b> · ${t("period", { start: day(dates[0]), end: day(dates.at(-1)), days: dates.length })}</p>
        <p class="note">${t("global")} · ${global}</p></div>
        <div class="figs">${figure("real", t("actual"))}${figure("pred", t("forecast"))}
          ${figure("err", t("wape"))}${figure("bias", t("bias"))}</div></div>
      <div class="row" style="--i:1"><span class="key" style="--c:#fff">${t("actual")}</span>
        <span class="key" style="--c:var(--ac)">${t("dashed")}</span><span class="note">${t("axis")}</span></div>
      <div class="chart horizon" style="--i:1" role="img" aria-label="${t("daily")}"></div>
      <div class="glass dock" style="--i:2">
        <div class="filters">${picker("store", stores, s => t("store") + " " + s)}${picker("family", families, familyName)}
          <p class="note">${t("formula")}</p></div>
        <div><h2>${t("matrix")} (%)</h2><p class="note">${t("choose")}</p>
          <div class="scroll mx" tabindex="0" role="region" aria-label="${t("matrix")}"><table>
            <thead><tr><th>${t("store")}</th>${families.map(f => `<th>${esc(familyName(f))}</th>`).join("")}</tr></thead>
            <tbody>${stores.map(s => `<tr><th scope="row">${s}</th>${families.map(f => cell(s, f)).join("")}</tr>`).join("")}</tbody>
          </table></div><p class="note">${t("zero")}</p></div>
      </div>
      <div class="details">${features}
        <div class="glass"><h2>${t("dayTable")}</h2><div class="scroll"><table><thead><tr>
          <th>${t("date")}</th><th class="num">${t("actual")}</th><th class="num">${t("forecast")}</th>
          <th class="num">${t("diff")}</th></tr></thead><tbody></tbody></table></div></div>
      </div></section>`);
    const chart = ui.chart($(".horizon"), {
      grid: { left: 12, right: 18, top: 20, bottom: 12, containLabel: true },
      tooltip: { trigger: "axis", formatter: p => {
        const a = p[0].value, b = p[1].value;
        return `<b>${day(p[0].axisValue)}</b><br>${t("actual")} · ${nf(a, 1)}<br>${t("forecast")} · ${nf(b, 1)}<br>${t("diff")} · ${signed(b - a)}`;
      }},
      xAxis: ui.axis({ type: "category", boundaryGap: false, data: dates,
        axisLabel: { color: ui.INK, formatter: day, hideOverlap: true, margin: 12 } }),
      yAxis: ui.axis({ type: "value", scale: true, splitNumber: 4, axisLine: { show: false },
        axisLabel: { color: ui.INK, formatter: v => nf(v) } })
    });
    const line = { type: "line", smooth: .3, smoothMonotone: "x", symbolSize: 9, showSymbol: false,
      animationDuration: 1300, animationDurationUpdate: 700 };
    const buttons = $$(".mx button");
    function draw() {
      const { store, family } = state;
      $(".selection").textContent = [store && t("store") + " " + store, family && familyName(family)]
        .filter(Boolean).join(" · ") || t("allStores");
      const rows = groups.filter(g => (!store || store === String(g.store)) && (!family || family === g.family))
        .flatMap(g => g.days);
      const actual = sum(rows, r => r[1]), prediction = sum(rows, r => r[2]), wape = error(rows, actual);
      const daily = new Map(dates.map(d => [d, [0, 0]]));
      for (const [date, sales, forecast] of rows) {
        daily.get(date)[0] += sales;
        daily.get(date)[1] += forecast;
      }
      $("h1").textContent = wape == null ? t("undefinedError") : t("headline", { error: percent(wape) });
      count($("[data-f=real]"), actual, nf);
      count($("[data-f=pred]"), prediction, nf);
      $("[data-f=err]").textContent = percent(wape);
      const bias = actual ? 100 * (prediction - actual) / actual : null;
      $("[data-f=bias]").textContent = (bias > 0 ? "+" : "") + percent(bias);
      chart.setOption({ series: [
        { ...line, name: t("actual"), data: dates.map(d => daily.get(d)[0]), z: 2,
          lineStyle: { color: "#fff", width: 2.5 }, itemStyle: { color: "#fff" },
          areaStyle: { color: { type: "linear", x: 0, y: 0, x2: 0, y2: 1, colorStops: [
            { offset: 0, color: "rgba(255,255,255,.24)" }, { offset: 1, color: "rgba(255,255,255,.02)" }] } } },
        { ...line, name: t("forecast"), data: dates.map(d => daily.get(d)[1]), z: 3,
          lineStyle: { color: "#efc173", width: 2.5, type: [7, 5] }, itemStyle: { color: "#efc173" } }
      ] });
      $(".details tbody").innerHTML = dates.map(d => {
        const [a, b] = daily.get(d);
        return `<tr><td>${day(d)}</td><td class="num">${nf(a, 1)}</td><td class="num">${nf(b, 1)}</td><td class="num">${signed(b - a)}</td></tr>`;
      }).join("");
      $$("select").forEach(s => s.value = state[s.name]);
      ui.press(buttons, b => b.dataset.s === store && b.dataset.f === family);
      buttons.forEach(b => b.classList.toggle("off", !!((store && b.dataset.s !== store) || (family && b.dataset.f !== family))));
    }
    $$("select").forEach(s => s.onchange = () => { state[s.name] = s.value; draw(); });
    buttons.forEach(b => b.onclick = () => {
      const same = b.getAttribute("aria-pressed") === "true";
      state.store = same ? "" : b.dataset.s;
      state.family = same ? "" : b.dataset.f;
      draw();
      ui.reveal($("h1"));
    });
    draw();
  };
}
