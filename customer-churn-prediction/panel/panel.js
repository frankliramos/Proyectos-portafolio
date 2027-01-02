function panel(ui) {
  const { main, $, $$, t, nf, pct, esc, memory } = ui;
  main.innerHTML = "";
  const risks = ["low", "medium", "high"];
  const rate = v => pct(v * 100, 1);
  const label = name => t(name.replace(/\W|_/g, ""));
  const range = values => values.map(v => pct(v * 100)).join("–");
  const ci = (name, v, [a, b]) => `<div><div class="row between"><span>${name}</span><b>${nf(v, 4)}</b></div>
    <div class="ci"><i style="--a:${a * 100}%;--b:${b * 100}%"></i><u style="--p:${v * 100}%"></u></div>
    <p class="note">${t("interval", { a: nf(a, 3), b: nf(b, 3) })}</p></div>`;

  function summary(test, threshold) {
    const cm = test.confusion_matrix, max = Math.max(...cm.flat());
    const cell = v => `<b style="--h:${v / max * 100}%;--t:${v / max > .45 ? "#1b1b1b" : "#fff"}">${nf(v)}</b>`;
    return `<div class="glass rank"><h2>${t("rank")}</h2>
      ${ci("ROC AUC", test.roc_auc, test.roc_auc_ci_95)}
      ${ci("PR AUC", test.pr_auc, test.pr_auc_ci_95)}
      <p>${t("top", { n: nf(test.precision_at_k.k), rate: rate(test.precision_at_k.value) })}</p></div>
      <div class="glass matrix"><h2>${t("recall", { rate: rate(test.classification_report.Churn.recall) })}</h2>
        <p class="note">${t("threshold")} · ${rate(threshold)}</p>
        <div class="cm"><span></span><span>${t("predictStay")}</span><span>${t("predictLeave")}</span>
          <span class="r">${t("stay")}</span>${cm[0].map(cell).join("")}
          <span class="r">${t("leave")}</span>${cm[1].map(cell).join("")}</div></div>`;
  }

  function details({ test, gain, scenario }) {
    const [lo, hi] = scenario.net_savings_annualized;
    const zero = 100 * -lo / (hi - lo);
    return `<div class="trio" style="--i:2">
      ${gain.length ? `<div class="glass"><h2>${t("importance")}</h2><p class="note">${t("gain")}</p>
        <div class="chart imp" role="img" aria-label="${t("importance")}"></div></div>` : ""}
      <div class="glass"><h2>${t("calibration")}</h2>
        <p class="note">${t("diagonal", { score: nf(test.brier_score, 3) })}</p>
        <div class="chart cal" role="img" aria-label="${t("calibration")}"></div></div>
      <div class="glass"><h2>${t("savings")}</h2><p class="note">${t("annual")}</p>
        <div class="span" style="--z:${zero}%"><b>${nf(lo, 2)}</b><b>+${nf(hi, 2)}</b>
          <div class="rg"></div><div class="z"></div><em>0</em></div>
        <p class="note">${t("assumptions", { success: range(scenario.success_rate),
          cost: range(scenario.offer_cost_share_of_monthly_charge), months: scenario.annualization_months })}</p>
      </div></div>`;
  }

  function charts({ test, gain, histogram, threshold }) {
    const color = "#f2d9bb";
    const axisLabel = { color: ui.INK, formatter: v => pct(v * 100) };
    ui.chart($(".hist"), {
      grid: { left: 12, right: 15, top: 32, bottom: 10, containLabel: true },
      tooltip: { formatter: p => `${pct(p.value[0] * 100 - 1)} – ${pct(p.value[0] * 100 + 1)}<br>${t("customers")} · ${nf(p.value[1])}` },
      xAxis: ui.axis({ type: "value", min: 0, max: 1, interval: .2, axisLabel }),
      yAxis: ui.axis({ type: "value", axisLine: { show: false } }),
      series: [{ type: "bar", barWidth: "90%", data: histogram.map((n, i) => [(i + .5) / 50, n]),
        itemStyle: { color }, markLine: { symbol: "none", silent: true, lineStyle: { color: "#fff", width: 2 },
          label: { formatter: rate(threshold), color: "#fff" }, data: [{ xAxis: threshold }] } }]
    });
    if (!test) return;
    if (gain.length) {
      ui.chart($(".imp"), {
        grid: { left: 6, right: 45, top: 10, bottom: 4, containLabel: true },
        tooltip: { formatter: p => `${esc(p.name)}<br><b>${nf(p.value, 1)}</b>` },
        xAxis: { type: "value", show: false },
        yAxis: ui.axis({ type: "category", inverse: true, data: gain.map(([name]) => label(name)),
          axisLine: { show: false }, axisLabel: { color: "#fff", fontSize: 12, width: 132, overflow: "truncate" } }),
        series: [{ type: "bar", barWidth: 14, data: gain.map(([, value]) => value),
          itemStyle: { color, borderRadius: [0, 4, 4, 0] },
          label: { show: true, position: "right", color: "#fff", formatter: p => nf(p.value, 1) } }]
      });
    }
    const curve = test.calibration_curve;
    const scale = { type: "value", min: 0, max: 1, interval: .25, axisLabel };
    ui.chart($(".cal"), {
      grid: { left: 48, right: 22, top: 16, bottom: 40 },
      tooltip: { formatter: p => p.seriesIndex ? `${t("predicted")} ${rate(p.value[0])}<br>${t("observed")} <b>${rate(p.value[1])}</b>` : "" },
      xAxis: ui.axis({ ...scale, name: t("predicted"), nameLocation: "middle", nameGap: 24, nameTextStyle: { color: ui.INK } }),
      yAxis: ui.axis({ ...scale, axisLine: { show: false } }),
      series: [
        { type: "line", silent: true, symbol: "none", data: [[0, 0], [1, 1]],
          lineStyle: { color: "rgba(255,255,255,.6)", type: "dashed", width: 1 } },
        { type: "line", data: curve.mean_predicted_probability.map((x, i) => [x, curve.observed_churn_rate[i]]),
          symbol: "circle", symbolSize: 9, lineStyle: { color, width: 2 }, itemStyle: { color } }
      ]
    });
  }

  function simulator({ columns, categories }) {
    const form = $("form");
    const fields = form.elements;
    form.innerHTML = columns.map(name => {
      const key = esc(name);
      const input = categories[name] ? `<select name="${key}" class="field">${categories[name].map(v =>
        `<option value="${esc(v)}">${esc(label(v))}</option>`).join("")}</select>` :
        `<input name="${key}" class="field" type="number" min="0" step="${name === "Tenure Months" ? 1 : "any"}" value="0" required>`;
      return `<label>${esc(label(name))}${input}</label>`;
    }).join("") + `<button class="btn" type="submit">${t("submit")}</button>`;
    for (const name of columns) {
      if (memory.values?.[name] != null) fields[name].value = memory.values[name];
    }
    function sync() {
      for (const [service, missing] of [["Internet Service", "No internet service"], ["Phone Service", "No phone service"]]) {
        const unavailable = fields[service].value === "No";
        for (const name of columns.filter(k => categories[k]?.includes(missing))) {
          const select = fields[name];
          select.disabled = unavailable;
          select.querySelector(`option[value="${missing}"]`).hidden = !unavailable;
          if (unavailable) select.value = missing;
          else if (select.value === missing) select.value = "No";
        }
      }
      memory.values = Object.fromEntries(columns.map(name => [name, fields[name].value]));
    }
    sync();
    form.oninput = () => {
      sync();
      memory.request = null;
      $("output").textContent = "";
    };
    form.onsubmit = e => {
      e.preventDefault();
      const values = Object.fromEntries(columns.map(name => [name, categories[name] ? fields[name].value : fields[name].valueAsNumber]));
      memory.request = (memory.counter ?? 0) + 1;
      memory.counter = memory.request;
      $("output").textContent = t("pending");
      ui.send("customer", { values, id: memory.request });
    };
  }

  function draw(data) {
    const { segments, test, threshold, warning } = data;
    const n = segments.reduce((sum, s) => sum + s.customers, 0);
    const churned = segments.reduce((sum, s) => sum + s.churned, 0);
    const rates = segments.map(s => s.customers ? rate(s.churned / s.customers) : "–");
    const bounds = ["≤ " + pct(30), "> " + pct(30) + " – " + pct(70), "> " + pct(70)];
    main.insertAdjacentHTML("afterbegin", `<section class="churn">
      <div><h1>${segments[0].customers && segments[2].customers ? t("headline", { high: rates[2], low: rates[0] }) : t("title")}</h1>
        <p class="sub">${t("intro", { n: nf(n), rate: rate(churned / n) })}</p>
        <div class="vessels">${segments.map((s, i) => `<div class="vessel" tabindex="0"
          style="--n:${s.customers};--v:${s.customers ? 100 * s.churned / s.customers : 0}%">
          <div class="glassy"><div class="liq"></div></div>
          <div class="lbl"><b>${rates[i]}</b><span>${t(risks[i])}, ${nf(s.customers)}</span></div>
          <div class="tip">${t("tip", { name: t(risks[i]), n: nf(s.customers), share: rate(s.customers / n) })}</div>
        </div>`).join("")}</div></div>
      <div class="side" style="--i:1">${test ? summary(test, threshold) : `<p class="warn">${t(warning)}</p>`}</div>
      ${test ? details(data) : ""}
      <div class="analysis">
        <div class="glass"><h2>${t("distribution")}</h2><p class="note">${t("threshold")} · ${rate(threshold)}</p>
          <div class="chart hist" role="img" aria-label="${t("distribution")}"></div></div>
        <div class="glass"><h2>${t("strategy")}</h2><div class="scroll"><table aria-label="${t("strategy")}"><thead>
          <tr><th>${t("risk")}</th><th>${t("probability")}</th><th class="num">${t("customers")}</th>
          <th class="num">${t("rate")}</th><th>${t("strategy")}</th></tr></thead>
          <tbody>${segments.map((s, i) => `<tr><td>${t(risks[i])}</td><td>${bounds[i]}</td>
            <td class="num" data-label="${t("customers")}">${nf(s.customers)}</td>
            <td class="num" data-label="${t("rate")}">${rates[i]}</td><td>${t(risks[i] + "Plan")}</td></tr>`).join("")}</tbody>
          </table></div></div>
      </div>
      <div class="glass simulator"><h2>${t("simulator")}</h2><form></form><output aria-live="polite"></output></div>
    </section>`);
    simulator(data);
    charts(data);
  }

  return function update(data) {
    if (data.error) {
      if (!$("section")) main.insertAdjacentHTML("afterbegin", `<section><p class="warn">${t(data.error)}</p></section>`);
      return;
    }
    if (!$(".churn")) draw(data);
    if (!memory.request || data.prediction?.id !== memory.request) return;
    const p = data.prediction.probability;
    const risk = p <= .3 ? "low" : p <= .7 ? "medium" : "high";
    $("output").innerHTML = p == null ? t("invalid") :
      `<b>${t("probability")} · ${rate(p)} · ${t(risk)}</b><p>${t(risk + "Advice")}</p>`;
  };
}
