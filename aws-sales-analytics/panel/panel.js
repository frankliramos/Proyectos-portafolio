function panel(ui) {
  const { main, $, $$, t, nf, pct, esc, count, memory } = ui;
  const COL = { web: "#f1d891", store: "#81beed", marketplace: "#ed9b7e" };
  const S = memory.state ??= { month: "" };
  const money = v => "$" + nf(v);
  const sum = a => a.reduce((acc, o) => acc + o.amount_clp, 0);
  const parseDate = s => new Date(s + "T12:00:00");
  const day = s => parseDate(s).toLocaleDateString(t("locale"), { day: "numeric", month: "short" });
  const chLabel = id => t("ch_" + id);
  const stLabel = s => s === "completed" ? t("completed") : t("cancelled");

  let orders = [], channels = [], ranking = [], max = 1, nameToId = {};
  let chartObj = null;

  main.innerHTML = `<section class="orders">
    <div class="head"><h1></h1><p class="sub">${t("subtitle")}</p>
      <div class="row between"><span class="warn">${t("synthetic")}</span>
      <div class="row legend-row"></div></div></div>
    <div class="towers" style="--i:1"></div>
    <div class="glass" style="--i:2"><h2>${t("by_channel")}</h2><div class="chart channel-chart" style="height:214px"></div></div>
    <div class="glass" style="--i:3"><h2>${t("by_status")}</h2><div class="stat"></div></div>
    <div class="glass" style="--i:4"><h2>${t("orders")}</h2>
      <div class="scroll orders-scroll" tabindex="0" role="region" aria-label="${t("orders_region")}">
        <table><thead><tr><th>${t("col_date")}</th><th>${t("col_channel")}</th><th>${t("col_status")}</th><th>${t("col_amount")}</th></tr></thead><tbody class="orders-body"></tbody></table>
      </div></div>
  </section>
  <section class="extra">
    <div class="glass wide" style="--i:5"><h2>${t("query_result")}</h2><p class="note">${t("query_note")}</p>
      <div class="scroll" tabindex="0" role="region" aria-label="${t("query_result")}">
        <table><thead><tr><th>${t("col_month")}</th><th>${t("col_channel")}</th><th class="num">${t("col_orders")}</th><th class="num">${t("col_revenue")}</th><th class="num">${t("col_rank")}</th></tr></thead><tbody class="rank-body"></tbody></table>
      </div></div>
    <details class="glass" style="--i:6"><summary>${t("sql_title")}</summary><pre class="sql-code"><code></code></pre></details>
    <details class="glass" style="--i:7"><summary>${t("athena_title")}</summary>
      <table class="athena-table"><thead><tr><th>${t("athena_item")}</th><th>${t("athena_value")}</th></tr></thead><tbody class="athena-body"></tbody></table>
    </details>
  </section>`;

  const hatch = { symbol: "rect", color: "rgba(0,0,0,.5)", dashArrayX: [1, 0], dashArrayY: [3, 4], rotation: -Math.PI / 4 };
  $(".stat").innerHTML = ["completed", "cancelled"].map(s =>
    `<div class="stat-item"><div class="row between"><span class="key ${s === "completed" ? "k-full" : "k-hatch"}" style="--c:#fff">${stLabel(s)}</span><span class="note" data-n="${s}"></span></div>` +
    `<b class="big stat-value" data-m="${s}"></b>` +
    `<span class="bar"><i data-b="${s}" class="${s === "cancelled" ? "stat-hatch" : ""}" style="${s === "completed" ? "--c:#fff" : ""}"></i></span></div>`
  ).join("");

  chartObj = ui.chart($(".channel-chart"), {});

  function draw() {
    if (!orders.length) return;
    const on = orders.filter(o => o.order_date.startsWith(S.month));
    const dead = on.filter(o => o.status !== "completed");
    const tot = sum(on);
    const when = S.month === "2026-01" ? t("in_jan") : S.month === "2026-02" ? t("in_feb") : "";
    const share = tot ? pct(100 * sum(dead) / tot, 1) : pct(0, 1);
    $("h1").textContent = t(dead.length === 1 ? "title_one" : "title_many", {
      total: nf(orders.length),
      when,
      dead: nf(dead.length),
      on: nf(on.length),
      share,
    });

    const ends = S.month === "2026-01" ? ["2026-01-02", "2026-01-23"] : S.month ? ["2026-02-01", "2026-03-01"] : ["2026-01-03", "2026-02-28"];
    const [a, b] = ends.map(parseDate);
    const towersBox = $(".towers");
    const H = Math.max(80, towersBox.clientHeight - 34);
    const tight = towersBox.clientWidth < 1150;
    const narrow = main.clientWidth <= 640;

    $$(".tower").forEach(el => {
      const o = orders.find(x => x.order_id === +el.dataset.id);
      const i = on.indexOf(o);
      el.classList.toggle("gone", i < 0);
      const x = tight && i >= 0 ? (i + 0.5) / on.length : (parseDate(o.order_date) - a) / (b - a);
      el.style.setProperty("--x", 100 * Math.min(1.05, Math.max(-0.05, x)) + "%");
      el.style.setProperty("--w", narrow ? "26px" : tight ? "44px" : S.month ? "70px" : "32px");
      el.style.setProperty("--h", (H * o.amount_clp / max) + "px");
    });

    $$(".orders-body tr").forEach(r => { r.hidden = !on.some(o => o.order_id === +r.dataset.id); });

    ["completed", "cancelled"].forEach(s => {
      const q = s === "completed" ? on.filter(o => o.status === "completed") : dead;
      count($(`[data-m=${s}]`), sum(q), money);
      $(`[data-n=${s}]`).textContent = t(q.length === 1 ? "order_one" : "order_many", { n: nf(q.length) });
      $(`[data-b=${s}]`).style.setProperty("--v", (tot ? 100 * sum(q) / tot : 0) + "%");
    });

    chartObj.setOption({
      grid: { left: 92, right: 30, top: 8, bottom: 26 },
      tooltip: { trigger: "item", formatter: p => `${esc(p.name)}, ${esc(p.seriesName.toLowerCase())}<br><b>${money(p.value)}</b>` },
      xAxis: ui.axis({
        type: "value",
        splitNumber: 3,
        axisLine: { show: false },
        axisLabel: { color: ui.INK, fontSize: 12, formatter: v => v ? t("k_label", { n: nf(v / 1000) }) : "0" },
      }),
      yAxis: ui.axis({
        type: "category",
        inverse: true,
        data: channels.map(c => chLabel(c.channel_id)),
        axisLabel: { color: "#fff", fontSize: 13 },
      }),
      series: ["completed", "cancelled"].map((s, k) => ({
        name: stLabel(s),
        type: "bar",
        stack: "x",
        barWidth: 24,
        animationDurationUpdate: 700,
        data: channels.map(c => ({
          value: sum(on.filter(o => (s === "completed" ? o.status === "completed" : o.status !== "completed") && o.channel_id === c.channel_id)),
          itemStyle: {
            color: COL[c.channel_id] || "#f1d891",
            borderColor: "rgba(12,56,37,.9)",
            borderWidth: 1,
            borderRadius: 4,
            decal: k ? hatch : { symbol: "none" },
          },
        })),
      })),
    });

    const filteredRanking = S.month ? ranking.filter(r => r.sales_month === S.month) : ranking;
    $(".rank-body").innerHTML = filteredRanking.map(r => {
      const cid = nameToId[r.channel_name];
      const cname = cid ? chLabel(cid) : r.channel_name;
      return `<tr><td>${esc(r.sales_month)}</td><td>${esc(cname)}</td><td class="num">${nf(r.completed_orders)}</td><td class="num">${money(r.revenue_clp)}</td><td class="num">${nf(r.revenue_rank)}</td></tr>`;
    }).join("");
  }

  function link(e, hot) {
    const el = e.target.closest("[data-id]");
    if (el) $$(`[data-id="${el.dataset.id}"]`).forEach(x => x.classList.toggle("hot", hot));
  }
  [$(".towers"), $(".orders-body")].forEach(z => {
    z.onmouseover = e => link(e, true);
    z.onmouseout = e => link(e, false);
  });

  ui.onResize(draw);

  return function update(data) {
    orders = data.orders;
    channels = data.channels;
    ranking = data.ranking;
    max = Math.max(1, ...orders.map(o => o.amount_clp));
    nameToId = Object.fromEntries(channels.map(c => [c.channel_name, c.channel_id]));

    $(".legend-row").innerHTML =
      channels.map(c => `<span class="key k-full" style="--c:${COL[c.channel_id] || "#f1d891"}">${esc(chLabel(c.channel_id))}</span>`).join("") +
      `<span class="key k-hatch">${esc(t("cancelled"))}</span>` +
      ui.seg("mes", t("month_label"), [["", t("month_all")], ["2026-01", t("month_01")], ["2026-02", t("month_02")]], S.month);
    ui.onSeg("mes", v => { S.month = v; draw(); });

    $(".towers").innerHTML = orders.map((o, i) =>
      `<div class="tower ${o.status === "completed" ? "completed" : "cancelled"}" data-id="${o.order_id}" style="--n:${i};--c:${COL[o.channel_id] || "#f1d891"}">` +
      `<i></i><b>${money(o.amount_clp)}</b><small>${esc(day(o.order_date))}</small></div>`
    ).join("");

    $(".orders-body").innerHTML = orders.map(o =>
      `<tr data-id="${o.order_id}"><td>${esc(day(o.order_date))}</td><td>${esc(chLabel(o.channel_id))}</td><td>${esc(stLabel(o.status))}</td><td>${money(o.amount_clp)}</td></tr>`
    ).join("");

    $(".sql-code code").textContent = data.sql;
    const athenaRows = [
      [t("athena_date"), data.athena.date_region],
      [t("athena_id"), data.athena.query_id],
      [t("athena_engine"), data.athena.engine],
      [t("athena_scanned"), data.athena.scanned],
      [t("athena_time"), data.athena.time],
    ];
    $(".athena-body").innerHTML = athenaRows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join("");

    draw();
  };
}
