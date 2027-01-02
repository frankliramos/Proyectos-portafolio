function panel(ui) {
  const {main, $, $$, t, nf, pct, seg, onSeg, press, esc, memory, INK} = ui;
  main.replaceChildren();
  return function update(C) {
    if ($("section")) return;
    const T = C.delivery_totals, topics = C.topics, aws = C.aws, PER = 25;
    const KINDS = [["sin entrega", "#fff", t("undelivered")], ["tarde", "#f0cc64", t("late")],
      ["a tiempo", "#bd7387", t("onTime")]];
    const delivery = Object.fromEntries(KINDS.map(([key, , name]) => [key, name]));
    const theme = {
      "No llegó": t("missing"), "Llegó roto": t("broken"), "Producto equivocado": t("wrong"),
      "Falta una parte": t("part"), "Mala atención": t("service"), "Satisfecho": t("satisfied")
    };
    const sum = rows => rows.reduce((a, r) => a + r.reviews, 0);
    const share = (rows, filter) => pct(100 * sum(rows.filter(filter)) / sum(rows), 1);
    const byScore = s => share(T.filter(r => r.score === s), r => r.delivery !== "a tiempo");
    const byKind = k => share(T.filter(r => r.delivery === k), r => r.score === 1);
    const titles = {
      nota: t("byScore", {first: byScore(1), last: byScore(5)}),
      entrega: t("byDelivery", {first: byKind("sin entrega"), last: byKind("a tiempo")})
    };
    const date = new Date(aws.date).toLocaleDateString(main.parentElement.lang, {
      year: "numeric", month: "long", day: "numeric", timeZone: "UTC"
    });
    const latencyMax = Math.max(...aws.engines.map(e => e.ms_filtered), ...aws.engines.map(e => e.ms));
    let mode = memory.mode ?? "nota", focus = memory.focus;
    const language = memory.language ?? "es";
    main.insertAdjacentHTML("afterbegin", `<section class="p-complaints">
      <div class="scene">
        <div><h1>${titles[mode]}</h1><p class="sub">${t("intro", {total: nf(C.total), n: PER})}</p></div>
        <div class="row between">
          ${seg("modo", t("group"), [["nota", t("scoreMode")], ["entrega", t("deliveryMode")]], mode)}
          <div class="row" style="gap:8px">${KINDS.map(([k, color, name]) =>
            `<button class="key" style="--c:${color}" data-k="${k}" aria-pressed="${k === focus}">${name}</button>`).join("")}</div>
        </div>
        <div class="chart dots" role="img"></div>
      </div>
      <div class="glass topics" style="--i:1">
        <h2>${t("topics")}</h2><p class="note">${t("topicNote", {n: nf(topics[0].reviews)})}</p>
        ${topics.map(r => `<button class="topic" aria-expanded="false">
          <span class="row between"><span>${theme[r.theme]}</span><b>${pct(100 * r.problem, 1)}</b></span>
          <span class="bar"><i style="--v:${100 * r.problem}%"></i></span>
          <span class="more"><span>${t("average")} · ${nf(r.score, 2)} / 5 ★</span></span>
        </button>`).join("")}
        <p class="row between">${t("overall")} <b>${pct(100 * C.overall, 1)}</b></p>
      </div>
      <div class="glass awsbox" style="--i:2">
        <div class="full"><h2>${t("aws")}</h2>
          <p class="note">${t("measurement", {date, region: esc(aws.region), n: nf(C.total), ms: aws.network_ms})}</p>
        </div>
        ${aws.engines.map(e => `<div class="engine"><h2>${esc(e.engine)}</h2><dl>
          ${[[t("recall"), e.recall, 1], [t("recallFilters"), e.recall_filtered, 1],
            [t("latency"), e.ms, latencyMax], [t("latencyFilters"), e.ms_filtered, latencyMax]]
            .map(([name, value, max]) => `<dt>${name}</dt><dd>${max === 1 ? nf(value, 3) : nf(value) + " ms"}</dd>
            <span class="bar" style="--c:${max === 1 ? "var(--ac)" : "#fff"}"><i style="--v:${100 * value / max}%"></i></span>`).join("")}
        </dl></div>`).join("")}
        <div>
          <div class="row between"><h2>${t("precision")}</h2>
            ${seg("idioma", t("query"), [["es", t("spanish")], ["pt", t("portuguese")]], language)}
          </div>
          <p class="note">${t("precisionNote")}</p>
          <div class="row" style="margin-top:10px"><span class="key" style="--c:#f0cc64">Jina</span>
            <span class="key" style="--c:#fff">Titan V2</span></div>
          <div class="dumb"></div>
        </div>
      </div>
      <div class="glass explore">
        <h2>${t("explore")}</h2>
        <div class="row">
          <label>${t("topic")}<select class="field theme">${Object.entries(theme).map(([key, name]) =>
            `<option value="${key}">${name}</option>`).join("")}</select></label>
          <label>${t("category")}<select class="field category"></select></label>
          ${["min", "max"].map(key => `<label>${t(key)}<select class="field ${key}">${[1, 2, 3, 4, 5].map(n =>
            `<option>${n}</option>`).join("")}</select></label>`).join("")}
        </div>
        <div class="row" role="group" aria-label="${t("delivery")}">${KINDS.map(([key, , name]) =>
          `<label><span><input type="checkbox" value="${key}" checked> ${name}</span></label>`).join("")}</div>
        <div class="summary row" aria-live="polite"></div>
        <div class="chart histogram" hidden></div>
        <div class="scroll" tabindex="0"><table>
          <thead><tr>${["rank", "rating", "delivery", "days", "category", "state", "body"].map(key =>
            `<th>${t(key)}</th>`).join("")}</tr></thead><tbody></tbody>
        </table></div>
        <p class="note">${t("privacy")}</p>
      </div>
    </section>`);
    const dots = [];
    T.forEach(r => { for (let i = 0; i < Math.round(r.reviews / PER); i++) dots.push(r); });

    const box = $(".dots"), c = ui.chart(box, { grid: { left: 0, right: 0, top: 0, bottom: 0 }, xAxis: {}, yAxis: {} });
    function draw() {
      if (box.clientWidth < 50) return;
      const W = box.clientWidth, H = box.clientHeight - 50, kinds = KINDS.map(k => k[0]);
      const groups = mode === "nota" ? [1, 2, 3, 4, 5] : kinds;
      const key = r => mode === "nota" ? r.score : r.delivery;
      const gw = W / groups.length, n = groups.map(g => dots.filter(r => key(r) === g).length), max = Math.max(...n);
      let p = 14; while (p > 1.5 && Math.ceil(max / Math.floor(gw * .9 / p)) * p > H) p -= .1;
      const cols = Math.floor(gw * .9 / p);
      const pos = new Map(), order = dots.map((r, i) => i).sort((a, b) => mode === "nota"
        ? kinds.indexOf(dots[a].delivery) - kinds.indexOf(dots[b].delivery) : dots[a].score - dots[b].score);
      const labels = groups.map((g, i) => mode === "nota" ? [g + " ★", byScore(g)]
        : [KINDS[i][2], byKind(g) + " " + t("oneStar")]);
      box.setAttribute("aria-label", labels.map(label => label.join(" ")).join(", "));
      const seen = groups.map(() => 0);
      order.forEach(i => {
        const g = groups.indexOf(key(dots[i])), k = seen[g]++;
        const x = gw * g + (gw - cols * p) / 2 + (k % cols + .5) * p;
        const y = 50 + (Math.floor(k / cols) + .5) * p;
        pos.set(i, [x, y]);
      });
      c.setOption({
        xAxis: { type: "value", min: 0, max: W, show: false }, yAxis: { type: "value", min: 0, max: H + 50, show: false },
        tooltip: { formatter: q => {
          if (q.seriesIndex) return "";
          const r = dots[q.dataIndex];
          const stars = t(r.score === 1 ? "star" : "stars", {n: r.score});
          return `<b>${nf(r.reviews)}</b> ${t("reviews")}<br>${stars}, ${delivery[r.delivery]}`;
        } },
        series: [{
          type: "scatter", symbolSize: p * .8, large: false, progressive: 0,
          animationDuration: 0, animationDurationUpdate: 900, animationEasingUpdate: "cubicInOut", animationDelayUpdate: i => i * .25,
          data: dots.map((r, i) => {
            const color = KINDS[kinds.indexOf(r.delivery)][1];
            const opacity = focus ? (r.delivery === focus ? 1 : .13) : mode === "entrega" && r.score > 1 ? .36 : 1;
            return {value: pos.get(i), itemStyle: {color, opacity}};
          }),
          emphasis: { scale: 1.5 }
        }, {
          type: "scatter", symbolSize: 0, silent: true, animation: false,
          data: groups.map((g, i) => ({ value: [gw * (i + .5), 24], label: { show: true, align: "center", formatter: `{a|${labels[i][0]}}\n{b|${labels[i][1]}}` } })),
          label: { rich: { a: { color: "#fff", fontSize: W > 600 ? 16 : 14, fontWeight: 600, lineHeight: 22, fontFamily: "Archivo" }, b: { color: INK, fontSize: W > 600 ? 13 : 12, lineHeight: 18, fontFamily: "Archivo" } } }
        }]
      });
    }
    draw();
    ui.onResize(draw);
    onSeg("modo", v => { mode = memory.mode = v; $("h1").textContent = titles[v]; draw(); });
    const keys = $$(".scene button.key");
    keys.forEach(b => b.onclick = () => {
      focus = memory.focus = focus === b.dataset.k ? null : b.dataset.k;
      press(keys, x => x.dataset.k === focus);
      draw();
    });
    $$(".topic").forEach(b => b.onclick = () => b.setAttribute("aria-expanded", b.getAttribute("aria-expanded") !== "true"));

    function showPrecision(lang) {
      memory.language = lang;
      $(".dumb").innerHTML = aws.models.filter(m => m.language === lang).map(m => {
        const start = 100 * Math.min(m.jina, m.titan), width = 100 * Math.abs(m.jina - m.titan);
        return `<span>${theme[m.theme]}<br><span class="note">${nf(m.jina, 2)} / ${nf(m.titan, 2)}</span></span>
          <span class="track" title="Jina ${nf(m.jina, 2)}, Titan V2 ${nf(m.titan, 2)}">
            <u style="left:${start}%;width:${width}%"></u>
            <i style="--c:#fff;left:${100 * m.titan}%"></i>
            <i style="--c:#f0cc64;left:${100 * m.jina}%"></i>
          </span>`;
      }).join("");
    }
    showPrecision(language);
    onSeg("idioma", showPrecision);

    const category = $(".category"), histogram = $(".histogram");
    let selected, chart;
    function explore() {
      const deliveries = $$(".explore input:checked").map(el => el.value);
      const low = +$(".min").value, high = +$(".max").value;
      const rows = selected.filter(r => deliveries.includes(r.delivery) && r.score >= low && r.score <= high
        && (!category.value || category.value === r.category));
      const late = rows.filter(r => r.delivery === "tarde").map(r => r.delay_days).sort((a, b) => a - b);
      const mid = Math.floor(late.length / 2);
      const median = late.length ? nf((late[mid] + late[late.length - 1 - mid]) / 2, 0) : "—";
      const average = nf(rows.reduce((sum, r) => sum + r.score, 0) / rows.length, 2);
      $(".summary").innerHTML = rows.length ? `
        <span>${t("reviews")} <b>${nf(rows.length)}</b></span>
        <span>${t("average")} <b>${average}</b></span>
        <span>${t("median")} <b>${median}</b></span>` : t("empty");
      $(".explore .scroll").hidden = !rows.length;
      $("tbody").innerHTML = rows.map(r => `<tr><td>${r.position}</td><td>${r.score}</td>
        <td>${delivery[r.delivery]}</td><td>${r.delay_days == null ? "—" : nf(r.delay_days)}</td>
        <td>${esc(r.category ?? "—")}</td><td>${esc(r.state ?? "—")}</td>
        <td lang="pt">${esc(r.body)}</td></tr>`).join("");
      if (chart) ui.drop([chart]);
      chart = null;
      histogram.hidden = !late.length;
      if (!late.length) return;
      const bins = Array(Math.floor(late.at(-1) / 5) + 1).fill(0);
      late.forEach(days => bins[Math.floor(days / 5)]++);
      chart = ui.chart(histogram, {
        title: {text: t("histogram"), textStyle: {color: INK, fontSize: 14}},
        grid: {left: 36, bottom: 32, right: 12, top: 44},
        xAxis: ui.axis({type: "category", data: bins.map((_, i) => `${5 * i}–${5 * i + 4}`)}),
        yAxis: ui.axis({type: "value", minInterval: 1}),
        tooltip: {formatter: `{b} · ${t("reviews")} {c}`},
        series: [{type: "bar", data: bins, itemStyle: {color: "#f0cc64"}, barCategoryGap: "5%"}]
      });
    }
    $(".theme").onchange = () => {
      selected = C.reviews.filter(r => r.theme === $(".theme").value);
      const categories = [...new Set(selected.map(r => r.category).filter(Boolean))].sort();
      category.replaceChildren(new Option(t("all"), ""), ...categories.map(name => new Option(name, name)));
      explore();
    };
    $(".max").value = 5;
    $$(".explore input, .category, .min, .max").forEach(el => { el.onchange = explore; });
    $(".theme").onchange();
  };
}
