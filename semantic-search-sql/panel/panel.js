function panel(ui) {
  const { main, $, $$, t, nf, esc, count, memory } = ui;
  const DEFAULT_K = 60, DEFAULT_WEIGHT = 0.5;
  const S = memory.state ??= { query: 1, k: DEFAULT_K, weight: DEFAULT_WEIGHT, open: false };

  let Q = [], pos = {}, rels = {}, zero = 0;
  let precChart = null;

  function combine(lists, k, weight) {
    const scores = new Map();
    for (const [method, part] of [["significado", weight], ["palabras", 1 - weight]]) {
      lists[method].forEach((id, i) => {
        scores.set(id, (scores.get(id) ?? 0) + part / (k + i + 1));
      });
    }
    return [...scores.entries()]
      .filter(([, s]) => s > 0)
      .sort((a, b) => (b[1] - a[1]) || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
      .map(([id]) => id);
  }

  function computeRows() {
    return Q.map(q => {
      const lists = pos[q];
      const rel = new Set(rels[q]);
      const hit = arr => arr.slice(0, 5).filter(id => rel.has(id)).length / 5;
      return {
        q,
        words: hit(lists.palabras),
        meaning: hit(lists.significado),
        combined: hit(combine(lists, S.k, S.weight)),
      };
    });
  }

  main.innerHTML = `<section class="search">
    <div class="head">
      <div><h1></h1><p class="sub"></p></div>
      <div class="score">${[["words", t("words")], ["meaning", t("meaning")], ["combined", t("combined")]].map(([k, n]) =>
        `<div><div class="col"><i data-bar="${k}" style="--v:0"></i></div><b data-p="${k}"></b><span>${esc(n)}</span></div>`
      ).join("")}</div>
    </div>
    <div class="glass queries" style="--i:1"><h2 class="q-title"></h2><ul class="q-list"></ul><p class="note queries-note">${t("evaluated_note")}</p></div>
    <div class="link" style="--i:2">
      <div class="row between"><p class="ask" aria-live="polite"></p>
        <div class="row"><span class="key" style="--c:var(--ac)">${t("legend_rel")}</span><span class="key" style="--c:rgb(255 255 255 / .5)">${t("legend_other")}</span></div>
      </div>
      <div class="slope"></div><p class="read"></p>
    </div>
  </section>
  <section class="extra">
    <div class="glass" style="--i:3">
      <h2>${t("fusion_title")}</h2><p class="note">${t("fusion_note")}</p>
      <div class="sliders">
        <label><span class="row between"><span>k</span><output class="k-out"></output></span><input class="k-in" type="range" min="1" max="200" step="1"><span class="note">${t("k_help")}</span></label>
        <label><span class="row between"><span>${t("weight_label")}</span><output class="w-out"></output></span><input class="w-in" type="range" min="0" max="1" step="0.05"><span class="note">${t("weight_help")}</span></label>
      </div>
      <div class="reset-row"><button class="btn reset-btn">${t("reset")}</button></div>
      <span class="warn mod-warn" hidden>${t("modified_warn")}</span>
    </div>
    <div class="glass top5-wrap" style="--i:4">
      <h2>${t("top5_title")}</h2>
      <div class="scroll" tabindex="0" role="region" aria-label="${t("top5_title")}">
        <table><thead><tr><th>${t("col_pos")}</th><th>${t("col_review")}</th><th class="num">${t("col_rank_meaning")}</th><th class="num">${t("col_rank_words")}</th><th>${t("col_answers")}</th></tr></thead><tbody class="top5-body"></tbody></table>
      </div>
      <p class="note">${t("top5_note")}</p>
    </div>
    <details class="glass wide prec-details" style="--i:5"><summary>${t("precision_title")}</summary>
      <div class="chart precision-chart"></div>
      <div class="scroll precision-scroll" tabindex="0" role="region" aria-label="${t("precision_title")}">
        <table><thead><tr><th>${t("col_query")}</th><th class="num">${t("words")}</th><th class="num">${t("meaning")}</th><th class="num">${t("combined")}</th></tr></thead><tbody class="prec-body"></tbody></table>
      </div>
    </details>
    <details class="glass wide" style="--i:6"><summary>${t("sql_title")}</summary><pre class="sql-code"><code></code></pre></details>
  </section>`;

  const box = $(".slope"), read = $(".read");
  const kIn = $(".k-in"), wIn = $(".w-in"), kOut = $(".k-out"), wOut = $(".w-out");
  const resetBtn = $(".reset-btn"), modWarn = $(".mod-warn"), precDetails = $(".prec-details");

  function drawSlope() {
    if (!Q.length) return;
    const q = Q[S.query];
    const W = box.clientWidth, H = box.clientHeight;
    $(".ask").textContent = q;
    ui.press($$("[data-q]"), b => +b.dataset.q === S.query);
    if (!W || !H) return;

    const small = W < 520;
    const rel = new Set(rels[q]);
    const A = pos[q].palabras, B = pos[q].significado;
    const bw = small ? 104 : 190, top = 30, big = 30, rest = (H - top - 5 * big - 10) / 45;
    const y = i => i < 5 ? top + i * big : top + 5 * big + 10 + (i - 5) * rest;
    const h = i => i < 5 ? big - 4 : Math.max(2, rest - 2.2);
    const mid = i => y(i) + h(i) / 2;
    const col = (ids, x) => ids.map((id, i) =>
      `<g class="rk${rel.has(id) ? " rel" : ""}" data-id="${esc(id)}" style="animation:in .4s both ${i * 9}ms">` +
      `<rect x="${x}" y="${y(i)}" width="${bw}" height="${h(i)}" rx="${i < 5 ? 7 : 1.5}"/>` +
      (i < 5 ? `<text class="id" x="${x + 12}" y="${mid(i) + 4.5}">${small ? "" : (i + 1) + ".  "}${esc(id)}</text>` : "") +
      `</g>`
    ).join("");

    const x1 = bw, x2 = W - bw, m = (x1 + x2) / 2;
    const common = A.filter(id => B.includes(id));
    const hit = l => l.slice(0, 5).filter(id => rel.has(id)).length;
    const info = t(common.length === 1 ? "info_one" : "info_many", {
      common: nf(common.length),
      hitA: nf(hit(A)),
      hitB: nf(hit(B)),
    });
    read.textContent = info;
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(info)}">` +
      `<text class="hd" x="0" y="16">${esc(t("col_words"))}</text>` +
      `<text class="hd" x="${W}" y="16" text-anchor="end">${esc(t("col_meaning"))}</text>` +
      common.map(id => `<path class="ln${rel.has(id) ? " rel" : ""}" pathLength="1" data-id="${esc(id)}" d="M${x1 + 3} ${mid(A.indexOf(id))}C${m} ${mid(A.indexOf(id))} ${m} ${mid(B.indexOf(id))} ${x2 - 3} ${mid(B.indexOf(id))}"/>`).join("") +
      col(A, 0) + col(B, W - bw) +
      (A.length ? "" : `<foreignObject x="0" y="${top}" width="${Math.min(W - bw - 16, 280)}" height="120"><p class="empty-msg">${esc(t("empty_words"))}</p></foreignObject>`) +
      `</svg>`;

    const over = (id, on) => {
      box.classList.toggle("hov", on && common.includes(id));
      $$(`[data-id="${id}"]`, box).forEach(e => e.classList.toggle("hot", on));
      if (!on) { read.textContent = info; return; }
      const a = A.indexOf(id) + 1, b = B.indexOf(id) + 1;
      const wa = a ? t("read_words_at", { p: nf(a) }) : t("read_words_no");
      const mb = b ? t("read_meaning_at", { p: nf(b) }) : t("read_meaning_no");
      read.textContent = `${id}: ${wa}, ${mb}${rel.has(id) ? t("read_rel") : "."}`;
    };
    $$("[data-id]", box).forEach(e => {
      e.onmouseenter = () => over(e.dataset.id, true);
      e.onmouseleave = () => over(e.dataset.id, false);
    });
  }

  function drawTop5() {
    if (!Q.length) return;
    const q = Q[S.query];
    const lists = pos[q];
    const rel = new Set(rels[q]);
    const top = combine(lists, S.k, S.weight).slice(0, 5);
    $(".top5-body").innerHTML = top.map((id, i) => {
      const pm = lists.significado.indexOf(id) + 1;
      const pw = lists.palabras.indexOf(id) + 1;
      return `<tr><td>${i + 1}</td><td>${esc(id)}</td><td class="num">${pm ? nf(pm) : "—"}</td><td class="num">${pw ? nf(pw) : "—"}</td><td>${esc(rel.has(id) ? t("yes") : t("no"))}</td></tr>`;
    }).join("");
  }

  function drawPrecision(rows) {
    $(".prec-body").innerHTML = rows.map(r =>
      `<tr><td>${esc(r.q)}</td><td class="num">${nf(r.words, 2)}</td><td class="num">${nf(r.meaning, 2)}</td><td class="num">${nf(r.combined, 2)}</td></tr>`
    ).join("");
    if (!precDetails.open) return;
    const chartEl = $(".precision-chart");
    if (!precChart) precChart = ui.chart(chartEl, {});
    precChart.setOption({
      grid: { left: main.clientWidth <= 640 ? 150 : 280, right: 24, top: 36, bottom: 28 },
      legend: { top: 0, right: 0, textStyle: { color: ui.INK, fontSize: 12.5 } },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      xAxis: ui.axis({ type: "value", min: 0, max: 1, splitNumber: 5, name: "P@5", nameLocation: "middle", nameGap: 20, axisLabel: { color: ui.INK, fontSize: 12, formatter: v => nf(v, 1) } }),
      yAxis: ui.axis({ type: "category", inverse: true, data: rows.map(r => r.q), axisLabel: { color: ui.INK, fontSize: 11.5, width: main.clientWidth <= 640 ? 136 : 264, overflow: "truncate" } }),
      series: [
        { name: t("words"), type: "bar", data: rows.map(r => r.words), itemStyle: { color: "rgba(255,255,255,.36)", borderRadius: [0, 3, 3, 0] } },
        { name: t("meaning"), type: "bar", data: rows.map(r => r.meaning), itemStyle: { color: "#d8b272", borderRadius: [0, 3, 3, 0] } },
        { name: t("combined"), type: "bar", data: rows.map(r => r.combined), itemStyle: { color: "#a9d8f0", borderRadius: [0, 3, 3, 0] } },
      ],
    });
    precChart.resize?.();
  }

  function refreshMetrics() {
    if (!Q.length) return;
    const rows = computeRows();
    const avg = key => rows.reduce((acc, r) => acc + r[key], 0) / rows.length;
    const P = { words: avg("words"), meaning: avg("meaning"), combined: avg("combined") };
    $("h1").textContent = t("title", {
      n: nf(Q.length),
      combined: nf(P.combined, 2),
      meaning: nf(P.meaning, 2),
      words: nf(P.words, 2),
    });
    $(".sub").textContent = t("subtitle", { n: nf(Q.length), zero: nf(zero) });
    Object.keys(P).forEach(k => {
      $(`[data-bar=${k}]`).style.setProperty("--v", P[k]);
      count($(`[data-p=${k}]`), P[k], v => nf(v, 2));
    });
    const modified = S.k !== DEFAULT_K || Math.abs(S.weight - DEFAULT_WEIGHT) > 1e-9;
    kIn.value = S.k; kOut.textContent = nf(S.k);
    wIn.value = S.weight; wOut.textContent = nf(S.weight, 2);
    resetBtn.hidden = !modified;
    modWarn.hidden = !modified;
    drawTop5();
    drawPrecision(rows);
  }

  kIn.oninput = () => { S.k = +kIn.value; refreshMetrics(); };
  wIn.oninput = () => { S.weight = +wIn.value; refreshMetrics(); };
  resetBtn.onclick = () => { S.k = DEFAULT_K; S.weight = DEFAULT_WEIGHT; refreshMetrics(); };
  precDetails.ontoggle = () => {
    S.open = precDetails.open;
    if (precDetails.open && Q.length) drawPrecision(computeRows());
  };

  ui.onResize(() => {
    drawSlope();
    if (precDetails.open && precChart) drawPrecision(computeRows());
  });

  return function update(data) {
    Q = data.queries;
    pos = data.posiciones;
    rels = data.relevantes;
    zero = Q.filter(q => !pos[q].palabras.length).length;
    if (S.query >= Q.length) S.query = 0;

    $(".q-title").textContent = t("evaluated_title", { n: nf(Q.length) });
    $(".q-list").innerHTML = Q.map((q, i) =>
      `<li><button data-q="${i}"><span>${esc(q)}</span><span>${pos[q].palabras.length || "0"} / ${pos[q].significado.length}</span></button></li>`
    ).join("");
    $$("[data-q]").forEach(b => b.onclick = () => {
      S.query = +b.dataset.q;
      drawSlope();
      drawTop5();
      if (main.clientWidth <= 1060) ui.reveal($(".link"), "start");
    });

    $(".sql-code code").textContent = data.sql;
    precDetails.open = !!S.open;

    refreshMetrics();
    drawSlope();
  };
}
