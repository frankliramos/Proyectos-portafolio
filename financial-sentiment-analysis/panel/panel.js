function panel(ui) {
  const {main, $, $$, t, esc, memory} = ui;
  main.replaceChildren();
  return function update(S) {
    if ($("section")) return;
    const POS = new Set(S.positive_words), NEG = new Set(S.negative_words);
    const NAME = {positive: t("positive"), negative: t("negative"), neutral: t("neutral")};
    const words = s => s.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
    const rule = s => {
      const w = words(s);
      const p = w.filter(x => POS.has(x)), n = w.filter(x => NEG.has(x));
      return { p, n, v: p.length > n.length ? "positive" : n.length > p.length ? "negative" : "neutral" };
    };
    const ok = S.headlines.filter(([h, l]) => rule(h).v === l).length;
    const blind = S.headlines.filter(([h, l]) => { const r = rule(h); return r.v !== l && !r.p.length && !r.n.length; }).length;
    memory.headline ??= S.headlines[0][0];
    memory.batch ??= S.headlines.map(([h]) => h).join("\n");
    main.insertAdjacentHTML("afterbegin", `<section class="p-sentiment">
      <div class="head"><h1>${t("title", {n: S.headlines.length, ok})} ${blind && blind === S.headlines.length - ok ? t("missed", {n: blind}) : ""}</h1><span class="warn">${t("method")}</span></div>
      <div class="glass type" style="--i:1"><label for="hl">${t("input")}</label><textarea id="hl" rows="3" lang="en" spellcheck="false"></textarea><p class="lit" lang="en"></p></div>
      <div class="scale" style="--i:2"><p class="verdict" aria-live="polite"></p><p class="note tally"></p>
        <svg viewBox="0 0 520 270" role="img" aria-label="${t("scale")}"><path d="M260 66V246M206 250H314" stroke="#fff" stroke-width="7" stroke-linecap="round"/><g class="beam" style="transform-origin:260px 66px"><path d="M90 66H430" stroke="#fff" stroke-width="7" stroke-linecap="round"/></g><circle cx="260" cy="66" r="11" fill="#fff"/>
        ${[["n", 90], ["p", 430]].map(([k, x]) => `<g class="pan" data-pan="${k}"><path d="M${x} 66L${x - 62} 168M${x} 66L${x + 62} 168" stroke="rgba(255,255,255,.7)" stroke-width="1.5"/><path d="M${x - 78} 168H${x + 78}Q${x + 62} 196 ${x} 196T${x - 78} 168Z" fill="var(--${k === "n" ? "neg" : "pos"})"/><g class="load"></g><text x="${x}" y="220" text-anchor="middle">${t(k === "n" ? "neg" : "pos")}</text></g>`).join("")}</svg></div>
      <div class="glass" style="--i:3">
        <h2>${t("examples")}</h2><p class="note">${t("hint")}</p>
        <div class="heads">
          <div class="th"><span>${t("headline")}</span><span>${t("label")}</span><span>${t("rule")}</span></div>
          ${S.headlines.map(([headline, label], i) => {
            const {v} = rule(headline);
            return `<button data-h="${i}"><span lang="en">${esc(headline)}</span>
              <span>${NAME[label]}</span><span class="${v === label ? "" : "bad"}">${NAME[v]}</span></button>`;
          }).join("")}
        </div>
      </div>
      <div class="glass dict" style="--i:4;align-content:start">
        <div><h2>${t("lists")}</h2><p class="note">${t("exact")}</p></div>
        ${[["pos", S.positive_words], ["neg", S.negative_words]].map(([color, list]) => `<div>
          <span class="key" style="--c:var(--${color})">${t(color)}, ${list.length}</span>
          <div class="words" lang="en" style="--c:var(--${color})">
            ${list.map(w => `<button data-w="${w}">${w}</button>`).join("")}
          </div>
        </div>`).join("")}
      </div>
      <div class="glass batch">
        <h2>${t("batch")}</h2>
        <label for="lines">${t("lines")}</label>
        <textarea id="lines" class="field" rows="7" lang="en"></textarea>
        <button class="btn analyze">${t("analyze")}</button>
        <div class="results" aria-live="polite"></div>
      </div>
      <details class="glass about"><summary>${t("about")}</summary><p class="sub">${t("description")}</p></details>
    </section>`);
    const ta = $("#hl");
    ta.value = memory.headline;
    function draw() {
      const headline = memory.headline = ta.value;
      const r = rule(headline);
      $(".lit").innerHTML = headline.split(/([\p{L}\p{N}]+)/u).map(x => {
        if (POS.has(x.toLowerCase())) return `<mark>${esc(x)}</mark>`;
        if (NEG.has(x.toLowerCase())) return `<mark class="neg">${esc(x)}</mark>`;
        return esc(x);
      }).join("") || t("empty");
      $(".verdict").textContent = headline.trim() ? NAME[r.v] : "—";
      $(".tally").textContent = !r.p.length && !r.n.length ? t("none") : `${t("pos")} ${r.p.length} · ${t("neg")} ${r.n.length}`;
      const a = Math.max(-16, Math.min(16, 6 * (r.p.length - r.n.length)));
      const dy = 170 * Math.sin(a * Math.PI / 180), dx = 170 * (1 - Math.cos(a * Math.PI / 180));
      $(".beam").style.transform = `rotate(${a}deg)`;
      [["p", 430, dy, -dx, r.p], ["n", 90, -dy, dx, r.n]].forEach(([k, x, d, s, list]) => {
        const pan = $(`[data-pan=${k}]`), load = $(".load", pan);
        pan.style.transform = `translate(${s}px,${d}px)`;
        if (load.dataset.k === list.join()) return;
        load.dataset.k = list.join();
        // shortcut: la balanza dibuja hasta diez fichas por plato. El recuento siempre incluye todas.
        const offsets = [[-36, 0], [-12, 0], [12, 0], [36, 0], [-24, 21], [0, 21], [24, 21], [-12, 42], [12, 42], [0, 63]];
        load.innerHTML = list.slice(0, offsets.length).map((w, i) => {
          const [left, up] = offsets[i];
          return `<circle class="wt" cx="${x + left}" cy="${155 - up}" r="11.5"
            fill="var(--${k === "p" ? "pos" : "neg"})" stroke="rgba(0,0,0,.35)"
            style="animation-delay:${i * 70}ms"><title>${w}</title></circle>`;
        }).join("");
      });
      const all = new Set([...r.p, ...r.n]);
      $$("[data-w]").forEach(b => b.classList.toggle("on", all.has(b.dataset.w)));
    }
    ta.oninput = draw;
    $$("[data-h]").forEach(b => b.onclick = () => { ta.value = S.headlines[b.dataset.h][0]; draw(); if (innerWidth <= 1060) ui.reveal($(".type")); });
    $$("[data-w]").forEach(b => b.onclick = () => { ta.value = (ta.value.trimEnd() + " " + b.dataset.w).trim(); draw(); });
    draw();
  
    const batch = $("#lines"), results = $(".results");
    batch.value = memory.batch;
    batch.oninput = () => { memory.batch = batch.value; };
    let pie;
    $(".analyze").onclick = () => {
      if (pie) ui.drop([pie]);
      const lines = batch.value.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
      if (!lines.length) {
        results.textContent = t("required");
        return;
      }
      const counts = {positive: 0, negative: 0, neutral: 0};
      const rows = lines.map(line => {
        const {p, n, v} = rule(line);
        counts[v]++;
        return [line, NAME[v], p.length, n.length];
      });
      const columns = [t("headline"), t("rule"), t("pos"), t("neg")];
      const colors = ["#8cd9b8", "#ed9e8d", "#fff"];
      const data = Object.keys(counts).map((key, i) => ({
        name: NAME[key], value: counts[key], itemStyle: {color: colors[i]}
      }));
      results.innerHTML = `<div class="row between">
        ${data.map(d => `<span class="key" style="--c:${d.itemStyle.color}">${d.name} · ${d.value}</span>`).join("")}
        <button class="btn download">${t("download")}</button></div>
        <div class="chart" role="img" aria-label="${t("distribution")}"></div>
        <div class="scroll" tabindex="0"><table>
        <thead><tr>${columns.map(c => `<th>${c}</th>`).join("")}</tr></thead>
        <tbody>${rows.map(([line, label, p, n]) => `<tr><td lang="en">${esc(line)}</td><td>${label}</td><td>${p}</td><td>${n}</td></tr>`).join("")}</tbody>
        </table></div>`;
      pie = ui.chart($(".batch .chart"), {
        tooltip: {formatter: "{b} · {c}"},
        series: [{type: "pie", radius: ["45%", "82%"], label: {show: false}, data}]
      });
      $(".download").onclick = () => ui.csv("sentiment_results.csv", [columns, ...rows.map(([line, ...rest]) =>
        [/^[=+@-]/.test(line) ? "'" + line : line, ...rest])]);
    };
  }
}
