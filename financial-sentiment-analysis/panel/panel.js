function panel(ui) {
  const {main, $, $$, t, esc, memory} = ui;
  main.replaceChildren();
  let refresh;
  return function update(S) {
    memory.scores ??= new Map();
    S.scores.forEach(([text, odds]) => memory.scores.set(text, odds));
    if (S.status !== "loading") memory.status = S.status;
    if (refresh) { refresh(); return; }
    const POS = new Set(S.positive_words), NEG = new Set(S.negative_words);
    const NAME = {positive: t("positive"), negative: t("negative"), neutral: t("neutral")};
    const COLOR = {positive: "#8cd9b8", negative: "#ed9e8d", neutral: "#fff"};
    const words = s => s.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
    const rule = s => {
      const w = words(s);
      const p = w.filter(x => POS.has(x)), n = w.filter(x => NEG.has(x));
      return { p, n, v: p.length > n.length ? "positive" : n.length > p.length ? "negative" : "neutral" };
    };
    /* Python recorta los textos largos, así que la clave es el texto ya recortado */
    const key = s => s.slice(0, S.limits.characters);
    const model = s => {
      const odds = memory.status === "failed" ? null : memory.scores.get(key(s));
      return odds && { odds, v: S.labels[odds.indexOf(Math.max(...odds))] };
    };
    const ask = texts => {
      const missing = [...new Set(texts.filter(s => s.trim()).map(key))].filter(s => !memory.scores.has(s));
      if (missing.length && memory.status !== "failed") ui.send("texts", missing);
    };
    const ok = S.headlines.filter(([h, l]) => rule(h).v === l).length;
    const blind = S.headlines.filter(([h, l]) => { const r = rule(h); return r.v !== l && !r.p.length && !r.n.length; }).length;
    memory.headline ??= S.headlines[0][0];
    memory.batch ??= S.headlines.map(([h]) => h).join("\n");
    main.insertAdjacentHTML("afterbegin", `<section class="p-sentiment">
      <div class="head"><h1></h1><p class="sub few" hidden>${t("few")}</p><span class="warn state" role="status"></span></div>
      <div class="glass type" style="--i:1"><label for="hl">${t("input")}</label><textarea id="hl" rows="3" lang="en" spellcheck="false"></textarea><p class="lit" lang="en"></p></div>
      <div class="scale" style="--i:2"><div class="duel">
        <div class="bert"><span class="note">FinBERT</span><p class="verdict" aria-live="polite"></p><dl class="odds" aria-label="${t("odds")}">${S.labels.map(l => `<dt>${NAME[l]}</dt><dd class="bar ${l}"><i></i></dd><dd></dd>`).join("")}</dl></div>
        <div class="count"><span class="note">${t("words")}</span><p class="verdict" aria-live="polite"></p><p class="note tally"></p></div></div>
        <svg viewBox="0 0 520 270" role="img" aria-label="${t("scale")}"><path d="M260 66V246M206 250H314" stroke="#fff" stroke-width="7" stroke-linecap="round"/><g class="beam" style="transform-origin:260px 66px"><path d="M90 66H430" stroke="#fff" stroke-width="7" stroke-linecap="round"/></g><circle cx="260" cy="66" r="11" fill="#fff"/>
        ${[["n", 90], ["p", 430]].map(([k, x]) => `<g class="pan" data-pan="${k}"><path d="M${x} 66L${x - 62} 168M${x} 66L${x + 62} 168" stroke="rgba(255,255,255,.7)" stroke-width="1.5"/><path d="M${x - 78} 168H${x + 78}Q${x + 62} 196 ${x} 196T${x - 78} 168Z" fill="var(--${k === "n" ? "neg" : "pos"})"/><g class="load"></g><text x="${x}" y="220" text-anchor="middle">${t(k === "n" ? "neg" : "pos")}</text></g>`).join("")}</svg></div>
      <div class="glass" style="--i:3">
        <h2>${t("examples")}</h2><p class="note">${t("hint")}</p>
        <div class="heads">
          <div class="th"><span>${t("headline")}</span><span>${t("label")}</span><span>${t("rule")}</span><span>FinBERT</span></div>
          ${S.headlines.map(([headline, label], i) => {
            const {v} = rule(headline);
            return `<button data-h="${i}"><span lang="en">${esc(headline)}</span>
              <span>${NAME[label]}</span><span class="${v === label ? "" : "bad"}">${NAME[v]}</span><span class="fb"></span></button>`;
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
      <details class="glass about"><summary>${t("about")}</summary><p class="sub">${t("description")}</p><p class="note"><a href="${esc(S.model_url)}" target="_blank" rel="noopener">${t("license")}</a></p></details>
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
      $(".count .verdict").textContent = headline.trim() ? NAME[r.v] : "—";
      const m = model(headline);
      $(".bert").hidden = memory.status === "failed";
      $(".bert .verdict").textContent = m ? NAME[m.v] : headline.trim() ? "…" : "—";
      S.labels.forEach((label, i) => {
        $(`.odds .${label} i`).style.width = (m ? 100 * m.odds[i] : 0) + "%";
        $(`.odds .${label} + dd`).textContent = m ? ui.pct(100 * m.odds[i]) : "–";
      });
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
    /* Espera a que se deje de escribir antes de pedir el cálculo */
    let typing;
    ta.oninput = () => { draw(); clearTimeout(typing); typing = setTimeout(() => ask([ta.value]), 500); };
    const use = text => { ta.value = text; draw(); ask([text]); };
    $$("[data-h]").forEach(b => b.onclick = () => { use(S.headlines[b.dataset.h][0]); if (innerWidth <= 1060) ui.reveal($(".type")); });
    $$("[data-w]").forEach(b => b.onclick = () => { use((ta.value.trimEnd() + " " + b.dataset.w).trim()); });
    function status() {
      const found = S.headlines.map(([h, label]) => [model(h), label]), ready = found.every(([m]) => m);
      $("h1").textContent = ready ? t("title_both", {n: S.headlines.length, ok, model: found.filter(([m, label]) => m.v === label).length})
        : t("title", {n: S.headlines.length, ok}) + (blind && blind === S.headlines.length - ok ? " " + t("missed", {n: blind}) : "");
      $(".few").hidden = !ready;
      $(".state").hidden = memory.status === "ready";
      $(".state").textContent = t(memory.status === "failed" ? "failed" : "loading");
      $(".heads").classList.toggle("single", memory.status === "failed");
      $$(".heads .fb").forEach((cell, i) => {
        const [m, label] = found[i];
        cell.textContent = m ? NAME[m.v] : "…";
        cell.classList.toggle("bad", !!m && m.v !== label);
      });
    }

    const batch = $("#lines"), results = $(".results");
    batch.value = memory.batch;
    batch.oninput = () => { memory.batch = batch.value; };
    let chart, pending;
    const batchLines = () => batch.value.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
    $(".analyze").onclick = () => {
      const all = batchLines();
      pending = all.slice(0, S.limits.texts);
      if (!pending.length) { pending = null; results.textContent = t("required"); return; }
      pending.cut = all.length > pending.length;
      ask(pending);
      report();
    };
    /* Espera a FinBERT; si no está disponible, el informe sale solo de las palabras */
    function report() {
      if (!pending) return;
      const failed = memory.status === "failed";
      if (!failed && !pending.every(model)) { results.textContent = t("working"); return; }
      const lines = pending, kinds = ["positive", "neutral", "negative"];
      pending = null;
      if (chart) ui.drop([chart]);
      const methods = failed ? [[t("words"), s => rule(s).v]] : [[t("words"), s => rule(s).v], ["FinBERT", s => model(s).v]];
      const columns = [t("headline"), t("rule"), t("pos"), t("neg"), ...(failed ? [] : ["FinBERT", ...S.labels.map(l => `${NAME[l]} (%)`)])];
      const rows = lines.map(line => {
        const r = rule(line), m = model(line);
        return [line, NAME[r.v], r.p.length, r.n.length, ...(failed ? [] : [NAME[m.v], ...m.odds.map(x => +(100 * x).toFixed(1))])];
      });
      results.innerHTML = `${lines.cut ? `<p class="note">${t("limit", {n: S.limits.texts})}</p>` : ""}<div class="row between">
        <div class="row">${kinds.map(k => `<span class="key" style="--c:${COLOR[k]}">${NAME[k]}</span>`).join("")}</div>
        <button class="btn download">${t("download")}</button></div>
        <div class="chart" role="img" aria-label="${t("distribution")}"></div>
        <div class="scroll" tabindex="0" role="region" aria-label="${t("batch")}"><table>
        <thead><tr>${columns.map((c, i) => `<th${i > 1 && i !== 4 ? ' class="num"' : ""}>${c}</th>`).join("")}</tr></thead>
        <tbody>${rows.map(([line, ...rest]) => `<tr><td lang="en">${esc(line)}</td>${rest.map((v, i) => typeof v === "number"
          ? `<td class="num">${ui.nf(v, i > 3 ? 1 : 0)}</td>` : `<td>${v}</td>`).join("")}</tr>`).join("")}</tbody>
        </table></div>`;
      chart = ui.chart($(".batch .chart"), {
        grid: {left: 8, right: 8, top: 8, bottom: 8, containLabel: true},
        tooltip: {formatter: p => `${p.name} · ${p.seriesName}<br><b>${ui.nf(p.value)}</b>`},
        xAxis: {type: "value", max: lines.length, show: false},
        yAxis: ui.axis({type: "category", data: methods.map(([name]) => name), axisLine: {show: false}, splitLine: {show: false}, axisLabel: {color: ui.INK, fontSize: 14}}),
        series: kinds.map(k => ({type: "bar", stack: "all", name: NAME[k], barWidth: 34,
          itemStyle: {color: COLOR[k], borderColor: "#242b38", borderWidth: 2, borderRadius: 6},
          label: {show: true, color: "#15202b", fontWeight: 600, formatter: p => p.value || ""},
          data: methods.map(([, verdict]) => lines.filter(line => verdict(line) === k).length)}))
      });
      $(".download").onclick = () => ui.csv("sentiment_results.csv", [columns, ...rows.map(([line, ...rest]) =>
        [/^[=+@-]/.test(line) ? "'" + line : line, ...rest])]);
    }

    refresh = () => { status(); draw(); report(); };
    refresh();
    ask([...S.headlines.map(([h]) => h), ta.value]);
  };
}
