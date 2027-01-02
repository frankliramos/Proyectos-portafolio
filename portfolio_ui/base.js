/* Base de los paneles. Cada panel.js define `function panel(ui)`, que dibuja en ui.main y devuelve
   una función update(datos) para cuando Python envía datos nuevos. */
const portfolio = (() => {
  const ECHARTS = "https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.esm.min.js";
  const FONT = "https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,300..800&display=swap";
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const live = new WeakMap();
  let library;

  /* Una página sin conexión al CDN sigue mostrando todo salvo las gráficas */
  const assets = () => library ??= (async () => {
    if (!document.querySelector(`link[href="${FONT}"]`)) {
      const link = Object.assign(document.createElement("link"), { rel: "stylesheet", href: FONT });
      const loaded = new Promise(done => { link.onload = link.onerror = done; });
      document.head.append(link);
      await Promise.race([loaded, new Promise(done => setTimeout(done, 1200))]);
    }
    const fonts = Promise.race([Promise.all(["400", "600"].map(w => document.fonts.load(`${w} 14px Archivo`))).catch(() => {}),
      new Promise(done => setTimeout(done, 1200))]);
    const [echarts] = await Promise.all([import(ECHARTS).catch(() => null), fonts]);
    return echarts;
  })();

  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const INK = "rgba(255,255,255,.86)";
  const TIP = { backgroundColor: "#fff", borderWidth: 0, padding: [9, 13], confine: true,
    textStyle: { color: "#1b1b1b", fontFamily: "Archivo", fontSize: 13 }, extraCssText: "border-radius:12px;box-shadow:0 14px 34px rgba(0,0,0,.35)" };

  /* Número que cuenta desde su valor anterior */
  function count(el, to, format) {
    const from = +(el.dataset.v || 0), start = performance.now();
    cancelAnimationFrame(el.frame);
    el.dataset.v = to;
    if (reduced.matches || document.hidden) { el.textContent = format(to); return; }
    (function step(now) {
      const p = Math.min(1, Math.max(0, (now - start) / 750));
      el.textContent = format(p === 1 ? to : from + (to - from) * (1 - (1 - p) ** 4));
      if (p < 1) el.frame = requestAnimationFrame(step);
    })(start);
  }

  function create(host, echarts) {
    const app = document.createElement("div");
    app.className = "app";
    app.innerHTML = `<div class="wall" aria-hidden="true"><div class="sun">${"<i></i>".repeat(6)}</div></div>
      <div class="edge" aria-hidden="true"></div><header class="top"></header><main></main>`;
    host.append(app);
    const main = app.querySelector("main"), top = app.querySelector(".top");
    let charts = [], resize = [], data, update, timer, width = 0;

    const ui = {
      main, reduced, esc, count, INK, memory: {},
      $: (s, r = main) => r.querySelector(s),
      $$: (s, r = main) => [...r.querySelectorAll(s)],
      /* Texto de texts.toml; {nombre} se sustituye por vars.nombre */
      t: (key, vars = {}) => (data.text[key] ?? key).replace(/\{(\w+)\}/g, (_, k) => vars[k] ?? ""),
      nf: (v, d = 0) => new Intl.NumberFormat(data.lang === "en" ? "en-US" : "es-ES",
        { minimumFractionDigits: d, maximumFractionDigits: d, useGrouping: "always" }).format(v || 0).replace("-", "−"),
      pct: (v, d = 0) => ui.nf(v, d) + (data.lang === "en" ? "%" : "\u00a0%"),
      /* Avisa a Python: portfolio_ui.value(nombre) lo lee en la siguiente ejecución */
      send: (name, v) => api.setStateValue(name, v),
      trigger: (name, v = true) => api.setTriggerValue(name, v),
      press: (buttons, on) => buttons.forEach(b => b.setAttribute("aria-pressed", String(!!on(b)))),
      seg: (name, label, options, current) => `<div class="seg" role="group" aria-label="${esc(label)}" data-seg="${name}">${options.map(([v, text]) =>
        `<button data-v="${esc(v)}" aria-pressed="${String(v) === String(current)}">${esc(text)}</button>`).join("")}</div>`,
      onSeg: (name, fn) => { const all = ui.$$(`[data-seg=${name}] button`); all.forEach(b => b.onclick = () => { ui.press(all, x => x === b); fn(b.dataset.v); }); },
      axis: o => ({ axisLine: { lineStyle: { color: "rgba(255,255,255,.4)" } }, axisTick: { show: false },
        axisLabel: { color: INK, fontSize: 12 }, splitLine: { lineStyle: { color: "rgba(255,255,255,.15)" } }, ...o }),
      chart(el, option) {
        if (!echarts) { el.textContent = data.lang === "en" ? "The charts could not be loaded." : "No se pudieron cargar las gráficas."; return { setOption() {}, dispose() {} }; }
        const c = echarts.init(el);
        c.setOption({ animation: !reduced.matches, textStyle: { fontFamily: "Archivo", color: INK }, ...option, tooltip: { ...TIP, ...option.tooltip } });
        charts.push(c);
        return c;
      },
      drop(list) { list.forEach(c => c.dispose()); charts = charts.filter(c => !list.includes(c)); },
      connect: list => { if (echarts) echarts.connect(list); },
      /* fn se llama cuando cambia el ancho del panel */
      onResize: fn => resize.push(fn),
      csv(name, rows) {
        const cell = v => v == null ? "" : /[",\n]/.test(v) ? `"${String(v).replaceAll('"', '""')}"` : v;
        const url = URL.createObjectURL(new Blob(["\ufeff" + rows.map(r => r.map(cell).join(",")).join("\n")], { type: "text/csv" }));
        Object.assign(document.createElement("a"), { href: url, download: name }).click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      },
      reveal: (el, block = "center") => el.scrollIntoView({ behavior: reduced.matches ? "auto" : "smooth", block }),
    };
    let api;

    function header() {
      top.innerHTML = `<span class="brand">${esc(data.brand)}</span><div class="tools"><nav class="nav glass" aria-label="${data.lang === "en" ? "Dashboards" : "Paneles"}">${data.nav.map(n =>
        `<a ${n.room === data.room ? 'aria-current="page"' : `href="${esc(n.url)}" target="_blank" rel="noopener"`} style="--chip:${n.color}"><i></i>${esc(n.name)}</a>`).join("")}</nav>
        <div class="seg langs" role="group" aria-label="Idioma / Language">${[["es", "Español"], ["en", "English"]].map(([v, name]) =>
        `<button data-lang="${v}" lang="${v}" aria-label="${name}" aria-pressed="${v === data.lang}">${v.toUpperCase()}</button>`).join("")}</div></div>`;
      top.querySelectorAll("[data-lang]").forEach(b => b.onclick = () => ui.send("lang", b.dataset.lang));
      const nav = top.querySelector(".nav"), here = top.querySelector("[aria-current]");
      nav.scrollLeft = here.offsetLeft - nav.clientWidth / 2 + here.offsetWidth / 2;
    }

    const observer = new ResizeObserver(() => {
      if (main.clientWidth === width) return;
      width = main.clientWidth;
      clearTimeout(timer);
      timer = setTimeout(() => { charts.forEach(c => c.resize()); resize.forEach(fn => fn()); }, 120);
    });
    observer.observe(main);
    const edge = new IntersectionObserver(([e]) => app.classList.toggle("scrolled", !e.isIntersecting));
    edge.observe(app.querySelector(".edge"));
    app.onpointermove = e => {
      if (reduced.matches || e.pointerType === "touch") return;
      app.style.setProperty("--px", (e.clientX / innerWidth - .5) * -10 + "px");
      app.style.setProperty("--py", (e.clientY / innerHeight - .5) * -7 + "px");
      const glass = e.target.closest?.(".glass");
      if (glass) { const b = glass.getBoundingClientRect(); glass.style.setProperty("--mx", e.clientX - b.x + "px"); glass.style.setProperty("--my", e.clientY - b.y + "px"); }
    };

    return {
      render(component, draw) {
        const fresh = !data || data.lang !== component.data.lang;
        api = component; data = component.data;
        if (fresh) {
          app.lang = data.lang;
          charts.forEach(c => c.dispose()); charts = []; resize = [];
          header();
          update = draw(ui);
          main.insertAdjacentHTML("beforeend", `<footer class="foot"><span>${ui.t("footer")}</span><a href="${esc(data.source)}" target="_blank" rel="noopener">${data.lang === "en" ? "Code on GitHub" : "Código en GitHub"}</a></footer>`);
        }
        update(data.panel);
      },
      destroy() { observer.disconnect(); edge.disconnect(); clearTimeout(timer); charts.forEach(c => c.dispose()); app.remove(); },
    };
  }

  return (component, draw) => {
    const host = component.parentElement;
    let entry = live.get(host);
    if (!entry) { entry = { last: component }; live.set(host, entry); entry.ready = assets().then(lib => { if (!entry.gone) entry.view = create(host, lib); }); }
    entry.last = component;
    entry.ready.then(() => { if (!entry.gone && entry.last === component) entry.view.render(component, draw); });
    return () => { entry.gone = true; entry.view?.destroy(); live.delete(host); };
  };
})();

export default component => portfolio(component, panel);
