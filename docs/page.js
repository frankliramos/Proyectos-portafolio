const root = document.documentElement;
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const es = () => root.lang === "es";
const t = (spanish, english) => es() ? spanish : english;
const nf = (v, d = 0) => v.toLocaleString(es() ? "es-ES" : "en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = v => nf(v, 1) + t("\u00a0%", "%");

/* Número que avanza desde su valor anterior */
function count(el, to, format) {
  const from = el.shown ?? to, start = performance.now();
  cancelAnimationFrame(el.frame);
  el.shown = to;
  $("[role=status]", el.parentElement).textContent = format(to);
  if (reduced.matches || from === to) { el.textContent = format(to); return; }
  (function step(now) {
    const p = Math.min(1, Math.max(0, (now - start) / 700));
    el.textContent = format(from + (to - from) * (1 - (1 - p) ** 4));
    if (p < 1) el.frame = requestAnimationFrame(step);
  })(start);
}

/* Lleva la pastilla blanca hasta el botón elegido */
function slide(box) {
  const button = $("[aria-pressed=true]", box), thumb = $(".thumb", box);
  if (!button?.offsetWidth) return;
  Object.assign(thumb.style, { width: button.offsetWidth + "px", height: button.offsetHeight + "px",
    transform: `translate(${button.offsetLeft}px, ${button.offsetTop}px)` });
}
const resized = new ResizeObserver(entries => entries.forEach(({ target }) => slide(target)));
function thumb(box) {
  box.prepend(Object.assign(document.createElement("i"), { className: "thumb", ariaHidden: "true" }));
  resized.observe(box);
}

/* Botones de un solo valor; conserva el foco al cambiar de idioma */
function seg(box, label, options, chosen, pick) {
  box.setAttribute("aria-label", label);
  if (!box.children.length) {
    thumb(box);
    box.append(...options.map(() => Object.assign(document.createElement("button"), { type: "button" })));
  }
  $$("button", box).forEach((b, i) => {
    b.textContent = options[i];
    b.setAttribute("aria-pressed", i === chosen);
    b.onclick = () => { box.classList.add("moving"); pick(i); };
  });
  slide(box);
}

/* Vistas que comparten marco: la elegida se ve y las demás salen hacia su lado */
const show = (panes, chosen) => panes.forEach((pane, i) => {
  pane.classList.toggle("off", i !== chosen);
  pane.classList.toggle("before", i < chosen);
});

/* Quejas: 300 reseñas por tema */
const TOPICS = { "Mala atención": "Poor service", "No llegó": "Not received", "Falta una parte": "Missing part",
  "Producto equivocado": "Wrong product", "Llegó roto": "Arrived broken", "Satisfecho": "Satisfied" };
const complaints = (() => {
  const box = $("#viz-complaints"), dots = $(".dots", box);
  dots.innerHTML = "<i></i>".repeat(300);
  let topic = 0;
  return function draw() {
    const { theme, problem } = DATA.topics[topic];
    seg($(".seg", box), t("Tema", "Topic"), DATA.topics.map(x => t(x.theme, TOPICS[x.theme])), topic, i => { topic = i; draw(); });
    count($(".huge", box), problem / 3, pct);
    [...dots.children].forEach((dot, i) => {
      dot.style.transitionDelay = i * 1.5 + "ms";
      dot.classList.toggle("on", i < problem);
    });
  };
})();

/* Búsqueda: los cinco primeros resultados de cada consulta */
const search = (() => {
  const box = $("#viz-search"), list = $(".queries", box), methods = ["words", "meaning", "combined"];
  list.innerHTML = DATA.queries.map(q => `<li><span lang="es" data-text>${q.text}</span><span class="sr-only"></span>${'<i aria-hidden="true"></i>'.repeat(5)}</li>`).join("");
  let method = 2;
  return function draw() {
    const key = methods[method];
    seg($(".seg", box), t("Método", "Method"), es() ? ["Solo palabras", "Solo significado", "Combinado"] : ["Words only", "Meaning only", "Combined"],
      method, i => { method = i; draw(); });
    count($(".huge", box), DATA.queries.reduce((sum, q) => sum + q[key].reduce((a, b) => a + b), 0) / (5 * DATA.queries.length), v => nf(v, 2));
    $$("li", list).forEach((row, n) => {
      const hits = DATA.queries[n][key];
      const positions = hits.flatMap((hit, i) => hit ? [i + 1] : []);
      const summary = t(`${positions.length} de 5 resultados relevantes`, `${positions.length} of 5 relevant results`);
      const ranks = positions.length ? t(". Posiciones ", ". Positions ") + positions.join(", ") : "";
      $(".sr-only", row).textContent = ". " + summary + ranks;
      $$("i", row).forEach((dot, i) => {
        dot.style.transitionDelay = n * 18 + i * 30 + "ms";
        dot.classList.toggle("on", hits[i] === 1);
      });
    });
  };
})();

/* Motores: ciclos estimados frente a reales */
const turbofan = (() => {
  const box = $("#viz-turbofan"), svg = $("svg", box), range = $("input", box);
  const x = v => 46 + v * 3.9, y = v => 380 - v * 2.4;
  const ticks = [0, 50, 100, 150];
  const near = new Map(DATA.engines.map(([id, estimate, real]) => [id, { estimate, real }]));
  function select(id) {
    const { estimate, real } = near.get(id);
    range.value = id;
    range.setAttribute("aria-valuetext", t(`Motor ${id}`, `Engine ${id}`));
    $$("circle", svg).forEach(c => { const on = +c.dataset.id === id; c.classList.toggle("chosen", on); c.setAttribute("r", on ? 9 : 5.5); });
    const gap = $(".gap", svg);
    Object.entries({ x1: x(real), x2: x(real), y1: y(real), y2: y(estimate) }).forEach(([k, v]) => gap.setAttribute(k, v));
    $(".huge", box).textContent = nf(estimate, 1);
    $(".detail", box).textContent = t(`ciclos estimados para el motor ${id}. Le quedaban ${real}.`, `cycles estimated for engine ${id}. It had ${real} left.`);
  }
  svg.addEventListener("pointermove", e => {
    const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * 640 / r.width, py = (e.clientY - r.top) * 430 / r.height;
    const distance = ([, estimate, real]) => (x(real) - px) ** 2 + (y(estimate) - py) ** 2;
    const best = DATA.engines.reduce((a, b) => distance(b) < distance(a) ? b : a);
    if (best[0] !== +range.value) select(best[0]);
  });
  range.oninput = () => select(+range.value);
  return () => {
    svg.innerHTML = ticks.map(v => `<line class="grid" x1="${x(0)}" x2="${x(150)}" y1="${y(v)}" y2="${y(v)}"/>
        <text x="${x(0) - 10}" y="${y(v) + 5}" text-anchor="end">${v}</text><text x="${x(v)}" y="${y(0) + 24}" text-anchor="middle">${v}</text>`).join("")
      + `<text x="${x(0)}" y="${y(150) - 12}">${t("Ciclos estimados", "Estimated cycles")}</text>
        <text x="${x(150)}" y="${y(0) + 46}" text-anchor="end">${t("Ciclos reales", "Actual cycles")}</text>
        <line class="exact" x1="${x(0)}" y1="${y(0)}" x2="${x(150)}" y2="${y(150)}"/><line class="gap"/>`
      + DATA.engines.map(([id, estimate, real]) => `<circle data-id="${id}" cx="${x(real)}" cy="${y(estimate)}" r="5.5"/>`).join("");
    select(+range.value);
  };
})();

/* Cada caso alterna entre la gráfica y la captura del panel */
const views = $$(".case .stage").map(stage => {
  let view = 0;
  return function draw() {
    seg($(".view", stage), t("Vista", "View"), es() ? ["Gráfica", "Captura del panel"] : ["Chart", "Dashboard screenshot"], view, i => { view = i; draw(); });
    show([...$(".panes", stage).children], view);
  };
});

/* Resumen de la presentación */
const preview = (() => {
  const box = $("#preview"), peeks = $$(".peek", box);
  let chosen = 0;
  return function draw() {
    seg($(".seg", box), t("Proyecto destacado", "Featured project"), es() ? ["Quejas", "Búsqueda", "Motores"] : ["Complaints", "Search", "Engines"],
      chosen, i => { chosen = i; $(".hero").dataset.wall = peeks[i].dataset.room; paint($(".hero")); draw(); });
    show(peeks, chosen);
  };
})();

/* Al llegar a la vista, cada bloque aparece y su gráfica se enciende */
root.classList.add("js");
const appear = new IntersectionObserver(entries => entries.forEach(({ isIntersecting, target }) => {
  if (isIntersecting) { target.classList.add("seen", "lit"); appear.unobserve(target); }
}), { rootMargin: "0px 0px -12%" });
$$(".case, .small").forEach(block => appear.observe(block));

/* El fondo y el índice siguen al bloque que ocupa el centro de la ventana */
const paint = block => { root.dataset.room = block.dataset.wall ?? block.dataset.room; };
const index = $(".index");
function mark(id) {
  $$("a", index).forEach(a => {
    const on = a.hash === "#" + id;
    a.toggleAttribute("aria-current", on);
    if (on) a.setAttribute("aria-current", "true");
    if (on) Object.assign($("i", index).style, { height: a.offsetHeight + "px", transform: `translateY(${a.offsetTop}px)` });
  });
}
const blocks = $$(".hero, .case, #more, #about, #contact");
let current;
function follow() {
  const end = innerHeight + scrollY >= root.scrollHeight - 4;
  const block = end ? blocks.at(-1) : blocks.findLast(b => b.getBoundingClientRect().top < innerHeight * .45) ?? blocks[0];
  if (block === current) return;
  current = block;
  paint(block);
  mark(block.id);
}
addEventListener("scroll", follow, { passive: true });
addEventListener("resize", follow);

function language(lang) {
  root.lang = lang;
  document.title = t("Franklin Ramos · Portafolio de datos", "Franklin Ramos · Data portfolio");
  $('meta[name="description"]').content = t("Ciencia de datos, aprendizaje automático y SQL. Siete proyectos con panel interactivo.",
    "Data science, machine learning and SQL. Seven projects with interactive dashboards.");
  $$("[data-lang]").forEach(b => b.setAttribute("aria-pressed", b.dataset.lang === lang));
  $$(".langs").forEach(slide);
  [complaints, search, turbofan, preview, ...views].forEach(draw => draw());
  current = null;
  follow();
}
$$("[data-lang]").forEach(b => {
  b.onclick = () => {
    $(".langs").classList.add("moving");
    try { localStorage.setItem("lang", b.dataset.lang); } catch { /* sin almacenamiento: vale para esta visita */ }
    const url = new URL(location);
    url.searchParams.set("lang", b.dataset.lang);
    history.replaceState(null, "", url);
    language(b.dataset.lang);
  };
});
thumb($(".langs"));
language(root.lang);
