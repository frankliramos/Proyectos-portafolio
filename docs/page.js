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

/* Botones de un solo valor; conserva el foco al cambiar de idioma */
function seg(box, label, options, chosen, pick) {
  box.setAttribute("aria-label", label);
  if (!box.children.length) box.append(...options.map(() => Object.assign(document.createElement("button"), { type: "button" })));
  [...box.children].forEach((b, i) => {
    b.textContent = options[i];
    b.setAttribute("aria-pressed", i === chosen);
    b.onclick = () => pick(i);
  });
}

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

/* Cada gráfica se enciende la primera vez que aparece */
const appear = new IntersectionObserver(entries => entries.forEach(({ isIntersecting, target }) => {
  if (isIntersecting) target.classList.add("lit");
}), { rootMargin: "0px 0px -25%" });
$$(".viz").forEach(box => appear.observe(box));

/* La pared toma el color del cuarto que ocupa el centro de la ventana */
const slats = $$(".slat");
const paint = room => { root.dataset.room = room; };
const inHero = new IntersectionObserver(entries => entries.forEach(({ isIntersecting, target }) => {
  if (isIntersecting) paint(target.dataset.room ?? $(".slat.open").dataset.room);
}), { rootMargin: "-50% 0px -50%" });
[$(".hero"), ...$$(".project")].forEach(section => inHero.observe(section));
const rest = new IntersectionObserver(([{ isIntersecting }]) => { if (isIntersecting) paint("sentiment"); }, { rootMargin: "-50% 0px -50%" });
rest.observe($(".rest"));

function open(slat) {
  slats.forEach(s => s.classList.toggle("open", s === slat));
  paint(slat.dataset.room);
}
slats.forEach(slat => {
  slat.addEventListener("pointerenter", e => { if (e.pointerType === "mouse") open(slat); });
  slat.addEventListener("focus", () => { if (slat.matches(":focus-visible")) open(slat); });
  /* En pantalla táctil, el primer toque abre el cuarto y el segundo lleva al proyecto */
  slat.addEventListener("click", e => { if (!slat.classList.contains("open")) { e.preventDefault(); open(slat); } });
});

/* Filtro por área */
let area = "";
function filter() {
  const fits = el => !area || el.dataset.area.split(" ").includes(area);
  $$("[data-area]").forEach(el => el.classList.toggle("out", !fits(el)));
  $$("[data-filter]").forEach(b => b.setAttribute("aria-pressed", b.dataset.filter === area));
  const visible = slats.filter(fits);
  if (!visible.includes($(".slat.open"))) open(visible[0]);
  $(".shown").textContent = t(`${visible.length} de ${slats.length} proyectos`, `${visible.length} of ${slats.length} projects`);
}
$$("[data-filter]").forEach(b => { b.onclick = () => { area = b.dataset.filter; filter(); }; });

function language(lang) {
  root.lang = lang;
  document.title = t("Franklin Ramos · Portafolio de datos", "Franklin Ramos · Data portfolio");
  $('meta[name="description"]').content = t("Ciencia de datos, aprendizaje automático y SQL. Siete proyectos con panel interactivo.",
    "Data science, machine learning and SQL. Seven projects with interactive dashboards.");
  $$("[data-lang]").forEach(b => b.setAttribute("aria-pressed", b.dataset.lang === lang));
  filter();
  [complaints, search, turbofan].forEach(draw => draw());
}
$$("[data-lang]").forEach(b => {
  b.onclick = () => {
    try { localStorage.setItem("lang", b.dataset.lang); } catch { /* sin almacenamiento: vale para esta visita */ }
    const url = new URL(location);
    url.searchParams.set("lang", b.dataset.lang);
    history.replaceState(null, "", url);
    language(b.dataset.lang);
  };
});
language(root.lang);

const scrolled = () => root.classList.toggle("scrolled", scrollY > 90);
addEventListener("scroll", scrolled, { passive: true });
scrolled();
