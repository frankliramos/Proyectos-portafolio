"""La portada de docs/ muestra los mismos datos que los proyectos y está completa en los dos idiomas."""
import csv
import json
import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "docs/index.html").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def data():
    text = (ROOT / "docs/data.js").read_text(encoding="utf-8").split("window.DATA = ", 1)[1].strip().rstrip(";")
    return json.loads(text)


def test_complaint_topics_match_the_reviews(data):
    with (ROOT / "olist-complaints-search/dashboard/theme_reviews.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert set(Counter(r["theme"] for r in rows).values()) == {300}
    problems = Counter(r["theme"] for r in rows if r["delivery"] != "a tiempo")
    assert {t["theme"]: t["problem"] for t in data["topics"]} == dict(problems)
    assert round(problems["Mala atención"] / 3, 1) == 68.3


def test_search_dots_match_the_evaluation(data):
    folder = ROOT / "semantic-search-sql/evaluacion"
    rankings = json.loads((folder / "posiciones.json").read_text(encoding="utf-8"))
    relevant = json.loads((folder / "relevantes.json").read_text(encoding="utf-8"))
    assert [q["text"] for q in data["queries"]] == list(rankings)
    for query in data["queries"]:
        for key, method in (("words", "palabras"), ("meaning", "significado")):
            hits = [int(i in relevant[query["text"]]) for i in rankings[query["text"]][method][:5]]
            assert query[key] == hits + [0] * (5 - len(hits))
    precision = {key: sum(sum(q[key]) for q in data["queries"]) / 100 for key in ("words", "meaning", "combined")}
    assert precision == {"words": 0.37, "meaning": 0.73, "combined": 0.79}


def test_engine_estimates_give_the_published_error(data):
    with (ROOT / "turbofan-predictive-maintenance/results/metrics_lstm_test.csv").open() as file:
        published = float(next(csv.DictReader(file))["mae"])
    errors = [abs(estimate - real) for _, estimate, real in data["engines"]]
    assert len(errors) == 100 and sum(errors) / 100 == pytest.approx(published, abs=0.005)


def test_engine_case_quotes_the_recorded_errors():
    with (ROOT / "turbofan-predictive-maintenance/results/metrics_lstm_test.csv").open() as file:
        metrics = next(csv.DictReader(file))
    page = HTML.split('id="turbofan"', 1)[1].split("</article>", 1)[0]
    assert "Random Forest" not in page
    results = re.findall(r'<dd><span lang="es">(.*?)</span><span lang="en">(.*?)</span></dd>', page)[-1]
    for result, separator in zip(results, (",", ".")):
        assert metrics["n_engines"] in result
        expected = [f'{float(metrics[key]):.2f}'.replace(".", separator) for key in ("mae", "rmse", "r2")]
        assert re.findall(r"\d+[.,]\d+", result) == expected


def test_churn_rates_match_the_panel(open_panel, churn_modules, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "customer-churn-prediction"))
    low, _, high = open_panel("customer-churn-prediction/app.py")["panel"]["segments"]
    page = HTML.split('id="churn"', 1)[1].split("</article>", 1)[0]
    for group, risk in ((high, "alto"), (low, "bajo")):
        rate = f'{100 * group["churned"] / group["customers"]:.1f}'
        assert f'riesgo {risk} abandonó el {rate.replace(".", ",")}&nbsp;%' in page
        assert f"{rate}% " in page


def test_page_is_complete_in_both_languages():
    body = HTML.split("<body>")[1]
    assert body.count('lang="es"') == body.count('lang="en"')
    for image in re.findall(r'<img [^>]+>', HTML):
        assert 'loading="lazy"' in image
        source = re.search(r'src="(img/[^"]+)"', image)[1]
        assert (ROOT / "docs" / source).is_file(), source
    ids = re.findall(r'id="([^"]+)"', HTML)
    assert len(ids) == len(set(ids)) and set(re.findall(r'href="#([^"]+)"', HTML)) <= set(ids)
    assert {"complaints", "search", "turbofan", "forecast", "churn", "orders", "sentiment"} <= set(ids)
    assert '<a class="skip" href="#top">' in body


@pytest.mark.parametrize("readme", ["README.md", "README_ES.md"])
def test_readme_links_exist(readme):
    text = (ROOT / readme).read_text(encoding="utf-8")
    assert "](https://frankliramos.github.io/Proyectos-portafolio/)" in text.split("![", 1)[0]
    for path in re.findall(r'(?:\]\(|src=")\./([^)"#]+)', text):
        assert (ROOT / path).exists(), path
