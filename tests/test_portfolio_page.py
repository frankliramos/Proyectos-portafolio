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


def test_page_is_complete_in_both_languages():
    body = HTML.split("<body>")[1]
    assert body.count('lang="es"') == body.count('lang="en"')
    for source in re.findall(r'src="(img/[^"]+)"', HTML):
        assert (ROOT / "docs" / source).is_file(), source
    targets = set(re.findall(r'href="#([^"]+)"', HTML))
    assert targets <= set(re.findall(r'id="([^"]+)"', HTML)) and len(targets) == 8


@pytest.mark.parametrize("readme", ["README.md", "README_ES.md"])
def test_readme_links_exist(readme):
    text = (ROOT / readme).read_text(encoding="utf-8")
    for path in re.findall(r'(?:\]\(|src=")\./([^)"#]+)', text):
        assert (ROOT / path).exists(), path
