"""Simula AWS: no se conecta ni gasta créditos. Stubber rechaza los parámetros que AWS no aceptaría."""
import gzip
import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import boto3
import pytest
from botocore.response import StreamingBody
from botocore.stub import ANY, Stubber

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aws  # noqa: E402

ARN = "arn:aws:s3vectors:us-east-2:000000000000:bucket/bucket-de-prueba"
FACTS = """review_id,order_id,score,body,delivery,category
r1,o1,1,não recebi,tarde,toys
r2,o2,5,bom,a tiempo,
r3,o3,5,bom,a tiempo,toys
"""


@pytest.fixture
def stubs(monkeypatch, tmp_path):
    """Reemplaza aws.client por clientes con credenciales falsas y respuestas preparadas."""
    created = {}

    def stub(name):
        if name not in created:
            client = boto3.client(name, region_name="us-east-2", aws_access_key_id="x", aws_secret_access_key="x")
            created[name] = Stubber(client)
            created[name].activate()
        return created[name]

    monkeypatch.setattr(aws, "client", lambda name: stub(name).client)
    monkeypatch.setattr(aws, "BUCKET", "bucket-de-prueba")
    monkeypatch.setattr(aws, "DIMENSIONS", 2)
    monkeypatch.setattr(aws, "FACTS", tmp_path / "facts.csv")
    monkeypatch.setattr(aws, "VECTORS", tmp_path / "titan.jsonl")
    monkeypatch.setattr(aws.time, "sleep", lambda seconds: None)
    aws.FACTS.write_text(FACTS, encoding="utf-8")
    yield stub
    for item in created.values():
        item.assert_no_pending_responses()


def execution(state, **status):
    return {"QueryExecution": {"Status": {"State": state, **status}, "Statistics": {"DataScannedInBytes": 468},
                               "ResultConfiguration": {"OutputLocation": "s3://b/results/q.csv"}}}


def test_athena_waits_until_the_query_finishes(stubs):
    athena = stubs("athena")
    athena.add_response("start_query_execution", {"QueryExecutionId": "q"})
    for state in ("QUEUED", "RUNNING", "SUCCEEDED"):
        athena.add_response("get_query_execution", execution(state), {"QueryExecutionId": "q"})
    assert aws.athena("SELECT 1") == ("s3://b/results/q.csv", 468)


def test_athena_reports_the_reason_of_a_failure(stubs):
    athena = stubs("athena")
    athena.add_response("start_query_execution", {"QueryExecutionId": "q"})
    athena.add_response("get_query_execution", execution("FAILED", StateChangeReason="tabla inexistente"))
    with pytest.raises(RuntimeError, match="tabla inexistente"):
        aws.athena("SELECT 1")


def test_tables_keeps_reviews_with_line_breaks_in_one_row(stubs, monkeypatch, tmp_path):
    (tmp_path / "reviews.csv").write_text('\ufeffreview_id,body\nr1,"veio\n\ntarde"\nr2,\n', encoding="utf-8")
    monkeypatch.setattr(aws.complaints, "DATA", tmp_path)
    monkeypatch.setattr(aws.complaints, "FILES", {"order_reviews": "reviews.csv"})
    s3, queries = MagicMock(), []
    monkeypatch.setattr(aws, "client", lambda name: s3)
    monkeypatch.setattr(aws, "athena", lambda sql, database=None: queries.append(sql) or ("s3://b/results/q.csv", 0))
    aws.tables()
    lines = gzip.decompress(s3.put_object.call_args.kwargs["Body"]).decode().split("\n")
    assert [json.loads(line) for line in lines] == [{"review_id": "r1", "body": "veio\n\ntarde"},
                                                    {"review_id": "r2", "body": None}]
    assert all(s3.put_public_access_block.call_args.kwargs["PublicAccessBlockConfiguration"].values())
    assert "(review_id string, body string)" in queries[1]
    assert "s3://bucket-de-prueba/facts/" in queries[2]


def test_titan_reads_the_vector_and_the_tokens(stubs):
    body = json.dumps({"embedding": [1.0, 0.0], "inputTextTokenCount": 3}).encode()
    stubs("bedrock-runtime").add_response(
        "invoke_model", {"body": StreamingBody(io.BytesIO(body), len(body)), "contentType": "application/json"},
        {"modelId": aws.MODEL, "body": ANY})
    assert aws.titan("hola", aws.client("bedrock-runtime")) == ([1.0, 0.0], 3)


def test_embed_requests_each_text_once_and_resumes(stubs, monkeypatch):
    requested = []
    monkeypatch.setattr(aws, "titan", lambda text, service: requested.append(text) or ([1.0, 0.5], 1))
    aws.embed()
    assert sorted(requested) == ["bom", "não recebi"]  # «bom» aparece en dos reseñas
    aws.embed()
    assert len(requested) == 2
    assert dict(aws.saved_vectors()) == {"bom": (1.0, 0.5), "não recebi": (1.0, 0.5)}


def test_vectors_uploads_in_batches_with_metadata(stubs, monkeypatch):
    monkeypatch.setattr(aws, "saved_vectors", lambda: [("bom", (0.0, 1.0)), ("não recebi", (1.0, 0.0))])
    store, target = stubs("s3vectors"), {"vectorBucketName": "bucket-de-prueba", "indexName": aws.INDEX}

    def item(key, data, **metadata):
        return {"key": key, "data": {"float32": data}, "metadata": metadata}

    store.add_response("create_vector_bucket", {"vectorBucketArn": ARN}, {"vectorBucketName": "bucket-de-prueba"})
    store.add_response("create_index", {"indexArn": ARN}, {
        **target, "dataType": "float32", "dimension": 2, "distanceMetric": "cosine",
        "metadataConfiguration": {"nonFilterableMetadataKeys": ["body"]}})
    store.add_response("put_vectors", {}, {**target, "vectors": [
        item("r1:o1", [1.0, 0.0], score=1, delivery="tarde", body="não recebi", category="toys"),
        item("r2:o2", [0.0, 1.0], score=5, delivery="a tiempo", body="bom")]})  # sin categoría no se envía la clave
    store.add_response("put_vectors", {}, {**target, "vectors": [
        item("r3:o3", [0.0, 1.0], score=5, delivery="a tiempo", body="bom", category="toys")]})
    aws.vectors(batch=2)


def test_cleanup_deletes_nothing_without_confirmation(stubs, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: "no")
    with pytest.raises(SystemExit, match="Cancelado"):
        aws.cleanup()


def test_cleanup_continues_when_something_is_already_gone(stubs, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: "bucket-de-prueba")
    store, glue, s3 = stubs("s3vectors"), stubs("glue"), stubs("s3")
    store.add_client_error("delete_index", "NotFoundException")
    store.add_response("delete_vector_bucket", {}, {"vectorBucketName": "bucket-de-prueba"})
    glue.add_client_error("delete_database", "EntityNotFoundException")
    s3.add_response("list_objects_v2", {"Contents": [{"Key": "raw/a"}]}, {"Bucket": "bucket-de-prueba"})
    s3.add_response("delete_objects", {}, {"Bucket": "bucket-de-prueba", "Delete": {"Objects": [{"Key": "raw/a"}]}})
    s3.add_response("delete_bucket", {}, {"Bucket": "bucket-de-prueba"})
    aws.cleanup()


def test_cleanup_does_not_hide_other_errors(stubs, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: "bucket-de-prueba")
    stubs("s3vectors").add_client_error("delete_index", "AccessDeniedException")
    with pytest.raises(aws.client("s3vectors").exceptions.AccessDeniedException):
        aws.cleanup()
