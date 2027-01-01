import pytest


def test_preview_returns_the_first_rows(client, uploaded):
    response = client.get(f"/datasets/{uploaded['id']}/preview", params={"limit": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == uploaded["id"]
    assert [row["prompt"] for row in body["rows"]] == ["2+2?", "Capital of France?"]


def test_preview_default_limit_is_5(client, uploaded):
    response = client.get(f"/datasets/{uploaded['id']}/preview")
    assert response.status_code == 200
    rows = response.json()["rows"]
    assert len(rows) == 3                                  # the sample has 3 rows, fewer than 5
    assert rows[2]["response"] == "\u0633\u06b5\u0627\u0648"


@pytest.mark.parametrize("limit", [0, 101, "abc"])
def test_preview_limit_is_validated(client, uploaded, limit):
    response = client.get(f"/datasets/{uploaded['id']}/preview", params={"limit": limit})
    assert response.status_code == 422


def test_preview_unknown_dataset_is_404(client):
    assert client.get("/datasets/aaaaaaaaaaaa/preview").status_code == 404


def test_preview_malformed_id_is_422(client):
    assert client.get("/datasets/not-an-id/preview").status_code == 422


def test_preview_answer_is_described_in_the_docs(client):
    schema = client.get("/openapi.json").json()
    answer = schema["paths"]["/datasets/{dataset_id}/preview"]["get"]["responses"]["200"]
    assert answer["content"]["application/json"]["schema"] == {"$ref": "#/components/schemas/PreviewOut"}
    assert set(schema["components"]["schemas"]["PreviewOut"]["properties"]) == {"id", "rows"}
