"""The plate downloader, offline: a fake Met answers its requests, and can start refusing them the
way the real one does when it is asked too fast."""
import json
import sys
import urllib.error
import urllib.request
from io import BytesIO

import pytest
from PIL import Image

import fetch_fashion_plates as fetch

PLATES = {                       # object ID: title, for artworks whose title names a magazine
    101: 'Two Women, from "Le Moniteur de la Mode"',
    102: 'No. 51, from "La Mode Illustr\u00e9e"',
    103: 'Walking Dresses, from "Le Moniteur de la Mode"',
}
CARTOON = {201: "The Slave of Fashion"}


def jpeg() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (600, 800), (210, 190, 160)).save(buffer, "JPEG")
    return buffer.getvalue()


class FakeMet:
    """Stands in for urlopen. Every search finds all four artworks; records and images answer as The
    Met's do. After refuse_after requests, every request gets HTTP 403."""

    def __init__(self, refuse_after: int | None = None):
        self.refuse_after = refuse_after
        self.urls: list[str] = []

    def __call__(self, request, timeout=None):
        url = request.full_url
        self.urls.append(url)
        if self.refuse_after is not None and len(self.urls) > self.refuse_after:
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
        if "/search?" in url:
            return BytesIO(json.dumps({"total": 4, "objectIDs": [*PLATES, *CARTOON]}).encode())
        if "/objects/" in url:
            object_id = int(url.rsplit("/", 1)[1])
            return BytesIO(json.dumps({
                "title": PLATES.get(object_id) or CARTOON[object_id],
                "isPublicDomain": True,
                "artistDisplayName": "Jules David",
                "objectDate": "1887",
                "objectURL": f"https://www.metmuseum.org/art/collection/search/{object_id}",
                "primaryImageSmall": f"https://images.metmuseum.org/{object_id}.jpg",
            }).encode())
        return BytesIO(jpeg())


@pytest.fixture
def met(monkeypatch):
    def install(refuse_after=None):
        fake = FakeMet(refuse_after)
        monkeypatch.setattr(urllib.request, "urlopen", fake)
        return fake
    monkeypatch.setattr(fetch, "PAUSE", 0)
    return install


def run(monkeypatch, folder, count):
    monkeypatch.setattr(sys, "argv", ["fetch_fashion_plates.py", str(folder), "--count", str(count)])
    fetch.main()
    return json.loads((folder / "credits.json").read_text(encoding="utf-8"))


def test_a_refusal_keeps_what_was_downloaded(tmp_path, monkeypatch, met, capsys):
    folder = tmp_path / "plates"
    met(refuse_after=5)          # one search, then a record and an image each for two plates
    credits = run(monkeypatch, folder, 10)
    assert sorted(path.name for path in folder.glob("*.jpg")) == ["met-101.jpg", "met-102.jpg"]
    assert [item["title"] for item in credits] == [PLATES[101], PLATES[102]]
    assert (tmp_path / "plates_preview.jpg").exists()       # next to the folder, so it is not trained on
    assert "refused" in capsys.readouterr().out


def test_a_second_run_keeps_the_plates_and_adds_only_what_is_missing(tmp_path, monkeypatch, met):
    folder = tmp_path / "plates"
    folder.mkdir()
    (folder / "met-101.jpg").write_bytes(jpeg())             # a plate from a run that stopped before saving credits
    (folder / "credits.json").write_text(json.dumps([{"file": "met-999.jpg", "id": 999, "title": "deleted by hand"}]))
    fake = met()
    credits = run(monkeypatch, folder, 4)                    # asks for 4, but the cartoon is no plate
    assert [item["file"] for item in credits] == ["met-101.jpg", "met-102.jpg", "met-103.jpg"]
    assert credits[0]["title"] == PLATES[101]                # looked up, since no run had saved it
    assert not any(url.endswith("/101.jpg") for url in fake.urls)       # never downloaded again
    assert any(url.endswith("/objects/201") for url in fake.urls)       # the cartoon was looked at, and left


def test_without_an_answer_the_credits_are_still_written(tmp_path, monkeypatch, met, capsys):
    folder = tmp_path / "plates"
    folder.mkdir()
    (folder / "met-101.jpg").write_bytes(jpeg())

    def offline(request, timeout=None):
        raise urllib.error.URLError("no internet")

    met()
    monkeypatch.setattr(urllib.request, "urlopen", offline)
    credits = run(monkeypatch, folder, 3)
    assert credits == [{"file": "met-101.jpg", "id": 101, "page": "https://www.metmuseum.org/art/collection/search/101"}]
    assert "did not answer" in capsys.readouterr().out
