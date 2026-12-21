"""Download public-domain fashion plates from The Met's Open Access collection: training images for
the image LoRA that nobody holds a copyright on.

The Met marks every artwork it believes to be in the public domain with isPublicDomain, and its
images of those are free for any use, commercial included. This script searches the titles of its
19th-century fashion plates and keeps the public-domain ones that have an image and whose title is
about fashion: a search alone also matches furniture plates and portraits. They are saved next to a
credits file. data/ is git-ignored, so the images stay on your machine.

    uv run python fetch_fashion_plates.py                          30 plates into data/plates
    uv run python fetch_fashion_plates.py data/more --count 50
"""
import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from io import BytesIO
from pathlib import Path

from PIL import Image

API = "https://collectionapi.metmuseum.org/public/collection"
HEADERS = {"User-Agent": "fine-tune-studio/0.1 (+https://github.com/DIYA73/Fine-tune-Studio)"}
DRAWINGS_AND_PRINTS = 9          # the Met department that keeps its fashion plates
SEARCHES = [                     # title searches, the most consistent look first: Paris fashion magazines of about 1850 to 1890
    {"q": "The Latest Fashions", "title": "true", "departmentId": DRAWINGS_AND_PRINTS},
    {"q": "Toilettes", "title": "true", "departmentId": DRAWINGS_AND_PRINTS},
    {"q": "Modes", "title": "true", "departmentId": DRAWINGS_AND_PRINTS},
    {"q": "fashion plate", "title": "true"},
]
FASHION_TITLE = re.compile(r"\b(fashions?|modes?|toilettes?|costumes?|dress(es)?)\b", re.IGNORECASE)
MAX_CHECKS = 400                 # artworks looked at in all, so a search with few usable images cannot run forever
MIN_SIDE = 512                   # smaller images would have to be blown up to train at 512 x 512
MAX_SIDE = 1024                  # bigger ones are shrunk before saving: training never needs more
PAUSE = 0.05                     # seconds between requests: far below the Met's limit of 80 a second


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def search(filters: dict) -> list[int]:
    """Object IDs of the artworks with images that match the filters: the first 500."""
    query = urllib.parse.urlencode({**filters, "hasImages": "true", "limit": 500}, quote_via=urllib.parse.quote)
    return json.loads(get(f"{API}/v1.1/search?{query}")).get("objectIDs") or []


def fashion_plate(object_id: int) -> dict | None:
    """The artwork's credits and image links, or None unless it is public domain, has an image and
    has a title about fashion ("modes" counts, "modern" does not)."""
    record = json.loads(get(f"{API}/v1/objects/{object_id}"))
    images = [url for url in (record.get("primaryImageSmall"), record.get("primaryImage")) if url]
    title = record.get("title", "")
    if not record.get("isPublicDomain") or not images or not FASHION_TITLE.search(title):
        return None
    return {
        "id": object_id,
        "title": title,
        "artist": record.get("artistDisplayName", ""),
        "date": record.get("objectDate", ""),
        "page": record.get("objectURL", ""),
        "images": images,
    }


def download(plate: dict):
    """The plate's image with a short side of at least MIN_SIDE pixels: the web-sized image when it is
    big enough, otherwise the full-size original. None when neither is."""
    for url in plate["images"]:
        image = Image.open(BytesIO(get(url))).convert("RGB")
        if min(image.size) >= MIN_SIDE:
            image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
            return image
    return None


def main():
    parser = argparse.ArgumentParser(description="Download public-domain fashion plates from The Met.")
    parser.add_argument("folder", nargs="?", type=Path, default=Path("data") / "plates", help="where to save them (default: data/plates)")
    parser.add_argument("--count", type=int, default=30, help="how many plates (default: 30)")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)

    credits, seen = [], set()
    for filters in SEARCHES:
        if len(credits) >= args.count or len(seen) >= MAX_CHECKS:
            break
        try:
            ids = search(filters)
        except (urllib.error.URLError, TimeoutError, ValueError) as err:
            raise SystemExit(f"The Met's search did not answer ({err}); check the internet connection and try again")
        print(f"titles with {repr(filters['q'])}: {len(ids)} artworks with images")
        for object_id in ids:
            if len(credits) >= args.count or len(seen) >= MAX_CHECKS:
                break
            if object_id in seen:
                continue
            seen.add(object_id)
            time.sleep(PAUSE)
            try:
                plate = fashion_plate(object_id)
                image = download(plate) if plate else None
            except Exception as err:          # one bad record or image must not stop the rest
                print(f"   skipped {object_id}: {err}")
                continue
            if image is None:
                continue
            name = f"met-{object_id}.jpg"
            image.save(args.folder / name, quality=92)
            credits.append({"file": name, **{key: value for key, value in plate.items() if key != "images"}})
            print(f"   {len(credits):>2}/{args.count}  {name}  {plate['title'][:70]}")

    (args.folder / "credits.json").write_text(json.dumps(credits, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(credits)} public-domain fashion plates in {args.folder} (looked at {len(seen)} artworks); credits in {args.folder / 'credits.json'}")
    if len(credits) < 20:
        print("fewer than 20: training still works, but 20 to 50 images give a steadier style")


if __name__ == "__main__":
    main()
