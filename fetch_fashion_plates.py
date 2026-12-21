"""Download public-domain fashion plates from The Met's Open Access collection: training images for
the image LoRA that nobody holds a copyright on.

The Met marks every artwork it believes to be in the public domain with isPublicDomain, and its
images of those are free for any use, commercial included. A fashion plate is a hand-coloured print
from a 19th-century fashion magazine, and the Met titles them after the magazine ("..., from 'Le
Moniteur de la Mode'"). So this script searches titles for those magazines, and keeps an artwork
only if its title really names one: a title search alone also returns cartoons, Turkish friezes and
cigarette cards with "fashion" somewhere in their title.

The plates go to data/plates (git-ignored), and data/plates_preview.jpg shows them all on one page.

    uv run python fetch_fashion_plates.py                          30 plates into data/plates
    uv run python fetch_fashion_plates.py data/more --count 50
"""
import argparse
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

API = "https://collectionapi.metmuseum.org/public/collection"
HEADERS = {"User-Agent": "fine-tune-studio/0.1 (+https://github.com/DIYA73/Fine-tune-Studio)"}
MAGAZINES = [                    # what to search titles for, and what a title must then contain to count
    ("Moniteur de la Mode", r"moniteur de la mode"),
    ("Mode Illustr\u00e9e", r"mode illustree"),
    ("Journal des Demoiselles", r"journal des demoiselles"),
    ("Petit Courrier des Dames", r"petit courrier des dames"),
    ("Le Follet", r"\bfollet\b"),
    ("Modes Parisiennes", r"modes parisiennes"),
    ("Conseiller des Dames", r"conseiller des dames"),
    ("Magasin des Demoiselles", r"magasin des demoiselles"),
    ("La Elegancia", r"\belegancia\b"),
    ("Godey", r"\bgodey"),
    ("Toilettes de", r"\btoilettes de\b"),
    ("Modes de", r"\bmodes de\b"),
    ("Latest Fashions", r"latest (french )?fashions"),
    ("Journal des Dames", r"journal des dames"),
    ("fashion plate", r"\bfashion plates?\b"),
]
FASHION_PLATE_TITLE = re.compile("|".join(f"(?:{pattern})" for _, pattern in MAGAZINES))
MISSES = 40                      # a search's best matches come first: after this many rejects in a row, try the next one
MAX_CHECKS = 1500                # artworks looked at in all, so the script always ends
MIN_SIDE = 512                   # smaller images would have to be blown up to train at 512 x 512
MAX_SIDE = 1024                  # bigger ones are shrunk before saving: training never needs more
PAUSE = 0.05                     # seconds between requests: far below the Met's limit of 80 a second


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def plain(text: str) -> str:
    """Lower case with the accents taken off, so a title matches whether or not it is spelt with accents."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def search(words: str) -> list[int]:
    """Object IDs of artworks with images whose title matches the words, best matches first: the first 500."""
    query = urllib.parse.urlencode({"q": words, "title": "true", "hasImages": "true", "limit": 500}, quote_via=urllib.parse.quote)
    return json.loads(get(f"{API}/v1.1/search?{query}")).get("objectIDs") or []


def fashion_plate(object_id: int) -> dict | None:
    """The artwork's credits and image links, or None unless it is public domain, has an image and
    its title names one of the magazines (any of them: a plate can turn up in another magazine's search)."""
    record = json.loads(get(f"{API}/v1/objects/{object_id}"))
    images = [url for url in (record.get("primaryImageSmall"), record.get("primaryImage")) if url]
    title = record.get("title", "")
    if not record.get("isPublicDomain") or not images or not FASHION_PLATE_TITLE.search(plain(title)):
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


def preview(folder: Path, names: list[str]) -> Path:
    """Every plate as a small picture with its file name, on one page next to the folder (not in it,
    so it is not trained on): one file to open to check them all."""
    columns, width, height = 6, 180, 250
    rows = max(1, -(-len(names) // columns))
    sheet = Image.new("RGB", (columns * width, rows * height), (255, 255, 255))
    pen = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=12)
    except (TypeError, ValueError, OSError):
        font = ImageFont.load_default()
    for index, name in enumerate(names):
        with Image.open(folder / name) as image:
            thumb = image.convert("RGB")
        thumb.thumbnail((width - 10, height - 30))
        x, y = (index % columns) * width, (index // columns) * height
        sheet.paste(thumb, (x + 5, y + 5))
        pen.text((x + 5, y + height - 20), name, fill=(60, 60, 60), font=font)
    out = folder.parent / f"{folder.name}_preview.jpg"
    sheet.save(out, quality=85)
    return out


def main():
    parser = argparse.ArgumentParser(description="Download public-domain fashion plates from The Met.")
    parser.add_argument("folder", nargs="?", type=Path, default=Path("data") / "plates", help="where to save them (default: data/plates)")
    parser.add_argument("--count", type=int, default=30, help="how many plates (default: 30)")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)

    credits, seen = [], set()
    for words, _ in MAGAZINES:
        if len(credits) >= args.count or len(seen) >= MAX_CHECKS:
            break
        try:
            ids = search(words)
        except (urllib.error.URLError, TimeoutError, ValueError) as err:
            raise SystemExit(f"The Met's search did not answer ({err}); check the internet connection and try again")
        print(f"titles with {repr(words)}: {len(ids)} artworks with images")
        misses = 0
        for object_id in ids:
            if len(credits) >= args.count or len(seen) >= MAX_CHECKS or misses >= MISSES:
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
                image = None
            if image is None:
                misses += 1
                continue
            misses = 0
            name = f"met-{object_id}.jpg"
            image.save(args.folder / name, quality=92)
            credits.append({"file": name, **{key: value for key, value in plate.items() if key != "images"}})
            print(f"   {len(credits):>2}/{args.count}  {name}  {plate['title'][:70]}")

    (args.folder / "credits.json").write_text(json.dumps(credits, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(credits)} public-domain fashion plates in {args.folder} (looked at {len(seen)} artworks); credits in {args.folder / 'credits.json'}")
    if credits:
        print(f"see them all on one page:  open {preview(args.folder, [item['file'] for item in credits])}")
    if len(credits) < 20:
        print("fewer than 20: training still works, but 20 to 50 images give a steadier style")


if __name__ == "__main__":
    main()
