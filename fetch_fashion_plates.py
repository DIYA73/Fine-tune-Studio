"""Download public-domain fashion plates from The Met's Open Access collection: training images for
the image LoRA that nobody holds a copyright on.

The Met marks every artwork it believes to be in the public domain with isPublicDomain, and its
images of those are free for any use, commercial included. A fashion plate is a hand-coloured print
from a 19th-century fashion magazine, and the Met titles them after the magazine ("..., from 'Le
Moniteur de la Mode'"). So this script searches titles for those magazines, and keeps an artwork
only if its title really names one: a title search alone also returns cartoons, Turkish friezes and
cigarette cards with "fashion" somewhere in their title.

The plates go to data/plates (git-ignored) with their credits in credits.json, and
data/plates_preview.jpg shows them all on one page. Plates already in the folder are kept and count
towards --count, so running it again only adds what is missing. When The Met refuses requests
(HTTP 403 or 429: too many, too fast), the script stops asking and still saves the credits.

    uv run python fetch_fashion_plates.py                          up to 30 plates in data/plates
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
PAGE = "https://www.metmuseum.org/art/collection/search/{id}"     # an artwork's page: a credit even without its record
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
PLATE_FILE = re.compile(r"met-(\d+)\.jpg")
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}     # what the preview shows: every image training would use
MISSES = 40                      # a search's best matches come first: after this many rejects in a row, try the next one
MAX_CHECKS = 1500                # artworks looked at in all, so the script always ends
MIN_SIDE = 512                   # smaller images would have to be blown up to train at 512 x 512
MAX_SIDE = 1024                  # bigger ones are shrunk before saving: training never needs more
PAUSE = 0.5                      # seconds between requests: the Met's limit is 80 a second on paper, but at 20 it refused within a minute
BLOCKED = {403, 429}             # what The Met answers when it wants fewer requests


class Blocked(Exception):
    """The Met refused a request with HTTP 403 or 429: asking again soon only prolongs it."""


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()
    except urllib.error.HTTPError as err:
        if err.code in BLOCKED:
            raise Blocked(f"HTTP {err.code} from {urllib.parse.urlsplit(url).netloc}") from err
        raise


def plain(text: str) -> str:
    """Lower case with the accents taken off, so a title matches whether or not it is spelt with accents."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def search(words: str) -> list[int]:
    """Object IDs of artworks with images whose title matches the words, best matches first: the first 500."""
    query = urllib.parse.urlencode({"q": words, "title": "true", "hasImages": "true", "limit": 500}, quote_via=urllib.parse.quote)
    return json.loads(get(f"{API}/v1.1/search?{query}")).get("objectIDs") or []


def record(object_id: int) -> dict:
    return json.loads(get(f"{API}/v1/objects/{object_id}"))


def credit(object_id: int, found: dict) -> dict:
    return {
        "id": object_id,
        "title": found.get("title", ""),
        "artist": found.get("artistDisplayName", ""),
        "date": found.get("objectDate", ""),
        "page": found.get("objectURL") or PAGE.format(id=object_id),
    }


def fashion_plate(object_id: int) -> dict | None:
    """The artwork's credits and image links, or None unless it is public domain, has an image and
    its title names one of the magazines (any of them: a plate can turn up in another magazine's search)."""
    found = record(object_id)
    images = [url for url in (found.get("primaryImageSmall"), found.get("primaryImage")) if url]
    if not found.get("isPublicDomain") or not images or not FASHION_PLATE_TITLE.search(plain(found.get("title", ""))):
        return None
    return {**credit(object_id, found), "images": images}


def download(plate: dict):
    """The plate's image with a short side of at least MIN_SIDE pixels: the web-sized image when it is
    big enough, otherwise the full-size original. None when neither is."""
    for url in plate["images"]:
        image = Image.open(BytesIO(get(url))).convert("RGB")
        if min(image.size) >= MIN_SIDE:
            image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
            return image
    return None


def read_credits(folder: Path) -> dict[str, dict]:
    """The credits of the plates in the folder, by file name, as earlier runs saved them. A plate
    deleted by hand drops out; one whose credits were never saved (its run stopped early) gets its
    ID and page for now, and fill_credits looks up the rest."""
    saved = {}
    path = folder / "credits.json"
    if path.exists():
        try:
            saved = {item["file"]: item for item in json.loads(path.read_text(encoding="utf-8"))}
        except (ValueError, KeyError, TypeError):
            print(f"{path} could not be read: writing it again")
    credits = {}
    for file in sorted(folder.glob("met-*.jpg")):
        match = PLATE_FILE.fullmatch(file.name)
        if match:
            object_id = int(match.group(1))
            credits[file.name] = saved.get(file.name) or {"file": file.name, "id": object_id, "page": PAGE.format(id=object_id)}
    return credits


def fill_credits(credits: dict[str, dict]) -> int:
    """Look up the title, artist and date of plates whose credits lack them. How many were filled in."""
    filled = 0
    for name, item in credits.items():
        if item.get("title"):
            continue
        time.sleep(PAUSE)
        try:
            found = record(item["id"])
        except Blocked:
            raise
        except Exception as err:          # the plate stays, credited with its ID and page
            print(f"   no record for {name}: {err}")
            continue
        credits[name] = {"file": name, **credit(item["id"], found)}
        filled += 1
    return filled


def add_plates(folder: Path, credits: dict[str, dict], count: int, seen: set[int]) -> None:
    """Search the magazines and download plates until the folder holds count of them. Every artwork
    looked at goes into seen, so a refusal halfway still leaves the tally."""
    have = {item["id"] for item in credits.values()}
    for words, _ in MAGAZINES:
        if len(credits) >= count or len(seen) >= MAX_CHECKS:
            return
        ids = search(words)
        print(f"titles with {repr(words)}: {len(ids)} artworks with images")
        misses = 0
        for object_id in ids:
            if len(credits) >= count or len(seen) >= MAX_CHECKS or misses >= MISSES:
                break
            if object_id in seen or object_id in have:
                continue
            seen.add(object_id)
            time.sleep(PAUSE)
            try:
                plate = fashion_plate(object_id)
                image = download(plate) if plate else None
            except Blocked:
                raise
            except Exception as err:          # one bad record or image must not stop the rest
                print(f"   skipped {object_id}: {err}")
                image = None
            if image is None:
                misses += 1
                continue
            misses = 0
            name = f"met-{object_id}.jpg"
            image.save(folder / name, quality=92)
            credits[name] = {"file": name, **{key: value for key, value in plate.items() if key != "images"}}
            print(f"   {len(credits):>2}/{count}  {name}  {plate['title'][:70]}")


def preview(folder: Path) -> Path | None:
    """Every image in the folder as a small picture with its file name, on one page next to the folder
    (not in it, so it is not trained on): one file to open to check them all. None for an empty folder."""
    names = sorted(path.name for path in folder.iterdir() if path.suffix.lower() in IMAGE_TYPES and not path.name.startswith("."))
    if not names:
        return None
    columns, width, height = 6, 180, 250
    rows = -(-len(names) // columns)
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
    parser.add_argument("--count", type=int, default=30,
                        help="how many plates the folder should hold (default: 30); plates already in it count")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)

    credits = read_credits(args.folder)
    kept = len(credits)
    if kept:
        print(f"{kept} plates already in {args.folder}: keeping them")
    seen: set[int] = set()
    try:
        filled = fill_credits(credits)
        if filled:
            print(f"   looked up the credits of {filled} of them")
        add_plates(args.folder, credits, args.count, seen)
    except Blocked as err:
        print(f"The Met refused a request ({err}): it wants fewer requests for a while. "
              "Everything so far is kept; run this again in an hour or so to add the rest.")
    except (OSError, ValueError) as err:
        print(f"The Met did not answer ({err}); check the internet connection. Everything so far is kept.")
    except KeyboardInterrupt:
        print("stopped: everything so far is kept")

    items = [credits[name] for name in sorted(credits)]
    (args.folder / "credits.json").write_text(json.dumps(items, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(items)} public-domain fashion plates in {args.folder} ({len(items) - kept} new, looked at {len(seen)} "
          f"artworks); credits in {args.folder / 'credits.json'}")
    sheet = preview(args.folder)
    if sheet:
        print(f"see them all on one page:  open {sheet}")
    if len(items) < 20:
        print("fewer than 20: training still works, but 20 to 50 images give a steadier style")


if __name__ == "__main__":
    main()
