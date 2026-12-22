"""Score a style LoRA with CLIP, at one or more strengths, on the two measures style-tuning papers
report (StyleDrop calls them style consistency and text alignment):

style    how much the drawings look like the training images: each drawing's CLIP image embedding
         against every training image's, cosine similarity averaged (CLIP-I).
garment  how well a drawing still shows what was asked for: its CLIP image embedding against the
         text of the prompt with the trigger phrase left out (CLIP-T).

Strength 0 is the base model. As the strength rises, style should rise towards the score the training
images get among themselves. When garment falls well below the base model's, the LoRA has started
drawing its training images' clothes instead of the ones asked for: past that strength, the style
costs the design.
"""
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from studio import image_lora

CLIP_MODEL = "openai/clip-vit-base-patch32"     # 600 MB: the CLIP that CLIP scores are most often reported with
BATCH = 16                                      # images per CLIP pass
GARMENTS = [                                    # what the drawings show: the trigger and "full length" are added
    "a woman in an evening gown",
    "a woman in an oversized denim jacket and jeans",
    "a woman in a floral summer dress",
    "a man in a tailored wool coat",
    "a woman in a trench coat",
    "a woman in a pleated skirt and a silk blouse",
    "a man in a three-piece suit",
    "a woman in a knitted sweater and wide trousers",
]


@dataclass
class Clip:
    model: object
    tokenizer: object
    processor: object
    device: torch.device

    @torch.no_grad()
    def images(self, pictures: list) -> torch.Tensor:
        """One unit-length CLIP embedding per PIL image, as rows."""
        rows = []
        for start in range(0, len(pictures), BATCH):
            batch = [picture.convert("RGB") for picture in pictures[start:start + BATCH]]
            pixels = self.processor(images=batch, return_tensors="pt")["pixel_values"].to(self.device)
            rows.append(self.model.get_image_features(pixel_values=pixels).pooler_output.float().cpu())
        return torch.nn.functional.normalize(torch.cat(rows), dim=-1)

    @torch.no_grad()
    def texts(self, texts: list[str]) -> torch.Tensor:
        """One unit-length CLIP embedding per text, as rows."""
        tokens = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        out = self.model.get_text_features(
            input_ids=tokens["input_ids"].to(self.device), attention_mask=tokens["attention_mask"].to(self.device),
        )
        return torch.nn.functional.normalize(out.pooler_output.float().cpu(), dim=-1)


@lru_cache(maxsize=1)
def load_clip(name: str = CLIP_MODEL) -> Clip:
    from transformers import CLIPImageProcessorPil, CLIPModel, CLIPTokenizer

    device = image_lora.pick_device()
    model = CLIPModel.from_pretrained(name).eval().to(device)
    return Clip(model, CLIPTokenizer.from_pretrained(name), CLIPImageProcessorPil.from_pretrained(name), device)


@dataclass
class Score:
    strength: float              # 0 is the base model
    style: float                 # CLIP-I to the training images: higher is more of the style
    garment: float               # CLIP-T to the prompt without the trigger: higher is truer to the design
    drawings: int                # drawings scored; black ones (the safety checker's) are left out
    per_garment: dict[str, float]


@dataclass
class Evaluation:
    scores: list[Score]          # the base model first, then one per strength
    reference: float             # the training images' style score among themselves: the ceiling for style
    prompts: list[str]
    rows: list[tuple]            # the drawings, one row per prompt and seed: the base model's, then one per strength


def evaluate(lora_dir: Path, image_dir: Path, strengths: list[float], garments: list[str] = GARMENTS,
             seeds: list[int] = (0,), steps: int = 25, size: int = image_lora.RESOLUTION,
             clip_model: str = CLIP_MODEL, full_precision: bool = False) -> Evaluation:
    """Draw every garment with the base model and with the LoRA at every strength (the same noise for
    all of them), then score each strength on style and garment."""
    info = image_lora.read_info(lora_dir)
    prompts = [f"{info['trigger']}, {garment}, full length" for garment in garments]
    rows, which = [], []         # which: the garment each row shows
    for seed in seeds:
        _, drawn = image_lora.before_after(lora_dir, prompts, seed, list(strengths), steps, size, full_precision)
        rows += drawn
        which += range(len(garments))

    clip = load_clip(clip_model)
    references = clip.images([image_lora.load_image(path, size) for path in image_lora.find_images(image_dir)])
    words = clip.texts(list(garments))
    pairs = references @ references.T
    count = len(references)
    reference = ((pairs.sum() - pairs.diagonal().sum()) / (count * (count - 1))).item() if count > 1 else 1.0

    scores = []
    for column, strength in enumerate([0.0, *strengths]):
        kept = [(index, row[column]) for index, row in zip(which, rows) if not row[column].black]
        if not kept:
            scores.append(Score(strength, math.nan, math.nan, 0, {}))
            continue
        shown = clip.images([drawing.image for _, drawing in kept])
        indices = torch.tensor([index for index, _ in kept])
        matches = (shown * words[indices]).sum(dim=-1)
        per_garment = {garments[index]: matches[indices == index].mean().item() for index in sorted(set(indices.tolist()))}
        scores.append(Score(strength, (shown @ references.T).mean().item(), matches.mean().item(), len(kept), per_garment))
    return Evaluation(scores, reference, prompts, rows)


def recommend(scores: list[Score], keep: float = 0.95) -> Score | None:
    """The strength with the most style whose garment score is still at least keep times the base
    model's: as much of the style as the designs can take. None if every strength costs more."""
    base = scores[0]
    floor = base.garment - (1 - keep) * abs(base.garment)       # keep x base, and still right if a score is negative
    fine = [score for score in scores[1:] if score.drawings and score.garment >= floor]
    return max(fine, key=lambda score: score.style, default=None)


def table(evaluation: Evaluation) -> str:
    """The scores as a Markdown table, ready for a README."""
    lines = ["| strength | style (CLIP-I) | garment (CLIP-T) | drawings |", "|---|---|---|---|"]
    for number, score in enumerate(evaluation.scores):
        name = "base model" if number == 0 else f"{score.strength:g}"
        lines.append(f"| {name} | {score.style:.3f} | {score.garment:.3f} | {score.drawings} |")
    lines.append(f"| training images, among themselves | {evaluation.reference:.3f} | | |")
    return "\n".join(lines)
