"""Measure a style LoRA at several strengths with CLIP: how much the drawings look like the training
images (style), and how well they still show the garment asked for (garment). It names the strength
with the most style that keeps the garment, and writes eval.md (a table for the README), eval.json and
eval_grid.jpg (every drawing it scored) next to the LoRA.

    uv run python eval_image_lora.py data/image-lora/plates-captioned --images data/plates
    uv run python eval_image_lora.py data/image-lora/plates-captioned --images data/plates --scale 1 1.5 2 --seeds 0 1

The first run downloads CLIP ViT-B/32 (600 MB). By default it draws 8 garments with the base model and
at 5 strengths: 48 drawings, about 6 minutes on an Apple Silicon Mac.
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")    # an operation the Mac GPU lacks runs on the CPU instead of failing

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

from studio import image_eval, image_lora


def duration(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


def main():
    parser = argparse.ArgumentParser(description="Score a style LoRA at several strengths with CLIP.")
    parser.add_argument("lora", type=Path, help="a folder demo_image_lora.py saved a LoRA in")
    parser.add_argument("--images", type=Path, required=True, help="the folder of images it was trained on")
    parser.add_argument("--scale", type=float, nargs="+", default=[1, 1.25, 1.5, 1.75, 2],
                        help="the strengths to score (default: 1 1.25 1.5 1.75 2)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="more seeds: steadier scores, longer run")
    parser.add_argument("--keep", type=float, default=0.95,
                        help="the garment score a strength must keep, as a share of the base model's (default: 0.95)")
    parser.add_argument("--fp32", action="store_true", help="draw in full precision, if half precision gives black images")
    parser.add_argument("--clip", default=image_eval.CLIP_MODEL, help=f"the CLIP to score with (default: {image_eval.CLIP_MODEL})")
    args = parser.parse_args()
    try:
        image_lora.read_info(args.lora)
        if not image_lora.find_images(args.images):
            raise FileNotFoundError(f"no images in {args.images}")
    except (FileNotFoundError, NotADirectoryError) as err:
        raise SystemExit(f"stopped: {err}")

    garments, strengths = image_eval.GARMENTS, args.scale
    count = len(garments) * len(args.seeds) * (1 + len(strengths))
    print(f"drawing {count} images: {len(garments)} garments x {len(args.seeds)} seed(s), by the base model "
          f"and at strength {', '.join(f'{scale:g}' for scale in strengths)}...")
    started = time.perf_counter()
    evaluation = image_eval.evaluate(args.lora, args.images, strengths, garments, seeds=args.seeds,
                                     clip_model=args.clip, full_precision=args.fp32)
    print(f"   drawn and scored in {duration(time.perf_counter() - started)}\n")
    report = image_eval.table(evaluation)
    print(report + "\n")

    best = image_eval.recommend(evaluation.scores, args.keep)
    if best:
        verdict = (f"most style that keeps the garment: strength {best.strength:g} "
                   f"(its garment score is at least {args.keep:.0%} of the base model's)")
    else:
        verdict = (f"every strength drops the garment score below {args.keep:.0%} of the base model's: "
                   "the LoRA copies its training images' clothes. Describe them in more detail in the captions.")
    print(verdict)
    blacked = sum(1 for row in evaluation.rows for drawing in row if drawing.black)
    if blacked:
        print(f"{blacked} drawings came out black (the safety checker) and were left out of the scores")

    (args.lora / "eval.md").write_text(report + "\n\n" + verdict + "\n", encoding="utf-8")
    scores = [{key: (None if isinstance(value, float) and math.isnan(value) else value) for key, value in asdict(score).items()}
              for score in evaluation.scores]
    (args.lora / "eval.json").write_text(json.dumps({
        "clip_model": args.clip, "images": str(args.images), "seeds": args.seeds, "keep": args.keep,
        "prompts": evaluation.prompts, "reference": evaluation.reference, "scores": scores,
        "recommended": best.strength if best else None,
    }, indent=2) + "\n", encoding="utf-8")
    labels = ("Stable Diffusion 1.5", *(f"+ LoRA at {scale:g}" for scale in strengths))
    image_lora.grid(evaluation.prompts * len(args.seeds), evaluation.rows, labels).save(args.lora / "eval_grid.jpg", quality=85)
    print(f"saved {args.lora / 'eval.md'}, eval.json and eval_grid.jpg")


if __name__ == "__main__":
    main()
