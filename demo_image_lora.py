"""Image LoRA demo: teach Stable Diffusion 1.5 a brand's style from a folder of its designs, then draw
the same prompts with and without the LoRA, side by side.

Put 20 to 50 images of one brand's designs in a folder; data/ is git-ignored, so data/brand works
well. A .txt file next to an image says what it shows ("look01.txt" for "look01.jpg"): the people,
garments, colours and setting, not the style. Whatever the captions leave out, the trigger phrase
learns, so without them the LoRA copies the training images' content into every drawing.

    uv run python demo_image_lora.py data/brand --steps 30             a quick check that everything runs
    uv run python demo_image_lora.py data/brand                        the real run: 800 steps
    uv run python demo_image_lora.py --adapter data/image-lora/brand   draw again with a LoRA saved earlier
    uv run python demo_image_lora.py --adapter data/image-lora/brand --scale 1 1.5 2   three strengths side by side

The first run downloads Stable Diffusion 1.5: about 2 GB to train, 0.6 GB more (its safety checker)
to draw. On an Apple Silicon Mac it trains on the GPU.
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")    # an operation the Mac GPU lacks runs on the CPU instead of failing

import argparse
import time
from pathlib import Path

from studio import image_lora
from studio.trainer import TrainingError


def duration(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


def train(args) -> Path:
    examples = image_lora.collect(args.images, args.trigger)
    device = image_lora.pick_device()
    described = sum(1 for image, _ in examples if image.with_suffix(".txt").exists())
    print(f"1. {len(examples)} images in {args.images} ({described} with a .txt description), training on {device.type}")
    print(f"   first caption: {repr(examples[0][1])}")
    if described < len(examples):
        print(f"   tip: {len(examples) - described} images have no .txt saying what they show; the LoRA will "
              "copy their content (not just their style) into every drawing")
    if device.type == "cpu":
        print("   no GPU found: image training on a CPU takes hours")
    print("2. loading Stable Diffusion 1.5 and encoding the images (the first run downloads about 2 GB)...")

    def on_log(step: int, loss: float, seconds: float) -> None:
        per_step = seconds / step
        print(f"   step {step:>4}/{args.steps}  loss {loss:.4f}  {per_step:.2f}s a step  {duration(per_step * (args.steps - step))} left")

    result = image_lora.train(
        args.images, args.trigger, args.steps, args.lr, args.rank, image_lora.BASE_MODELS["sd15"],
        seed=args.seed, fit=args.fit, bf16=args.bf16, on_log=on_log,
    )
    lora_dir = args.out or Path("data") / "image-lora" / args.images.resolve().name
    image_lora.save(lora_dir, result)
    share = 100 * result.trainable_params / result.total_params
    size_mb = (lora_dir / "pytorch_lora_weights.safetensors").stat().st_size / 1e6
    passes = args.steps * image_lora.BATCH_SIZE / len(examples)
    print(f"3. trained {result.trainable_params:,} of {result.total_params:,} UNet parameters ({share:.2f}%) "
          f"in {duration(result.seconds)}, about {passes:.0f} passes over the images")
    print(f"   LoRA saved to {lora_dir} ({size_mb:.1f} MB)")
    del result                                   # the training UNet leaves memory before the drawing one arrives
    image_lora.free_memory(device)
    return lora_dir


def main():
    parser = argparse.ArgumentParser(description="Teach Stable Diffusion 1.5 a brand's style, then compare before and after.")
    parser.add_argument("images", nargs="?", type=Path, help="a folder of 20 to 50 images of one brand's designs")
    parser.add_argument("--trigger", default="neergz style", help='the phrase that switches the style on (default: "neergz style")')
    parser.add_argument("--steps", type=int, default=800, help="training steps, one image each (default: 800)")
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank: higher learns more detail and overfits sooner (default: 8)")
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate (default: 0.0001)")
    parser.add_argument("--fit", choices=["crop", "pad"], default="crop",
                        help="make the images square by cropping (default), or by padding with white: better for full-length sketches")
    parser.add_argument("--bf16", action="store_true", help="keep the frozen UNet in bfloat16: half the memory, faster on a Mac")
    parser.add_argument("--out", type=Path, help="where the LoRA goes (default: data/image-lora/<folder name>)")
    parser.add_argument("--adapter", type=Path, help="skip training and draw with a LoRA saved earlier")
    parser.add_argument("--prompt", action="append", help="draw this prompt instead of the fashion set; repeat for more")
    parser.add_argument("--scale", type=float, nargs="+", default=[1.0],
                        help="LoRA strength when drawing; give several to compare them side by side, as in --scale 1 1.5 2 (default: 1)")
    parser.add_argument("--fp32", action="store_true", help="draw in full precision, if half precision gives black images")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if (args.images is None) == (args.adapter is None):
        parser.error("give a folder of images to train on, or --adapter with a saved LoRA (one of the two)")

    try:
        lora_dir = args.adapter or train(args)
        info = image_lora.read_info(lora_dir)
    except (TrainingError, FileNotFoundError) as err:
        raise SystemExit(f"stopped: {err}")

    count = len(args.prompt) if args.prompt else len(image_lora.FASHION_PROMPTS)
    strengths = ", ".join(f"{scale:g}" for scale in args.scale)
    print(f"4. drawing {count} prompt{'' if count == 1 else 's'} without the LoRA, then with it at strength {strengths}, "
          "from the same starting noise...")
    started = time.perf_counter()
    prompts, rows = image_lora.before_after(lora_dir, args.prompt, seed=args.seed, lora_scale=args.scale, full_precision=args.fp32)
    if args.scale == [1.0]:
        labels = [f"+ LoRA: {info['trigger']}"]
    else:
        labels = [f"+ LoRA at {scale:g}" for scale in args.scale]
    sheet = image_lora.grid(prompts, rows, ("Stable Diffusion 1.5", *labels))
    out_file = lora_dir / "before_after.png"
    sheet.save(out_file)
    print(f"   done in {duration(time.perf_counter() - started)}: {out_file}")
    columns = ["the base model", *(f"the LoRA at {scale:g}" for scale in args.scale)]
    for number, drawings in enumerate(rows, start=1):
        for column, drawing in zip(columns, drawings):
            if drawing.flagged:
                print(f"   prompt {number} ({column}) is black: the safety checker flagged it; try another --seed")
            elif drawing.black:
                print(f"   prompt {number} ({column}) is black but was not flagged: run again with --fp32")
    print(f"   look at it:  open {out_file}")


if __name__ == "__main__":
    main()
