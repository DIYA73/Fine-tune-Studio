"""The image LoRA backend: teach Stable Diffusion 1.5 a brand's visual style from 20 to 50 images.

Stable Diffusion draws by starting from random noise and removing it a little at a time. The part
that decides which noise to remove is the UNet, so that is the part LoRA adapts: it freezes the
UNet's 860 million parameters and trains small matrices next to its attention layers, about 0.2% of
them. The result is a file of a few megabytes that makes "a summer dress" come out the way this
brand draws a summer dress, whenever the prompt contains the trigger phrase.

Training is the same loop as in trainer.py and lora.py: forward, loss, backward, step. Only the
example is different: take one of the brand's images, bury it under a random amount of noise, and
ask the UNet which noise was added. The loss is how far its guess is from the real noise.

The base model is downloaded once (about 2 GB, in half precision) and cached by Hugging Face. On an
Apple Silicon Mac everything runs on its GPU (MPS); STUDIO_DEVICE=cpu or cuda picks another device.
diffusers and peft are imported inside the functions, as in lora.py.
"""
import gc
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from studio.trainer import TrainingError

BASE_MODELS = {
    "sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5",     # 0.9B parameters, about 2 GB to download
}
RESOLUTION = 512            # SD 1.5 was trained on 512 x 512 images
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
MIN_IMAGES = 5              # with fewer, a LoRA can only copy the images back
BATCH_SIZE = 1              # one image per step: what fits next to the UNet on a 16 GB Mac
LOG_EVERY = 25              # steps per loss reading: the loss of a single step is mostly noise
TARGET_MODULES = ["to_q", "to_k", "to_v", "to_out.0"]      # the four projections of every attention layer
INFO_FILE = "image_lora.json"                               # saved next to the weights: what they were trained on
WHITE = (255, 255, 255)
NEGATIVE_PROMPT = "lowres, blurry, deformed, bad anatomy, watermark, text"
FASHION_PROMPTS = [         # {trigger} is replaced by the trigger phrase
    # Worded like the captions ("a woman in ..."), and with no "photo" in them: photo words pull a
    # drawing away from the trained style. Modern garments, to show the style carries over to them.
    "{trigger}, a woman in an evening gown, full length",
    "{trigger}, a woman in an oversized denim jacket and jeans, full length",
    "{trigger}, a woman in a floral summer dress, full length",
    "{trigger}, a man in a tailored wool coat, full length",
]


def pick_device() -> torch.device:
    """The Mac GPU (MPS) or a CUDA GPU when there is one: on a CPU, image training takes hours.
    STUDIO_DEVICE overrides the choice, as in lora.py."""
    wanted = os.environ.get("STUDIO_DEVICE")
    if wanted:
        return torch.device(wanted)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def free_memory(device: torch.device) -> None:
    """Hand memory that is no longer used back to the GPU, so the next model fits."""
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ images and captions

def find_images(folder: Path) -> list[Path]:
    """The images in a folder, in name order. Hidden files are skipped: macOS leaves "._look01.jpg"
    files on external drives, and they are not images."""
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_TYPES and not path.name.startswith(".")
    )


def caption_for(image: Path, trigger: str) -> str:
    """What an image is trained with. A .txt file next to it ("look01.txt" for "look01.jpg") says
    what it shows; without one it is just "a fashion design". The trigger phrase always comes first.
    Describe the content (who, which garments, colours, setting), never the style: whatever the
    captions leave out, the trigger learns. With no captions it learns the content as well, and then
    draws that content into everything, whatever the prompt asks for."""
    text_file = image.with_suffix(".txt")
    described = text_file.read_text(encoding="utf-8").strip() if text_file.exists() else ""
    return f"{trigger}, {described or 'a fashion design'}"


def collect(image_dir: Path, trigger: str) -> list[tuple[Path, str]]:
    """(image, caption) pairs to train on, or a TrainingError that says what is wrong."""
    if not trigger.strip():
        raise TrainingError("the trigger phrase is empty: prompts need it to switch the style on")
    if not image_dir.is_dir():
        raise TrainingError(f"{image_dir} is not a folder")
    heic = sorted(path.name for path in image_dir.iterdir() if path.suffix.lower() in (".heic", ".heif") and not path.name.startswith("."))
    if heic:                                     # iPhone photos: Pillow cannot read them, and skipping them silently would lose data
        raise TrainingError(f"{len(heic)} HEIC images ({', '.join(heic[:3])}) cannot be read: export them as JPEG or PNG first")
    images = find_images(image_dir)
    if len(images) < MIN_IMAGES:
        raise TrainingError(f"found {len(images)} images in {image_dir}; a LoRA needs at least {MIN_IMAGES}, and 20 to 50 works best")
    return [(image, caption_for(image, trigger.strip())) for image in images]


def load_image(path: Path, size: int = RESOLUTION, fit: str = "crop"):
    """The image as it looks on screen, made size x size.
    crop fills the square and cuts off what sticks out.
    pad fits the whole image in and fills the rest with white: better for full-length sketches,
    whose hems and shoes a crop would cut off.
    A transparent background (a PNG cut-out) becomes white, not black."""
    from PIL import Image, ImageOps

    if fit not in ("crop", "pad"):
        raise ValueError(f"fit must be crop or pad, not {repr(fit)}")
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened)          # phone photos are stored sideways, with a tag that says so
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, WHITE)
            image.paste(rgba, mask=rgba.getchannel("A"))
        else:
            image = image.convert("RGB")
    if fit == "crop":
        return ImageOps.fit(image, (size, size), Image.Resampling.LANCZOS)
    return ImageOps.pad(image, (size, size), Image.Resampling.LANCZOS, color=WHITE)


def to_tensor(image) -> torch.Tensor:
    """Pixels 0..255 become -1..1, channels first: the range and layout the VAE was trained on."""
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32))       # height x width x 3
    return (pixels / 127.5 - 1).permute(2, 0, 1)


# --------------------------------------------------------------------------- training

@torch.no_grad()
def encode(examples: list[tuple[Path, str]], base_model: str, device: torch.device, resolution: int, fit: str):
    """Every image goes through the VAE once (512 x 512 x 3 pixels become a 64 x 64 x 4 latent), and
    every caption through the CLIP text encoder once. That is all training needs from those two
    models, so they leave memory before the UNet arrives: on a 16 GB Mac that matters."""
    from diffusers import AutoencoderKL
    from transformers import CLIPTextModel, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(base_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base_model, subfolder="text_encoder", variant="fp16", dtype=torch.float32).to(device)
    vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae", variant="fp16", dtype=torch.float32).to(device)
    latents, embeddings = [], []
    for path, caption in examples:
        pixels = to_tensor(load_image(path, resolution, fit)).unsqueeze(0).to(device)
        latents.append(vae.encode(pixels).latent_dist.mode().cpu() * vae.config.scaling_factor)
        ids = tokenizer(caption, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids
        embeddings.append(text_encoder(ids.to(device))[0].cpu())
    del text_encoder, vae
    free_memory(device)
    return torch.cat(latents), torch.cat(embeddings)


def snr(alphas_cumprod: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
    """Signal-to-noise ratio of each noise level: how much image is left (alpha_bar) against how
    much noise was added (1 - alpha_bar). For SD 1.5 it is about 1,200 at step 0, where the image is
    almost clean, and about 0.005 at step 999, where it is almost pure noise."""
    alpha_bar = alphas_cumprod[timesteps]
    return alpha_bar / (1 - alpha_bar)


def noise_loss(predicted: torch.Tensor, noise: torch.Tensor, snr_values: torch.Tensor, gamma: float | None) -> torch.Tensor:
    """Mean squared error between the predicted and the real noise. With gamma, min-SNR weighting
    (Hang et al., 2023): measured in noise every level counts the same, but measured in the image,
    the almost-clean levels count SNR times more, although they only fix fine detail. Capping that
    at gamma lets the noisier levels, where shapes and style are decided, count more, and training
    converges faster."""
    per_image = F.mse_loss(predicted.float(), noise.float(), reduction="none").mean(dim=(1, 2, 3))
    if gamma is None:
        return per_image.mean()
    weights = torch.clamp(snr_values, max=gamma) / snr_values
    return (per_image * weights).mean()


@dataclass
class ImageLoraResult:
    unet: object                 # the UNet with the LoRA layers added
    base_model: str
    trigger: str
    captions: list[str]          # what each image was trained with, in name order
    losses: list[float]          # average loss of every LOG_EVERY steps
    seconds: float               # measured training time, without the download and the encoding
    trainable_params: int        # what LoRA trains...
    total_params: int            # ...out of everything in the UNet
    settings: dict               # steps, lr, rank and the rest: saved next to the weights


def train(
    image_dir: Path,
    trigger: str,
    steps: int,
    lr: float,
    rank: int,
    base_model: str,
    seed: int = 0,
    resolution: int = RESOLUTION,
    fit: str = "crop",
    snr_gamma: float | None = 5.0,
    bf16: bool = False,
    on_log: Callable[[int, float, float], None] | None = None,
) -> ImageLoraResult:
    """Train a LoRA on the images in image_dir. on_log(step, loss, seconds) is called every
    LOG_EVERY steps and after the last one, with the average loss since the previous call and the
    seconds since training began."""
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig

    if steps < 1:
        raise TrainingError("steps must be at least 1")
    examples = collect(image_dir, trigger)
    device = pick_device()
    torch.manual_seed(seed)                      # same seed, same LoRA: results can be reproduced
    latents, embeddings = encode(examples, base_model, device, resolution, fit)

    scheduler = DDPMScheduler.from_pretrained(base_model, subfolder="scheduler")
    if scheduler.config.prediction_type != "epsilon":
        raise TrainingError(f"{base_model} predicts {scheduler.config.prediction_type}; this trainer handles noise (epsilon) prediction")
    dtype = torch.bfloat16 if bf16 else torch.float32       # bfloat16 halves the frozen UNet's memory
    unet = UNet2DConditionModel.from_pretrained(base_model, subfolder="unet", variant="fp16", dtype=dtype).to(device)
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=TARGET_MODULES))
    trainable = [p for p in unet.parameters() if p.requires_grad]
    for param in trainable:
        param.data = param.data.float()          # the LoRA weights themselves always train in float32
    unet.enable_gradient_checkpointing()         # keep fewer activations and recompute them in backward: less memory, a bit slower
    trainable_params = sum(p.numel() for p in trainable)
    total_params = sum(p.numel() for p in unet.parameters())

    optimizer = torch.optim.AdamW(trainable, lr=lr)
    alphas_cumprod = scheduler.alphas_cumprod.to(device)
    generator = torch.Generator().manual_seed(seed)     # on the CPU, so a seed gives the same draws on every device

    unet.train()
    losses, window = [], []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        pick = torch.randint(len(latents), (BATCH_SIZE,), generator=generator)
        clean = latents[pick].to(device)
        noise = torch.randn(clean.shape, generator=generator).to(device)
        timesteps = torch.randint(scheduler.config.num_train_timesteps, (BATCH_SIZE,), generator=generator).to(device)
        noisy = scheduler.add_noise(clean, noise, timesteps)       # sqrt(alpha_bar) * image + sqrt(1 - alpha_bar) * noise
        predicted = unet(noisy.to(dtype), timesteps, encoder_hidden_states=embeddings[pick].to(device, dtype), return_dict=False)[0]
        loss = noise_loss(predicted, noise, snr(alphas_cumprod, timesteps), snr_gamma)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        window.append(loss.item())
        if len(window) == LOG_EVERY or step == steps:
            losses.append(sum(window) / len(window))
            window = []
            if on_log is not None:
                on_log(step, losses[-1], time.perf_counter() - started)
    seconds = time.perf_counter() - started
    unet.eval()

    settings = {
        "images": len(examples), "steps": steps, "lr": lr, "rank": rank, "resolution": resolution, "fit": fit,
        "snr_gamma": snr_gamma, "precision": "bf16" if bf16 else "fp32", "seed": seed, "device": device.type,
    }
    return ImageLoraResult(
        unet, base_model, trigger.strip(), [caption for _, caption in examples], losses, seconds,
        trainable_params, total_params, settings,
    )


# ------------------------------------------------------------------ saving and loading

def save(path: Path, result: ImageLoraResult) -> None:
    """Only the LoRA weights are saved: one safetensors file of a few megabytes, in the standard
    diffusers format, plus image_lora.json with what it was trained on and how. The base model stays
    in the Hugging Face cache."""
    from diffusers import StableDiffusionPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict

    path.mkdir(parents=True, exist_ok=True)
    lora = {name: tensor.detach().cpu() for name, tensor in get_peft_model_state_dict(result.unet).items()}
    weights = convert_state_dict_to_diffusers(lora)
    StableDiffusionPipeline.save_lora_weights(str(path), unet_lora_layers=weights, safe_serialization=True)
    info = {
        "base_model": result.base_model,
        "trigger": result.trigger,
        **result.settings,
        "trainable_params": result.trainable_params,
        "total_params": result.total_params,
        "seconds": round(result.seconds, 1),
        "log_every": LOG_EVERY,
        "losses": [round(loss, 5) for loss in result.losses],
        "captions": result.captions,
    }
    (path / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def read_info(lora_dir: Path) -> dict:
    info_file = lora_dir / INFO_FILE
    if not info_file.exists():
        raise FileNotFoundError(f"{info_file} not found: {lora_dir} is not a folder that save() wrote")
    return json.loads(info_file.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_pipeline(base_model: str, full_precision: bool = False):
    """The base model, ready to draw and kept in memory between calls. Half precision on a GPU:
    twice as fast, half the memory, and how the weights were downloaded anyway."""
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    device = pick_device()
    dtype = torch.float32 if full_precision or device.type == "cpu" else torch.float16
    pipe = StableDiffusionPipeline.from_pretrained(base_model, variant="fp16", dtype=dtype)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)    # good images in 25 steps instead of 50
    pipe.set_progress_bar_config(disable=True)
    if device.type == "mps":
        pipe.enable_attention_slicing()          # Hugging Face's advice for Macs with less than 64 GB: less memory pressure
    return pipe.to(device)


# -------------------------------------------------------------------------- drawing

@dataclass
class Drawing:
    image: object                # a PIL image
    flagged: bool                # the safety checker judged it unsafe and blacked it out

    @property
    def black(self) -> bool:
        """Nothing but black pixels: flagged, or half precision overflowed somewhere."""
        return max(high for _, high in self.image.getextrema()) == 0


@torch.no_grad()
def draw(pipe, prompts: list[str], seed: int = 0, steps: int = 25, size: int = RESOLUTION,
         guidance: float = 7.5, lora_scale: float | None = None) -> list[Drawing]:
    """One image per prompt. Prompt i always starts from the noise of seed + i, with or without the
    LoRA, so any difference between two drawings of the same prompt comes from the LoRA."""
    extra = {"cross_attention_kwargs": {"scale": lora_scale}} if lora_scale is not None else {}
    drawings = []
    for index, prompt in enumerate(prompts):
        generator = torch.Generator("cpu").manual_seed(seed + index)      # on the CPU: the same noise on every device
        out = pipe(
            prompt, negative_prompt=NEGATIVE_PROMPT, num_inference_steps=steps, guidance_scale=guidance,
            height=size, width=size, generator=generator, **extra,
        )
        flagged = bool(out.nsfw_content_detected and out.nsfw_content_detected[0])
        drawings.append(Drawing(out.images[0], flagged))
    return drawings


def before_after(lora_dir: Path, prompts: list[str] | None = None, seed: int = 0, lora_scale: float | list[float] = 1.0,
                 steps: int = 25, size: int = RESOLUTION, full_precision: bool = False):
    """The same prompts and seeds drawn by the base model alone, then with the LoRA at each strength
    in lora_scale (one number, or several to compare). Without prompts, the fashion set is used with
    the LoRA's trigger phrase. Returns the prompts and one row per prompt: the base drawing, then
    one drawing per strength. With one strength, the rows are (before, after) pairs."""
    info = read_info(lora_dir)
    prompts = prompts or [prompt.format(trigger=info["trigger"]) for prompt in FASHION_PROMPTS]
    scales = [lora_scale] if isinstance(lora_scale, (int, float)) else list(lora_scale)
    pipe = load_pipeline(info["base_model"], full_precision)
    base = draw(pipe, prompts, seed, steps, size)
    pipe.load_lora_weights(str(lora_dir))
    try:
        styled = [draw(pipe, prompts, seed, steps, size, lora_scale=scale) for scale in scales]
    finally:
        pipe.unload_lora_weights()               # the cached pipeline goes back to the plain base model
    return prompts, list(zip(base, *styled))


def label_font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)     # a scalable font, when Pillow has FreeType (it does on a Mac)
    except (TypeError, ValueError, OSError):
        return ImageFont.load_default()


def shorten(pen, text: str, font, width: float) -> str:
    """Cut text that is wider than width, ending it with three dots."""
    if pen.textlength(text, font=font) <= width:
        return text
    while text and pen.textlength(text + "...", font=font) > width:
        text = text[:-1]
    return text + "..."


def grid(prompts: list[str], rows: list[tuple[Drawing, ...]], header: tuple[str, ...] = ("base model", "with the LoRA")):
    """One row per prompt and one labelled column per drawing in a row: the base model on the left,
    then the LoRA (at each strength, when there are several)."""
    from PIL import Image, ImageDraw

    width, height = rows[0][0].image.size
    columns = len(rows[0])
    head, label = 48, 32
    sheet = Image.new("RGB", (columns * width, head + len(rows) * (label + height)), WHITE)
    pen = ImageDraw.Draw(sheet)
    big, small = label_font(24), label_font(16)
    for column, text in enumerate(header):
        pen.text((column * width + 12, 12), shorten(pen, text, big, width - 24), fill=(0, 0, 0), font=big)
    for row, (prompt, drawings) in enumerate(zip(prompts, rows)):
        top = head + row * (label + height)
        pen.text((12, top + 8), shorten(pen, prompt, small, columns * width - 24), fill=(90, 90, 90), font=small)
        for column, drawing in enumerate(drawings):
            sheet.paste(drawing.image, (column * width, top + label))
    return sheet
