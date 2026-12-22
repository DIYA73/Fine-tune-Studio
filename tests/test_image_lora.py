"""Image LoRA tests. A tiny Stable Diffusion, with a UNet, VAE and CLIP text encoder of under a million
random parameters each, is built offline, so the whole path from images to a LoRA file to a
before/after drawing runs on the CPU in seconds, and nothing is downloaded."""
import math

import pytest
import torch
from PIL import Image

from studio import image_lora
from studio.trainer import TrainingError

TRIGGER = "neergz style"
SIZE = 64                   # pixels: the tiny VAE turns 64 x 64 images into 8 x 8 latents, as SD 1.5's turns 512 into 64


def byte_alphabet() -> list[str]:
    """GPT-2's 256 visible characters, one for each byte value: CLIP's byte-level tokenizer works on them."""
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    codes = visible[:]
    for byte in range(256):
        if byte not in visible:
            visible.append(byte)
            codes.append(256 + len(codes) - 188)          # 188 bytes are visible as they are; the rest move up past 255
    return [chr(code) for code in codes]


def build_tiny_sd(path):
    """A Stable Diffusion with SD 1.5's layout and noise schedule but tiny random weights, saved the
    way the real one is published (half-precision variant files), so it loads through the same code."""
    from diffusers import AutoencoderKL, PNDMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1}          # no merges: every character is its own token
    for character in byte_alphabet():
        vocab.setdefault(character, len(vocab))
        vocab.setdefault(character + "</w>", len(vocab))
    tokenizer = CLIPTokenizer(vocab=vocab, merges=[], model_max_length=77)

    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        sample_size=SIZE // 8, in_channels=4, out_channels=4, layers_per_block=1, block_out_channels=(32, 64),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=32, attention_head_dim=8,
    )
    vae = AutoencoderKL(                                          # four levels: 8 times smaller latents, like SD 1.5's VAE
        in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(32, 32, 32, 32),
        down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
    )
    text_encoder = CLIPTextModel(CLIPTextConfig(
        vocab_size=len(vocab), hidden_size=32, intermediate_size=37, num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=77, bos_token_id=0, eos_token_id=1, pad_token_id=1,
    ))
    scheduler = PNDMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", skip_prk_steps=True, steps_offset=1)
    pipe = StableDiffusionPipeline(
        vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet, scheduler=scheduler,
        safety_checker=None, feature_extractor=None, requires_safety_checker=False,
    )
    model = path / "model"
    pipe.save_pretrained(model, variant="fp16")
    return str(model)


@pytest.fixture(scope="module")
def tiny_sd(tmp_path_factory):
    return build_tiny_sd(tmp_path_factory.mktemp("tiny-sd"))


@pytest.fixture(autouse=True)
def on_the_cpu(monkeypatch):
    """Every test runs on the CPU, so the results are the same on a Mac, a GPU box and CI."""
    monkeypatch.setenv("STUDIO_DEVICE", "cpu")
    yield
    image_lora.load_pipeline.cache_clear()


@pytest.fixture
def brand(tmp_path):
    """A folder of six small 'designs' in different colours; the first has a description."""
    folder = tmp_path / "brand"
    folder.mkdir()
    for index in range(6):
        Image.new("RGB", (40, 60), (40 * index, 120, 220 - 30 * index)).save(folder / f"look{index:02d}.png")
    (folder / "look00.txt").write_text("a red wool coat\n", encoding="utf-8")
    return folder


def test_captions_start_with_the_trigger_and_use_the_txt_file(brand):
    pairs = image_lora.collect(brand, f"  {TRIGGER} ")
    assert [image.name for image, _ in pairs] == [f"look{index:02d}.png" for index in range(6)]
    assert pairs[0][1] == "neergz style, a red wool coat"
    assert pairs[1][1] == "neergz style, a fashion design"


def test_hidden_files_and_other_files_are_not_images(brand):
    (brand / "._look00.png").write_bytes(b"macOS metadata, not an image")
    (brand / ".DS_Store").write_bytes(b"\0")
    (brand / "notes.md").write_text("ideas", encoding="utf-8")
    assert len(image_lora.find_images(brand)) == 6


def test_bad_folders_and_triggers_are_training_errors(tmp_path, brand):
    few = tmp_path / "few"
    few.mkdir()
    Image.new("RGB", (8, 8)).save(few / "one.png")
    with pytest.raises(TrainingError, match="at least 5"):
        image_lora.collect(few, TRIGGER)
    with pytest.raises(TrainingError, match="not a folder"):
        image_lora.collect(tmp_path / "missing", TRIGGER)
    with pytest.raises(TrainingError, match="trigger"):
        image_lora.collect(brand, "   ")
    (brand / "IMG_0001.HEIC").write_bytes(b"an iPhone photo")
    with pytest.raises(TrainingError, match="HEIC images .IMG_0001.HEIC. cannot be read"):
        image_lora.collect(brand, TRIGGER)


def test_load_image_makes_a_square_and_turns_transparency_white(tmp_path):
    path = tmp_path / "cutout.png"
    cutout = Image.new("RGBA", (40, 80), (0, 0, 0, 0))             # a transparent, tall image...
    cutout.paste((200, 0, 0, 255), (10, 30, 30, 50))               # ...with a red square in the middle
    cutout.save(path)
    cropped = image_lora.load_image(path, SIZE, "crop")
    padded = image_lora.load_image(path, SIZE, "pad")
    assert cropped.size == padded.size == (SIZE, SIZE)
    assert cropped.mode == padded.mode == "RGB"
    assert cropped.getpixel((0, 0)) == (255, 255, 255)             # transparent became white, not black
    assert padded.getpixel((1, SIZE // 2)) == (255, 255, 255)      # the padding at the side is white
    assert cropped.getpixel((SIZE // 2, SIZE // 2))[0] > 150       # the red square is still there
    with pytest.raises(ValueError):
        image_lora.load_image(path, SIZE, "stretch")


def test_to_tensor_maps_pixels_to_minus_one_to_one_channels_first():
    tensor = image_lora.to_tensor(Image.new("RGB", (4, 2), (0, 255, 255)))
    assert tensor.shape == (3, 2, 4)
    assert tensor[0].eq(-1).all() and tensor[1:].eq(1).all()


def test_min_snr_weighting_counts_the_almost_clean_steps_less():
    betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2         # SD 1.5's noise schedule
    alphas_cumprod = torch.cumprod(1 - betas, dim=0)
    levels = image_lora.snr(alphas_cumprod, torch.tensor([0, 500, 999]))
    assert levels[0] > 500 > 1 > levels[1] > levels[2]                       # almost clean ... almost pure noise
    guess, truth = torch.zeros(1, 4, 2, 2), torch.ones(1, 4, 2, 2)           # every guess is off by 1
    assert image_lora.noise_loss(guess, truth, levels[:1], None).item() == pytest.approx(1.0)
    assert image_lora.noise_loss(guess, truth, levels[:1], 5.0).item() < 0.01  # an almost-clean step barely counts
    assert image_lora.noise_loss(guess, truth, levels[2:], 5.0).item() == pytest.approx(1.0)


def test_train_learns_a_lora_and_reports_progress(tiny_sd, brand):
    seen = []
    result = image_lora.train(
        brand, TRIGGER, steps=30, lr=1e-3, rank=4, base_model=tiny_sd, resolution=SIZE,
        on_log=lambda step, loss, seconds: seen.append(step),
    )
    assert seen == [25, 30]                                        # every 25 steps, and after the last one
    assert len(result.losses) == 2 and all(math.isfinite(loss) for loss in result.losses)
    lora_b = [param for name, param in result.unet.named_parameters() if "lora_B" in name]
    assert lora_b and all(param.abs().sum() > 0 for param in lora_b)   # B starts at zero: gradients reached every layer
    assert 0 < result.trainable_params < result.total_params
    assert result.captions[0] == "neergz style, a red wool coat"
    assert result.settings["images"] == 6 and result.settings["steps"] == 30


def test_bfloat16_keeps_the_frozen_unet_small_and_the_lora_in_float32(tiny_sd, brand):
    result = image_lora.train(brand, TRIGGER, steps=3, lr=1e-3, rank=4, base_model=tiny_sd, resolution=SIZE, bf16=True)
    params = dict(result.unet.named_parameters())
    assert params["conv_in.weight"].dtype == torch.bfloat16
    lora = [param for name, param in params.items() if "lora_" in name]
    assert lora and all(param.dtype == torch.float32 for param in lora)
    assert all(param.abs().sum() > 0 for name, param in params.items() if "lora_B" in name)
    assert result.settings["precision"] == "bf16"


def test_save_then_draw_before_and_after(tiny_sd, brand, tmp_path):
    result = image_lora.train(brand, TRIGGER, steps=30, lr=1e-2, rank=4, base_model=tiny_sd, resolution=SIZE)
    lora_dir = tmp_path / "lora"
    image_lora.save(lora_dir, result)
    assert (lora_dir / "pytorch_lora_weights.safetensors").stat().st_size > 0
    info = image_lora.read_info(lora_dir)
    assert info["trigger"] == TRIGGER and info["base_model"] == tiny_sd
    assert info["steps"] == 30 and len(info["losses"]) == 2 and len(info["captions"]) == 6

    prompts, pairs = image_lora.before_after(lora_dir, steps=2, size=SIZE)
    assert prompts[0] == image_lora.FASHION_PROMPTS[0].format(trigger=TRIGGER)
    assert len(pairs) == len(image_lora.FASHION_PROMPTS)
    before, after = pairs[0]
    assert before.image.size == after.image.size == (SIZE, SIZE)
    assert not before.flagged and not after.flagged
    assert before.image.tobytes() != after.image.tobytes()          # the LoRA changed the drawing

    [again] = image_lora.draw(image_lora.load_pipeline(tiny_sd), prompts[:1], steps=2, size=SIZE)
    assert again.image.tobytes() == before.image.tobytes()          # afterwards the base model is back, untouched

    sheet = image_lora.grid(prompts, pairs, ("Stable Diffusion 1.5", f"+ LoRA: {TRIGGER}"))
    assert sheet.size == (2 * SIZE, 48 + len(pairs) * (32 + SIZE))

    # several strengths side by side: one row per prompt, the base drawing first
    _, rows = image_lora.before_after(lora_dir, prompts[:1], steps=2, size=SIZE, lora_scale=[0.0, 1.0])
    [(base, off, on)] = rows
    assert off.image.tobytes() == base.image.tobytes()               # strength 0 draws what the base model draws
    assert on.image.tobytes() == after.image.tobytes()               # strength 1 is the default
    sheet = image_lora.grid(prompts[:1], rows, ("Stable Diffusion 1.5", "+ LoRA at 0", "+ LoRA at 1"))
    assert sheet.size == (3 * SIZE, 48 + 32 + SIZE)


def test_read_info_explains_a_folder_without_a_lora(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a folder that save"):
        image_lora.read_info(tmp_path)
