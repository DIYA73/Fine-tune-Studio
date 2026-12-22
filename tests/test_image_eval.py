"""Scoring a style LoRA with CLIP. A tiny CLIP and a tiny Stable Diffusion are built offline, so the
whole path, from a trained LoRA through drawings at several strengths to the scores, runs on the CPU
in seconds without downloading anything."""
import math

import pytest
import torch
from PIL import Image

from studio import image_eval, image_lora
from test_image_lora import SIZE, TRIGGER, build_tiny_sd, byte_alphabet

GARMENTS = ["a red wool coat", "a blue summer dress"]


def build_tiny_clip(path) -> str:
    """A CLIP with the real one's layout (text and image towers, projections) and tiny random weights,
    saved with its tokenizer and image processor the way openai/clip-vit-base-patch32 is published."""
    from transformers import CLIPConfig, CLIPImageProcessorPil, CLIPModel, CLIPTokenizer

    vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1}
    for character in byte_alphabet():
        vocab.setdefault(character, len(vocab))
        vocab.setdefault(character + "</w>", len(vocab))
    torch.manual_seed(0)
    model = CLIPModel(CLIPConfig(
        text_config={"vocab_size": len(vocab), "hidden_size": 32, "intermediate_size": 37, "num_hidden_layers": 2,
                     "num_attention_heads": 4, "max_position_embeddings": 77, "bos_token_id": 0, "eos_token_id": 1,
                     "pad_token_id": 1},
        vision_config={"image_size": 32, "patch_size": 8, "hidden_size": 32, "intermediate_size": 37,
                       "num_hidden_layers": 2, "num_attention_heads": 4},
        projection_dim=16,
    ))
    model.save_pretrained(path)
    CLIPTokenizer(vocab=vocab, merges=[], model_max_length=77).save_pretrained(path)
    CLIPImageProcessorPil(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}).save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def tiny_models(tmp_path_factory):
    return build_tiny_sd(tmp_path_factory.mktemp("tiny-sd")), build_tiny_clip(tmp_path_factory.mktemp("tiny-clip"))


@pytest.fixture(autouse=True)
def on_the_cpu(monkeypatch):
    monkeypatch.setenv("STUDIO_DEVICE", "cpu")
    yield
    image_lora.load_pipeline.cache_clear()
    image_eval.load_clip.cache_clear()


@pytest.fixture
def lora(tiny_models, tmp_path):
    """A LoRA trained for a few steps on five small 'designs', and the folder of those designs."""
    sd, _ = tiny_models
    brand = tmp_path / "brand"
    brand.mkdir()
    for index in range(5):
        Image.new("RGB", (40, 60), (50 * index, 120, 220 - 40 * index)).save(brand / f"look{index}.png")
    result = image_lora.train(brand, TRIGGER, steps=6, lr=1e-2, rank=4, base_model=sd, resolution=SIZE)
    lora_dir = tmp_path / "lora"
    image_lora.save(lora_dir, result)
    return lora_dir, brand


def test_scores_the_base_model_and_every_strength(tiny_models, lora):
    _, clip = tiny_models
    lora_dir, brand = lora
    evaluation = image_eval.evaluate(lora_dir, brand, [0.0, 1.0], GARMENTS, steps=2, size=SIZE, clip_model=clip)

    assert evaluation.prompts == [f"{TRIGGER}, {garment}, full length" for garment in GARMENTS]
    assert [score.strength for score in evaluation.scores] == [0.0, 0.0, 1.0]       # the base model first
    assert len(evaluation.rows) == 2 and all(len(row) == 3 for row in evaluation.rows)
    base, off, on = evaluation.scores
    assert all(score.drawings == 2 for score in evaluation.scores)
    assert off.style == pytest.approx(base.style) and off.garment == pytest.approx(base.garment)   # strength 0 is the base
    assert on.style != pytest.approx(base.style)                                     # the LoRA changed the drawings
    assert set(on.per_garment) == set(GARMENTS)
    for score in evaluation.scores:
        assert -1 <= score.style <= 1 and -1 <= score.garment <= 1
    assert -1 <= evaluation.reference <= 1

    report = image_eval.table(evaluation)
    assert "| base model |" in report and "| 1 |" in report and "among themselves" in report


def test_two_seeds_score_twice_the_drawings(tiny_models, lora):
    _, clip = tiny_models
    lora_dir, brand = lora
    evaluation = image_eval.evaluate(lora_dir, brand, [1.0], GARMENTS, seeds=[0, 1], steps=2, size=SIZE, clip_model=clip)
    assert len(evaluation.rows) == 4 and [score.drawings for score in evaluation.scores] == [4, 4]
    assert evaluation.rows[0][0].image.tobytes() != evaluation.rows[2][0].image.tobytes()    # another seed, other noise


def score(strength, style, garment):
    return image_eval.Score(strength, style, garment, drawings=8, per_garment={})


def test_recommends_the_most_style_that_keeps_the_garment():
    scores = [score(0, 0.50, 0.300), score(1, 0.60, 0.298), score(1.5, 0.70, 0.290), score(2, 0.80, 0.250)]
    assert image_eval.recommend(scores, keep=0.95).strength == 1.5          # 2 costs the garment more than 5%
    assert image_eval.recommend(scores, keep=0.99).strength == 1
    assert image_eval.recommend(scores[:1] + [score(2, 0.8, 0.1)], keep=0.95) is None
    # a negative base score (possible with an untrained CLIP) must not turn the rule around
    assert image_eval.recommend([score(0, 0.5, -0.200), score(1, 0.6, -0.205)], keep=0.95).strength == 1


def test_a_strength_with_only_black_drawings_scores_nothing(tiny_models, lora, monkeypatch):
    _, clip = tiny_models
    lora_dir, brand = lora
    real_draw = image_lora.draw

    def flag_the_lora(pipe, prompts, *args, lora_scale=None, **kwargs):
        drawings = real_draw(pipe, prompts, *args, lora_scale=lora_scale, **kwargs)
        if lora_scale is None:
            return drawings
        return [image_lora.Drawing(Image.new("RGB", drawing.image.size), True) for drawing in drawings]

    monkeypatch.setattr(image_lora, "draw", flag_the_lora)
    evaluation = image_eval.evaluate(lora_dir, brand, [1.0], GARMENTS, steps=2, size=SIZE, clip_model=clip)
    base, flagged = evaluation.scores
    assert base.drawings == 2 and flagged.drawings == 0 and math.isnan(flagged.style)
    assert image_eval.recommend(evaluation.scores) is None
