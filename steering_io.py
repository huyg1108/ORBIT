import ast
import os

import torch
import transformers
from PIL import Image
from transformers import AutoProcessor

INPUT_DTYPE = None

from steering_config import SteeringConfig
from steering_prompt import build_prompt_with_evidence_markers


def load_image(child_path, image_dir, max_side=480):
    """Load image, resize to fit within max_side x max_side while keeping aspect ratio."""
    img_path = image_dir + child_path
    if os.path.exists(img_path):
        image = Image.open(img_path).convert("RGB")
        if max_side and (image.width > max_side or image.height > max_side):
            image.thumbnail((max_side, max_side), Image.LANCZOS)
    else:
        print(f"Warning: Image not found: {img_path}")
        image = Image.new("RGB", (50, 50), "white")
    return image


def load_images_from_row(row, cfg: SteeringConfig):
    img_data = row.get("image_files")
    imgs = []
    if isinstance(img_data, str):
        paths = ast.literal_eval(img_data)
        if cfg.use_first_image_only:
            paths = paths[:1]
        for img_path in paths:
            imgs.append(load_image(child_path=img_path, image_dir=cfg.image_dir, max_side=cfg.max_side))
    return imgs


def build_inputs_for_sample(claim_text: str, evidence_text: str, images, cfg: SteeringConfig, processor):
    text_prompt = build_prompt_with_evidence_markers(claim_text, evidence_text, cfg)
    content = [{"type": "text", "text": text_prompt}]
    for img in images:
        content.append({"type": "image", "image": img})
    messages = [{"role": "user", "content": content}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    # Cast floating-point tensors (pixel_values, ...) to the model dtype (needed for Gemma / LFM2-VL in bf16)
    if INPUT_DTYPE is not None:
        for k, v in list(inputs.items()):
            if torch.is_tensor(v) and v.is_floating_point():
                inputs[k] = v.to(INPUT_DTYPE)
    return inputs


def load_model_and_processor(model_id: str):
    """Generic loader for any HF image-text-to-text model (Qwen3-VL, Gemma-4, LFM2-VL, ...)."""
    global INPUT_DTYPE
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = None
    last_err = None
    for auto_cls in ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModelForCausalLM", "AutoModel"):
        cls = getattr(transformers, auto_cls, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(
                model_id, dtype="auto", device_map="auto", trust_remote_code=True
            )
            break
        except Exception as e:  # try next auto class
            last_err = e
            print(f"[load_model] {auto_cls} failed: {e}")
    if model is None:
        raise RuntimeError(f"Cannot load model {model_id}") from last_err
    model.eval()
    INPUT_DTYPE = model.dtype
    # Some processors lack a pad token / use right padding; irrelevant for batch size 1 but set for safety
    tok = getattr(processor, "tokenizer", None)
    if tok is not None and tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, processor
