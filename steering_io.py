import ast
import os

from PIL import Image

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
    return inputs
