import argparse
import ast
import gc
import os
import random
import sys

from datetime import datetime
import numpy as np
import pandas as pd
import torch
import transformers
from huggingface_hub import login
from sklearn.model_selection import train_test_split
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

import steering
from save import *


def load_env_file(env_path: str = ".env"):
    """Load KEY=VALUE pairs from a local env file (best-effort).

    - Keeps existing os.environ values (does not override).
    - Supports optional leading `export `.
    - Ignores blank lines and comments starting with `#`.
    """
    if not env_path:
        return
    if not os.path.isfile(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            if line.startswith("export "):
                line = line[len("export ") :].strip()

            if "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if not key:
                continue

            os.environ.setdefault(key, value)

# Function to parse command-line arguments
def parse_arguments():
    parser = argparse.ArgumentParser(description="Multimodal Fact-Checking Cross-Lingual Enhancement")
    # Define arguments for the script
    parser.add_argument("--task_name", type=str, default="")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    # Dataset paths
    parser.add_argument("--dev_csv", type=str, default='dev_cross_lingual_data.csv', help="Path to the validation CSV file")
    parser.add_argument("--test_csv", type=str, default='test_cross_lingual_data.csv', help="Path to the test CSV file")
    parser.add_argument("--dev_img_root", type=str, default='dev_images/', help="Path to validation images")
    parser.add_argument("--test_img_root", type=str, default='test_images/', help="Path to test images")

    # Configurations
    parser.add_argument("--claim_lang", type=str, default="en", help="Language of the claims")
    parser.add_argument("--evidence_lang", type=str, default="en", help="Language of the evidence")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3-VL-4B-Instruct", help="SVLM model")
    parser.add_argument("--mode", type=str, default="steering", help="Operation mode")
    parser.add_argument("--save_ckpt", type=bool, default=True, help="Save V_global checkpoint")
    parser.add_argument("--ckpt_path", type=str, default=None, help="Path to V_global checkpoint")

    # Steering parameters
    parser.add_argument("--steer_target", type=str, default="evidence", help="Steering target: 'evidence' or 'decision'")
    parser.add_argument("--v_estimator", type=str, default="sign_align_mean", help="Value estimator for steering")
    parser.add_argument("--align_ref_n", type=int, default=16, help="Number of reference samples for alignment")
    parser.add_argument("--layer", type=int, default=8, help="Layer to apply steering")
    parser.add_argument("--lam", type=float, default=0.3, help="Steering strength (lambda)")
    parser.add_argument("--calib_samples", type=int, default=None, help="Number of samples to use for calibration")
    parser.add_argument("--max_samples", type=int, default=None, help="Maximum number of samples to evaluate")
    parser.add_argument("--max_new_tokens", type=int, default=16, help="Maximum number of new tokens to generate during evaluation")
    parser.add_argument("--max_side", type=int, default=480, help="Maximum side length for images")
    parser.add_argument("--use_first_image_only", action="store_true", help="Use only the first image for each sample")
    parser.add_argument("--max_evidence_chars", type=int, default=None, help="Maximum number of characters for evidence text (set to None for no limit)")
    
    return parser.parse_args()

# Function to set global random seed
def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8' 


# Main function to handle training, evaluation, and inference
def main():
    args = parse_arguments()
    set_seed(args.seed)

    # Load secrets from a local .env file (if present).
    load_env_file(".env")

    hf_token = os.environ.get("HF_TOKEN")
    try:
        if hf_token:
            login(token=hf_token)
        else:
            login()
    except Exception as e:
        raise RuntimeError(
            "Hugging Face auth failed. Set env var HF_TOKEN (recommended for SLURM/Kaggle) "
            "or run `huggingface-cli login` to cache a token."
        ) from e

    print(args.task_name)

    # Determine the device to use (GPU or CPU)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if torch.cuda.is_available():
        print(f"Number of GPUs available: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"Memory Allocated: {torch.cuda.memory_allocated(i) / 1024 ** 3:.2f} GB")
            print(f"Memory Cached: {torch.cuda.memory_reserved(i) / 1024 ** 3:.2f} GB")
            print(f"Memory Total: {torch.cuda.get_device_properties(i).total_memory / 1024 ** 3:.2f} GB")
    else:
        print("No GPU available.")

    df_dev = pd.read_csv(args.dev_csv)
    df_test = pd.read_csv(args.test_csv)

    processor = AutoProcessor.from_pretrained(args.model_id)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_id, dtype="auto", device_map="auto"
    )


    CFG_STEER = steering.SteeringConfig()

    CFG_STEER.claim_lang = args.claim_lang
    CFG_STEER.lr_lang = args.evidence_lang
    CFG_STEER.teacher_lang = "en"  # default
    CFG_STEER.steer_target = args.steer_target
    CFG_STEER.v_estimator = args.v_estimator
    CFG_STEER.align_ref_n = args.align_ref_n
    CFG_STEER.layer = args.layer
    CFG_STEER.lam = args.lam
    CFG_STEER.calib_samples = len(df_dev) if args.calib_samples is None else args.calib_samples
    CFG_STEER.max_samples = len(df_test) if args.max_samples is None else args.max_samples
    CFG_STEER.max_new_tokens = args.max_new_tokens
    CFG_STEER.max_side = args.max_side
    CFG_STEER.use_first_image_only = args.use_first_image_only
    CFG_STEER.max_evidence_chars = args.max_evidence_chars

    if args.mode == "steering":
        CFG_STEER.image_dir = args.dev_img_root
        df_dev_calib = df_dev.sample(
            n=min(CFG_STEER.calib_samples, len(df_dev)), random_state=args.seed
        ).reset_index(drop=True)
        V_global = steering.calibrate_global_shift(df_dev_calib, CFG_STEER, model, processor)

        if args.save_ckpt:
            ckpt_path = args.ckpt_path or f"V_global_{args.claim_lang}_{args.evidence_lang}.pt"
            save_V_global(V_global, CFG_STEER, ckpt_path)

    elif args.mode == "evaluation":
        CFG_STEER.image_dir = args.test_img_root
        if args.ckpt_path is None:
            raise ValueError("--ckpt_path is required for mode=evaluation")
        V_global = load_V_global(args.ckpt_path)
        steer_df = steering.evaluate_activation_steering(
            df_test,
            CFG_STEER,
            V_global,
            model,
            processor,
            output_csv=f"steering_global_{args.claim_lang}_{args.evidence_lang}.csv",
        )

if __name__ == "__main__":
    main()