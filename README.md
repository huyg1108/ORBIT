# ORBIT: Offset-based Activation Steering for Cross-lingual Multimodal Fact Verification

## Overview

Multimodal fact verification in low-resource and cross-lingual settings remains challenging for Small Vision-Language Models (SVLMs). When claims or retrieved evidence appear in low-resource languages, models often exhibit severe representational drift compared to high-resource (English) reasoning trajectories, degrading verification accuracy without expensive multilingual fine-tuning or test-time translation.

We propose **ORBIT**, a lightweight, training-free activation steering framework that aligns low-resource multimodal representations toward high-resource English reasoning states directly inside intermediate transformer layers:
- **Calibration via Parallel Shifts**: Estimates a global steering vector from a small parallel validation set by contrasting hidden states between English teacher inputs and low-resource inputs at a target language-model layer.
- **Unidirectional & Bidirectional Steering**: Supports both single-target steering (evidence span or final decision token) and **bidirectional steering**, which independently isolates and calibrates claim (`V_claim_global`) and evidence (`V_evidence_global`) shift vectors.
- **Inverse-Norm Adaptive Weighting**: Balances simultaneous claim and evidence interventions at inference time by inversely weighting each steering strength (`lambda_c`, `lambda_e`) by the relative vector norms, with automatic anchoring when one modality is already in the teacher language.
- **Robust Span Localization**: Uses explicit boundary markers (`<CLAIM_START>`/`<CLAIM_END>` and `<EVID_START>`/`<EVID_END>`) paired with tokenizer offset mapping and an incremental decode fallback to patch exact token spans across diverse VLM tokenizers (e.g., Qwen3-VL, Gemma-4, LFM2-VL).

At inference time, ORBIT operates purely on the low-resource inputs without requiring any translation or teacher signal, enabling compact Vision-Language Models (such as Qwen3-VL 4B) to achieve strong cross-lingual verification performance across `Supported`, `Refuted`, and `NEI` verdicts.

## Repository Structure

- `main.py`: Entry point for calibrating steering vectors (`steering`, `bidir_steering`) and running test-time evaluation (`evaluation`, `bidir_evaluation`).
- `steering.py`: Core implementation of ORBIT, including per-sample shift computation, global vector estimation (`mean`, `unit_mean`, `sign_align_mean`), forward-hook patching, inverse-norm bidirectional steering, and macro Accuracy/F1 evaluation.
- `steering_config.py`: Defines `SteeringConfig` and language-aware CSV column resolvers (`Claim` / `Claim_<lang>`, `Evidence` / `Evidence_<lang>`).
- `steering_io.py`: Generic Hugging Face Vision-Language Model and processor loader, image loading/resizing utilities, and multimodal chat-template input builder.
- `steering_prompt.py`: Prompt template constructor with claim/evidence span markers and output label parser (`supported`, `refuted`, `NEI`).
- `steering_span.py`: Maps claim and evidence character spans to exact `input_ids` token indices via `offset_mapping`, with an incremental per-token decode fallback.
- `save.py`: Utilities for saving and loading unidirectional (`V_global`) and bidirectional (`V_claim_global`, `V_evidence_global`) steering checkpoints along with metadata and configuration.

## Installation

Ensure you have Python 3.11 installed. Install the required dependencies using `pip`. Note that Qwen3-VL and recent Vision-Language Models require `transformers>=4.57.0`:

```bash
pip install torch "transformers>=4.57.0" accelerate qwen-vl-utils huggingface_hub pandas numpy scikit-learn pillow
```

## Usage

Prepare validation (`dev`) and test (`test`) CSV files along with their corresponding image directories. The CSV files should include:
- `Claim` (for `en`) and/or `Claim_<lang>` (e.g., `Claim_vi`, `Claim_mi`)
- `Evidence` (for `en`) and/or `Evidence_<lang>` (e.g., `Evidence_vi`, `Evidence_mi`)
- `image_files`: A stringified Python list of relative image filenames (e.g., `["img1.jpg"]`)
- `cleaned_truthfulness` (or `truthfulness`): Ground-truth label (`Supported`, `Refuted`, or `NEI`)

> **Note:** Parallel English (`en`) columns are only required on the validation set (`--dev_csv`) during calibration. At test time (`--test_csv`), ORBIT requires only the target language inputs. Make sure the output directory `../enhance_results/` exists before running evaluation modes.

### 1. Bidirectional Steering (Recommended)

**Step 1: Calibrate claim and evidence steering vectors on the validation set**

```bash
python main.py \
    --mode bidir_steering \
    --model_id "Qwen/Qwen3-VL-4B-Instruct" \
    --dev_csv dev_cross_lingual_data.csv \
    --test_csv test_cross_lingual_data.csv \
    --dev_img_root dev_images/ \
    --claim_lang vi \
    --evidence_lang vi \
    --layer 8 \
    --v_estimator sign_align_mean \
    --ckpt_path v_shift/V_bidir_vi_vi_L8.pt
```

**Step 2: Evaluate bidirectional steering on the test set**

```bash
python main.py \
    --mode bidir_evaluation \
    --model_id "Qwen/Qwen3-VL-4B-Instruct" \
    --dev_csv dev_cross_lingual_data.csv \
    --test_csv test_cross_lingual_data.csv \
    --test_img_root test_images/ \
    --claim_lang vi \
    --evidence_lang vi \
    --layer 8 \
    --lam 0.3 \
    --ckpt_path v_shift/V_bidir_vi_vi_L8.pt
```

### 2. Unidirectional Steering

**Step 1: Calibrate a single global shift vector (`V_global`)**

```bash
python main.py \
    --mode steering \
    --model_id "Qwen/Qwen3-VL-4B-Instruct" \
    --dev_csv dev_cross_lingual_data.csv \
    --test_csv test_cross_lingual_data.csv \
    --dev_img_root dev_images/ \
    --claim_lang en \
    --evidence_lang vi \
    --steer_target evidence \
    --layer 8 \
    --v_estimator sign_align_mean \
    --ckpt_path v_shift/V_global_en_vi_L8.pt
```

**Step 2: Evaluate unidirectional steering on the test set**

```bash
python main.py \
    --mode evaluation \
    --model_id "Qwen/Qwen3-VL-4B-Instruct" \
    --dev_csv dev_cross_lingual_data.csv \
    --test_csv test_cross_lingual_data.csv \
    --test_img_root test_images/ \
    --claim_lang en \
    --evidence_lang vi \
    --steer_target evidence \
    --layer 8 \
    --lam 0.3 \
    --ckpt_path v_shift/V_global_en_vi_L8.pt
```

### Command-Line Arguments

- `--mode`: Operation mode: `steering`, `evaluation`, `bidir_steering`, or `bidir_evaluation` (default: `steering`).
- `--model_id`: Hugging Face model identifier for the VLM (default: `Qwen/Qwen3-VL-4B-Instruct`).
- `--dev_csv`: Path to the validation CSV file used for calibration (default: `dev_cross_lingual_data.csv`).
- `--test_csv`: Path to the test CSV file used for evaluation (default: `test_cross_lingual_data.csv`).
- `--dev_img_root`: Directory containing validation images (default: `dev_images/`).
- `--test_img_root`: Directory containing test images (default: `test_images/`).
- `--claim_lang`: Language code of the claims (default: `en`).
- `--evidence_lang`: Language code of the evidence (default: `en`).
- `--steer_target`: Token span target for unidirectional steering: `evidence` or `decision` (default: `evidence`).
- `--v_estimator`: Aggregation estimator for global shift vectors: `mean`, `unit_mean`, or `sign_align_mean` (default: `sign_align_mean`).
- `--align_ref_n`: Number of reference samples used by `sign_align_mean` (default: `16`).
- `--layer`: Transformer layer index at which steering is estimated and applied (default: `8`).
- `--lam`: Steering strength scaling factor λ (default: `0.3`).
- `--ckpt_path`: Path to save or load the steering vector checkpoint (`.pt`). Required for `evaluation` and `bidir_evaluation`.
- `--save_ckpt`: Whether to save the calibrated steering checkpoint to disk (default: `True`).
- `--calib_samples`: Number of validation samples to use for calibration (default: all rows in `--dev_csv`).
- `--max_samples`: Maximum number of test samples to evaluate (default: all rows in `--test_csv`).
- `--max_new_tokens`: Maximum number of tokens to generate during evaluation (default: `16`).
- `--max_side`: Maximum image side length when resizing while preserving aspect ratio (default: `480`).
- `--use_first_image_only`: Flag to use only the first image listed in `image_files` for each sample.
- `--max_evidence_chars`: Optional character limit for evidence text to prevent OOM (default: `None`).
- `--seed`: Random seed for reproducibility (default: `42`).
- `--task_name`: Optional experiment label printed at startup.

## Citation

If you find this repository or our paper useful in your research, please consider citing:

```bibtex
@inproceedings{trieu2026orbit,
  title={{ORBIT}: Offset-based Activation Steering for Cross-lingual Multimodal Fact Verification},
  author={Trieu, Huy and Nguyen-Tran, Duy-Minh and Nguyen, Thanh-Dat and Nguyen, Huy Tien and Le, Tung},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=uAwsyUczIL},
}
```
