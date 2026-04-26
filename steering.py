import gc
from typing import Tuple

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from steering_config import SteeringConfig, claim_col, evidence_col
from steering_io import build_inputs_for_sample as _build_inputs_for_sample, load_images_from_row
from steering_prompt import format_label
from steering_span import get_steer_span_from_inputs as _get_steer_span_from_inputs


def build_inputs_for_sample(claim_text: str, evidence_text: str, images, cfg: SteeringConfig, processor):
    return _build_inputs_for_sample(claim_text, evidence_text, images, cfg, processor)


def get_steer_span_from_inputs(
    inputs,
    cfg: SteeringConfig,
    processor,
    tokenizer=None,
    evidence_text=None,
) -> Tuple[int, int]:
    tok = processor.tokenizer if tokenizer is None else tokenizer
    return _get_steer_span_from_inputs(inputs, cfg, tok, evidence_text=evidence_text)


def get_lm_layers(m):
    # Try a few known Qwen3-VL layouts
    for getter in [
        lambda mm: mm.model.language_model.model.layers,
        lambda mm: mm.model.language_model.layers,
        lambda mm: mm.model.layers,
        lambda mm: mm.language_model.model.layers,
        lambda mm: mm.language_model.layers,
    ]:
        try:
            layers = getter(m)
            if layers is not None and len(layers) > 0:
                return layers
        except Exception:
            pass
    raise AttributeError("Cannot locate LM layers on this model object.")


def resolve_layer_index(cfg_layer: int, n_layers: int) -> int:
    return cfg_layer if cfg_layer >= 0 else (n_layers + cfg_layer)


@torch.inference_mode()
def compute_shift_vector_for_calibration_row(row: pd.Series, cfg: SteeringConfig, model, processor) -> torch.Tensor:
    """DEV-only: compute per-sample v_shift at layer L using cfg.steer_target."""
    layers = get_lm_layers(model)
    L = resolve_layer_index(cfg.layer, len(layers))
    if L < 0 or L >= len(layers):
        raise ValueError(f"Bad layer index {cfg.layer} resolved to {L} for n_layers={len(layers)}")

    claim_col_lr = claim_col(cfg.claim_lang)
    claim_col_t = claim_col(cfg.teacher_lang)
    lr_evi_col = evidence_col(cfg.lr_lang)
    t_evi_col = evidence_col(cfg.teacher_lang)

    claim_text_lr = row[claim_col_lr]
    claim_text_t = row[claim_col_t] if claim_col_t in row else row[claim_col_lr]
    lr_evi = row[lr_evi_col]
    t_evi = row[t_evi_col]

    images = load_images_from_row(row, cfg)
    inputs_lr = build_inputs_for_sample(claim_text_lr, lr_evi, images, cfg, processor).to(model.device)
    inputs_t = build_inputs_for_sample(claim_text_t, t_evi, images, cfg, processor).to(model.device)

    span_lr = get_steer_span_from_inputs(inputs_lr, cfg, processor, evidence_text=lr_evi)
    span_t = get_steer_span_from_inputs(inputs_t, cfg, processor, evidence_text=t_evi)

    out_lr = model(**inputs_lr, output_hidden_states=True, use_cache=False, return_dict=True)
    out_t = model(**inputs_t, output_hidden_states=True, use_cache=False, return_dict=True)

    hs_lr = out_lr.hidden_states[L + 1][0]  # (T, D)
    hs_t = out_t.hidden_states[L + 1][0]  # (T, D)

    s_lr, e_lr = span_lr
    s_t, e_t = span_t
    mu_lr = hs_lr[s_lr:e_lr].mean(dim=0)
    mu_t = hs_t[s_t:e_t].mean(dim=0)
    v_shift = (mu_t - mu_lr).detach().to("cpu")

    del out_lr, out_t, hs_lr, hs_t, mu_lr, mu_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return v_shift


@torch.inference_mode()
def calibrate_global_shift(df_dev: pd.DataFrame, cfg: SteeringConfig, model, processor) -> torch.Tensor:
    """Estimate ONE V_global_shift on DEV (parallel teacher/LR evidence)."""
    n = min(cfg.calib_samples, len(df_dev))
    if n <= 0:
        raise ValueError("Empty df_dev for calibration.")

    shifts = []
    used = 0
    for i in range(n):
        row = df_dev.iloc[i]
        try:
            v = compute_shift_vector_for_calibration_row(row, cfg, model, processor)
            shifts.append(v)
            used += 1
            if (i + 1) % 10 == 0:
                print(f"calib {i+1}/{n} ok")
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                print(f"calib {i}: OOM - skip")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
            else:
                raise
        except Exception as e:
            print(f"calib {i}: error - skip: {e}")

    if used == 0:
        raise RuntimeError("Calibration failed on all samples.")

    X = torch.stack(shifts, dim=0)  # (n, D)
    est = getattr(cfg, "v_estimator", "mean")
    if est == "mean":
        V = X.mean(dim=0)
    elif est == "unit_mean":
        norms = torch.norm(X, dim=1, keepdim=True)
        V = (X / (norms + float(getattr(cfg, "unit_eps", 1e-8)))).mean(dim=0)
    elif est == "sign_align_mean":
        k = int(min(getattr(cfg, "align_ref_n", 16), X.size(0)))
        ref = X[:k].mean(dim=0)
        dots = (X * ref.unsqueeze(0)).sum(dim=1)
        signs = torch.where(dots >= 0, torch.ones_like(dots), -torch.ones_like(dots))
        V = (X * signs.unsqueeze(1)).mean(dim=0)
    else:
        raise ValueError(f"Unknown cfg.v_estimator={est}")

    mean_norm = float(torch.norm(V).item())
    avg_norm = float(torch.norm(X, dim=1).mean().item())
    ratio = mean_norm / (avg_norm + 1e-12)
    print(
        f"V_global_shift computed from n={used}, estimator={est}, target={getattr(cfg,'steer_target','evidence')}"
    )
    print(f"  ||mean(V)||={mean_norm:.4f} | E||v_i||={avg_norm:.4f} | cancellation_ratio={ratio:.4f}")
    return V


def _patch_layer_output(hidden: torch.Tensor, span: Tuple[int, int], v_shift: torch.Tensor, lam: float):
    s, e = span
    if hidden.dim() != 3:
        return hidden
    # Only patch when prefix tokens are present (with KV cache, later steps are length=1)
    if hidden.size(1) < e:
        return hidden
    shift = (lam * v_shift.to(hidden.device)).view(1, 1, -1)
    hidden[:, s:e, :] = hidden[:, s:e, :] + shift
    return hidden


@torch.inference_mode()
def generate_with_global_shift(
    row: pd.Series,
    cfg: SteeringConfig,
    V_global_shift: torch.Tensor,
    model,
    processor,
) -> str:
    """TEST-time: apply fixed V_global_shift to LR evidence only (no teacher/oracle)."""
    layers = get_lm_layers(model)
    layer_idx = resolve_layer_index(cfg.layer, len(layers))
    target_layer = layers[layer_idx]

    claim_col_name = claim_col(cfg.claim_lang)
    lr_evi_col_name = evidence_col(cfg.lr_lang)
    claim_text = row[claim_col_name]
    lr_evi = row[lr_evi_col_name]

    images = load_images_from_row(row, cfg)
    inputs = build_inputs_for_sample(claim_text, lr_evi, images, cfg, processor).to(model.device)
    span_lr = get_steer_span_from_inputs(inputs, cfg, processor, evidence_text=lr_evi)

    def hook_fn(module, inp, out):
        if isinstance(out, tuple):
            h = out[0]
            h2 = _patch_layer_output(h, span_lr, V_global_shift, cfg.lam)
            return (h2,) + out[1:]
        else:
            return _patch_layer_output(out, span_lr, V_global_shift, cfg.lam)

    handle = target_layer.register_forward_hook(hook_fn)
    try:
        generated_ids = model.generate(**inputs, max_new_tokens=cfg.max_new_tokens, do_sample=False)
        trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)]
        text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    finally:
        handle.remove()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    return format_label(text)


def evaluate_activation_steering(
    df_test: pd.DataFrame,
    cfg: SteeringConfig,
    V_global_shift: torch.Tensor,
    model,
    processor,
    output_csv: str = "steering_results.csv",
):
    y_true = []
    y_steer = []
    out_rows = []

    n = min(cfg.max_samples, len(df_test))
    V_norm = float(torch.norm(V_global_shift).item())
    for i in range(n):
        row = df_test.iloc[i]
        gold = format_label(row.get("cleaned_truthfulness", row.get("truthfulness", "NEI")))
        try:
            steer_pred = generate_with_global_shift(row, cfg, V_global_shift, model, processor)
            y_true.append(gold)
            y_steer.append(steer_pred)
            out_rows.append({"idx": i, "gold": gold, "pred_steer": steer_pred, "V_norm": V_norm})
            print(f"{i}: gold={gold} steer={steer_pred} | ||V||={V_norm:.3f}")
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                print(f"{i}: OOM - skip")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
            else:
                raise
        except Exception as e:
            print(f"{i}: error - skip: {e}")

    df_out = pd.DataFrame(out_rows)
    df_out.to_csv(output_csv, index=False)

    if len(y_true) > 0:
        acc_s = accuracy_score(y_true, y_steer)
        f1_s = f1_score(y_true, y_steer, average="macro")
        print("\n=== Metrics (macro) ===")
        print(f"Steering: acc={acc_s:.4f}  f1={f1_s:.4f}")
    else:
        print("No successful samples to score.")

    return df_out
