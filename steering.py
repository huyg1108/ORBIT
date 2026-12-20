import gc
from typing import Dict, Optional, Tuple

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from steering_config import SteeringConfig, claim_col, evidence_col
from steering_io import build_inputs_for_sample as _build_inputs_for_sample, load_images_from_row
from steering_prompt import format_label
from steering_span import (
    get_claim_span_from_input_ids,
    get_evidence_span_from_input_ids,
    get_steer_span_from_inputs as _get_steer_span_from_inputs,
)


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


def _aggregate_with_estimator(X: torch.Tensor, cfg: SteeringConfig) -> torch.Tensor:
    """Aggregate vectors using same estimator options as calibrate_global_shift."""
    est = getattr(cfg, "v_estimator", "mean")
    if est == "mean":
        return X.mean(dim=0)
    if est == "unit_mean":
        norms = torch.norm(X, dim=1, keepdim=True)
        eps = float(getattr(cfg, "unit_eps", 1e-8))
        return (X / (norms + eps)).mean(dim=0)
    if est == "sign_align_mean":
        k = int(min(getattr(cfg, "align_ref_n", 16), X.size(0)))
        ref = X[:k].mean(dim=0)
        dots = (X * ref.unsqueeze(0)).sum(dim=1)
        signs = torch.where(dots >= 0, torch.ones_like(dots), -torch.ones_like(dots))
        return (X * signs.unsqueeze(1)).mean(dim=0)
    raise ValueError(f"Unknown cfg.v_estimator={est}")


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


@torch.inference_mode()
def compute_bidirectional_shift_vectors(
    row: pd.Series,
    cfg: SteeringConfig,
    model,
    processor,
) -> Dict[str, torch.Tensor]:
    """DEV-only: compute per-sample claim_shift and evidence_shift at layer cfg.layer."""
    layers = get_lm_layers(model)
    L = resolve_layer_index(cfg.layer, len(layers))
    if L < 0 or L >= len(layers):
        raise ValueError(f"Bad layer index {cfg.layer} resolved to {L} for n_layers={len(layers)}")

    claim_lr_col = claim_col(cfg.claim_lang)
    claim_en_col = claim_col(cfg.teacher_lang)
    evidence_lr_col = evidence_col(cfg.lr_lang)
    evidence_en_col = evidence_col(cfg.teacher_lang)

    for col in [claim_lr_col, claim_en_col, evidence_lr_col, evidence_en_col]:
        if col not in row:
            raise KeyError(f"Missing required column for bidirectional calibration: {col}")

    claim_lr = row[claim_lr_col]
    claim_en = row[claim_en_col]
    evidence_lr = row[evidence_lr_col]
    evidence_en = row[evidence_en_col]

    images = load_images_from_row(row, cfg)

    # 1) LR_claim + EN_evidence (isolate claim effect)
    inputs_lr_en = build_inputs_for_sample(claim_lr, evidence_en, images, cfg, processor).to(model.device)
    out_lr_en = model(**inputs_lr_en, output_hidden_states=True, use_cache=False, return_dict=True)
    h_lr_en = out_lr_en.hidden_states[L + 1][0]

    # 2) EN_claim + LR_evidence (isolate evidence effect)
    inputs_en_lr = build_inputs_for_sample(claim_en, evidence_lr, images, cfg, processor).to(model.device)
    out_en_lr = model(**inputs_en_lr, output_hidden_states=True, use_cache=False, return_dict=True)
    h_en_lr = out_en_lr.hidden_states[L + 1][0]

    # 3) EN_claim + EN_evidence (baseline)
    inputs_en_en = build_inputs_for_sample(claim_en, evidence_en, images, cfg, processor).to(model.device)
    out_en_en = model(**inputs_en_en, output_hidden_states=True, use_cache=False, return_dict=True)
    h_en_en = out_en_en.hidden_states[L + 1][0]

    claim_span_lr = get_claim_span_from_input_ids(inputs_lr_en["input_ids"], cfg, processor.tokenizer, claim_text=claim_lr)
    claim_span_en = get_claim_span_from_input_ids(inputs_en_en["input_ids"], cfg, processor.tokenizer, claim_text=claim_en)
    s_lr, e_lr = claim_span_lr
    s_en, e_en = claim_span_en
    mu_claim_lr = h_lr_en[s_lr:e_lr].mean(dim=0)
    mu_claim_en = h_en_en[s_en:e_en].mean(dim=0)
    v_claim_shift = (mu_claim_en - mu_claim_lr).detach().to("cpu")

    evid_span_lr = get_evidence_span_from_input_ids(
        inputs_en_lr["input_ids"], cfg, processor.tokenizer, evidence_text=evidence_lr
    )
    evid_span_en = get_evidence_span_from_input_ids(
        inputs_en_en["input_ids"], cfg, processor.tokenizer, evidence_text=evidence_en
    )
    s_lr, e_lr = evid_span_lr
    s_en, e_en = evid_span_en
    mu_evid_lr = h_en_lr[s_lr:e_lr].mean(dim=0)
    mu_evid_en = h_en_en[s_en:e_en].mean(dim=0)
    v_evidence_shift = (mu_evid_en - mu_evid_lr).detach().to("cpu")

    del out_lr_en, out_en_lr, out_en_en, h_lr_en, h_en_lr, h_en_en, mu_claim_lr, mu_claim_en, mu_evid_lr, mu_evid_en
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return {"claim_shift": v_claim_shift, "evidence_shift": v_evidence_shift}


@torch.inference_mode()
def calibrate_bidirectional_global_shifts(
    df_dev: pd.DataFrame,
    cfg: SteeringConfig,
    model,
    processor,
) -> Dict[str, torch.Tensor]:
    """Estimate 2 global vectors on DEV: claim_global and evidence_global."""
    n = int(min(getattr(cfg, "calib_samples", len(df_dev)), len(df_dev)))
    if n <= 0:
        raise ValueError("Empty df_dev for calibration.")

    claim_shifts = []
    evidence_shifts = []
    used = 0

    for i in range(n):
        row = df_dev.iloc[i]
        try:
            shifts = compute_bidirectional_shift_vectors(row, cfg, model, processor)
            claim_shifts.append(shifts["claim_shift"])
            evidence_shifts.append(shifts["evidence_shift"])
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

    X_claim = torch.stack(claim_shifts, dim=0)
    X_evidence = torch.stack(evidence_shifts, dim=0)

    V_claim_global = _aggregate_with_estimator(X_claim, cfg)
    V_evidence_global = _aggregate_with_estimator(X_evidence, cfg)

    print("\nBidirectional globals computed:")
    print(f"  V_claim_global:    ||V||={torch.norm(V_claim_global).item():.4f}")
    print(f"  V_evidence_global: ||V||={torch.norm(V_evidence_global).item():.4f}")

    return {"claim_global": V_claim_global, "evidence_global": V_evidence_global}


@torch.inference_mode()
def generate_with_bidirectional_steering(
    row: pd.Series,
    cfg: SteeringConfig,
    V_claim_global: torch.Tensor,
    V_evidence_global: torch.Tensor,
    model,
    processor,
) -> str:
    """TEST-time: apply both claim and evidence steering to LR input (no teacher/oracle)."""
    layers = get_lm_layers(model)
    layer_idx = resolve_layer_index(cfg.layer, len(layers))
    target_layer = layers[layer_idx]

    claim_text = row[claim_col(cfg.claim_lang)]
    lr_evi = row[evidence_col(cfg.lr_lang)]
    images = load_images_from_row(row, cfg)

    inputs = build_inputs_for_sample(claim_text, lr_evi, images, cfg, processor).to(model.device)
    span_claim = get_claim_span_from_input_ids(inputs["input_ids"], cfg, processor.tokenizer, claim_text=claim_text)
    span_evidence = get_evidence_span_from_input_ids(inputs["input_ids"], cfg, processor.tokenizer, evidence_text=lr_evi)

    # def hook_fn(module, inp, out):
    #     if isinstance(out, tuple):
    #         h = out[0]
    #         h = _patch_layer_output(h, span_claim, V_claim_global, cfg.lam)
    #         h = _patch_layer_output(h, span_evidence, V_evidence_global, cfg.lam)
    #         return (h,) + out[1:]
    #     h = out
    #     h = _patch_layer_output(h, span_claim, V_claim_global, cfg.lam)
    #     h = _patch_layer_output(h, span_evidence, V_evidence_global, cfg.lam)
    #     return h
    norm_c = torch.norm(V_claim_global).item()
    norm_e = torch.norm(V_evidence_global).item()
    sum_norms = norm_c + norm_e

    if sum_norms < 1e-8:  # Safety check (n_c + n_e < 1e-8)
        lambda_c = cfg.lam * 0.5
        lambda_e = cfg.lam * 0.5
    elif norm_c < 1e-8:  # Anchor claim (n_c = 0)
        lambda_c = 0.0
        lambda_e = cfg.lam
    elif norm_e < 1e-8:  # Anchor evidence (n_e = 0)
        lambda_c = cfg.lam
        lambda_e = 0.0
    else:
        # Inverse weighting: smaller vector gets larger λ (n_c, n_e > 0)
        lambda_c = cfg.lam * (norm_e / sum_norms)
        lambda_e = cfg.lam * (norm_c / sum_norms)

    def hook_fn(module, inp, out):
        if isinstance(out, tuple):
            h = out[0]
            h = _patch_layer_output(h, span_claim, V_claim_global, lambda_c)
            h = _patch_layer_output(h, span_evidence, V_evidence_global, lambda_e)
            return (h,) + out[1:]
        h = out
        h = _patch_layer_output(h, span_claim, V_claim_global, lambda_c)
        h = _patch_layer_output(h, span_evidence, V_evidence_global, lambda_e)
        return h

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


def evaluate_bidirectional_steering(
    df_test: pd.DataFrame,
    cfg: SteeringConfig,
    V_claim_global: torch.Tensor,
    V_evidence_global: torch.Tensor,
    model,
    processor,
    output_csv: str = "bidir_steering_results.csv",
    max_rows: Optional[int] = None,
):
    """Evaluate bidirectional steering on a dataframe and write a CSV."""
    y_true = []
    y_pred = []
    out_rows = []

    n = int(
        min(
            max_rows if max_rows is not None else getattr(cfg, "max_samples", len(df_test)),
            len(df_test),
        )
    )
    Vc_norm = float(torch.norm(V_claim_global).item())
    Ve_norm = float(torch.norm(V_evidence_global).item())

    for i in range(n):
        row = df_test.iloc[i]
        gold = format_label(row.get("cleaned_truthfulness", row.get("truthfulness", "NEI")))
        try:
            pred = generate_with_bidirectional_steering(
                row, cfg, V_claim_global, V_evidence_global, model, processor
            )
            y_true.append(gold)
            y_pred.append(pred)
            out_rows.append({"idx": i, "gold": gold, "pred": pred, "Vc_norm": Vc_norm, "Ve_norm": Ve_norm})
            print(f"{i}: gold={gold} pred={pred} | ||Vc||={Vc_norm:.3f} ||Ve||={Ve_norm:.3f}")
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
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average="macro")
        print("\n=== Metrics (macro) ===")
        print(f"Bidirectional: acc={acc:.4f}  f1={f1:.4f}")
    else:
        print("No successful samples to score.")

    return df_out
