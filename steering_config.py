from dataclasses import dataclass
from typing import Optional


@dataclass
class SteeringConfig:
    claim_lang: str = "en"
    lr_lang: str = "mi"
    teacher_lang: str = "en"
    layer: int = -8  # negative => count from top of LM layers
    lam: float = 0.35  # steering strength

    # Where to apply / estimate steering:
    #  - 'evidence': patch only evidence span tokens
    #  - 'decision': patch the last prompt token (most directly affects first generated token logits)
    steer_target: str = "decision"

    # How to aggregate per-sample shifts into one V_global_shift:
    #  - 'mean': plain average
    #  - 'unit_mean': normalize each v_i then average
    #  - 'sign_align_mean': flip v_i to align with a reference before averaging
    v_estimator: str = "sign_align_mean"
    align_ref_n: int = 16
    unit_eps: float = 1e-8

    calib_samples: int = 80  # dev samples to estimate V_global_shift
    max_samples: int = 50  # test samples to evaluate
    max_new_tokens: int = 16

    max_side: int = 480
    use_first_image_only: bool = True
    image_dir: str = "/kaggle/input/datasets/huyg1122/mocheg-test-set/images/images/"

    # Evidence span markers (kept short to reduce tokenization issues)
    mark_start: str = "<EVID_START>"
    mark_end: str = "<EVID_END>"

    max_evidence_chars: Optional[int] = None  # If OOM, set e.g. 1500


def claim_col(lang: str) -> str:
    return "Claim" if lang == "en" else f"Claim_{lang}"


def evidence_col(lang: str) -> str:
    return "Evidence" if lang == "en" else f"Evidence_{lang}"
