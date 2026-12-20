from dataclasses import asdict
from pathlib import Path

from typing import Dict

import torch

from steering_config import SteeringConfig

def save_V_global(V_global: torch.Tensor, cfg: SteeringConfig, path: str):
    """Save V_global_shift to disk as a torch checkpoint (CPU tensor + metadata)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "V_global_shift": V_global.detach().to("cpu"),
        "meta": {
            "claim_lang": cfg.claim_lang,
            "lr_lang": cfg.lr_lang,
            "teacher_lang": cfg.teacher_lang,
            "layer": int(cfg.layer),
            "lam": float(cfg.lam),
            "norm": float(torch.norm(V_global).item()),
        },
        "cfg": asdict(cfg),
    }
    torch.save(payload, str(p))
    print(f"Saved V_global_shift to {p} (||V||={payload['meta']['norm']:.4f})")

def load_V_global(path: str) -> torch.Tensor:
    """Load V_global_shift from disk (returned tensor stays on CPU)."""
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "V_global_shift" in payload:
        V = payload["V_global_shift"]
        meta = payload.get("meta", {})
        print(f"Loaded V_global_shift from {path} (meta={meta})")
        return V
    # Backward compatible: older checkpoints might be saved as a raw tensor
    if torch.is_tensor(payload):
        print(f"Loaded V_global_shift tensor from {path}")
        return payload
    raise ValueError(f"Unrecognized V checkpoint format at: {path}")


def save_V_bidirectional(vectors: Dict[str, torch.Tensor], cfg: SteeringConfig, path: str):
    """Save bidirectional globals: claim_global and evidence_global."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    Vc = vectors["claim_global"].detach().to("cpu")
    Ve = vectors["evidence_global"].detach().to("cpu")

    payload = {
        "V_claim_global": Vc,
        "V_evidence_global": Ve,
        "meta": {
            "claim_lang": cfg.claim_lang,
            "lr_lang": cfg.lr_lang,
            "teacher_lang": cfg.teacher_lang,
            "layer": int(cfg.layer),
            "lam": float(cfg.lam),
            "norm_claim": float(torch.norm(Vc).item()),
            "norm_evidence": float(torch.norm(Ve).item()),
        },
        "cfg": asdict(cfg),
    }
    torch.save(payload, str(p))
    print(
        f"Saved bidirectional vectors to {p} "
        f"(||Vc||={payload['meta']['norm_claim']:.4f}, ||Ve||={payload['meta']['norm_evidence']:.4f})"
    )


def load_V_bidirectional(path: str) -> Dict[str, torch.Tensor]:
    """Load bidirectional vectors; returns CPU tensors in a dict."""
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Unrecognized bidirectional checkpoint format at: {path}")
    if "V_claim_global" in payload and "V_evidence_global" in payload:
        meta = payload.get("meta", {})
        print(f"Loaded bidirectional vectors from {path} (meta={meta})")
        return {
            "claim_global": payload["V_claim_global"],
            "evidence_global": payload["V_evidence_global"],
        }
    raise ValueError(f"Missing keys in bidirectional checkpoint: {path}")
