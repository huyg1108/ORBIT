from typing import List, Optional, Tuple

import torch

from steering_config import SteeringConfig


def _tokenize(text: str, tokenizer) -> List[int]:
    return tokenizer(text, add_special_tokens=False).input_ids


def _find_subsequence(haystack: List[int], needle: List[int]) -> int:
    if len(needle) == 0 or len(haystack) < len(needle):
        return -1
    for i in range(0, len(haystack) - len(needle) + 1):
        if haystack[i : i + len(needle)] == needle:
            return i
    return -1


def _marker_variants(marker: str) -> List[str]:
    return [
        marker,
        " " + marker,
        "\n" + marker,
        "\n\n" + marker,
        "\r\n" + marker,
        "\n " + marker,
        "\r\n " + marker,
        "\t" + marker,
    ]


def _find_marker_position(ids: List[int], marker: str, tokenizer) -> Tuple[int, int]:
    """Return (start_index, length) for marker token seq; (-1, 0) if not found."""
    best = (-1, 0)
    for v in _marker_variants(marker):
        tok = _tokenize(v, tokenizer)
        pos = _find_subsequence(ids, tok)
        if pos >= 0:
            if best[0] < 0 or pos < best[0] or (pos == best[0] and len(tok) < best[1]):
                best = (pos, len(tok))
    return best


def get_evidence_span_from_input_ids(
    input_ids: torch.Tensor,
    cfg: SteeringConfig,
    tokenizer,
    evidence_text: Optional[str] = None,
) -> Tuple[int, int]:
    """Return (start, end) token indices for evidence payload (excluding markers)."""
    ids = input_ids.squeeze(0).tolist()

    s0, slen = _find_marker_position(ids, cfg.mark_start, tokenizer)
    e0, elen = _find_marker_position(ids, cfg.mark_end, tokenizer)

    if s0 >= 0 and e0 >= 0 and e0 > (s0 + slen):
        s = s0 + slen
        e = e0
        if e > s:
            return s, e

    if evidence_text is not None:
        quoted = f"\"{str(evidence_text)}\""
        ev_ids = _tokenize(quoted, tokenizer)
        pos = _find_subsequence(ids, ev_ids)
        if pos >= 0 and len(ev_ids) > 0:
            return pos, pos + len(ev_ids)

    raise ValueError("Could not reliably locate evidence span in tokenized prompt.")


def get_steer_span_from_inputs(inputs, cfg: SteeringConfig, tokenizer, evidence_text: Optional[str] = None) -> Tuple[int, int]:
    if getattr(cfg, "steer_target", "evidence") == "decision":
        T = int(inputs["input_ids"].shape[1])
        return (T - 1, T)

    return get_evidence_span_from_input_ids(inputs["input_ids"], cfg, tokenizer, evidence_text=evidence_text)
