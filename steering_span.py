from typing import List, Optional, Tuple

import torch

from steering_config import SteeringConfig
from steering_prompt import CLAIM_MARK_END, CLAIM_MARK_START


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


def _token_span_from_char_span(offsets, start_char: int, end_char: int) -> Tuple[int, int]:
    s_tok = None
    e_tok = None
    for i, (a, b) in enumerate(offsets):
        if s_tok is None and b > start_char:
            s_tok = i
        if a < end_char:
            e_tok = i + 1
    if s_tok is None or e_tok is None or e_tok <= s_tok:
        raise ValueError("Could not map char span to token span.")
    return int(s_tok), int(e_tok)


def _incremental_decode_text_and_char_ends(input_ids: List[int], tokenizer) -> Tuple[str, List[int]]:
    pieces: List[str] = []
    char_ends: List[int] = []
    total = 0
    for tid in input_ids:
        piece = tokenizer.decode(
            [tid], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        pieces.append(piece)
        total += len(piece)
        char_ends.append(total)
    return "".join(pieces), char_ends


def _token_span_from_char_ends(char_ends: List[int], start_char: int, end_char: int) -> Tuple[int, int]:
    s_tok = None
    e_tok = None
    for i, end in enumerate(char_ends):
        if s_tok is None and end > start_char:
            s_tok = i
        if e_tok is None and end >= end_char:
            e_tok = i + 1
            break
    if s_tok is None or e_tok is None or e_tok <= s_tok:
        raise ValueError("Could not map char span to token span (incremental decode fallback).")
    return int(s_tok), int(e_tok)


def _span_between_markers_in_text(text: str, start_marker: str, end_marker: str) -> Tuple[int, int]:
    s0 = text.find(start_marker)
    e0 = text.find(end_marker)
    if s0 < 0 or e0 < 0 or e0 <= s0:
        return -1, -1
    return s0 + len(start_marker), e0


def _token_span_between_markers_in_input_ids(
    input_ids: List[int],
    start_marker: str,
    end_marker: str,
    tokenizer,
    tighten_text: Optional[str] = None,
) -> Tuple[int, int]:
    """Robust span mapping derived from the actual model input_ids.

    Fast path: decode -> encode with offset_mapping -> map char span -> token span.
    Fallback: incremental per-token decode (robust to any decode/encode non-roundtrip).
    """

    text = tokenizer.decode(
        input_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    s_char, e_char = _span_between_markers_in_text(text, start_marker, end_marker)
    if s_char >= 0 and tighten_text is not None:
        needle = f"\"{str(tighten_text)}\""
        qpos = text.find(needle, s_char, e_char)
        if qpos >= 0:
            s_char, e_char = qpos, qpos + len(needle)

    if s_char >= 0:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.get("offset_mapping")
        enc_ids = enc.get("input_ids")
        if offsets is not None and enc_ids is not None:
            enc_ids = list(enc_ids)
            if enc_ids == list(input_ids):
                return _token_span_from_char_span(offsets, s_char, e_char)
            base = _find_subsequence(list(input_ids), enc_ids)
            if base >= 0:
                s_tok, e_tok = _token_span_from_char_span(offsets, s_char, e_char)
                return int(base) + s_tok, int(base) + e_tok

    inc_text, char_ends = _incremental_decode_text_and_char_ends(list(input_ids), tokenizer)
    s_char, e_char = _span_between_markers_in_text(inc_text, start_marker, end_marker)
    if s_char < 0:
        raise ValueError(f"Could not locate marker window: {start_marker} ... {end_marker}")

    if tighten_text is not None:
        needle = f"\"{str(tighten_text)}\""
        qpos = inc_text.find(needle, s_char, e_char)
        if qpos >= 0:
            s_char, e_char = qpos, qpos + len(needle)

    return _token_span_from_char_ends(char_ends, s_char, e_char)


def get_claim_span_from_input_ids(
    input_ids: torch.Tensor,
    cfg: SteeringConfig,
    tokenizer,
    claim_text: Optional[str] = None,
) -> Tuple[int, int]:
    ids = input_ids.squeeze(0).tolist()
    return _token_span_between_markers_in_input_ids(
        ids,
        CLAIM_MARK_START,
        CLAIM_MARK_END,
        tokenizer,
        tighten_text=claim_text,
    )


def get_evidence_span_from_input_ids(
    input_ids: torch.Tensor,
    cfg: SteeringConfig,
    tokenizer,
    evidence_text: Optional[str] = None,
) -> Tuple[int, int]:
    """Return (start, end) token indices for evidence payload (excluding markers)."""
    ids = input_ids.squeeze(0).tolist()
    return _token_span_between_markers_in_input_ids(
        ids,
        cfg.mark_start,
        cfg.mark_end,
        tokenizer,
        tighten_text=evidence_text,
    )


def get_steer_span_from_inputs(inputs, cfg: SteeringConfig, tokenizer, evidence_text: Optional[str] = None) -> Tuple[int, int]:
    if getattr(cfg, "steer_target", "evidence") == "decision":
        T = int(inputs["input_ids"].shape[1])
        return (T - 1, T)

    return get_evidence_span_from_input_ids(inputs["input_ids"], cfg, tokenizer, evidence_text=evidence_text)
