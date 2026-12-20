from steering_config import SteeringConfig


CLAIM_MARK_START = "<CLAIM_START>"
CLAIM_MARK_END = "<CLAIM_END>"


def format_label(raw_label: str) -> str:
    cleaned = str(raw_label).strip().lower()

    if "supported" in cleaned:
        return "supported"
    elif "refuted" in cleaned:
        return "refuted"
    elif "nei" in cleaned or "not enough" in cleaned:
        return "NEI"
    else:
        return str(raw_label).strip()


def build_prompt_with_evidence_markers(claim_text: str, evidence_text: str, cfg: SteeringConfig) -> str:
    if cfg.max_evidence_chars is not None:
        evidence_text = str(evidence_text)[: cfg.max_evidence_chars]

    # NOTE: Keep markers on their own lines to be robust to chat template formatting.
    prompt = f"""Your task is to verify the truthfulness of the following claim using the provided text evidence and the accompanying image evidence.

IMPORTANT: The marker strings are for processing only; ignore them.

Classify the claim into exactly one of the following categories:
- Supported
- Refuted
- NEI (Not Enough Information)

Claim:
{CLAIM_MARK_START}
\"{claim_text}\"
{CLAIM_MARK_END}

Text Evidence:
{cfg.mark_start}
\"{evidence_text}\"
{cfg.mark_end}

Output only the label (Supported, Refuted, or NEI):"""
    return prompt
