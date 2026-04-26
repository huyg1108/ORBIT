from steering_config import SteeringConfig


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

    prompt = f"""Your task is to verify the truthfulness of the following claim using the provided text evidence and the accompanying image evidence.

IMPORTANT: The strings {cfg.mark_start} and {cfg.mark_end} are just markers; ignore them.

Classify the claim into exactly one of the following categories:
- Supported: The combined text and image evidence confirms the claim is true.
- Refuted: The combined text and image evidence prove the claim is false.
- NEI (Not Enough Information): The combined evidence does not contain sufficient information to either support or refute the claim.

Claim:
\"{claim_text}\"

Text Evidence:
{cfg.mark_start}
\"{evidence_text}\"
{cfg.mark_end}

Output only the label (Supported, Refuted, or NEI):"""
    return prompt
