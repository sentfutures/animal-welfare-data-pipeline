"""Shared helpers for the post-hoc deliberation stage (dad_pipeline/cot_posthoc.py).

A <deliberation>...</deliberation> tag is backfilled onto each record of an
already-finished DAD corpus, one call per record, via cot/posthoc_trace.txt.
Neither the tag nor the prompt wording names what this is to the model (see
prompts/dad/cot/README.md, "Prompting around the refusal") — several
frontier models refuse a request that reads as reasoning extraction.
"""

OPEN_TAG = "<deliberation>"
CLOSE_TAG = "</deliberation>"


def extract_deliberation(text: str) -> str | None:
    """the <deliberation> content alone, or None when the tag or its content
    is missing — callers treat None like truncation (skip without
    checkpointing, so --resume retries the call). The teacher is asked to
    return only the deliberation (the response is already fixed), so no
    paired response is required or parsed."""
    start = text.find(OPEN_TAG)
    end = text.find(CLOSE_TAG)
    if start == -1 or end == -1 or end < start:
        return None
    deliberation = text[start + len(OPEN_TAG):end].strip()
    return deliberation or None
