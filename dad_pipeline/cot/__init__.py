"""Shared helpers for the post-hoc deliberation stage (dad_pipeline/cot/posthoc.py).

A <deliberation>...</deliberation> tag is backfilled onto each record of an
already-finished DAD corpus, one call per record, via cot/posthoc_trace.txt.
Neither the tag nor the prompt wording names what this is to the model (see
prompts/dad/cot/README.md, "Prompting around the refusal") — several
frontier models refuse a request that reads as reasoning extraction.
"""

import json
from pathlib import Path

from dad_pipeline import profiles

OPEN_TAG = "<deliberation>"
CLOSE_TAG = "</deliberation>"


def require_cot_templates(prompts_dir: Path, profile_name: str) -> None:
    """the deliberation stages exist only for profiles whose prompts dir has
    cot/ templates — fail here, before a run dir or any paid call, not with a
    raw FileNotFoundError on the first record."""
    if (prompts_dir / "cot").is_dir():
        return
    supported = sorted(
        name for name in profiles.PROFILES
        if (profiles.REPO_ROOT / "prompts" / profiles.get(name).PROMPTS_SUBDIR / "cot").is_dir())
    raise SystemExit(
        f"profile {profile_name!r} has no cot/ prompt templates ({prompts_dir / 'cot'} is "
        f"missing) — the deliberation stages currently support: {', '.join(supported)}.")


def refuse_profile_mismatch(run_dir: Path, name: str) -> None:
    """a run keeps its profile for life (the dad_pipeline/run.py rule):
    resuming under another would write traces against the wrong principles."""
    try:
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return
    was = profiles.name_from_manifest(manifest)
    if was != name:
        raise SystemExit(f"{run_dir.name} was made with DAD profile {was!r}; resuming it "
                         f"with {name!r} would mix profiles. Pass --profile {was}.")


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
