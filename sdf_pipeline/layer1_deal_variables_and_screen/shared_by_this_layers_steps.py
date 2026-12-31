"""Layer 1: the file names and defaults the deal, screen, redeal and driver share, the shuffle seed name, and the
readers of the screen's files used by the audit and the report (``load_screen_outputs`` and the row builders)."""

import json
from pathlib import Path

from shared import sdf_run_layouts, utils
from sdf_pipeline.compatibility_with_runs_made_by_earlier_code.checkpoint_marks import marked_as_finished
from sdf_pipeline.shared_step_machinery.step_record import StageFile

# The shuffles of the screen's batches and of the redeal are seeded with this text (with the run seed and the
# round). Kept literal: deriving it from a layout's tag would change every batch.
SHUFFLE_SEED_NAME = "layer1_screen"
TEMPLATE_FILENAME = "layer1_screen.txt"
HAND_BLOCK_FILENAME = "layer1_screen_specification_block.txt"
SCHEMA_FILENAME = "layer1_screen_answer_schema.json"
HANDS_FILENAME = "screen_hands.jsonl"
ROUNDS_FILENAME = "screen_rounds.jsonl"
BATCHES_FILENAME = "screen_batches.jsonl"
JUDGMENTS_FILENAME = "screen_judgments.jsonl"
REJECTIONS_FILENAME = "screen_rejections.jsonl"
SCREENED_HANDS_FILENAME = "screened_hands.jsonl"
SUMMARY_FILENAME = "screen_summary.json"
# The fallback after a reasoning_extraction refusal (``screen.py``): its setting and its two prompt files.
DROP_REASONING_SETTING = "screen_drop_reasoning_after_reasoning_extraction_refusal"
WORDING_WITHOUT_REASONING_FILENAME = "layer1_screen_wording_without_reasoning.txt"
SCHEMA_WITHOUT_REASONING_FILENAME = "layer1_screen_answer_schema_without_reasoning.json"
# The accepted hands (what planning reads) and the composed planning prompts. The compose step between the screen and
# the plan has no step of its own; seeding at the plan copies prompts.jsonl (which lives in the plan's folder) with the
# screen's files.
SCREENED_HANDS = StageFile(sdf_run_layouts.DEAL_VARIABLES_AND_SCREEN, SCREENED_HANDS_FILENAME, "prompt_id")
PROMPTS = StageFile(sdf_run_layouts.DESCRIPTION_WRITE_AND_DESCRIPTION_REWRITE, "prompts.jsonl", "prompt_id")
REASONING_EXTRACTION_REFUSALS = StageFile(
    sdf_run_layouts.DEAL_VARIABLES_AND_SCREEN, "screen_reasoning_extraction_refusals.jsonl", "batch_id")
DEFAULT_BATCH_SIZE = 10
DEFAULT_REDEAL_ROUNDS = 3
MAX_REDEAL_ATTEMPTS = 25  # reshuffles tried per round before the removed cards are given up on

# Values an evaluation or report flags: a variable value removed at more than
# this multiple of the corpus-wide removal rate (with at least MIN_REMOVED_TO_FLAG
# removals, so a single removal in a tiny cell is not a finding).
FLAG_RATE_MULTIPLE = 2.0
MIN_REMOVED_TO_FLAG = 2


def hand_record(prompt_id: str, round_number: int, variables: dict, value_ids: dict | None = None,
                document_subtype: str | None = None) -> dict:
    """A hand as screen_hands.jsonl holds it; ``variable_value_ids`` and ``document_subtype``
    follow ``variables`` when given."""
    record = {"prompt_id": prompt_id, "round": round_number, "variables": variables}
    if value_ids is not None:
        record["variable_value_ids"] = value_ids
    if document_subtype:
        record["document_subtype"] = document_subtype
    return record


def finished_screen_batch_ids(stage_dir: Path) -> set:
    """The batches whose every hand has a judgment (the judgments are written last, so a batch interrupted while being
    written is not finished)."""
    judged_ids: dict = {}
    for judgment in utils.load_jsonl(stage_dir / JUDGMENTS_FILENAME):
        judged_ids.setdefault(judgment["batch_id"], set()).add(judgment["prompt_id"])
    return {batch["batch_id"] for batch in utils.load_jsonl(stage_dir / BATCHES_FILENAME)
            if judged_ids.get(batch["batch_id"]) == set(batch["prompt_ids"])}


def load_rejections(output_dir: Path) -> dict[str, dict]:
    """{prompt_id: rejection record}, de-duplicated."""
    return {r["prompt_id"]: r for r in utils.load_jsonl(output_dir / REJECTIONS_FILENAME)}


# ---------------------------------------------------------------- reporting

def load_screen_outputs(run_dir: Path) -> dict | None:
    """The screen's results for a run, or None when it never ran (no screen_hands.jsonl); ``accepted_ids`` is None until the screen finishes."""
    stage_dir = utils.sdf_stage_folder(run_dir, sdf_run_layouts.DEAL_VARIABLES_AND_SCREEN)
    hands = utils.load_jsonl(stage_dir / HANDS_FILENAME)
    if not hands:
        return None
    batches = utils.load_jsonl(stage_dir / BATCHES_FILENAME)
    marks = marked_as_finished("screen", stage_dir)
    finished_ids = finished_screen_batch_ids(stage_dir) if marks is None else marks
    done = [b for b in batches if b["batch_id"] in finished_ids]
    accepted = utils.load_jsonl(stage_dir / SCREENED_HANDS_FILENAME)
    summary_path = stage_dir / SUMMARY_FILENAME
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    return {
        "hands": hands,
        "rounds": utils.load_jsonl(stage_dir / ROUNDS_FILENAME),
        "dealt_hands": [h for h in hands if h["round"] == 0],
        "screened_ids": {pid for b in done for pid in b["prompt_ids"]},
        "removed": load_rejections(stage_dir),
        "accepted_ids": {h["prompt_id"] for h in accepted} if summary else None,
        "leftover_ids": set(summary["leftover_prompt_ids"]) if summary else set(),
        "batches_total": len(batches),
        "batches_done": len(done),
    }


def removal_rate_rows(screen: dict, axes: list[str] | None = None) -> list[dict]:
    """Removal rate per variable value over every screened hand (a redealt hand counts afresh), flagged rows first.
    Flagged: rate above FLAG_RATE_MULTIPLE x the corpus rate with at least MIN_REMOVED_TO_FLAG removals."""
    screened = [h for h in screen["hands"] if h["prompt_id"] in screen["screened_ids"]]
    removed_ids = set(screen["removed"])
    corpus_rate = (sum(h["prompt_id"] in removed_ids for h in screened) / len(screened)) if screened else 0.0
    counts: dict[tuple[str, str], list[int]] = {}
    for hand in screened:
        for axis, value in hand["variables"].items():
            if axes is not None and axis not in axes:
                continue
            cell = counts.setdefault((axis, value), [0, 0])
            cell[0] += 1
            cell[1] += hand["prompt_id"] in removed_ids
    rows = []
    for (axis, value), (n_screened, n_removed) in counts.items():
        rate = n_removed / n_screened
        rows.append({
            "variable": axis, "value": value, "screened": n_screened, "removed": n_removed,
            "rate": rate, "corpus_rate": corpus_rate,
            "flagged": n_removed >= MIN_REMOVED_TO_FLAG and rate > FLAG_RATE_MULTIPLE * corpus_rate,
        })
    rows.sort(key=lambda r: (not r["flagged"], -r["rate"], r["variable"], r["value"]))
    return rows


def round_rows(screen: dict) -> list[dict]:
    """One row per round: hands screened, hands removed."""
    removed_ids = set(screen["removed"])
    return [
        {"round": r["round"], "hands": len(r["prompt_ids"]),
         "removed": sum(pid in removed_ids for pid in r["prompt_ids"]), "note": r.get("note", "")}
        for r in screen["rounds"]
    ]


def share_shift_rows(screen: dict) -> list[dict]:
    """Per variable value, its share of the dealt hands against the accepted hands (the shift from leftover hands); empty until the screen finishes."""
    if screen["accepted_ids"] is None:
        return []
    dealt = screen["dealt_hands"]
    accepted = [h for h in screen["hands"] if h["prompt_id"] in screen["accepted_ids"]]
    counts: dict[tuple[str, str], list[int]] = {}
    for position, group in enumerate((dealt, accepted)):
        for hand in group:
            for axis, value in hand["variables"].items():
                counts.setdefault((axis, value), [0, 0])[position] += 1
    rows = []
    for (axis, value), (n_dealt, n_accepted) in counts.items():
        dealt_share = n_dealt / len(dealt) if dealt else 0.0
        final_share = n_accepted / len(accepted) if accepted else 0.0
        rows.append({
            "variable": axis, "value": value, "dealt": n_dealt, "accepted": n_accepted,
            "dealt_share": dealt_share, "final_share": final_share, "shift": final_share - dealt_share,
        })
    rows.sort(key=lambda r: (-abs(r["shift"]), r["variable"], r["value"]))
    return rows
