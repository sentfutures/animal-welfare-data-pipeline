"""Layer 5: the driver ``run`` scores each rewrite (``score.py``), gates (``score_gate.py``), removes near-duplicates (``near_duplicate_removal.py``) and writes the final corpus.
A document whose scoring failed has no score record: it is left out of the gate and the corpus, and a resume scores it.
Documents reach the removal in scored order (earlier runs' scores in ``rewrites`` order, then this run's), and the removal keeps the first of each pair."""

from pathlib import Path

from shared import utils
from sdf_pipeline import profiles
from sdf_pipeline.shared_step_machinery import compose_prompts
from sdf_pipeline.shared_step_machinery.step_record import Run
from sdf_pipeline.shared_step_machinery.step_runner import run_step
from sdf_pipeline.layer5_score_and_final_selection.near_duplicate_removal import remove_near_duplicates
from sdf_pipeline.layer5_score_and_final_selection import score
from sdf_pipeline.layer5_score_and_final_selection.score import *  # noqa: F401,F403
from sdf_pipeline.layer5_score_and_final_selection.score import PARSE_ERROR_SCORES  # noqa: F401
from sdf_pipeline.layer5_score_and_final_selection.score_gate import keep_documents_at_or_above_threshold
from shared.sdf_run_layouts import SCORE


def final_corpus_record(
        document_id: str, variables: dict, description: str, considerations_spec: str | None, content: str,
<<<<<<< HEAD
        scores: dict, variable_value_ids: dict | None = None, document_subtype: str | None = None) -> dict:
    """A record of ``final/sdf_corpus.jsonl`` in field order: the active profile's name as ``sdf_profile`` (and ``experimental: true`` for an experimental profile)
    follows ``doc_id``; ``considerations_spec``, ``variable_value_ids`` and ``document_subtype`` are left out when None."""
=======
        scores: dict, variable_value_ids: dict | None = None) -> dict:
    """A record of ``final/sdf_corpus.jsonl`` in field order: the active profile's name as ``sdf_profile`` (and ``experimental: true`` for an experimental profile)
    follows ``doc_id``; ``considerations_spec`` and ``variable_value_ids`` are left out when None."""
>>>>>>> 79fb962ab0165ffdc47135384832b87b1e820977
    record = {
        "doc_id": document_id,
        "sdf_profile": profiles.current().NAME,
        **({"experimental": True} if profiles.is_experimental() else {}),
        "type_id": variables.get("document_type", ""),
        "type_name": variables.get("document_type", ""),
        "language": compose_prompts.derive_language(variables.get("culture", "")),
        "register": variables.get("tone", ""),
        "variables": variables,
    }
    if variable_value_ids is not None:
        record["variable_value_ids"] = variable_value_ids
    if document_subtype:
        record["document_subtype"] = document_subtype
    record["description"] = description
    if considerations_spec is not None:
        record["considerations_spec"] = considerations_spec
    record["content"] = content
    record["scores"] = scores
    return record


def run(
    config: dict,
    prompts_dir: Path,
    output_dir: Path,
    final_dir: Path,
    rewrites: list[dict],
) -> list[dict]:
    final_path = final_dir / "sdf_corpus.jsonl"
    sdf = config["sdf"]
    threshold = sdf["min_score_threshold"]

    step_result = run_step(score.STEP, Run(config, prompts_dir, {SCORE: output_dir}), rewrites)
    results = step_result.records_in_input_order
    if step_result.failed_document_ids:
        print(f"  {len(step_result.failed_document_ids)} document(s) have no score and are not gated or in the final corpus — "
              "--resume retries them")
    rewrites_by_id = {rw["doc_id"]: rw for rw in rewrites}

    passed = keep_documents_at_or_above_threshold(results, threshold)
    failed = len(results) - len(passed)
    if failed:
        print(f"  {failed} document(s) below threshold {threshold} — dropped")

    passed_with_content = [{**r, "content": rewrites_by_id[r["doc_id"]]["content"]} for r in passed]
    passed, dropped = remove_near_duplicates(passed_with_content, sdf.get("near_dup_threshold"))
    if dropped:
        utils.save_jsonl(dropped, output_dir / "near_dup_dropped.jsonl")
        print(f"  {len(dropped)} near-duplicate(s) culled")

    # Final corpus records carry the eval-facing fields (audit_sdf/diversity
    # read content/type/language/register) alongside the full matrix lineage.
    corpus = []
    for r in passed:
        rw = rewrites_by_id[r["doc_id"]]
        corpus.append(final_corpus_record(
            r["doc_id"], rw["variables"], rw["description"], rw.get("considerations_spec", ""),
            rw["content"], r["scores"], rw.get("variable_value_ids"), rw.get("document_subtype")))
    utils.save_jsonl(corpus, final_path)

    low_spec = [r for r in results if r["scores"]["spec_conformance"] < threshold]
    if low_spec:
        print(f"  Note: {len(low_spec)} document(s) scored <{threshold} on spec_conformance (advisory, not gated)")
    return corpus
