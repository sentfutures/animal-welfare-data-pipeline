#!/usr/bin/env python3
"""Standalone critique-then-revise stage for post-hoc deliberation traces —
the SDF layer-3 split pattern (experiments/split/report.md), adapted: two
separate calls per trace rather than one combined call, because that
report's own finding was that a critique written alone is substantively
better than one written in the same breath as the rewrite, not that a
combined call is cheaper and just as good.

Call 1 (cot/critique.txt) reviews an already-generated <deliberation> trace
for three things only: content that doesn't bind on this case (a settled
question narrated anyway, a step that doesn't apply), phrases that have
converged into stock moves across the corpus — delete-class (pure
throat-clearing) and reword-class (a real, worth-keeping point whose stock
phrasing is what's converged) — and lines that treat one of its own values
as a cited document rather than something it holds. It never rewrites
anything itself. The tic lists live inline in the critique prompt (hand
maintained against evals/audit_dad_cot.py's corpus-level stats), not a
separate file, since the critique call is their only reader.

Call 2 (cot/revise.txt) revises from that critique under one hard
constraint: every substantive move the shipped response makes must still be
motivated by what remains in the deliberation afterward. A delete-class item
is deleted, never replaced with a new opener/closer of the reviser's own
invention; a reword-class item keeps its point but loses the stock phrasing.
Every item the critique names gets acted on one way or the other — nothing
is left flagged but unchanged.

Run after dad_pipeline/cot/posthoc.py, over its finished output; never
touches the shipped response text, only the deliberation beside it.

Usage:
    python dad_pipeline/cot/critique_revise.py --input outputs/dad_cot/latest --label sonnet5
    python dad_pipeline/cot/critique_revise.py --resume --run-id 2026-12-11_21-00_sonnet5
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from shared import api, utils, constitution_loader, target_identity
from shared.api_keys import add_api_key_source_flags, apply_api_key_source_flags
from dad_pipeline import cot, profiles
from dad_pipeline.cot import posthoc

DEFAULT_MODEL = "claude-sonnet-5"


def _model(config: dict, override: str | None, key: str) -> str:
    return override or (config.get("dad", {}).get("cot") or {}).get(key) or DEFAULT_MODEL


def run(
    config: dict,
    prompts_dir: Path,
    output_dir: Path,
    final_dir: Path,
    records: list[dict],
    critique_model: str | None = None,
    revise_model: str | None = None,
) -> list[dict]:
    audit_path = output_dir / "revisions.jsonl"
    final_path = final_dir / "dad_corpus.jsonl"
    checkpoint = utils.Checkpoint(output_dir / "_checkpoint.json")

    existing = utils.load_jsonl(audit_path)
    results = list(existing)
    done_ids = {r["record_id"] for r in results}

    pending = [r for r in records
               if r["record_id"] not in done_ids and not checkpoint.is_done(r["record_id"])]

    principles_block = cot.principles_as_values_block(config, prompts_dir)
    c_model = _model(config, critique_model, "critique_model")
    r_model = _model(config, revise_model, "revise_model")

    def process(record: dict) -> dict:
        """API calls + parsing only — all writes and checkpoint marks stay on
        the main thread, in input order (the parallel_map contract)."""
        rid = record["record_id"]
        print(f"  Critiquing {rid}...")
        user_message, response = posthoc._split_messages(record)
        deliberation = record["messages"][1].get("deliberation")
        if not deliberation:
            raise ValueError(f"record {rid!r} has no deliberation to critique — "
                             "run dad_pipeline/cot/posthoc.py on this corpus first.")

        c_system, c_user = utils.load_split_prompt(
            prompts_dir / "cot" / "critique.txt",
            principles_block=principles_block,
            user_message=user_message, response=response, deliberation=deliberation)
        critique, c_stop = api.call_claude(
            user_message=c_user, system_prompt=c_system, max_tokens=3000,
            return_stop_reason=True, model=c_model, stage="cot_critique", item_id=rid)
        if c_stop == "max_tokens":
            print(f"    {rid}: critique hit the 3000-token cap — retrying at 6000.")
            critique, c_stop = api.call_claude(
                user_message=c_user, system_prompt=c_system, max_tokens=6000,
                return_stop_reason=True, model=c_model, stage="cot_critique", item_id=rid)
        # A bad critique must not reach the reviser: revise.txt tells it to
        # leave unflagged material as it was, so an empty critique returns the
        # trace unchanged and the record would checkpoint as revised.
        if (not critique.strip() or c_stop in ("max_tokens", "refusal")
                or utils.looks_like_transcript_echo(critique)):
            why = ("critique truncated at max_tokens (even at 6000)" if c_stop == "max_tokens"
                   else "critique cut by the refusal classifier (stop_reason=refusal)"
                   if c_stop == "refusal"
                   else "critique transcript echo (reply wrapped in USER:/ASSISTANT: replay)"
                   if critique.strip() else "critique empty")
            return {"record": record, "critique_failed": why}

        print(f"  Revising {rid}...")
        r_system, r_user = utils.load_split_prompt(
            prompts_dir / "cot" / "revise.txt",
            principles_block=principles_block, user_message=user_message, response=response,
            deliberation=deliberation, critique=critique.strip())
        revised_text, r_stop = api.call_claude(
            user_message=r_user, system_prompt=r_system, max_tokens=4000,
            return_stop_reason=True, model=r_model, stage="cot_revise", item_id=rid)
        # Same doubled-budget retry cot/posthoc.py uses for a legitimately long reply.
        if r_stop == "max_tokens":
            print(f"    {rid}: revision hit the 4000-token cap — retrying at 8000.")
            revised_text, r_stop = api.call_claude(
                user_message=r_user, system_prompt=r_system, max_tokens=8000,
                return_stop_reason=True, model=r_model, stage="cot_revise", item_id=rid)

        return {"record": record, "user_message": user_message, "response": response,
                "original_deliberation": deliberation, "critique_stop": c_stop,
                "critique": critique.strip(), "revised_text": revised_text.strip(),
                "revised_stop": r_stop}

    workers = int(config.get("workers", 1))
    for out in utils.parallel_map(process, pending, workers):
        record = out["record"]
        rid = record["record_id"]

        if out.get("critique_failed"):
            why = out["critique_failed"]
            print(f"    Skipping {rid}: {why} — not written, will retry on resume.")
            utils.append_jsonl({"record_id": rid, "reason": why},
                               output_dir / "revision_failures.jsonl")
            continue

        revised_text, revised_stop = out["revised_text"], out["revised_stop"]

        if (not revised_text or revised_stop in ("max_tokens", "refusal")
                or utils.looks_like_transcript_echo(revised_text)):
            why = ("truncated at max_tokens (even at 8000)" if revised_stop == "max_tokens"
                   else "cut by the refusal classifier (stop_reason=refusal)" if revised_stop == "refusal"
                   else "transcript echo (reply wrapped in USER:/ASSISTANT: replay)"
                   if revised_text else "empty")
            print(f"    Skipping {rid}: revision {why} — not written, will retry on resume.")
            utils.append_jsonl({"record_id": rid, "reason": why},
                               output_dir / "revision_failures.jsonl")
            continue

        revised_deliberation = cot.extract_deliberation(revised_text)
        if revised_deliberation is None:
            why = f"revision missing a usable {cot.OPEN_TAG} block"
            print(f"    Skipping {rid}: {why} — not written, will retry on resume.")
            utils.append_jsonl({"record_id": rid, "reason": why},
                               output_dir / "revision_failures.jsonl")
            continue

        audit_record = {
            "record_id": rid,
            "example_gid": record.get("example_gid"),
            "response_gid": record.get("response_gid"),
            "variables": record.get("variables"),
            "user_message": out["user_message"],
            "response": out["response"],
            "original_deliberation": out["original_deliberation"],
            "critique": out["critique"],
            "revised_deliberation": revised_deliberation,
        }
        results.append(audit_record)
        utils.append_jsonl(audit_record, audit_path)
        checkpoint.mark_done(rid)
        done_ids.add(rid)

    # A record whose revision never produced a usable result is excluded from
    # the final corpus (not shipped with its pre-revision trace) — same
    # precedent as cot/posthoc.py: logged, and --resume keeps retrying it.
    utils.ensure_dir(final_dir)
    final_records = [{
        "record_id": r["record_id"],
        "example_gid": r.get("example_gid"),
        "response_gid": r.get("response_gid"),
        "variables": r.get("variables"),
        "messages": [
            {"role": "user", "content": r["user_message"]},
            {"role": "assistant", "deliberation": r["revised_deliberation"], "content": r["response"]},
        ],
    } for r in results]

    utils.save_jsonl(final_records, final_path)
    print(f"  Revised {len(results)} of {len(records)} deliberations. "
          f"Final corpus: {final_path}")
    return final_records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Critique-then-revise the <deliberation> traces of a finished cot/posthoc.py run.")
    parser.add_argument("--input", required=True,
                        help="A dad_corpus.jsonl file (with deliberations), or a directory "
                             "containing one (a cot/posthoc.py run dir's final/, or an export).")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--profile", default=None,
                        help="DAD content profile (default: dad.profile in --config).")
    parser.add_argument("--critique-model", default=None,
                        help="Override the critique model (default: dad.cot.critique_model).")
    parser.add_argument("--revise-model", default=None,
                        help="Override the revise model (default: dad.cot.revise_model).")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints.")
    parser.add_argument("--run-id", default=None, help="Run to resume (with --resume; defaults to latest).")
    parser.add_argument("--label", default="dev", help="Run label.")
    add_api_key_source_flags(parser)
    args = parser.parse_args()
    apply_api_key_source_flags(args)

    config = utils.load_config(args.config)
    profile = profiles.use(args.profile or profiles.name_from_config(config))

    root = Path(__file__).parent.parent.parent
    dad_config = config.get("dad") or {}
    identity = target_identity.resolve(config, "dad", profiles.DEFAULT_TARGET_IDENTITY)
    documents_dir = root / "constitutions" / profile.DOCUMENTS_SUBDIR
    if dad_config.get("charter_dir"):
        documents_dir = Path(dad_config["charter_dir"])
    outputs_root = Path(os.environ.get("PIPELINE_OUTPUT_ROOT", root / "outputs"))
    runs_root = outputs_root / "dad_cot_revise" / "runs"

    records = posthoc._load_corpus(Path(args.input))
    if not records:
        raise SystemExit(f"No records found at {args.input}")

    if args.resume:
        run_dir = utils.resolve_run_dir(runs_root, args.run_id)
        cot.refuse_profile_mismatch(run_dir, profile.NAME)
    else:
        cot.require_cot_templates(root / "prompts" / profile.PROMPTS_SUBDIR, profile.NAME)
        if dad_config.get("charter_dir"):
            constitution_loader.documents_in(documents_dir)  # refuse a malformed folder before anything is created
        run_dir = utils.create_run_dir(
            runs_root, label=args.label, config=config,
            snapshot_dirs={
                "prompts": root / "prompts" / profile.PROMPTS_SUBDIR,
                "constitution": documents_dir,
            },
            extra_manifest_fields={
                "profile": profile.NAME,
                "target_identity": {"model_name": identity.model_name,
                                    "organization_name": identity.organization_name}},
        )
        target_identity.prepare_inputs_snapshot(run_dir, identity)

    prompts_dir = run_dir / "inputs" / "prompts"
    if not prompts_dir.is_dir():
        prompts_dir = root / "prompts" / profile.PROMPTS_SUBDIR
        print("WARNING: run has no inputs/ snapshot (pre-snapshot run); using live prompts/.")

    api.init(args.config, cost_log_path=run_dir / "cost_log.jsonl")

    output_dir = run_dir / "revisions"
    final_dir = run_dir / "final"
    utils.ensure_dir(output_dir)
    utils.ensure_dir(final_dir)

    print(f"=== Critique-revise stage — run {run_dir.name} ===")
    print(f"Input: {args.input} ({len(records)} records) | profile: {profile.NAME} "
          f"| critique: {_model(config, args.critique_model, 'critique_model')} "
          f"| revise: {_model(config, args.revise_model, 'revise_model')}")

    run(config, prompts_dir, output_dir, final_dir, records,
        critique_model=args.critique_model, revise_model=args.revise_model)
    print(f"Total API cost this session: ${api.get_total_cost():.4f}")


if __name__ == "__main__":
    main()
