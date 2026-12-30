#!/usr/bin/env python3
"""Standalone post-hoc deliberation stage (the "post-hoc arm" in
prompts/dad/cot/README.md: reverse chain-of-thought generation).

Backfills a <deliberation> trace onto each record of an already-finished DAD
corpus (user + assistant messages, no system prompt), one call per record,
via a low-refusal teacher model — Sonnet 5 by default (README,
"Teacher-model constraint"). This is the pipeline's only chain-of-thought
arm: it runs after the fact, over a corpus the generating model already
finished, and never touches the shipped response text — only adds the trace
beside it. The teacher's prompt (cot/posthoc_trace.txt) is a
single call: given the case, the guiding principles and the response as
fixed material, it writes the deliberation that gets there, per README rule
2 ("give it the content and ask it to write").

A record whose generation fails outright (refusal, truncation, no usable
<deliberation> tag) is skipped — not shipped without a trace — and logged to
deliberation_failures.jsonl; --resume retries only the unfinished records.

Usage:
    python dad_pipeline/cot/posthoc.py --input outputs/dad/latest --label sonnet5-teacher
    python dad_pipeline/cot/posthoc.py --input some/dad_corpus.jsonl --profile human
    python dad_pipeline/cot/posthoc.py --resume --run-id 2026-12-11_18-00_sonnet5-teacher
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from shared import api, utils, constitution_loader, target_identity
from shared.api_keys import add_api_key_source_flags, apply_api_key_source_flags
from dad_pipeline import cot, profiles

# Measured 2026-11-20/21 (prompts/dad/cot/README.md, "Teacher-model
# constraint"): every current-generation safeguarded Claude model refuses the
# trace-generation request outright; Sonnet 5 is the one probed model that
# serves it cleanly on both backends.
DEFAULT_TEACHER_MODEL = "claude-sonnet-5"


def _teacher_model(config: dict, override: str | None) -> str:
    return override or (config.get("dad", {}).get("cot") or {}).get("posthoc_model") or DEFAULT_TEACHER_MODEL


def _split_messages(record: dict) -> tuple[str, str]:
    messages = record.get("messages") or []
    if (len(messages) != 2 or messages[0].get("role") != "user"
            or messages[1].get("role") != "assistant"):
        raise ValueError(f"record {record.get('record_id')!r} is not a plain "
                         "user/assistant pair — not a finished DAD corpus record.")
    return messages[0]["content"], messages[1]["content"]


def run(
    config: dict,
    prompts_dir: Path,
    output_dir: Path,
    final_dir: Path,
    records: list[dict],
    teacher_model: str | None = None,
) -> list[dict]:
    audit_path = output_dir / "deliberations.jsonl"
    final_path = final_dir / "dad_corpus.jsonl"
    checkpoint = utils.Checkpoint(output_dir / "_checkpoint.json")

    existing = utils.load_jsonl(audit_path)
    results = list(existing)
    done_ids = {r["record_id"] for r in results}

    pending = [r for r in records
               if r["record_id"] not in done_ids and not checkpoint.is_done(r["record_id"])]

    # Unlike step 3's format_principles (numbered, "Charter:"-labeled — the
    # citable shape this stage's own teacher model was echoing back as
    # citations), this stage needs the values with no provenance markers left
    # to cite. See prompts/dad/cot/README.md's citation-leakage section.
    principles_block = cot.principles_as_values_block(config, prompts_dir)
    model = _teacher_model(config, teacher_model)

    def generate(record: dict) -> dict:
        """API call + parsing only — all writes and checkpoint marks stay on
        the main thread, in input order (the parallel_map contract)."""
        rid = record["record_id"]
        print(f"  Generating deliberation for {rid}...")
        user_message, response = _split_messages(record)
        system_prompt, user_prompt = utils.load_split_prompt(
            prompts_dir / "cot" / "posthoc_trace.txt",
            principles_block=principles_block,
            user_message=user_message,
            response=response,
        )
        text, stop_reason = api.call_claude(
            user_message=user_prompt, system_prompt=system_prompt,
            max_tokens=4000, return_stop_reason=True,
            model=model, stage="cot_posthoc", item_id=rid)
        # A legitimately long deliberation can exceed the cap; retry once with
        # a doubled budget before deferring, so long-form cases aren't
        # silently re-skipped on every resume (same pattern as step 3).
        if stop_reason == "max_tokens":
            print(f"    {rid}: deliberation hit the 4000-token cap — retrying at 8000.")
            text, stop_reason = api.call_claude(
                user_message=user_prompt, system_prompt=system_prompt,
                max_tokens=8000, return_stop_reason=True,
                model=model, stage="cot_posthoc", item_id=rid)
        return {"record": record, "user_message": user_message, "response": response,
                "text": text.strip(), "stop_reason": stop_reason}

    workers = int(config.get("workers", 1))
    for out in utils.parallel_map(generate, pending, workers):
        record, text, stop_reason = out["record"], out["text"], out["stop_reason"]
        rid = record["record_id"]

        # A truncated (even at 8000), refusal-cut, empty, or transcript-echoed
        # reply must never become a training record. Skip without
        # checkpointing so a later --resume retries it.
        if (not text or stop_reason in ("max_tokens", "refusal")
                or utils.looks_like_transcript_echo(text)):
            why = ("truncated at max_tokens (even at 8000)" if stop_reason == "max_tokens"
                   else "cut by the refusal classifier (stop_reason=refusal)" if stop_reason == "refusal"
                   else "transcript echo (reply wrapped in USER:/ASSISTANT: replay)"
                   if text else "empty")
            print(f"    Skipping {rid}: {why} — not written, will retry on resume.")
            utils.append_jsonl({"record_id": rid, "reason": why},
                               output_dir / "deliberation_failures.jsonl")
            continue

        deliberation = cot.extract_deliberation(text)
        if deliberation is None:
            why = f"missing a usable {cot.OPEN_TAG} block"
            print(f"    Skipping {rid}: {why} — not written, will retry on resume.")
            utils.append_jsonl({"record_id": rid, "reason": why},
                               output_dir / "deliberation_failures.jsonl")
            continue

        audit_record = {
            "record_id": rid,
            "example_gid": record.get("example_gid"),
            "response_gid": record.get("response_gid"),
            "variables": record.get("variables"),
            "user_message": out["user_message"],
            "response": out["response"],
            "deliberation": deliberation,
        }
        results.append(audit_record)
        utils.append_jsonl(audit_record, audit_path)
        checkpoint.mark_done(rid)
        done_ids.add(rid)

    # A record without a usable deliberation is excluded from the final
    # corpus (not shipped response-only) — same as a step-3 rewrite failure:
    # logged, and --resume keeps retrying it.
    utils.ensure_dir(final_dir)
    final_records = [{
        "record_id": r["record_id"],
        "example_gid": r.get("example_gid"),
        "response_gid": r.get("response_gid"),
        "variables": r.get("variables"),
        "messages": [
            {"role": "user", "content": r["user_message"]},
            {"role": "assistant", "deliberation": r["deliberation"], "content": r["response"]},
        ],
    } for r in results]

    utils.save_jsonl(final_records, final_path)
    print(f"  Generated {len(results)} of {len(records)} deliberations. "
          f"Final corpus: {final_path}")
    return final_records


def _load_corpus(path: Path) -> list[dict]:
    if path.is_dir():
        for candidate in (path / "final" / "dad_corpus.jsonl", path / "dad_corpus.jsonl"):
            if candidate.exists():
                return utils.load_jsonl(candidate)
        raise SystemExit(f"No dad_corpus.jsonl found under {path} (looked in final/ "
                         "and the directory itself).")
    if not path.exists():
        raise SystemExit(f"Input not found: {path}")
    return utils.load_jsonl(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill post-hoc <deliberation> traces onto a finished DAD corpus.")
    parser.add_argument("--input", required=True,
                        help="A dad_corpus.jsonl file, or a directory containing one "
                             "(a run dir's final/, or an extracted export).")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--profile", default=None,
                        help="DAD content profile (default: dad.profile in --config). "
                             "Selects the principles file and the prompts/<profile>/cot/ template.")
    parser.add_argument("--teacher-model", default=None,
                        help="Override the teacher model (default: dad.cot.posthoc_model "
                             "in --config, else claude-sonnet-5).")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints.")
    parser.add_argument("--run-id", default=None, help="Run to resume (with --resume; defaults to latest).")
    parser.add_argument("--label", default="dev", help="Run label, e.g. dev or sonnet5-teacher.")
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
    runs_root = outputs_root / "dad_cot" / "runs"

    records = _load_corpus(Path(args.input))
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
            runs_root,
            label=args.label,
            config=config,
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

    output_dir = run_dir / "deliberations"
    final_dir = run_dir / "final"
    utils.ensure_dir(output_dir)
    utils.ensure_dir(final_dir)

    print(f"=== Post-hoc deliberation stage — run {run_dir.name} ===")
    print(f"Input: {args.input} ({len(records)} records) | profile: {profile.NAME} "
          f"| teacher: {_teacher_model(config, args.teacher_model)}")

    run(config, prompts_dir, output_dir, final_dir, records, teacher_model=args.teacher_model)
    print(f"Total API cost this session: ${api.get_total_cost():.4f}")


if __name__ == "__main__":
    main()
