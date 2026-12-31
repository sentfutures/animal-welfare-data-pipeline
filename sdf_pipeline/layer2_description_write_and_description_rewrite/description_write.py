"""Layer 2 step: compose the prompt matrix offline, then plan each document (a description spec or INCOHERENT; only the description travels on).
prompts.jsonl is composed once and reloaded on ``--resume`` (the run's snapshot is authority); malformed output is not recorded, so ``--resume`` retries it.
A ``reasoning_extraction`` refusal is recorded; with ``sdf.description_write_drop_planning_notes_after_reasoning_extraction_refusal`` on, a document
that has one is sent a prompt that asks for the description only, without working notes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from shared import deal_constraints, utils
from sdf_pipeline.shared_step_machinery import compose_prompts as cp
from sdf_pipeline.shared_step_machinery.dealt_value_identifiers import (
    announce_hands_with_a_value_that_has_no_unique_id, deal_hand_records_with_value_ids, run_records_value_ids, value_ids_field_of, value_ids_of_hands)
from sdf_pipeline.layer1_deal_variables_and_screen.screen import reason_screen_is_inactive
from sdf_pipeline.layer1_deal_variables_and_screen.shared_by_this_layers_steps import PROMPTS, SCREENED_HANDS
from sdf_pipeline.shared_step_machinery.step_record import (
    Run, StageFile, Step, description_write_prompt_files, loaded_once_per_run)
from sdf_pipeline.shared_step_machinery.step_runner import run_step
from sdf_pipeline.shared_step_machinery.update_steps import (
    REASONING_EXTRACTION, Accepted, Failed, FailureKind, ModelReply, ModelRequest, OutcomeRecords, Removed, StepProgress,
    line_for_document_left_to_retry)
from shared.sdf_run_layouts import DESCRIPTION_WRITE_AND_DESCRIPTION_REWRITE


PLANS = StageFile(DESCRIPTION_WRITE_AND_DESCRIPTION_REWRITE, "plans.jsonl", "prompt_id")
REASONING_EXTRACTION_REFUSALS = StageFile(
    DESCRIPTION_WRITE_AND_DESCRIPTION_REWRITE, "description_write_reasoning_extraction_refusals.jsonl", "prompt_id")
DROP_NOTES_SETTING = "description_write_drop_planning_notes_after_reasoning_extraction_refusal"
WORDING_WITHOUT_NOTES_FILE = "layer1_wording_without_planning_notes.txt"


def required_prompt_files(config: dict, prompts_directory: Path) -> list:
    """The description write's prompt files, with the wording without planning notes when the setting is on."""
    files = description_write_prompt_files(config, prompts_directory)
    return files + [WORDING_WITHOUT_NOTES_FILE] if config["sdf"].get(DROP_NOTES_SETTING) else files


@loaded_once_per_run
def _ids_to_send_without_notes(run: Run) -> frozenset:
    """The documents with a refusal recorded before this invocation's calls; none with the setting off."""
    if not run.config["sdf"].get(DROP_NOTES_SETTING):
        return frozenset()
    return frozenset(record["prompt_id"] for record in run.records(REASONING_EXTRACTION_REFUSALS))


@loaded_once_per_run
def _wording_without_notes(run: Run) -> tuple:
    path = run.prompts_directory / WORDING_WITHOUT_NOTES_FILE
    return deal_constraints.parse_wording_file(path.read_text(encoding="utf-8"), path.name)


def _prompt_without_notes(prompt_record: dict, run: Run) -> str:
    """The stored prompt with the planning-notes paragraph replaced; ends the run if it is not there exactly once."""
    try:
        return deal_constraints.replace_template_lines(prompt_record["prompt"], _wording_without_notes(run))
    except ValueError as error:
        raise SystemExit(f"{prompt_record['prompt_id']}: cannot drop the planning notes from its stored prompt: {error}")


def build_request(documents: list, run: Run) -> ModelRequest:
    """The prompt the composer already wrote for the prompt record (``prompt_id``, ``variables``, ``prompt``, ``system``)."""
    (prompt_record,) = documents
    prompt = (_prompt_without_notes(prompt_record, run)
              if prompt_record["prompt_id"] in _ids_to_send_without_notes(run) else prompt_record["prompt"])
    return STEP.model_request(prompt_record, prompt, prompt_record.get("system"), run)


def read_reply(documents: list, reply: ModelReply, run: Run) -> dict:
    """A reply that declares the combination INCOHERENT is ``Removed``; its record is still written to plans.jsonl."""
    (prompt_record,) = documents
    if reply.stop_reason != "end_turn":
        outcome = Failed(FailureKind.UNUSABLE_ANSWER, f"truncated description write (stop_reason={reply.stop_reason})",
                         refusal_category=reply.refusal_category)
    else:
        description = cp.extract_description(reply.text)
        if cp.is_incoherent(reply.text):
            outcome = Removed("incoherent", {"plan": reply.text, "description": description})
        elif description is None:
            outcome = Failed(FailureKind.UNUSABLE_ANSWER, "no DOCUMENT DESCRIPTION found")
        else:
            outcome = Accepted({"plan": reply.text, "description": description})
    return {prompt_record["prompt_id"]: outcome}


def _plan_record(prompt_record: dict, plan: str, description, incoherent: bool, run: Run) -> dict:
    dropped = prompt_record["prompt_id"] in _ids_to_send_without_notes(run)
    return {
        "prompt_id": prompt_record["prompt_id"],
        "variables": prompt_record["variables"],
        **value_ids_field_of(prompt_record),
        **cp.subtype_field_of(prompt_record),
        "plan": plan,
        "description": description,
        "incoherent": incoherent,
        **({"planning_notes_dropped": True} if dropped else {}),
    }


def records(documents: list, outcomes: dict, run: Run) -> OutcomeRecords:
    """An accepted description write, and an INCOHERENT one (a finished one whose record says so), are one record each;
    a ``reasoning_extraction`` refusal is one record of the refused attempt."""
    (prompt_record,) = documents
    outcome = outcomes[prompt_record["prompt_id"]]
    if isinstance(outcome, Accepted):
        return OutcomeRecords(((PLANS.file_name, _plan_record(
            prompt_record, outcome.update["plan"], outcome.update["description"], False, run)),))
    if isinstance(outcome, Removed):
        return OutcomeRecords(((PLANS.file_name, _plan_record(
            prompt_record, outcome.detail["plan"], outcome.detail["description"], True, run)),))
    if outcome.refusal_category == REASONING_EXTRACTION:
        return OutcomeRecords(((REASONING_EXTRACTION_REFUSALS.file_name, {
            "prompt_id": prompt_record["prompt_id"], "refusal_category": outcome.refusal_category}),))
    return OutcomeRecords()


def progress_line(documents: list, outcomes: dict, progress: StepProgress, run: Run) -> str | None:
    (prompt_record,), (outcome,) = documents, outcomes.values()
    prompt_id = prompt_record["prompt_id"]
    if isinstance(outcome, Accepted):
        return f"  Wrote description for {prompt_id}"
    if isinstance(outcome, Removed):
        return f"  Wrote description for {prompt_id} (INCOHERENT)"
    if outcome.kind is FailureKind.THROWN_CALL:
        return line_for_document_left_to_retry(prompt_id, f"API call failed ({outcome.reason})")
    return line_for_document_left_to_retry(prompt_id, outcome.reason)


def _screened_hands_or_prompts(run: Run) -> StageFile:
    """What seeding selects from: planning composes prompts from the screened hands, or reads the composed ones."""
    return PROMPTS if reason_screen_is_inactive(run.config, run.prompts_directory) else SCREENED_HANDS


STEP = Step(
    name="description_write", folder_key=DESCRIPTION_WRITE_AND_DESCRIPTION_REWRITE, model_setting_keys=("description_write_model",),
    required_prompt_files=required_prompt_files,
    reads=lambda run: run.records(PROMPTS), seeds_from=_screened_hands_or_prompts,
    build_request=build_request, read_reply=read_reply, records=records, writes=(PLANS, REASONING_EXTRACTION_REFUSALS),
    progress_line=progress_line)


def run(
    config: dict, prompts_dir: Path, output_dir: Path, hands: list[dict] | None = None
) -> list[dict]:
    """Plan every hand; without ``hands`` (screen disabled) the composer deals its own."""
    prompts_path = output_dir / PROMPTS.file_name
    sdf = config["sdf"]

    if prompts_path.exists():
        prompts = utils.load_jsonl(prompts_path)
        print(f"  Reusing {len(prompts)} composed prompts from this run")
    else:
        template = utils.sdf_template_path(prompts_dir, 1).read_text(encoding="utf-8")
        values, weights, value_ids = cp.load_variables(prompts_dir / "variables.txt")
        preamble = (prompts_dir / "preamble.txt").read_text(encoding="utf-8")
        deal_rules = cp.load_deal_rules(prompts_dir / cp.DEAL_CONSTRAINTS_FILENAME, value_ids)
        if hands is None and sdf["n_prompts"] is not None:
            # Screen off: deal with the same function the screen's deal step calls, then compose
            # exactly those hands.
            dealt_hands, ids_by_hand, notes_by_hand = deal_hand_records_with_value_ids(
                template, values, weights, sdf["n_prompts"], sdf.get("seed", 0), deal_rules, value_ids)
            announce_hands_with_a_value_that_has_no_unique_id(notes_by_hand, len(dealt_hands))
            if run_records_value_ids(output_dir):
                dealt_hands = [{**hand, "variable_value_ids": ids_by_hand[hand["prompt_id"]]} for hand in dealt_hands]
            hands = dealt_hands
        document_subtypes, _ = cp.document_subtypes_beside(prompts_dir, config, value_ids)
        prompts = list(cp.compose_records(
            template, values, weights, preamble,
            n_prompts=sdf["n_prompts"],
            seed=sdf.get("seed", 0),
            entity_seed=sdf.get("entity_pool_seed", 137),
            deal_rules=deal_rules,
            hands=hands,
            value_ids=value_ids,
            document_subtypes=document_subtypes,
        ))
        if hands is None and run_records_value_ids(output_dir):   # full matrix: no deal, but each hand's ids
            ids_by_hand, notes_by_hand = value_ids_of_hands(prompts, value_ids)
            announce_hands_with_a_value_that_has_no_unique_id(notes_by_hand, len(prompts))
            prompts = [{"prompt_id": r["prompt_id"], "variables": r["variables"],
                        "variable_value_ids": ids_by_hand[r["prompt_id"]], **cp.subtype_field_of(r),
                        "system": r["system"], "prompt": r["prompt"]}
                       for r in prompts]
        for rec in prompts:
            utils.append_jsonl(rec, prompts_path)
        print(f"  Composed {len(prompts)} prompts (offline, $0.00)")

    step_run = Run(config, prompts_dir, {DESCRIPTION_WRITE_AND_DESCRIPTION_REWRITE: output_dir})
    result = run_step(STEP, step_run, prompts)
    if sdf.get(DROP_NOTES_SETTING):
        sent_without_notes = _ids_to_send_without_notes(step_run).intersection(result.pending_document_ids)
        print(f"  {len(sent_without_notes)} document(s) sent without planning notes after a reasoning_extraction refusal")
    results = result.records_in_input_order
    incoherent_n = sum(1 for r in results if r.get("incoherent"))
    if incoherent_n:
        print(f"  {incoherent_n} combination(s) declared INCOHERENT — dropped")
    return results
