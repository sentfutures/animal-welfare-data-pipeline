"""The description write after a reasoning_extraction refusal: the recorded refusal, the retry with and without the setting."""

from types import SimpleNamespace

import pytest

from sdf_pipeline.layer2_description_write_and_description_rewrite import description_write
from shared import api, deal_constraints, utils
from sdf_plan_draft_rewrite_and_score_test_builders import REPO_ROOT, plan_reply

SETTING = description_write.DROP_NOTES_SETTING


@pytest.fixture
def stub_replies(monkeypatch, fake_message, tmp_path):
    """Stub below ``call_claude``, so the refusal category travels the real path; returns the prompts sent."""
    api.init_cost_log_only(tmp_path / "cost_log.jsonl")
    def install(text, stop_reason="end_turn", category=None):
        sent = []

        def fake(**request):
            sent.append(request["messages"][0]["content"])
            response = fake_message(text, stop_reason=stop_reason)
            response.stop_details = SimpleNamespace(category=category, explanation=None) if category else None
            return response

        monkeypatch.setattr(api, "_call_with_retry", fake)
        return sent

    return install


def one_document_config(tiny_config, **settings):
    return {**tiny_config, "sdf": {**tiny_config["sdf"], "n_prompts": 1, **settings}}


def refuse_then_resume(config, prompts_directory, stage_dir, stub_replies, category):
    """(first prompt, resumed prompt, resumed records) for a refused first attempt."""
    sent = stub_replies("<document_planning>cut", "refusal", category)
    assert description_write.run(config, prompts_directory, stage_dir) == []
    resumed = stub_replies("<document_description>The spec.</document_description>")
    records = description_write.run(config, prompts_directory, stage_dir)
    return sent[0], resumed[0], records


def recorded_refusals(stage_dir):
    return utils.load_jsonl(stage_dir / description_write.REASONING_EXTRACTION_REFUSALS.file_name)


def test_setting_off_records_the_refusal_and_resends_the_original_prompt(
        tiny_config, prompts_sdf, stage_dir, stub_replies, capsys):
    first, resumed, (record,) = refuse_then_resume(
        one_document_config(tiny_config), prompts_sdf, stage_dir, stub_replies, "reasoning_extraction")
    assert resumed == first and "<document_planning>" in resumed
    assert recorded_refusals(stage_dir) == [{"prompt_id": record["prompt_id"], "refusal_category": "reasoning_extraction"}]
    assert "planning_notes_dropped" not in record
    assert "without planning notes" not in capsys.readouterr().out


def test_setting_on_resends_without_the_planning_instruction(
        tiny_config, prompts_sdf, stage_dir, stub_replies, capsys):
    first, resumed, (record,) = refuse_then_resume(
        one_document_config(tiny_config, **{SETTING: True}), prompts_sdf, stage_dir, stub_replies, "reasoning_extraction")
    assert "<document_planning>" in first
    assert "document_planning" not in resumed and "your notes" not in resumed
    assert "Inside <document_description>...</document_description> tags, write a self-contained description" in resumed
    assert record["planning_notes_dropped"] is True and record["description"] == "The spec."
    assert record["plan"] == "<document_description>The spec.</document_description>"
    printed = capsys.readouterr().out
    assert "0 document(s) sent without planning notes" in printed
    assert "1 document(s) sent without planning notes" in printed


def test_another_refusal_category_keeps_the_original_prompt(tiny_config, prompts_sdf, stage_dir, stub_replies):
    first, resumed, (record,) = refuse_then_resume(
        one_document_config(tiny_config, **{SETTING: True}), prompts_sdf, stage_dir, stub_replies, "bio")
    assert resumed == first and "planning_notes_dropped" not in record
    assert recorded_refusals(stage_dir) == []


def test_a_stored_prompt_without_the_paragraph_ends_the_run_naming_the_document(
        tiny_config, prompts_sdf, stage_dir, stub_replies):
    config = one_document_config(tiny_config, **{SETTING: True})
    stub_replies("", "refusal", "reasoning_extraction")
    description_write.run(config, prompts_sdf, stage_dir)
    (prompt_record,) = utils.load_jsonl(stage_dir / "prompts.jsonl")
    utils.save_jsonl([{**prompt_record, "prompt": "edited"}], stage_dir / "prompts.jsonl")
    sent = stub_replies(plan_reply())
    with pytest.raises(SystemExit, match=prompt_record["prompt_id"]):
        description_write.run(config, prompts_sdf, stage_dir)
    assert sent == []


def test_the_wording_file_is_required_only_with_the_setting_on(tiny_config, prompts_sdf):
    name = description_write.WORDING_WITHOUT_NOTES_FILE
    assert name not in description_write.required_prompt_files(tiny_config, prompts_sdf)
    assert name in description_write.required_prompt_files(one_document_config(tiny_config, **{SETTING: True}), prompts_sdf)


@pytest.mark.parametrize("profile_folder", sorted(p.parent.name for p in (REPO_ROOT / "prompts").glob("sdf*/layer1.txt")))
def test_the_wording_replaces_exactly_one_line_of_each_profiles_template(profile_folder):
    folder = REPO_ROOT / "prompts" / profile_folder
    pairs = deal_constraints.parse_wording_file(
        (folder / description_write.WORDING_WITHOUT_NOTES_FILE).read_text(encoding="utf-8"), profile_folder)
    ((original, replacement),) = pairs
    template = (folder / "layer1.txt").read_text(encoding="utf-8")
    assert template.split("\n").count(original) == 1
    rewritten = deal_constraints.replace_template_lines(template, pairs)
    assert "document_planning" not in rewritten and "your notes" not in rewritten
