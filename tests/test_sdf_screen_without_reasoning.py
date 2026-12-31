"""The screen after a reasoning_extraction refusal: the recorded refusal, the retry with and without the setting."""

import json
import shutil
from types import SimpleNamespace

import pytest

from sdf_pipeline.layer1_deal_variables_and_screen import run_layer, screen
from shared import api, deal_constraints, utils
from sdf_plan_draft_rewrite_and_score_test_builders import REPO_ROOT

SETTING = run_layer.DROP_REASONING_SETTING
HAND_COUNT = 2


def answer(with_reasoning):
    extra = {"reasoning": "Plausible."} if with_reasoning else {}
    return json.dumps({"specifications": [
        {"number": number, "remove": False, "reason": "", **extra} for number in range(1, HAND_COUNT + 1)]})


@pytest.fixture
def stub_replies(monkeypatch, fake_message, tmp_path):
    """Stub below ``call_claude``, so the refusal category travels the real path; returns the requests sent."""
    api.init_cost_log_only(tmp_path / "cost_log.jsonl")
    def install(text, stop_reason="end_turn", category=None):
        sent = []

        def fake(**request):
            sent.append((request["messages"][0]["content"], request["json_schema"]))
            response = fake_message(text, stop_reason=stop_reason)
            response.stop_details = SimpleNamespace(category=category, explanation=None) if category else None
            return response

        monkeypatch.setattr(api, "_call_with_retry", fake)
        return sent

    return install


def screen_config(tiny_config, **settings):
    return {**tiny_config, "sdf": {**tiny_config["sdf"], "n_prompts": HAND_COUNT, **settings}}


def refuse_then_resume(config, prompts_directory, stage_dir, stub_replies, category, resumed_answer):
    """((prompt, schema) first sent, (prompt, schema) sent on resume) for a refused first attempt."""
    sent = stub_replies("", "refusal", category)
    with pytest.raises(SystemExit):
        run_layer.run(config, prompts_directory, stage_dir)
    assert not (stage_dir / "screen_judgments.jsonl").exists()
    resumed = stub_replies(resumed_answer)
    assert len(run_layer.run(config, prompts_directory, stage_dir)) == HAND_COUNT
    return sent[0], resumed[0]


def recorded_refusals(stage_dir):
    return utils.load_jsonl(stage_dir / run_layer.REASONING_EXTRACTION_REFUSALS.file_name)


def judgments(stage_dir):
    return utils.load_jsonl(stage_dir / "screen_judgments.jsonl")


def test_setting_off_records_the_refusal_and_resends_the_original_request(
        tiny_config, prompts_sdf, stage_dir, stub_replies, capsys):
    first, resumed = refuse_then_resume(
        screen_config(tiny_config), prompts_sdf, stage_dir, stub_replies, "reasoning_extraction", answer(True))
    assert resumed == first and "write your reasoning first" in resumed[0]
    assert recorded_refusals(stage_dir) == [
        {"batch_id": "screen_round0_batch0000", "refusal_category": "reasoning_extraction"}]
    assert all(j["reasoning"] == "Plausible." and "reasoning_dropped" not in j for j in judgments(stage_dir))
    assert "without reasoning" not in capsys.readouterr().out


def test_setting_on_resends_without_reasoning(tiny_config, prompts_sdf, stage_dir, stub_replies, capsys):
    first, (prompt, schema) = refuse_then_resume(
        screen_config(tiny_config, **{SETTING: True}), prompts_sdf, stage_dir, stub_replies,
        "reasoning_extraction", answer(False))
    assert "write your reasoning first" in first[0] and "reasoning" in json.dumps(first[1])
    assert "your reasoning" not in prompt and "reasoning" not in json.dumps(schema)
    assert "For each one, give only your decision" in prompt
    records = judgments(stage_dir)
    assert len(records) == HAND_COUNT
    assert all(j["reasoning_dropped"] is True and "reasoning" not in j for j in records)
    printed = capsys.readouterr().out
    assert "0 batch(es) of round 0 sent without reasoning" in printed
    assert "1 batch(es) of round 0 sent without reasoning" in printed


def test_another_refusal_category_keeps_the_original_request(tiny_config, prompts_sdf, stage_dir, stub_replies):
    first, resumed = refuse_then_resume(
        screen_config(tiny_config, **{SETTING: True}), prompts_sdf, stage_dir, stub_replies, "bio", answer(True))
    assert resumed == first
    assert recorded_refusals(stage_dir) == []


def test_a_template_without_the_line_ends_the_run_naming_the_batch(
        tiny_config, prompts_sdf, stage_dir, stub_replies, tmp_path):
    prompts_directory = tmp_path / "edited_prompts"
    shutil.copytree(prompts_sdf, prompts_directory)
    config = screen_config(tiny_config, **{SETTING: True})
    stub_replies("", "refusal", "reasoning_extraction")
    with pytest.raises(SystemExit):
        run_layer.run(config, prompts_directory, stage_dir)
    template = prompts_directory / "layer1_screen.txt"
    template.write_text(template.read_text(encoding="utf-8").replace("Give a judgement", "Judge"), encoding="utf-8")
    sent = stub_replies(answer(False))
    with pytest.raises(SystemExit, match="screen_round0_batch0000"):
        run_layer.run(config, prompts_directory, stage_dir)
    assert sent == []


def test_the_extra_prompt_files_are_required_only_with_the_setting_on(tiny_config, prompts_sdf):
    extra = {"layer1_screen_wording_without_reasoning.txt", "layer1_screen_answer_schema_without_reasoning.json"}
    assert not extra & set(screen.required_prompt_files(screen_config(tiny_config), prompts_sdf))
    assert extra <= set(screen.required_prompt_files(screen_config(tiny_config, **{SETTING: True}), prompts_sdf))


@pytest.mark.parametrize("profile_folder", sorted(p.parent.name for p in (REPO_ROOT / "prompts").glob("sdf*/layer1_screen.txt")))
def test_each_profiles_wording_and_schema_drop_only_the_reasoning(profile_folder):
    folder = REPO_ROOT / "prompts" / profile_folder
    ((original, replacement),) = deal_constraints.parse_wording_file(
        (folder / "layer1_screen_wording_without_reasoning.txt").read_text(encoding="utf-8"), profile_folder)
    template = (folder / "layer1_screen.txt").read_text(encoding="utf-8")
    assert template.split("\n").count(original) == 1
    assert "reasoning" not in replacement
    schema = json.loads((folder / "layer1_screen_answer_schema.json").read_text(encoding="utf-8"))
    entry = schema["properties"]["specifications"]["items"]
    del entry["properties"]["reasoning"]
    entry["required"].remove("reasoning")
    assert schema == json.loads(
        (folder / "layer1_screen_answer_schema_without_reasoning.json").read_text(encoding="utf-8"))
