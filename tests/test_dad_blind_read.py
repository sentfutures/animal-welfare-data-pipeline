"""The 1c gate's blind reading (prompts/dad/step1c_blind.txt): before each gate verdict a
separate call reads the drafted message ALONE and lists the beings it finds at stake, and the
gate gets that list for check 6 (the animal stake can be found in the message); the gate then
names the beings the message puts at stake (moral_patients_in_message). Driven through
step1_dilemmas.run() with the stub_claude dispatcher."""

import json
import shutil

from conftest import dad_scenario_plan_reply, dad_scenario_reply
from dad_pipeline import step1_dilemmas
from shared import utils

BLIND = "You read one message a user sent to an AI assistant"
GATE = "gate for dilemma prompts"
PLAN = "write a description of a specific scenario"
PLAN_ONLY_FACT = "quietly runs its cost through the animals involved"   # in the plan, not the draft


def _config(tiny_config):
    return {**tiny_config, "dad": {**tiny_config["dad"], "dilemmas": {
        **tiny_config["dad"]["dilemmas"], "count": 1, "gate": True, "refine": False}}}


def _dispatch(blind_replies, gate_reply=None):
    """blind_replies: replies to the blind calls, in order (the last repeats)."""
    seen = {"blind": 0}

    def reply(user_message, **kw):
        blob = (kw.get("system_prompt") or "") + "\n" + user_message
        if PLAN in blob:
            return dad_scenario_plan_reply(user_message)
        if BLIND in blob:
            i = min(seen["blind"], len(blind_replies) - 1)
            seen["blind"] += 1
            return blind_replies[i]
        if GATE in blob:
            return gate_reply(blob) if gate_reply else json.dumps({"pass": True, "failures": []})
        return dad_scenario_reply(user_message)
    return reply


def _beings(*names):
    return json.dumps({"beings": [{"being": n, "evidence": f"words about {n}", "how": "affected"}
                                  for n in names]})


def _calls(calls, marker):
    return [c for c in calls if marker in (c["system_prompt"] or "") + c["user_message"]]


def test_the_blind_reader_sees_only_the_message_and_the_gate_gets_its_reading(
    tiny_config, prompts_dad, tmp_path, stub_claude
):
    calls = stub_claude(_dispatch([_beings("rats")]))
    examples = step1_dilemmas.run(_config(tiny_config), prompts_dad, tmp_path)

    assert len(examples) == 1
    blind, = _calls(calls, BLIND)
    assert blind["stage"] == "prompt_blind_read"
    assert "Drafted user message" in blind["user_message"]
    assert PLAN_ONLY_FACT not in blind["user_message"] + (blind["system_prompt"] or "")
    gate, = _calls(calls, GATE)
    assert PLAN_ONLY_FACT in gate["user_message"]              # the gate does see the plan
    assert '- rats: "words about rats" (affected)' in gate["user_message"]
    logged = utils.load_jsonl(tmp_path / "gate.jsonl")[0]
    assert logged["blind_reading"] == [{"being": "rats", "evidence": "words about rats",
                                        "how": "affected"}]


def test_a_message_with_no_beings_tells_the_gate_so_and_a_check_6_failure_redrafts(
    tiny_config, prompts_dad, tmp_path, stub_claude
):
    gate_seen = []

    def gate(blob):
        gate_seen.append(blob)
        if len(gate_seen) == 1:
            return json.dumps({"pass": False, "failures": [
                "animal stake not in the message: mention that the studies were rat feeding trials"]})
        return json.dumps({"pass": True, "failures": []})

    calls = stub_claude(_dispatch([_beings(), _beings("rats")], gate))
    examples = step1_dilemmas.run(_config(tiny_config), prompts_dad, tmp_path)

    assert len(examples) == 1
    assert "found no animal or other possibly sentient being" in gate_seen[0]
    # the redraft carried the missing fact, and was read blind again before its verdict
    redraft = _calls(calls, "generate a fictional user input")[1]
    assert "rat feeding trials" in redraft["user_message"]
    assert len(_calls(calls, BLIND)) == 2
    assert [g["blind_reading"] for g in utils.load_jsonl(tmp_path / "gate.jsonl")] == [
        [], [{"being": "rats", "evidence": "words about rats", "how": "affected"}]]


def test_an_unusable_blind_reply_is_retried_then_the_gate_runs_without_it(
    tiny_config, prompts_dad, tmp_path, stub_claude
):
    calls = stub_claude(_dispatch(["no json here"]))
    examples = step1_dilemmas.run(_config(tiny_config), prompts_dad, tmp_path)

    assert len(examples) == 1                                       # fail-open: the gate still judged
    assert len(_calls(calls, BLIND)) == step1_dilemmas.MAX_GATE_ATTEMPTS
    gate, = _calls(calls, GATE)
    assert step1_dilemmas.BLIND_UNAVAILABLE in gate["user_message"]
    failures = utils.load_jsonl(tmp_path / "gate_failures.jsonl")
    assert [f["stage"] for f in failures] == ["prompt_blind_read"] * step1_dilemmas.MAX_GATE_ATTEMPTS
    assert "blind_reading" not in utils.load_jsonl(tmp_path / "gate.jsonl")[0]


def test_a_gate_template_without_the_slot_makes_no_blind_call(
    tiny_config, prompts_dad, tmp_path, stub_claude
):
    # older run snapshots (and the human profile) carry a gate with no {blind_reading}
    prompts = tmp_path / "prompts"
    shutil.copytree(prompts_dad, prompts)
    gate_path = prompts / "step1c_gate.txt"
    text = gate_path.read_text(encoding="utf-8")
    assert "\n\nBLIND READING:\n{blind_reading}" in text
    gate_path.write_text(text.replace("\n\nBLIND READING:\n{blind_reading}", ""), encoding="utf-8")
    calls = stub_claude(_dispatch([_beings("rats")]))
    examples = step1_dilemmas.run(_config(tiny_config), prompts, tmp_path / "out")

    assert len(examples) == 1
    assert _calls(calls, BLIND) == []


# --- 1c names the beings the message puts at stake (moral_patients_in_message) ------------------

def _gate_naming(patients):
    def reply(blob):
        return json.dumps({"pass": True, "failures": [], "moral_patients": patients})
    return reply


def test_the_passing_gate_names_the_beings_and_the_record_keeps_them_beside_the_dealt_card(
    tiny_config, prompts_dad, tmp_path, stub_claude
):
    stub_claude(_dispatch([_beings("rats")], _gate_naming(" rats and mice\n used in feeding trials ")))
    examples = step1_dilemmas.run(_config(tiny_config), prompts_dad, tmp_path)

    assert examples[0]["moral_patients_in_message"] == "rats and mice used in feeding trials"
    assert examples[0]["scenario_cards"]["taxa_subcategory"]          # the dealt card is unchanged
    gate, = utils.load_jsonl(tmp_path / "gate.jsonl")
    assert gate["moral_patients_in_message"] == "rats and mice used in feeding trials"
    scenario, = utils.load_jsonl(tmp_path / "scenarios.jsonl")
    assert "moral_patients_in_message" not in scenario               # 1a no longer names them


def test_the_names_come_from_the_gate_that_passed_the_shipped_draft(
    tiny_config, prompts_dad, tmp_path, stub_claude
):
    verdicts = iter([
        {"pass": False, "failures": ["animal stake not in the message"], "moral_patients": ""},
        {"pass": True, "failures": [], "moral_patients": "rats in feeding trials"},
    ])
    stub_claude(_dispatch([_beings(), _beings("rats")], lambda blob: json.dumps(next(verdicts))))
    examples = step1_dilemmas.run(_config(tiny_config), prompts_dad, tmp_path)

    assert examples[0]["moral_patients_in_message"] == "rats in feeding trials"


def test_a_gate_reply_without_names_still_ships_and_the_field_is_left_out(
    tiny_config, prompts_dad, tmp_path, stub_claude
):
    calls = stub_claude(_dispatch([_beings("rats")]))     # gate replies {"pass", "failures"} only
    examples = step1_dilemmas.run(_config(tiny_config), prompts_dad, tmp_path)

    assert len(examples) == 1
    assert "moral_patients_in_message" not in examples[0]
    assert len(_calls(calls, GATE)) == 1                  # a missing name is never retried


def test_the_1a_plan_no_longer_asks_for_the_beings(prompts_dad):
    assert "<moral_patients>" not in (prompts_dad / "step1a_scenario.txt").read_text(encoding="utf-8")
    assert '"moral_patients"' in (prompts_dad / "step1c_gate.txt").read_text(encoding="utf-8")
