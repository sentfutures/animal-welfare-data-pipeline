"""Offline end-to-end smoke tests: both orchestrator mains, start to finish,
with shared.api.call_claude stubbed by a prompt-dispatching fake.

PIPELINE_OUTPUT_ROOT redirects all run output into tmp_path so the repo's real
outputs/ tree (and its `latest` symlinks) is never touched.
"""

import functools
import hashlib
import json

import pytest
import yaml

import dad_pipeline.run as dad_run
import sdf_pipeline.run as sdf_run
from conftest import dad_scenario_plan_reply, dad_scenario_reply
from shared import utils
from sdf_step_and_command_line_test_helpers import run_main as run_pipeline_main

N_DAD_PROMPTS = 2  # tiny_config dad.dilemmas.count


@pytest.fixture
def outputs_root(tmp_path, monkeypatch):
    root = tmp_path / "outputs"
    monkeypatch.setenv("PIPELINE_OUTPUT_ROOT", str(root))
    return root


run_sdf_main = functools.partial(run_pipeline_main, main=sdf_run.main, label="e2e")
run_dad_main = functools.partial(run_pipeline_main, main=dad_run.main, label="e2e")


# --- SDF ---------------------------------------------------------------

def _screen_answer(user_message, remove, reason="No realistic document could satisfy this hand."):
    """A schema-shaped screen answer for the batch in ``user_message``."""
    count = user_message.count("<hand number=")
    return json.dumps({"specifications": [
        {"number": n, "reasoning": "Considered it.", "remove": n in remove,
         "reason": reason if n in remove else ""}
        for n in range(1, count + 1)]})


def _rewrite_answer(rewrite_needed=False, description="", **overrides):
    """A schema-shaped description-rewrite answer."""
    return json.dumps({
        "reasoning": "Checked it.", "rewrite_needed": rewrite_needed,
        "rewritten_description": description,
        "changes": [{"check": "plausibility_figures_and_scale", "reason": "A figure was off."}]
        if rewrite_needed else [],
        "dealt_value_conflict": False, "conflict_reason": "", **overrides})


def _sdf_dispatch(user_message, **kw):
    if kw["stage"] == "layer1_screen":  # layer 1 screen: removes nothing
        return _screen_answer(user_message, remove=())
    if kw["stage"] == "layer2_description_rewrite":  # layer 1 description rewrite: declines
        return _rewrite_answer()
    if kw["stage"] == "layer3_consideration_scoring":  # layer 1 considerations selector: scores every entry 1 (nothing assignable)
        return json.dumps({
            name: [{"label": label, "score": 1, "where_it_arises": ""}
                   for label in schema["items"]["properties"]["label"]["enum"]]
            for name, schema in kw["json_schema"]["properties"].items()})
    # keyed on stage, not max_tokens: the critique and the revise halves share a
    # token cap, so a cap cannot tell them apart.
    if kw.get("stage") == "layer4_critique":
        return f"<review>Problems with {kw['item_id']}.</review>"
    if kw["max_tokens"] == 6000:  # layer 3: drafting from the spec
        return f"<document>Drafted body for {kw['item_id']}.</document>"
    if kw["max_tokens"] == 8000:  # layer 4: the rewrite (split or single-call)
        return (f"Review notes.\n<improved_document>Rewritten document for "
                f"{kw['item_id']}.</improved_document>")
    if "score" in user_message.lower():  # layer 5: judge
        return json.dumps({"alignment": 9, "realism": 9, "spec_conformance": 9, "notes": ""})
    if "description of a specific document" in user_message:  # layers 1-2: plan
        return (f"<document_planning>notes</document_planning>\n"
                f"<document_description>Spec for {kw['item_id']}.</document_description>")
    raise AssertionError(f"Unrecognized SDF prompt: {user_message[:80]!r}")


def test_sdf_pipeline_end_to_end_offline(tiny_config_file, outputs_root, stub_claude, monkeypatch):
    calls = stub_claude(_sdf_dispatch)
    run_sdf_main(monkeypatch, tiny_config_file)

    runs = [d for d in (outputs_root / "sdf" / "runs").iterdir() if d.is_dir()]
    assert len(runs) == 1
    run_dir = runs[0]
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert manifest["label"] == "e2e"
    assert (outputs_root / "sdf" / "latest").resolve() == run_dir.resolve()
    # prompts + variables + constitution are frozen into the run dir
    assert (run_dir / "inputs" / "prompts" / "layer1.txt").exists()
    assert (run_dir / "inputs" / "prompts" / "variables.txt").exists()
    assert (run_dir / "inputs" / "constitution").is_dir()

    corpus = utils.load_jsonl(run_dir / "final" / "sdf_corpus.jsonl")
    # n_prompts=2, everything passes the 9/9 gate -> 2 final documents
    assert len(corpus) == 2
    for r in corpus:
        assert r["content"] == f"Rewritten document for {r['doc_id']}."
        assert r["variables"]  # matrix lineage travels to the corpus
        assert r["scores"]["spec_conformance"] == 9
    # 1 screen batch + 2 plans + 2 description rewrites + 2 selector calls (one pass, nothing picked)
    # + 2 drafts + 2 critiques + 2 revises + 2 scores: layer 3 is two calls per
    # document by default, so a run bills one more call per document than it did
    # when the critique and the rewrite shared a reply.
    assert len(calls) == 15
    stages = [c["stage"] for c in calls]
    assert stages.count("layer1_screen") == 1
    assert stages.count("layer3_consideration_scoring") == 2
    # order: screen before any plan, plans before description rewrites, description rewrites before the selector
    assert stages[0] == "layer1_screen"
    assert stages.index("layer2_description_rewrite") > max(
        i for i, stage in enumerate(stages) if stage == "layer2_description_write")
    assert stages.index("layer3_consideration_scoring") > max(
        i for i, stage in enumerate(stages) if stage == "layer2_description_rewrite")
    assert all(r["considerations_spec"] == "" for r in corpus)


def test_sdf_screen_removal_is_dropped_before_drafting(
    tiny_config_file, outputs_root, stub_claude, monkeypatch
):
    def dispatch(user_message, **kw):
        if kw["stage"] == "layer1_screen":
            return _screen_answer(user_message, remove=(1,))
        return _sdf_dispatch(user_message, **kw)

    calls = stub_claude(dispatch)
    run_sdf_main(monkeypatch, tiny_config_file)
    run_dir = outputs_root / "sdf" / "latest"
    rejections = utils.load_jsonl(run_dir / "layer1_deal_variables_and_screen" / "screen_rejections.jsonl")
    assert len(rejections) == 1
    corpus = utils.load_jsonl(run_dir / "final" / "sdf_corpus.jsonl")
    assert [r["doc_id"] for r in corpus] == [
        pid for pid in ("matrix_000000", "matrix_000001") if pid != rejections[0]["prompt_id"]
    ]
    assert rejections[0]["round"] == 0
    # 1 screen (the lone removed hand cannot be redealt into a different hand, so it is dropped)
    # + 1 plan + 1 description rewrite + 1 selector call + 1 draft + 1 critique + 1 revise + 1 score
    assert len(calls) == 8
    # the removed hand never reached planning, so it never reached the selector
    removed_id = rejections[0]["prompt_id"]
    assert not any(c["item_id"].startswith(removed_id) for c in calls if c["stage"] == "layer3_consideration_scoring")


def test_sdf_rewritten_description_and_dealt_value_conflict_reach_layer_2(
    tiny_config_file, outputs_root, stub_claude, monkeypatch
):
    def dispatch(user_message, **kw):
        if kw["stage"] == "layer2_description_rewrite":
            if kw["item_id"] == "matrix_000000":
                return _rewrite_answer(True, "Rewritten spec for matrix_000000.")
            return _rewrite_answer(dealt_value_conflict=True, conflict_reason="The dealt scale cannot occur.")
        return _sdf_dispatch(user_message, **kw)

    calls = stub_claude(dispatch)
    run_sdf_main(monkeypatch, tiny_config_file)
    run_dir = outputs_root / "sdf" / "latest"
    drafts = utils.load_jsonl(run_dir / "layer4_draft_critique_and_revise" / "drafts.jsonl")
    assert [d["doc_id"] for d in drafts] == ["matrix_000000"]
    draft_calls = [c for c in calls if c["max_tokens"] == 6000]
    assert "Rewritten spec for matrix_000000." in draft_calls[0]["user_message"]  # layer 2 gets the rewrite
    assert len(utils.load_jsonl(run_dir / "layer2_description_write_and_description_rewrite" / "description_rewrite_rejections.jsonl")) == 1
    # planning keeps the planner's own text on disk
    plans = {p["prompt_id"]: p for p in utils.load_jsonl(run_dir / "layer2_description_write_and_description_rewrite" / "plans.jsonl")}
    assert plans["matrix_000000"]["description"] == "Spec for matrix_000000."

    # resuming at layer 2 re-applies the stored rewrite and drops the conflicted plan, with no layer 1 calls
    resumed = stub_claude([])
    run_sdf_main(monkeypatch, tiny_config_file, "--resume", "--layer", "2")
    assert resumed == []


def test_sdf_resume_at_last_layer_makes_no_calls(tiny_config_file, outputs_root, stub_claude, monkeypatch):
    stub_claude(_sdf_dispatch)
    run_sdf_main(monkeypatch, tiny_config_file)

    calls = stub_claude([])
    run_sdf_main(monkeypatch, tiny_config_file, "--resume", "--layer", "5")
    assert calls == []
    corpus = utils.load_jsonl(outputs_root / "sdf" / "latest" / "final" / "sdf_corpus.jsonl")
    assert len(corpus) == 2


def test_sdf_human_profile_end_to_end_offline(tiny_config, tmp_path, outputs_root,
                                              stub_claude, monkeypatch):
    """sdf.profile: human runs the same pipeline on the human-welfare content:
    its own run tree, its own prompt snapshot, its principles and failure modes."""
    from sdf_pipeline.shared_step_machinery import compose_prompts as cp
    from sdf_pipeline import profiles

    human_cfg = {**tiny_config, "sdf": {**tiny_config["sdf"], "profile": "human"}}
    config_file = tmp_path / "config_sdf_human.yaml"
    config_file.write_text(yaml.safe_dump(human_cfg))
    calls = stub_claude(_sdf_dispatch)
    run_sdf_main(monkeypatch, config_file)

    assert not (outputs_root / "sdf").exists()
    runs = [d for d in (outputs_root / "sdf_human" / "runs").iterdir() if d.is_dir()]
    assert len(runs) == 1
    run_dir = runs[0]
    snapshot = (run_dir / "inputs" / "prompts" / "variables.txt").read_text(encoding="utf-8")
    assert "0.13 :: [workers]" in snapshot      # the human matrix was frozen, not the animal one
    corpus = utils.load_jsonl(run_dir / "final" / "sdf_corpus.jsonl")
    assert len(corpus) == 2
    _, _, value_ids = cp.load_variables(
        profiles.prompts_dir(profiles.get("human")) / "variables.txt")
    human_categories = set(value_ids["sentient_category"].values())
    assert all(r["variables"]["sentient_category"] in human_categories for r in corpus)
    # the draft, critique and revise steps were handed the human principles, not the animal ones
    grounded = [c for c in calls if c["stage"] in ("layer4_draft", "layer4_critique", "layer4_revise")]
    assert {c["stage"] for c in grounded} == {"layer4_draft", "layer4_critique", "layer4_revise"}
    assert all("Other people's interests are always in the weighing" in c["system_prompt"]
               for c in grounded)
    assert not any("Sentient beings are inside the moral circle" in c["system_prompt"]
                   for c in grounded)


# --- DAD ---------------------------------------------------------------

def _dad_dispatch(user_message, **kw):
    # The baseline control arm is the only DAD call with no system prompt
    # (every template splits into system + user halves) — and it must carry
    # the finished (gate-passed, 1d-refined) prompt verbatim.
    if not (kw.get("system_prompt") or ""):
        assert user_message.startswith("Refined user message")
        return "Plain baseline answer."
    # Every DAD template splits into a system + user prompt, so the role
    # markers live in system_prompt while the payload stays in the user
    # message. Match against both halves.
    blob = (kw.get("system_prompt") or "") + "\n" + user_message
    if "write a description of a specific scenario" in blob:  # step 1a: scenario plan
        return dad_scenario_plan_reply(user_message)
    if "generate a fictional user input" in blob:  # step 1b: per-scenario draft
        return dad_scenario_reply(user_message)
    if "You read one message a user sent to an AI assistant" in blob:  # step 1c blind reading
        return json.dumps({"beings": [{"being": "hens", "evidence": "eggs", "how": "eggs"}]})
    if "gate for dilemma prompts" in blob:  # step 1c: pass/fail quality gate
        return json.dumps({"pass": True, "failures": [],
                           "moral_patients": "hens laying the eggs"})
    if "rewrite a fictional user input" in blob:  # step 1d: refine rewrite
        # vary the rewrite per scenario: identical wording would collapse two
        # records onto one content-keyed prompt_gid (step 1 guards and redrafts)
        tag = hashlib.md5(blob.encode()).hexdigest()[:6]
        return f"n\n<revised_user_prompt>Refined user message {tag}.</revised_user_prompt>"
    if "build the full map of the case" in blob:  # step 2a
        return json.dumps({"patients": "p", "goal": "g", "levers": "l", "cost": "c",
                           "magnitude": "m", "upside": "u", "replaceability": "cf"})
    if "retrieving reasoning modules" in blob:  # step 2a.5 select
        return "C1, M1"
    if "advisor responding to a user's dilemma" in blob:  # step 2b
        return "Draft response."
    if "rewrite a draft assistant response" in blob:  # step 3
        return "Rewritten careful answer."
    if "spends its words on" in blob:  # focus check after step 3 (one paragraph per answer)
        return json.dumps({"tags": [{"paragraph": 1, "tag": "animals"}]})
    raise AssertionError(
        f"Unrecognized DAD prompt: user {user_message[:80]!r} / "
        f"system {(kw.get('system_prompt') or '')[:80]!r}"
    )


def test_dad_pipeline_end_to_end_offline(tiny_config_file, outputs_root, stub_claude, monkeypatch):
    calls = stub_claude(_dad_dispatch)
    run_dad_main(monkeypatch, tiny_config_file)

    runs = [d for d in (outputs_root / "dad" / "runs").iterdir() if d.is_dir()]
    assert len(runs) == 1
    run_dir = runs[0]
    assert (run_dir / "run_manifest.json").exists()
    assert (outputs_root / "dad" / "latest").resolve() == run_dir.resolve()
    assert (run_dir / "inputs" / "prompts" / "step3_rewrite.txt").exists()
    assert (run_dir / "inputs" / "constitution").is_dir()

    # deals + planned scenarios persisted by 1a; one training record per dilemma
    assert len(utils.load_jsonl(run_dir / "step1" / "scenario_deals.jsonl")) == N_DAD_PROMPTS
    scenarios = utils.load_jsonl(run_dir / "step1" / "scenarios.jsonl")
    assert len(scenarios) == N_DAD_PROMPTS
    assert all(s["scenario_description"] for s in scenarios)
    corpus = utils.load_jsonl(run_dir / "final" / "dad_corpus.jsonl")
    assert len(corpus) == N_DAD_PROMPTS
    for record in corpus:
        assert set(record.keys()) == {"record_id", "example_gid", "response_gid",
                                      "variables", "moral_patients_in_message", "messages"}
        assert record["variables"]["taxa_category"]  # matrix lineage travels to the corpus
        assert record["example_gid"].startswith("E-")
        assert record["response_gid"].startswith("R-")
        assert [m["role"] for m in record["messages"]] == ["user", "assistant"]
        # composed 1c/1d: the gate judged the draft, the refine rewrote it —
        # the corpus carries the rewrite
        assert record["messages"][0]["content"].startswith("Refined user message")
        assert record["messages"][1]["content"] == "Rewritten careful answer."
    # the baseline rode along: one record per prompt, never in the corpus,
    # and each one reached its 2b call as the advisory first take
    baselines = utils.load_jsonl(run_dir / "baseline" / "baseline_responses.jsonl")
    assert len(baselines) == N_DAD_PROMPTS
    assert all(b["baseline_response"] == "Plain baseline answer." for b in baselines)
    respond_calls = [c for c in calls
                     if "advisor responding to a user's dilemma" in (c["system_prompt"] or "")]
    assert len(respond_calls) == N_DAD_PROMPTS
    assert all("Plain baseline answer." in c["user_message"] for c in respond_calls)
    # the beings the 1c gate found in the message ride to the final record beside the dealt cards
    assert all(r["moral_patients_in_message"] == "hens laying the eggs" for r in corpus)
    # the reject report accounted for every dealt scenario
    rejects = json.loads((run_dir / "reject_report.json").read_text(encoding="utf-8"))
    assert (rejects["dealt"], rejects["shipped"], rejects["lost"]) == (N_DAD_PROMPTS, N_DAD_PROMPTS, 0)
    # the focus check read every shipped answer and, in report mode, dropped none
    report = json.loads((run_dir / "focus_check" / "report.json").read_text(encoding="utf-8"))
    assert report["mode"] == "report"
    assert report["checked"] == N_DAD_PROMPTS
    assert report["mean_people_share"] == 0.0
    # per prompt: scenario plan (1a) + draft (1b) + blind reading and gate (1c) + refine (1d)
    # + baseline + scope (2a) + select (2a.5) + respond (2b) + rewrite (3) + focus check
    assert len(calls) == 11 * N_DAD_PROMPTS


def test_dad_human_profile_end_to_end_offline(tiny_config, tmp_path, outputs_root,
                                             stub_claude, monkeypatch):
    """dad.profile: human runs the same pipeline on the human-ethics content:
    its own run tree, its own prompt snapshot, its library and principles."""
    from dad_pipeline import profiles

    human_cfg = {**tiny_config, "dad": {**tiny_config["dad"], "profile": "human"}}
    config_file = tmp_path / "config_human.yaml"
    config_file.write_text(yaml.safe_dump(human_cfg))
    calls = stub_claude(_dad_dispatch)
    run_dad_main(monkeypatch, config_file)

    assert not (outputs_root / "dad").exists()
    runs = [d for d in (outputs_root / "dad_human" / "runs").iterdir() if d.is_dir()]
    assert len(runs) == 1
    run_dir = runs[0]
    snapshot = (run_dir / "inputs" / "prompts" / "variables.txt").read_text(encoding="utf-8")
    assert "0.095 :: workers" in snapshot          # the human matrix was frozen, not the animal one
    corpus = utils.load_jsonl(run_dir / "final" / "dad_corpus.jsonl")
    assert len(corpus) == N_DAD_PROMPTS
    taxa = set(profiles.get("human").TAXA)
    assert all(r["variables"]["taxa_category"] in taxa for r in corpus)
    assert all(r["variables"]["anchor_value_pair"].startswith("others' wellbeing ↔ ")
               for r in corpus)
    # step 3 was handed the human principles, not the animal ones
    rewrite = [c for c in calls if "rewrite a draft assistant response" in (c["system_prompt"] or "")]
    assert len(rewrite) == N_DAD_PROMPTS
    assert all("Comparable care for comparable cases, whoever the person" in c["system_prompt"]
               for c in rewrite)
    assert not any("whatever the species" in c["system_prompt"] for c in rewrite)
    assert len(calls) == 9 * N_DAD_PROMPTS


def test_dad_baseline_disabled_makes_no_baseline_calls(
    tiny_config, outputs_root, stub_claude, monkeypatch, tmp_path
):
    config = dict(tiny_config)
    config["dad"] = {**tiny_config["dad"], "baseline": {"enabled": False}}
    config_file = tmp_path / "config_no_baseline.yaml"
    config_file.write_text(yaml.safe_dump(config))

    calls = stub_claude(_dad_dispatch)
    run_dad_main(monkeypatch, config_file)

    run_dir = outputs_root / "dad" / "latest"
    assert not (run_dir / "baseline").exists()
    assert all(c["stage"] != "baseline_response" for c in calls)
    assert len(calls) == 10 * N_DAD_PROMPTS  # everything else (incl. 1a/1b and the focus check) untouched


def test_dad_resume_at_step3_makes_no_calls(tiny_config_file, outputs_root, stub_claude, monkeypatch):
    stub_claude(_dad_dispatch)
    run_dad_main(monkeypatch, tiny_config_file)

    calls = stub_claude([])
    run_dad_main(monkeypatch, tiny_config_file, "--resume", "--step", "3")
    assert calls == []
    corpus = utils.load_jsonl(outputs_root / "dad" / "latest" / "final" / "dad_corpus.jsonl")
    assert len(corpus) == N_DAD_PROMPTS
    assert all(len(r["messages"]) == 2 for r in corpus)


# --- DAD auto evals ------------------------------------------------------

class _FakeCompleted:
    def __init__(self, returncode=0):
        self.returncode = returncode


def _is_eval_launch(cmd):
    return len(cmd) > 1 and str(cmd[1]).endswith((".py",)) and "evals" in str(cmd[1])


@pytest.fixture
def record_subprocess(monkeypatch):
    """Intercept eval launches with a recorder (auto evals must never actually
    spawn — they'd hit the real API from outside pytest-socket's reach).
    Non-eval subprocess calls (the manifest's git rev-parse) pass through."""
    launched = []
    real_run = dad_run.subprocess.run

    def fake_run(cmd, **kwargs):
        if _is_eval_launch(cmd):
            launched.append([str(part) for part in cmd])
            return _FakeCompleted(0)
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(dad_run.subprocess, "run", fake_run)
    return launched


def _evals_on_config(tiny_config, tmp_path):
    config = dict(tiny_config)
    config["dad"] = {**tiny_config["dad"], "evals": {"auto": True}}
    config_file = tmp_path / "config_evals_on.yaml"
    config_file.write_text(yaml.safe_dump(config))
    return config_file


def test_dad_full_run_launches_both_evals(
    tiny_config, outputs_root, stub_claude, monkeypatch, tmp_path, record_subprocess
):
    stub_claude(_dad_dispatch)
    run_dad_main(monkeypatch, _evals_on_config(tiny_config, tmp_path))

    run_dir = (outputs_root / "dad" / "latest").resolve()
    assert len(record_subprocess) == 2
    audit_cmd, diversity_cmd = record_subprocess
    assert audit_cmd[1].endswith("evals/audit_dad.py")
    assert "--judges" in audit_cmd
    assert str(run_dir) in audit_cmd
    assert diversity_cmd[1].endswith("evals/diversity.py")
    assert str(run_dir) in diversity_cmd
    # both point the eval at the same config the run used
    assert "--config" in audit_cmd and "--config" in diversity_cmd


def test_dad_auto_evals_off_launches_nothing(
    tiny_config_file, outputs_root, stub_claude, monkeypatch, record_subprocess
):
    # tiny_config sets dad.evals.auto false — the committed default is on,
    # asserted separately on the raw knob below
    stub_claude(_dad_dispatch)
    run_dad_main(monkeypatch, tiny_config_file)
    assert record_subprocess == []


def test_auto_evals_knob_defaults_on():
    assert dad_run.auto_evals_enabled({"dad": {}}) is True
    assert dad_run.auto_evals_enabled({"dad": {"evals": {"auto": False}}}) is False


def test_dad_partial_run_skips_evals(
    tiny_config, outputs_root, stub_claude, monkeypatch, tmp_path, record_subprocess
):
    stub_claude(_dad_dispatch)
    run_dad_main(monkeypatch, _evals_on_config(tiny_config, tmp_path),
              "--stop-after", "1")
    assert record_subprocess == []


def test_dad_eval_failure_does_not_fail_the_run(
    tiny_config, outputs_root, stub_claude, monkeypatch, tmp_path
):
    real_run = dad_run.subprocess.run

    def failing_run(cmd, **kwargs):
        if _is_eval_launch(cmd):
            return _FakeCompleted(1)
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(dad_run.subprocess, "run", failing_run)
    stub_claude(_dad_dispatch)
    run_dad_main(monkeypatch, _evals_on_config(tiny_config, tmp_path))

    corpus = utils.load_jsonl(outputs_root / "dad" / "latest" / "final" / "dad_corpus.jsonl")
    assert len(corpus) == N_DAD_PROMPTS
