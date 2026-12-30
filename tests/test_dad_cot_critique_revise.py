"""The critique-then-revise stage (dad_pipeline/cot/critique_revise.py): two
separate calls per record — a read-only critique, then a revise call that
takes the critique back in — over records that already carry a
<deliberation> from dad_pipeline/cot/posthoc.py.
"""

import json
import sys

import pytest

from dad_pipeline.cot import critique_revise as m
from shared import utils
from test_dad_steps import _sysuser

CRITIQUE_TEXT = "NECESSITY: none\nTICS: none\nSPEC-VOICE: none"
TAGGED_REVISION = "<deliberation>\nRevised, tighter.\n</deliberation>"


def _corpus_record(rid="rec-1", deliberation="Original deliberation.", response="Shipped answer."):
    return {
        "record_id": rid,
        "example_gid": "E-0001",
        "response_gid": "R-0007",
        "variables": {"domain": ["farming"]},
        "messages": [
            {"role": "user", "content": "User dilemma text."},
            {"role": "assistant", "deliberation": deliberation, "content": response},
        ],
    }


class TestModelResolution:
    def test_defaults_to_sonnet_5(self, tiny_config):
        assert m._model(tiny_config, None, "critique_model") == m.DEFAULT_MODEL
        assert m._model(tiny_config, None, "revise_model") == m.DEFAULT_MODEL

    def test_config_knob_and_cli_override(self, tiny_config):
        config = dict(tiny_config)
        config["dad"] = {**tiny_config["dad"], "cot": {"critique_model": "claude-haiku-4-5"}}
        assert m._model(config, None, "critique_model") == "claude-haiku-4-5"
        assert m._model(config, "claude-opus-5", "critique_model") == "claude-opus-5"


class TestRun:
    def test_happy_path_critiques_then_revises_and_keeps_response_verbatim(
        self, tiny_config, prompts_dad, tmp_path, stub_claude
    ):
        calls = stub_claude([CRITIQUE_TEXT, TAGGED_REVISION])
        final = m.run(
            tiny_config, prompts_dad, tmp_path / "revisions", tmp_path / "final",
            [_corpus_record()]
        )

        assert len(final) == 1
        assistant = final[0]["messages"][1]
        assert list(assistant) == ["role", "deliberation", "content"]
        assert assistant["deliberation"] == "Revised, tighter."
        assert assistant["content"] == "Shipped answer."  # response never touched

        # call 1: critique sees the original deliberation, nothing of a critique yet
        assert "Original deliberation." in calls[0]["user_message"]
        assert "ORIGINAL DELIBERATION:" not in _sysuser(calls[0]["user_message"], calls[0])
        # call 2: revise sees both the original deliberation and the critique
        blob = _sysuser(calls[1]["user_message"], calls[1])
        assert "Original deliberation." in blob
        assert CRITIQUE_TEXT in blob

        stored = utils.load_jsonl(tmp_path / "revisions" / "revisions.jsonl")
        assert stored[0]["critique"] == CRITIQUE_TEXT
        assert stored[0]["revised_deliberation"] == "Revised, tighter."
        assert stored[0]["original_deliberation"] == "Original deliberation."

    def test_record_without_a_deliberation_is_refused_loudly(
        self, tiny_config, prompts_dad, tmp_path, stub_claude
    ):
        stub_claude([CRITIQUE_TEXT, TAGGED_REVISION])
        record = _corpus_record()
        del record["messages"][1]["deliberation"]
        with pytest.raises(ValueError, match="no deliberation to critique"):
            m.run(tiny_config, prompts_dad, tmp_path / "revisions", tmp_path / "final", [record])

    def test_malformed_revision_is_skipped_without_checkpoint_and_logged(
        self, tiny_config, prompts_dad, tmp_path, stub_claude
    ):
        stub_claude([CRITIQUE_TEXT, "A fluent reply with no deliberation tag."])
        final = m.run(
            tiny_config, prompts_dad, tmp_path / "revisions", tmp_path / "final", [_corpus_record()]
        )
        assert final == []
        failures = utils.load_jsonl(tmp_path / "revisions" / "revision_failures.jsonl")
        assert len(failures) == 1
        assert failures[0]["record_id"] == "rec-1"
        assert "deliberation" in failures[0]["reason"]

    def test_resume_retries_only_the_unfinished_record(
        self, tiny_config, prompts_dad, tmp_path, stub_claude
    ):
        records = [_corpus_record("rec-good", "Keep this one."),
                   _corpus_record("rec-bad", "Drop this one.")]

        def dispatch(user_message, **kw):
            blob = _sysuser(user_message, kw)
            if "ORIGINAL DELIBERATION:" not in blob:
                return CRITIQUE_TEXT  # every critique call succeeds
            if "Keep this one." in blob:
                return TAGGED_REVISION
            return "No tag here."

        stub_claude(dispatch)
        final = m.run(tiny_config, prompts_dad, tmp_path / "revisions", tmp_path / "final", records)
        assert [r["record_id"] for r in final] == ["rec-good"]

        calls = stub_claude([CRITIQUE_TEXT, TAGGED_REVISION])
        final = m.run(tiny_config, prompts_dad, tmp_path / "revisions", tmp_path / "final", records)
        assert len(calls) == 2  # only rec-bad's critique + revise, not rec-good's
        assert sorted(r["record_id"] for r in final) == ["rec-bad", "rec-good"]

    def test_critique_model_override_reaches_the_first_call_only(
        self, tiny_config, prompts_dad, tmp_path, stub_claude
    ):
        calls = stub_claude([CRITIQUE_TEXT, TAGGED_REVISION])
        m.run(
            tiny_config, prompts_dad, tmp_path / "revisions", tmp_path / "final",
            [_corpus_record()], critique_model="claude-opus-5"
        )
        assert calls[0]["model"] == "claude-opus-5"
        assert calls[1]["model"] == m.DEFAULT_MODEL

    def test_a_refused_critique_is_skipped_before_the_revise_call_and_retried_on_resume(
        self, tiny_config, prompts_dad, tmp_path, stub_claude
    ):
        # a refused critique is empty; revise.txt tells the reviser to leave
        # unflagged material as it was, so letting it through would checkpoint
        # the record as revised without it ever being critiqued
        calls = stub_claude([("", "refusal")])
        final = m.run(
            tiny_config, prompts_dad, tmp_path / "revisions", tmp_path / "final",
            [_corpus_record()]
        )
        assert final == []
        assert len(calls) == 1  # no revise call, no second bill, on a dead critique
        failures = utils.load_jsonl(tmp_path / "revisions" / "revision_failures.jsonl")
        assert failures[0]["record_id"] == "rec-1"
        assert "critique" in failures[0]["reason"]

        # resume: the record was not checkpointed, so it is retried in full
        calls = stub_claude([CRITIQUE_TEXT, TAGGED_REVISION])
        final = m.run(
            tiny_config, prompts_dad, tmp_path / "revisions", tmp_path / "final",
            [_corpus_record()]
        )
        assert len(calls) == 2
        assert final[0]["messages"][1]["deliberation"] == "Revised, tighter."

    def test_a_truncated_critique_gets_one_doubled_budget_retry(
        self, tiny_config, prompts_dad, tmp_path, stub_claude
    ):
        calls = stub_claude([("half a critique", "max_tokens"),
                             CRITIQUE_TEXT, TAGGED_REVISION])
        final = m.run(
            tiny_config, prompts_dad, tmp_path / "revisions", tmp_path / "final",
            [_corpus_record()]
        )
        assert calls[0]["max_tokens"] == 3000
        assert calls[1]["max_tokens"] == 6000
        assert len(final) == 1


def test_main_records_a_profile_override_in_the_manifest(
    monkeypatch, tiny_config_file, tmp_path, stub_claude
):
    # same rule as posthoc (see TestProfileForLife there): the config snapshot
    # alone cannot reconstruct a --profile override, so the manifest must
    corpus = tmp_path / "dad_corpus.jsonl"
    corpus.write_text(json.dumps(_corpus_record()) + "\n")
    monkeypatch.setenv("PIPELINE_OUTPUT_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setattr(sys, "argv", ["critique_revise.py", "--input", str(corpus),
                                      "--config", str(tiny_config_file),
                                      "--profile", "human_welfare"])
    stub_claude([CRITIQUE_TEXT, TAGGED_REVISION])
    m.main()
    runs = sorted((tmp_path / "outputs" / "dad_cot_revise" / "runs").iterdir())
    manifest = json.loads((runs[-1] / "run_manifest.json").read_text())
    assert manifest["profile"] == "human_welfare"
