"""The post-hoc deliberation stage (dad_pipeline/cot/posthoc.py): backfills a
<deliberation> trace onto each record of an already-finished DAD corpus, in
one call per record, without touching the shipped response text. This is the
only chain-of-thought arm in the pipeline — the earlier in-line arm (2b/step-3
writing a trace live during generation) was removed in favor of this one.
"""

import json
import sys

import pytest

from dad_pipeline import cot
from dad_pipeline.cot import posthoc as cot_posthoc
from shared import utils
from test_dad_steps import _sysuser

TAGGED = "<deliberation>\nWorked through it.\n</deliberation>"


def _corpus_record(rid="rec-1", response="Final shipped answer."):
    return {
        "record_id": rid,
        "example_gid": "E-0001",
        "response_gid": "R-0007",
        "variables": {"domain": ["farming"]},
        "messages": [
            {"role": "user", "content": "User dilemma text."},
            {"role": "assistant", "content": response},
        ],
    }


class TestCotHelpers:
    def test_extract_deliberation_reads_the_tag_alone(self):
        assert cot.extract_deliberation(
            "<deliberation>think</deliberation>") == "think"
        # no trailing response is required — the teacher is asked for the
        # tag alone, since the response is already fixed
        assert cot.extract_deliberation(
            "<deliberation>think</deliberation>\n") == "think"

    @pytest.mark.parametrize("bad", [
        "no tags at all",
        "<deliberation>unclosed, then nothing",
        "<deliberation></deliberation>",
        "</deliberation>before<deliberation>after",
    ], ids=["untagged", "unclosed", "empty", "reversed"])
    def test_extract_deliberation_unusable_shapes_return_none(self, bad):
        assert cot.extract_deliberation(bad) is None

class TestSplitMessages:
    def test_rejects_a_record_that_is_not_a_plain_user_assistant_pair(self):
        with pytest.raises(ValueError, match="not a plain"):
            cot_posthoc._split_messages({"record_id": "x", "messages": [
                {"role": "user", "content": "hi"}]})


class TestTeacherModel:
    def test_defaults_to_sonnet_5(self, tiny_config):
        assert cot_posthoc._teacher_model(tiny_config, None) == cot_posthoc.DEFAULT_TEACHER_MODEL

    def test_cli_override_wins_over_config(self, tiny_config):
        config = dict(tiny_config)
        config["dad"] = {**tiny_config["dad"], "cot": {"posthoc_model": "claude-haiku-4-5"}}
        assert cot_posthoc._teacher_model(config, "claude-opus-5") == "claude-opus-5"

    def test_config_knob_used_when_no_cli_override(self, tiny_config):
        config = dict(tiny_config)
        config["dad"] = {**tiny_config["dad"], "cot": {"posthoc_model": "claude-haiku-4-5"}}
        assert cot_posthoc._teacher_model(config, None) == "claude-haiku-4-5"


class TestRun:
    def test_happy_path_backfills_deliberation_and_preserves_the_response_verbatim(
        self, tiny_config, prompts_dad, tmp_path, stub_claude
    ):
        calls = stub_claude([TAGGED])
        final = cot_posthoc.run(
            tiny_config, prompts_dad, tmp_path / "delib", tmp_path / "final", [_corpus_record()]
        )

        assert len(final) == 1
        assert final[0]["record_id"] == "rec-1"
        assert final[0]["example_gid"] == "E-0001"
        assert final[0]["variables"] == {"domain": ["farming"]}
        assistant = final[0]["messages"][1]
        assert list(assistant) == ["role", "deliberation", "content"]
        assert assistant["deliberation"] == "Worked through it."
        # the shipped response text is never touched
        assert assistant["content"] == "Final shipped answer."
        assert final[0]["messages"][0] == {"role": "user", "content": "User dilemma text."}

        # the teacher call carries the case, the fixed response, and the
        # principles — and defaults to the probed teacher model
        blob = _sysuser(calls[0]["user_message"], calls[0])
        assert "USER: User dilemma text." in blob
        assert "RESPONSE: Final shipped answer." in blob
        assert calls[0]["model"] == cot_posthoc.DEFAULT_TEACHER_MODEL

        stored = utils.load_jsonl(tmp_path / "delib" / "deliberations.jsonl")
        assert stored[0]["deliberation"] == "Worked through it."
        assert utils.load_jsonl(tmp_path / "final" / "dad_corpus.jsonl") == final

    def test_malformed_output_is_skipped_without_checkpoint_and_logged(
        self, tiny_config, prompts_dad, tmp_path, stub_claude
    ):
        stub_claude(["A fluent reply with no deliberation tag."])
        final = cot_posthoc.run(
            tiny_config, prompts_dad, tmp_path / "delib", tmp_path / "final", [_corpus_record()]
        )
        assert final == []
        failures = utils.load_jsonl(tmp_path / "delib" / "deliberation_failures.jsonl")
        assert len(failures) == 1
        assert failures[0]["record_id"] == "rec-1"
        assert cot.OPEN_TAG in failures[0]["reason"]

    def test_resume_retries_only_the_unfinished_record_and_keeps_the_done_one(
        self, tiny_config, prompts_dad, tmp_path, stub_claude
    ):
        records = [_corpus_record("rec-good", "Good answer."),
                   _corpus_record("rec-bad", "Bad answer.")]

        def dispatch(user_message, **kw):
            blob = _sysuser(user_message, kw)
            if "RESPONSE: Good answer." in blob:
                return TAGGED
            return "No tag here."

        stub_claude(dispatch)
        final = cot_posthoc.run(
            tiny_config, prompts_dad, tmp_path / "delib", tmp_path / "final", records
        )
        assert [r["record_id"] for r in final] == ["rec-good"]

        # resume: only the failed record is retried — zero calls for the done one
        calls = stub_claude([TAGGED])
        final = cot_posthoc.run(
            tiny_config, prompts_dad, tmp_path / "delib", tmp_path / "final", records
        )
        assert len(calls) == 1
        assert sorted(r["record_id"] for r in final) == ["rec-bad", "rec-good"]

    def test_teacher_model_override_reaches_the_call(
        self, tiny_config, prompts_dad, tmp_path, stub_claude
    ):
        calls = stub_claude([TAGGED])
        cot_posthoc.run(
            tiny_config, prompts_dad, tmp_path / "delib", tmp_path / "final",
            [_corpus_record()], teacher_model="claude-opus-5"
        )
        assert calls[0]["model"] == "claude-opus-5"


class TestProfileForLife:
    """A --profile override must be recorded in the run's manifest (the config
    snapshot alone says the wrong profile), and a resume under another profile
    must be refused — the dad_pipeline/run.py rule."""

    def _main(self, monkeypatch, tiny_config_file, tmp_path, *extra):
        corpus = tmp_path / "dad_corpus.jsonl"
        if not corpus.exists():
            corpus.write_text(json.dumps(_corpus_record()) + "\n")
        monkeypatch.setenv("PIPELINE_OUTPUT_ROOT", str(tmp_path / "outputs"))
        monkeypatch.setattr(sys, "argv", ["posthoc.py", "--input", str(corpus),
                                          "--config", str(tiny_config_file), *extra])
        cot_posthoc.main()
        runs = sorted((tmp_path / "outputs" / "dad_cot" / "runs").iterdir())
        return runs[-1]

    def test_a_profile_override_is_recorded_canonically_in_the_manifest(
        self, monkeypatch, tiny_config_file, tmp_path, stub_claude
    ):
        stub_claude([TAGGED])
        # the pre-rename alias on the command line; the manifest gets the current name
        run_dir = self._main(monkeypatch, tiny_config_file, tmp_path, "--profile", "human")
        manifest = json.loads((run_dir / "run_manifest.json").read_text())
        assert manifest["profile"] == "human_welfare"

    def test_resume_under_another_profile_is_refused_before_any_call(
        self, monkeypatch, tiny_config_file, tmp_path, stub_claude
    ):
        stub_claude([TAGGED])
        self._main(monkeypatch, tiny_config_file, tmp_path, "--profile", "human_welfare")
        # no --profile on resume: the config's default (animal) disagrees with the run
        calls = stub_claude([])
        with pytest.raises(SystemExit, match="mix profiles"):
            self._main(monkeypatch, tiny_config_file, tmp_path, "--resume")
        assert calls == []

    def test_every_registered_profile_reaches_its_own_cot_templates(
        self, monkeypatch, tiny_config_file, tmp_path, stub_claude
    ):
        # the review-found failure mode: a profile whose prompts dir lacked
        # cot/ crashed mid-run — every profile carries the mirror now
        stub_claude(lambda user_message, **kw: TAGGED)
        run_dir = self._main(monkeypatch, tiny_config_file, tmp_path, "--profile", "human_ethics")
        manifest = json.loads((run_dir / "run_manifest.json").read_text())
        assert manifest["profile"] == "human_ethics"
        assert (run_dir / "inputs" / "prompts" / "cot" / "posthoc_trace.txt").is_file()

    def test_a_profile_without_cot_templates_is_refused_before_a_run_dir_exists(
        self, tmp_path
    ):
        with pytest.raises(SystemExit, match="no cot/ prompt templates"):
            cot.require_cot_templates(tmp_path / "prompts" / "dad_future", "future")
