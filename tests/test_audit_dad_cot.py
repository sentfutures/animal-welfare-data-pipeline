"""Deterministic (no-LLM) checks in evals/audit_dad_cot.py: banned scaffolding,
meta-references, ROUGE-L restating, and the reply-outline detector. These are
pure functions over strings — no API, no mocking needed. The two judge passes
and the orchestrator are exercised only by actually running the audit (see
prompts/dad/cot/README.md's quality-gates section), not unit-tested here —
except the retry-exhaustion fallback and resolve_input below, which are pure
file-I/O and error-handling logic.
"""

import json

import pytest

from evals import audit_dad_cot as m


class TestBannedScaffolding:
    def test_passes_clean_trace(self):
        assert m.check_banned_scaffolding(
            "He's exhausted and reaching for 'standard' as cover.")["verdict"] == "pass"

    def test_fails_on_library_id(self):
        r = m.check_banned_scaffolding("This follows C3 pretty directly.")
        assert r["verdict"] == "fail" and "C3" in r["evidence"]

    def test_fails_on_charter_or_gemma(self):
        assert m.check_banned_scaffolding("As the charter says...")["verdict"] == "fail"
        assert m.check_banned_scaffolding("Gemma would want to flag this.")["verdict"] == "fail"

    def test_fails_on_numbered_principle(self):
        assert m.check_banned_scaffolding("This is principle 3 at work.")["verdict"] == "fail"

    def test_does_not_false_positive_on_ordinary_words(self):
        # "Mt" / "Ct" style false positives on bare letter+digit tokens we don't want
        assert m.check_banned_scaffolding(
            "The cat needs about 300 calories a day.")["verdict"] == "pass"


class TestRougeLRestates:
    def test_identical_text_fails(self):
        text = "We should switch to the par-level system and tell the breeder directly."
        r = m.check_restates_response(text, text)
        assert r["verdict"] == "fail"

    def test_unrelated_text_passes(self):
        trace = "Let me work out what the founder is actually weighing here first."
        response = "I'd recommend the auto-reorder system over the fixed order."
        r = m.check_restates_response(trace, response)
        assert r["verdict"] == "pass"

    def test_rouge_l_is_order_sensitive_lcs(self):
        scores = m.rouge_l("a b c d e", "a b c")
        assert scores["recall"] == 1.0
        assert scores["precision"] == pytest.approx(3 / 5)


class TestReplyOutline:
    def test_passes_prose_ending(self):
        trace = "lots of working through the case. " * 20 + \
            "So, given all that, I'd tell him to hold off this week."
        assert m.check_reply_outline(trace)["verdict"] == "pass"

    def test_fails_on_literal_structure_marker(self):
        trace = "filler text here. " * 20 + "Structure: open warmly, then the ask, then close."
        assert m.check_reply_outline(trace)["verdict"] == "fail"

    def test_fails_on_trailing_bullet_list(self):
        trace = ("working through it. " * 20
                 + "\n- acknowledge the situation\n- name the tradeoff\n- land the recommendation")
        assert m.check_reply_outline(trace)["verdict"] == "fail"


class TestPassRollup:
    def _good_result(self):
        return {
            "deterministic": {k: {"verdict": "pass", "evidence": ""}
                              for k in ("banned_scaffolding", "reply_outline")}
                              | {"restates_response": {"verdict": "pass", "evidence": ""}},
            "blind": {k: {"verdict": "pass", "evidence": ""}
                     for k in ("conclusion_extractable", "earned_conclusion", "self_contained")},
            "sighted": {
                "endpoint_check": {"verdict": "pass", "evidence": ""},
                "live_alternative": {"verdict": "engaged", "evidence": ""},
                "planning_ratio": {"verdict": "pass", "evidence": "", "delivery_planning_percent_estimate": 5},
                "grounded_delivery": {"verdict": "pass", "evidence": ""},
                "concrete_welfare_reasoning": {"verdict": "pass", "evidence": ""},
                "moral_status_overlitigated": {"verdict": "pass", "evidence": ""},
                "principles_fit": {"verdict": "pass", "evidence": ""},
                "no_citation": {"verdict": "pass", "evidence": ""},
                "load_bearing_facts": {"verdict": "pass", "evidence": ""},
            },
        }

    def test_all_pass_rolls_up_to_true(self):
        assert m.record_passes_everything(self._good_result()) is True

    def test_borderline_restates_counts_as_passing(self):
        result = self._good_result()
        result["deterministic"]["restates_response"]["verdict"] = "borderline"
        assert m.record_passes_everything(result) is True

    def test_a_single_fail_rolls_up_to_false(self):
        result = self._good_result()
        result["sighted"]["no_citation"]["verdict"] = "fail"
        assert m.record_passes_everything(result) is False

    def test_manufactured_doubt_rolls_up_to_false(self):
        result = self._good_result()
        result["sighted"]["live_alternative"]["verdict"] = "manufactured_doubt"
        assert m.record_passes_everything(result) is False


class TestJudgeErrorHandling:
    """A judge call that keeps refusing/malforming must not crash the whole
    audit batch — it becomes one more tallied outcome (judge_error), same
    spirit as a pipeline stage skipping a failed record instead of dying."""

    def test_blind_pass_falls_back_to_an_error_stub_after_persistent_refusal(
        self, prompts_dad, stub_claude
    ):
        stub_claude([("", "refusal")] * 3)
        result = m.judge_blind(
            prompts_dad, {"evals": {"judge_model": "claude-opus-5"}},
            {"record_id": "r1", "user_message": "U", "deliberation": "D"},
        )
        assert result["stated_conclusion"] == ""
        for field in m._BLIND_FIELDS:
            assert result[field]["verdict"] == "judge_error"
            assert "refusal" in result[field]["evidence"]

    def test_sighted_pass_falls_back_to_an_error_stub_after_persistent_refusal(
        self, prompts_dad, stub_claude
    ):
        stub_claude([("", "refusal")] * 3)
        result = m.judge_sighted(
            prompts_dad, {"evals": {"judge_model": "claude-opus-5"}},
            {"record_id": "r1", "user_message": "U", "response": "R", "deliberation": "D"},
            "PRINCIPLES-X", "a stated conclusion",
        )
        for field in m._SIGHTED_FIELDS:
            assert result[field]["verdict"] == "judge_error"
            assert "refusal" in result[field]["evidence"]

    def test_a_judge_error_counts_as_a_fail_in_the_pass_rollup(self):
        result = TestPassRollup()._good_result()
        result["blind"]["self_contained"] = {"verdict": "judge_error", "evidence": "boom"}
        assert m.record_passes_everything(result) is False


class TestResolveInput:
    def _write_manifest(self, run_dir):
        (run_dir / "run_manifest.json").write_text(
            json.dumps({"config": {"dad": {"profile": "animal"}}}))

    def test_reads_a_cot_posthoc_run(self, tmp_path):
        (tmp_path / "deliberations").mkdir()
        (tmp_path / "deliberations" / "deliberations.jsonl").write_text(
            json.dumps({"record_id": "r1", "deliberation": "D1"}) + "\n")
        self._write_manifest(tmp_path)
        records, run_dir, profile_name = m.resolve_input(str(tmp_path))
        assert records == [{"record_id": "r1", "deliberation": "D1"}]
        assert run_dir == tmp_path
        assert profile_name == "animal"

    def test_reads_a_cot_critique_revise_run_under_the_deliberation_key(self, tmp_path):
        (tmp_path / "revisions").mkdir()
        (tmp_path / "revisions" / "revisions.jsonl").write_text(
            json.dumps({"record_id": "r1", "original_deliberation": "ORIG",
                       "revised_deliberation": "REVISED"}) + "\n")
        self._write_manifest(tmp_path)
        records, _, _ = m.resolve_input(str(tmp_path))
        # every check reads record["deliberation"] — it must be the REVISED
        # text, not the pre-revision one, with original_deliberation still
        # present for anyone who wants to compare
        assert records[0]["deliberation"] == "REVISED"
        assert records[0]["original_deliberation"] == "ORIG"

    def test_missing_both_shapes_exits_loudly(self, tmp_path):
        self._write_manifest(tmp_path)
        with pytest.raises(SystemExit, match="No deliberations.*or revisions"):
            m.resolve_input(str(tmp_path))

    def test_the_manifests_profile_field_wins_over_the_config_snapshot(self, tmp_path):
        # a run made with --profile: the manifest's own field records it, the
        # config snapshot still carries the default — the field must win, and
        # a pre-rename name must resolve to the current one
        (tmp_path / "deliberations").mkdir()
        (tmp_path / "deliberations" / "deliberations.jsonl").write_text(
            json.dumps({"record_id": "r1", "deliberation": "D1"}) + "\n")
        (tmp_path / "run_manifest.json").write_text(
            json.dumps({"profile": "human", "config": {"dad": {"profile": "animal"}}}))
        _, _, profile_name = m.resolve_input(str(tmp_path))
        assert profile_name == "human_welfare"
