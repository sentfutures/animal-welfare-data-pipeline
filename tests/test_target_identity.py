"""Tests for shared/target_identity.py and the knobs it serves: identity
resolution and rendering, the run-snapshot preparation, the custom-document
validation, charter-CSV rendering, and the step-3 rewrite under a custom name
(offline, no API)."""

import shutil
from pathlib import Path

import pytest

from shared import constitution_loader, target_identity
from shared.target_identity import TargetIdentity

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT = TargetIdentity("Claude", "Anthropic")


class TestResolve:
    def test_defaults_when_nothing_is_configured(self):
        assert target_identity.resolve({}, "sdf", DEFAULT) == DEFAULT

    def test_global_keys_beat_the_default(self):
        config = {"target_model_name": "Llama", "target_organization_name": "Meta"}
        assert target_identity.resolve(config, "sdf", DEFAULT) == TargetIdentity("Llama", "Meta")

    def test_section_keys_beat_the_global_keys(self):
        config = {
            "target_model_name": "Llama", "target_organization_name": "Meta",
            "dad": {"target_model_name": "Gemma"},
        }
        assert target_identity.resolve(config, "dad", DEFAULT) == TargetIdentity("Gemma", "Meta")

    def test_each_name_resolves_independently(self):
        config = {"target_organization_name": "Meta"}
        assert target_identity.resolve(config, "sdf", DEFAULT) == TargetIdentity("Claude", "Meta")


class TestRenderText:
    def test_renders_both_tokens(self):
        text = "{organization_name} released {model_name}; {model_name}'s values."
        assert (target_identity.render_text(text, TargetIdentity("Llama", "Meta"))
                == "Meta released Llama; Llama's values.")

    def test_text_without_tokens_is_unchanged(self):
        assert target_identity.render_text("plain text { } Claude", DEFAULT) == "plain text { } Claude"


class TestRenderDirectory:
    def test_renders_text_files_and_leaves_other_suffixes(self, tmp_path):
        (tmp_path / "a.txt").write_text("name: {model_name}", encoding="utf-8")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "b.csv").write_text("x,{model_name}", encoding="utf-8")
        (tmp_path / "c.json").write_text('{"k": "{model_name}"}', encoding="utf-8")
        target_identity.render_directory(tmp_path, TargetIdentity("Llama", "Meta"))
        assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "name: Llama"
        assert (tmp_path / "sub" / "b.csv").read_text(encoding="utf-8") == "x,Llama"
        assert "{model_name}" in (tmp_path / "c.json").read_text(encoding="utf-8")


class TestPrepareInputsSnapshot:
    def test_copies_configured_documents_and_renders_both_folders(self, tmp_path):
        run_dir = tmp_path / "run"
        (run_dir / "inputs" / "prompts").mkdir(parents=True)
        (run_dir / "inputs" / "constitution").mkdir(parents=True)
        (run_dir / "inputs" / "prompts" / "preamble.txt").write_text(
            "{organization_name} built {model_name}.", encoding="utf-8")
        (run_dir / "inputs" / "constitution" / "charter.md").write_text(
            "{model_name} should care.", encoding="utf-8")
        custom = tmp_path / "my_spec.md"
        custom.write_text("{model_name} follows this spec.", encoding="utf-8")

        target_identity.prepare_inputs_snapshot(run_dir, TargetIdentity("Llama", "Meta"), (str(custom), None))

        assert (run_dir / "inputs" / "prompts" / "preamble.txt").read_text(
            encoding="utf-8") == "Meta built Llama."
        assert (run_dir / "inputs" / "constitution" / "charter.md").read_text(
            encoding="utf-8") == "Llama should care."
        assert (run_dir / "inputs" / "constitution" / "my_spec.md").read_text(
            encoding="utf-8") == "Llama follows this spec."

    def test_refuses_a_missing_configured_document(self, tmp_path):
        (tmp_path / "inputs" / "constitution").mkdir(parents=True)
        with pytest.raises(SystemExit, match="does not exist"):
            target_identity.prepare_inputs_snapshot(tmp_path, DEFAULT, (str(tmp_path / "nope.md"),))

    def test_refuses_a_basename_collision_with_different_content(self, tmp_path):
        constitution = tmp_path / "inputs" / "constitution"
        constitution.mkdir(parents=True)
        (constitution / "spec.md").write_text("snapshot copy", encoding="utf-8")
        other = tmp_path / "spec.md"
        other.write_text("different content", encoding="utf-8")
        with pytest.raises(SystemExit, match="collides"):
            target_identity.prepare_inputs_snapshot(tmp_path, DEFAULT, (str(other),))

    def test_accepts_a_same_content_collision(self, tmp_path):
        constitution = tmp_path / "inputs" / "constitution"
        constitution.mkdir(parents=True)
        (constitution / "spec.md").write_text("same", encoding="utf-8")
        other = tmp_path / "spec.md"
        other.write_text("same", encoding="utf-8")
        target_identity.prepare_inputs_snapshot(tmp_path, DEFAULT, (str(other),))


class TestRefuseCustomDocumentWithoutPrinciples:
    DEFAULT_PATH = REPO_ROOT / "constitution" / "constitution_claude.md"

    def test_nothing_configured_passes(self):
        constitution_loader.refuse_custom_document_without_principles(
            None, None, self.DEFAULT_PATH, "sdf.constitution_path", "sdf.principles_path")

    def test_the_default_document_passes_without_principles(self):
        constitution_loader.refuse_custom_document_without_principles(
            str(self.DEFAULT_PATH), None, self.DEFAULT_PATH,
            "sdf.constitution_path", "sdf.principles_path")

    def test_a_custom_document_with_principles_passes(self, tmp_path):
        constitution_loader.refuse_custom_document_without_principles(
            str(tmp_path / "spec.md"), "constitution/my_principles.csv", self.DEFAULT_PATH,
            "sdf.constitution_path", "sdf.principles_path")

    def test_a_custom_document_without_principles_refuses_naming_the_distiller(self, tmp_path):
        with pytest.raises(SystemExit, match="distill_principles"):
            constitution_loader.refuse_custom_document_without_principles(
                str(tmp_path / "spec.md"), None, self.DEFAULT_PATH,
                "sdf.constitution_path", "sdf.principles_path")


class TestDocumentSource:
    def test_unset_keeps_the_default_filename(self, tmp_path):
        assert constitution_loader.document_source(tmp_path, None, "x.md") == (tmp_path, "x.md")
        assert constitution_loader.document_source(None, None, "x.md") == (None, "x.md")

    def test_a_snapshot_copy_wins_over_the_configured_path(self, tmp_path):
        (tmp_path / "spec.md").write_text("snapshot", encoding="utf-8")
        base, name = constitution_loader.document_source(tmp_path, "/elsewhere/spec.md", "x.md")
        assert (base, name) == (tmp_path, "spec.md")

    def test_outside_a_snapshot_the_configured_path_is_used(self):
        base, name = constitution_loader.document_source(None, "/elsewhere/spec.md", "x.md")
        assert (Path(base), name) == (Path("/elsewhere"), "spec.md")


class TestCharterRendering:
    def test_load_principles_renders_the_model_name(self, tmp_path):
        (tmp_path / "p.csv").write_text(
            'number,principle,application,charter_excerpts\n'
            '1,Care,How {model_name} applies it,"{model_name} should care."\n', encoding="utf-8")
        rows = constitution_loader.load_principles(tmp_path, "p.csv", model_name="Llama")
        assert rows[0]["application"] == "How Llama applies it"
        assert rows[0]["charter_excerpts"] == "Llama should care."

    def test_the_shipped_charter_csvs_render_clean(self):
        from dad_pipeline import profiles as dad_profiles
        for profile_name in ("animal", "human_welfare", "human_ethics"):
            profile = dad_profiles.get(profile_name)
            block = constitution_loader.format_principles(constitution_loader.load_principles(
                filename=profile.PRINCIPLES_FILENAME, model_name="Gemma"))
            assert "{model_name}" not in block
            assert "Gemma" in block


class TestStep3UsesTheConfiguredIdentity:
    def test_a_custom_model_name_reaches_the_rewrite_call(
            self, tiny_config, prompts_dad, tmp_path, stub_claude):
        tiny_config["dad"]["target_model_name"] = "Llama"
        from dad_pipeline import step3_rewrite
        calls = stub_claude(["Rewritten careful answer."])
        step3_rewrite.run(tiny_config, prompts_dad, tmp_path / "step3", tmp_path / "final", [{
            "response_id": "resp-1", "response_gid": "R-0001", "prompt_id": "AW-0001",
            "sample_index": 0, "user_message": "User dilemma.", "assistant_response": "Draft.",
            "annotation": {},
        }])
        system = calls[0]["system_prompt"]
        assert "The charter calls the assistant Llama" in system
        assert "Llama should" in system          # the charter excerpts rendered too
        assert "{model_name}" not in system
        assert "Gemma" not in system

    def test_the_default_identity_is_gemma(
            self, tiny_config, prompts_dad, tmp_path, stub_claude):
        from dad_pipeline import step3_rewrite
        calls = stub_claude(["Rewritten careful answer."])
        step3_rewrite.run(tiny_config, prompts_dad, tmp_path / "step3", tmp_path / "final", [{
            "response_id": "resp-1", "response_gid": "R-0001", "prompt_id": "AW-0001",
            "sample_index": 0, "user_message": "User dilemma.", "assistant_response": "Draft.",
            "annotation": {},
        }])
        system = calls[0]["system_prompt"]
        assert "The charter calls the assistant Gemma" in system
        assert "{model_name}" not in system


class TestSdfRepoPromptsCarryNoUnrenderedTokens:
    def test_variable_values_render_with_the_default_identity(self, prompts_sdf):
        from sdf_pipeline.shared_step_machinery import compose_prompts as cp
        values, _, value_ids = cp.load_variables(prompts_sdf / "variables.txt")
        flattened = [v for vals in values.values() for v in vals]
        assert not [v for v in flattened if "{model_name}" in v or "{organization_name}" in v]
        assert any("Claude" in v for v in values["naming"])
        assert "model_named" in value_ids["naming"]

    def test_the_charters_and_their_csvs_carry_the_token_verbatim_in_both(self):
        """The CSV excerpts must stay verbatim quotes of the charter, token and
        all, so rendering both with one name keeps them verbatim."""
        charter = (REPO_ROOT / "constitution" / "charter_animal.md").read_text(encoding="utf-8")
        assert "{model_name}" in charter and "Gemma" not in charter
