"""Tests for shared/target_identity.py and the document-set plumbing it serves:
identity resolution and rendering, the run-snapshot rendering, the
constitutions/ set classification, charter-CSV rendering, and the step-3
rewrite under a custom name (offline, no API)."""

import shutil
from pathlib import Path

import pytest

from shared import constitution_loader, target_identity
from shared.target_identity import TargetIdentity

REPO_ROOT = Path(__file__).resolve().parent.parent
CONSTITUTIONS = REPO_ROOT / "constitutions"
DEFAULT = TargetIdentity("Claude", "Anthropic")


class TestResolveRun:
    """resolve_run: the identity a finished run's prompts were rendered with,
    which the SDF eval judges describe the corpus by."""

    @staticmethod
    def _run_dir(tmp_path, manifest_json: str) -> Path:
        run = tmp_path / "2026-01-01_00-00_dev"
        run.mkdir()
        (run / "run_manifest.json").write_text(manifest_json, encoding="utf-8")
        return run

    def test_no_run_dir_gives_the_default(self, tmp_path):
        assert target_identity.resolve_run(None, "sdf", DEFAULT) == DEFAULT
        assert target_identity.resolve_run(tmp_path / "missing", "sdf", DEFAULT) == DEFAULT

    def test_manifest_stamp_wins(self, tmp_path):
        run = self._run_dir(tmp_path, '{"target_identity": {"model_name": "Gemma", '
                                      '"organization_name": "Google"}, '
                                      '"config": {"target_model_name": "Llama"}}')
        assert target_identity.resolve_run(run, "sdf", DEFAULT) == TargetIdentity("Gemma", "Google")

    def test_unstamped_run_resolves_its_config_snapshot(self, tmp_path):
        run = self._run_dir(tmp_path, '{"config": {"target_model_name": "Llama", '
                                      '"target_organization_name": "Meta"}}')
        assert target_identity.resolve_run(run, "sdf", DEFAULT) == TargetIdentity("Llama", "Meta")

    def test_pre_token_run_gives_the_default(self, tmp_path):
        run = self._run_dir(tmp_path, '{"config": {"model": "claude-sonnet-5"}}')
        assert target_identity.resolve_run(run, "sdf", DEFAULT) == DEFAULT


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
    def test_renders_both_snapshot_folders(self, tmp_path):
        run_dir = tmp_path / "run"
        (run_dir / "inputs" / "prompts").mkdir(parents=True)
        (run_dir / "inputs" / "constitution").mkdir(parents=True)
        (run_dir / "inputs" / "prompts" / "preamble.txt").write_text(
            "{organization_name} built {model_name}.", encoding="utf-8")
        (run_dir / "inputs" / "constitution" / "charter.md").write_text(
            "{model_name} should care.", encoding="utf-8")

        target_identity.prepare_inputs_snapshot(run_dir, TargetIdentity("Llama", "Meta"))

        assert (run_dir / "inputs" / "prompts" / "preamble.txt").read_text(
            encoding="utf-8") == "Meta built Llama."
        assert (run_dir / "inputs" / "constitution" / "charter.md").read_text(
            encoding="utf-8") == "Llama should care."


class TestDocumentsIn:
    def test_classifies_every_shipped_set(self):
        for set_dir in sorted(d for d in CONSTITUTIONS.iterdir() if d.is_dir()):
            found = constitution_loader.documents_in(set_dir)
            assert found["principles"].endswith(".csv")
            assert found["failure_modes"].startswith("failure_modes")
            assert found["document"].startswith(("constitution", "charter")), set_dir

    def test_a_custom_folder_classifies_by_prefix(self, tmp_path):
        (tmp_path / "constitution_acme.md").write_text("doc", encoding="utf-8")
        (tmp_path / "my_principles.csv").write_text("number,principle\n", encoding="utf-8")
        (tmp_path / "failure_modes_acme.md").write_text("modes", encoding="utf-8")
        assert constitution_loader.documents_in(tmp_path) == {
            "document": "constitution_acme.md",
            "principles": "my_principles.csv",
            "failure_modes": "failure_modes_acme.md",
        }

    def test_a_folder_missing_a_kind_is_refused_naming_it(self, tmp_path):
        (tmp_path / "charter_acme.md").write_text("doc", encoding="utf-8")
        (tmp_path / "failure_modes.md").write_text("modes", encoding="utf-8")
        with pytest.raises(SystemExit, match="exactly one .csv"):
            constitution_loader.documents_in(tmp_path)

    def test_two_documents_are_refused(self, tmp_path):
        for name in ("charter_a.md", "charter_b.md", "p.csv", "failure_modes.md"):
            (tmp_path / name).write_text("x", encoding="utf-8")
        with pytest.raises(SystemExit, match="exactly one"):
            constitution_loader.documents_in(tmp_path)


class TestResolveDocument:
    def test_no_snapshot_keeps_the_default_filename(self):
        assert constitution_loader.resolve_document(None, "x.md", "document") == (None, "x.md")

    def test_the_expected_filename_in_the_snapshot_wins(self, tmp_path):
        (tmp_path / "constitution_claude.md").write_text("snap", encoding="utf-8")
        (tmp_path / "other.csv").write_text("x", encoding="utf-8")
        assert constitution_loader.resolve_document(
            tmp_path, "constitution_claude.md", "document") == (tmp_path, "constitution_claude.md")

    def test_a_custom_set_snapshot_resolves_by_kind(self, tmp_path):
        (tmp_path / "constitution_acme.md").write_text("doc", encoding="utf-8")
        (tmp_path / "acme_principles.csv").write_text("number\n", encoding="utf-8")
        (tmp_path / "failure_modes_acme.md").write_text("modes", encoding="utf-8")
        base, name = constitution_loader.resolve_document(
            tmp_path, "constitution_claude.md", "document")
        assert (base, name) == (tmp_path, "constitution_acme.md")

    def test_an_unclassifiable_snapshot_falls_back_to_the_default_name(self, tmp_path):
        (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
        assert constitution_loader.resolve_document(
            tmp_path, "constitution_claude.md", "document") == (tmp_path, "constitution_claude.md")


class TestSharedCopiesStayInSync:
    def test_same_named_files_across_sets_are_identical(self):
        """A file two sets share is duplicated (self-contained folders); the
        copies must not drift."""
        by_name = {}
        for path in sorted(CONSTITUTIONS.glob("*/*")):
            by_name.setdefault(path.name, []).append(path)
        shared = {name: paths for name, paths in by_name.items() if len(paths) > 1}
        assert shared, "expected at least one duplicated shared file"
        for name, paths in shared.items():
            contents = {p.read_bytes() for p in paths}
            assert len(contents) == 1, f"{name} differs between {[str(p) for p in paths]}"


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

    def test_a_custom_charter_set_snapshot_feeds_the_rewrite(
            self, tiny_config, prompts_dad, tmp_path, stub_claude):
        """A run snapshotted from a dad.charter_dir folder carries freely-named
        files; step 3 finds them by kind."""
        from dad_pipeline import step3_rewrite
        inputs = tmp_path / "run" / "inputs"
        shutil.copytree(prompts_dad, inputs / "prompts")
        (inputs / "constitution").mkdir(parents=True)
        (inputs / "constitution" / "charter_acme.md").write_text("ACME charter.", encoding="utf-8")
        (inputs / "constitution" / "acme_principles.csv").write_text(
            "number,principle,application,charter_excerpts\n"
            "1,ACME-PRINCIPLE,apply it,ACME quote\n", encoding="utf-8")
        (inputs / "constitution" / "failure_modes_acme.md").write_text(
            "ACME failure modes.", encoding="utf-8")
        calls = stub_claude(["Rewritten careful answer."])
        step3_rewrite.run(tiny_config, inputs / "prompts", tmp_path / "step3",
                          tmp_path / "final", [{
            "response_id": "resp-1", "response_gid": "R-0001", "prompt_id": "AW-0001",
            "sample_index": 0, "user_message": "User dilemma.", "assistant_response": "Draft.",
            "annotation": {},
        }])
        system = calls[0]["system_prompt"]
        assert "ACME-PRINCIPLE" in system
        assert "ACME failure modes." in system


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
        charter = (CONSTITUTIONS / "charter_animal" / "charter_animal.md").read_text(encoding="utf-8")
        assert "{model_name}" in charter and "Gemma" not in charter
