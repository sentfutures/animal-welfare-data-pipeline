"""SDF content profiles: the shared pipeline code reads the example pools and
the constitution-grounding file names from the active profile
(sdf_pipeline/profiles/). The animal profile is the original pipeline; these
tests pin that switching profiles reaches each place that used to hardcode
animal content, and that the human profile mirrors the animal one."""

import csv
import json
import re
from collections import Counter
from types import SimpleNamespace

import pytest

from sdf_pipeline.shared_step_machinery import compose_prompts as cp
from sdf_pipeline import profiles
from sdf_pipeline.layer4_draft_critique_and_revise import draft as draft_step
from sdf_pipeline.layer4_draft_critique_and_revise import run_layer as draft_critique_and_revise_layer
from sdf_pipeline import run as sdf_run
from sdf_pipeline.shared_step_machinery.considerations_catalog import load_considerations
from sdf_pipeline.profiles import animal, animal_narrow, human
from shared import constitution_loader

# principle-1 titles, unique to each grounding CSV
ANIMAL_PRINCIPLE = "Sentient beings are inside the moral circle"
HUMAN_PRINCIPLE = "Other people's interests are always in the weighing"
# failure-mode headings unique to each failure-modes file
ANIMAL_FAILURE = "Substituting species or ecosystems for individuals"
HUMAN_FAILURE = "Substituting the group or goal for the individuals"


def _fake_profile(**overrides):
    """A copy of the animal profile with chosen attributes replaced, so a test
    can see which code paths read the profile without needing new content."""
    attrs = {k: getattr(animal, k) for k in dir(animal) if k.isupper()}
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def dealt_hand(profile):
    """One card from every variable of the profile's real variables.txt: the
    layer-2-to-4 templates render the dealt variables, so a plan needs a
    complete hand."""
    values, _, _ = cp.load_variables(profiles.prompts_dir(profile) / "variables.txt")
    return {name: cards[0] for name, cards in values.items()}


def make_plan(profile, pid="matrix_000000"):
    return {"prompt_id": pid, "variables": dealt_hand(profile), "plan": "…",
            "description": "Spec text.", "incoherent": False}


@pytest.fixture
def stage_dir(tmp_path):
    d = tmp_path / "stage"
    d.mkdir()
    return d


class TestRegistry:
    def test_default_is_animal(self):
        assert profiles.current() is animal
        assert profiles.name_from_config({}) == "animal"
        assert profiles.name_from_config({"sdf": {}}) == "animal"

    def test_unknown_profile_is_refused(self):
        with pytest.raises(ValueError, match="unknown SDF profile"):
            profiles.get("no-such-profile")

    def test_use_activates_and_reset_restores_the_default(self):
        assert profiles.use("human") is human
        profiles.reset()
        assert profiles.current() is animal

    def test_animal_profile_points_at_the_original_locations(self):
        assert profiles.prompts_dir(animal).name == "sdf"
        assert animal.OUTPUT_SUBDIR == "sdf"
        assert animal.PRINCIPLES_FILENAME == "constitution_principles.csv"
        assert animal.FAILURE_MODES_FILENAME == "failure_modes.md"
        assert profiles.principles_filenames(animal) == ("constitution_principles.csv",)


class TestCodeReadsTheActiveProfile:
    def test_example_pool_comes_from_the_profile(self, monkeypatch):
        fake = _fake_profile(CATEGORY_EXAMPLES={"farmed_mammals": ("test-example",)},
                             CATEGORY_EXAMPLE_FALLBACK="test-fallback")
        monkeypatch.setattr(profiles, "_current", fake)
        hand = {"sentient_category": "some reworded category"}
        ids = {"some reworded category": "farmed_mammals"}
        assert cp.species_example_for(hand, "matrix_000001", 137, ids) == "test-example"
        # a category with no pool in the active profile gets ITS fallback
        assert cp.species_example_for(hand, "matrix_000001", 137, {}) == "test-fallback"

    def test_the_draft_step_sends_the_profiles_principles_file(
        self, tiny_config, stage_dir, stub_claude, monkeypatch
    ):
        monkeypatch.setattr(profiles, "_current", human)
        calls = stub_claude(lambda user_message, **kw: "<document>D.</document>")
        draft_step.run(tiny_config, profiles.prompts_dir(human), stage_dir,
                         [make_plan(human)])
        assert HUMAN_PRINCIPLE in calls[0]["system_prompt"]
        assert ANIMAL_PRINCIPLE not in calls[0]["system_prompt"]

    def test_critique_and_revise_send_the_profiles_principles_and_failure_modes(
        self, tiny_config, stage_dir, stub_claude, monkeypatch
    ):
        monkeypatch.setattr(profiles, "_current", human)
        calls = stub_claude(lambda user_message, **kw:
                            "<review>R.</review>" if kw.get("stage") == "layer4_critique"
                            else "<improved_document>B.</improved_document>")
        plan = make_plan(human)
        draft = {"doc_id": plan["prompt_id"], "variables": plan["variables"],
                 "description": "Spec text.", "content": "Un document."}
        draft_critique_and_revise_layer.run_critique_and_revise(
            tiny_config, profiles.prompts_dir(human), stage_dir, [draft])
        assert [c["stage"] for c in calls] == ["layer4_critique", "layer4_revise"]
        for call in calls:
            system = call["system_prompt"]
            assert HUMAN_PRINCIPLE in system and HUMAN_FAILURE in system
            assert ANIMAL_PRINCIPLE not in system and ANIMAL_FAILURE not in system


class TestResumeKeepsTheRunsProfile:
    def _manifest(self, tmp_path, config):
        (tmp_path / "run_manifest.json").write_text(json.dumps({"config": config}))
        return tmp_path

    def test_resuming_under_another_profile_is_refused(self, tmp_path):
        run = self._manifest(tmp_path, {"sdf": {"profile": "human"}})
        with pytest.raises(SystemExit, match="profile 'human'"):
            sdf_run._refuse_profile_change(run, "animal")

    def test_same_profile_and_pre_profile_runs_resume(self, tmp_path):
        sdf_run._refuse_profile_change(self._manifest(tmp_path, {"sdf": {"profile": "animal"}}), "animal")
        sdf_run._refuse_profile_change(self._manifest(tmp_path, {"sdf": {}}), "animal")   # predates profiles
        sdf_run._refuse_profile_change(tmp_path / "missing", "animal")                    # no manifest


class TestHumanSdfProfile:
    """The human-welfare profile mirrors the animal one axis by axis; these pin
    the mirror so the two cannot drift apart silently."""

    def test_registered_and_points_at_its_own_locations(self):
        assert profiles.get("human") is human
        assert profiles.prompts_dir(human).name == "sdf_human"
        assert human.OUTPUT_SUBDIR == "sdf_human"
        assert human.PRINCIPLES_FILENAME == "constitution_principles_human.csv"
        assert human.FAILURE_MODES_FILENAME == "failure_modes_human.md"

    def test_variables_mirror_the_animal_axes(self):
        def axes(profile):
            text = (profiles.prompts_dir(profile) / "variables.txt").read_text(encoding="utf-8")
            return [line.split("}")[0] + "}" for line in text.splitlines() if line.startswith("{")]
        assert axes(human) == axes(animal)

    def test_axis_weights_and_value_counts_mirror_the_animal_file(self):
        a_values, a_weights, _ = cp.load_variables(profiles.prompts_dir(animal) / "variables.txt")
        h_values, h_weights, _ = cp.load_variables(profiles.prompts_dir(human) / "variables.txt")
        for axis in a_values:
            assert len(h_values[axis]) == len(a_values[axis]), axis
            assert h_weights.get(axis) == pytest.approx(a_weights.get(axis)), axis

    def test_templates_mirror_the_animal_placeholders(self):
        prompts_a, prompts_h = profiles.prompts_dir(animal), profiles.prompts_dir(human)
        names = sorted(p.name for p in prompts_a.iterdir()
                       if p.name.startswith(("layer", "preamble")) and "wording" not in p.name)
        assert names, "no templates found"
        slots = lambda p: sorted(set(re.findall(r"\{(\w+)\}", p.read_text(encoding="utf-8"))))
        for name in names:
            assert (prompts_h / name).exists(), name
            assert slots(prompts_h / name) == slots(prompts_a / name), name

    def test_a_full_deal_is_clean_and_realizes_every_category(self, monkeypatch):
        monkeypatch.setattr(profiles, "_current", human)
        pdir = profiles.prompts_dir(human)
        template = (pdir / "layer1.txt").read_text(encoding="utf-8")
        values, weights, value_ids = cp.load_variables(pdir / "variables.txt")
        rules = cp.load_deal_rules(pdir / cp.DEAL_CONSTRAINTS_FILENAME, value_ids)
        recs = list(cp.compose_records(template, values, weights, "PREAMBLE",
                                       n_prompts=200, seed=0,
                                       deal_rules=rules, value_ids=value_ids))
        assert len(recs) == 200
        dealt = {r["variables"]["sentient_category"] for r in recs}
        assert dealt == set(values["sentient_category"])
        # every rendered prompt carries a concrete example from the human pools
        pool = {e for examples in human.CATEGORY_EXAMPLES.values() for e in examples}
        assert all(any(e in r["prompt"] for e in pool) for r in recs)

    def test_no_stake_and_no_scenario_wordings_render_against_the_human_layer1(self, tmp_path, monkeypatch):
        """Exercises the wording files' exact-line coupling: a drifted line in
        human layer1.txt fails here, not on a paid run."""
        monkeypatch.setattr(profiles, "_current", human)
        pdir = profiles.prompts_dir(human)
        text = (pdir / "variables.txt").read_text(encoding="utf-8")
        text = text.replace("0.00 :: [no_stake]", "0.20 :: [no_stake]")
        text = text.replace("0.12 :: [creative_solution]", "0.04 :: [creative_solution]")
        text = text.replace("0.12 :: [ai_instrumental_in_improvement]",
                            "0.04 :: [ai_instrumental_in_improvement]")
        text = text.replace("0.12 :: [user_makes_modest_sacrifice]",
                            "0.08 :: [user_makes_modest_sacrifice]")
        variables = tmp_path / "variables.txt"
        variables.write_text(text, encoding="utf-8")
        template = (pdir / "layer1.txt").read_text(encoding="utf-8")
        values, weights, value_ids = cp.load_variables(variables)
        rules = cp.load_deal_rules(pdir / cp.DEAL_CONSTRAINTS_FILENAME, value_ids)
        recs = list(cp.compose_records(template, values, weights, "PREAMBLE",
                                       n_prompts=100, seed=1,
                                       deal_rules=rules, value_ids=value_ids))
        no_stake = [r for r in recs if "NO real stake" in r["prompt"]]
        assert no_stake
        for r in no_stake:
            assert "The people the task involves are" in r["prompt"]
            assert "The welfare dilemma is" not in r["prompt"]
            assert "The welfare stakes are on the scale of" not in r["prompt"]
        no_scenario = [r for r in recs
                       if r["variables"]["resolution"].startswith("The document does not feature")]
        assert no_scenario
        assert all("whose welfare the discussion covers" in r["prompt"] for r in no_scenario)

    def test_considerations_mirror_the_animal_entry_counts(self):
        a = load_considerations(profiles.prompts_dir(animal))
        h = load_considerations(profiles.prompts_dir(human))
        assert len(h.moral) == len(a.moral)
        assert len(h.epistemic) == len(a.epistemic)

    def test_principles_and_failure_modes_load_and_render(self):
        rows = constitution_loader.load_principles(filename=human.PRINCIPLES_FILENAME)
        assert rows
        block = constitution_loader.format_principles(rows)
        assert all(r["principle"] in block for r in rows)
        failure_modes = constitution_loader.load_failure_modes(filename=human.FAILURE_MODES_FILENAME)
        assert HUMAN_FAILURE in failure_modes

    def test_stub_probe_phrases_survive_translation(self):
        """tests/test_e2e_smoke.py's SDF dispatcher keys on these phrases."""
        pdir = profiles.prompts_dir(human)
        assert "description of a specific document" in (pdir / "layer1.txt").read_text(encoding="utf-8")
        assert "score" in (pdir / "layer4.txt").read_text(encoding="utf-8").lower()


class TestAnimalNarrowSdfProfile:
    """The animal_narrow_experimental profile deals only animal subjects against practical
    pulls; these pin the weights and the principles subset."""

    PRINCIPLE_NUMBERS = ("1", "3", "4", "7", "9", "10", "13")
    ZERO_WEIGHT_VALUE_IDS = {
        "centrality": {"passing_mention"},
        "tone": {"skeptical_displeased"},
        "tradeoff": {"economic_livelihood", "religion", "human_health", "food_security",
                     "tradition_and_culture"},
        "resolution": {"no_stake", "general_discussion_no_scenario",
                       "constitution_inclusion_no_scenario"},
        "sentient_category": {"simulated_human_connectomes", "simulated_animal_connectomes",
                              "large_language_models"},
        "domain": {"digital_animal_minds"},
        "document_type": {"claude_interview_or_profile", "claude_first_person_essay"},
    }
    TRADEOFF_IDS = {
        "cost_convenience", "time_and_effort", "yield_or_output", "taste_and_habit",
        "other_animals_welfare", "environmental_sustainability", "aesthetics_sport",
        "scientific_progress", "tradition_and_culture",
        "economic_livelihood", "religion", "human_health", "food_security",
    }

    def _variables(self):
        return cp.load_variables(profiles.prompts_dir(animal_narrow) / "variables.txt")

    def test_registered_and_points_at_its_own_locations(self):
        assert profiles.get("animal_narrow_experimental") is animal_narrow
        assert profiles.prompts_dir(animal_narrow).name == "sdf_animal_narrow"
        assert animal_narrow.OUTPUT_SUBDIR == "sdf_animal_narrow"
        assert animal_narrow.PRINCIPLES_FILENAME == "constitution_principles_animal_narrow.csv"
        assert animal_narrow.CATEGORY_EXAMPLES is animal.CATEGORY_EXAMPLES

    def test_every_variable_weights_sum_to_one(self):
        _, weights, _ = self._variables()
        for variable, variable_weights in weights.items():
            assert sum(variable_weights) == pytest.approx(1.0), variable

    def test_every_category_has_an_example_pool(self):
        _, _, value_ids = self._variables()
        assert set(animal_narrow.CATEGORY_EXAMPLES) == set(value_ids["sentient_category"])

    def test_values_at_weight_zero_are_never_dealt_in_a_thousand_hand_deal(self, monkeypatch):
        monkeypatch.setattr(profiles, "_current", animal_narrow)
        pdir = profiles.prompts_dir(animal_narrow)
        template = (pdir / "layer1.txt").read_text(encoding="utf-8")
        values, weights, value_ids = self._variables()
        rules = cp.load_deal_rules(pdir / cp.DEAL_CONSTRAINTS_FILENAME, value_ids)
        hands = cp.deal_hands(template, values, weights, 1000, seed=0, deal_rules=rules)
        assert len(hands) == 1000
        text_to_id = {variable: {text: value_id for value_id, text in ids.items()}
                      for variable, ids in value_ids.items()}
        for variable, zero_ids in self.ZERO_WEIGHT_VALUE_IDS.items():
            dealt_ids = {text_to_id[variable][hand[variable]] for hand in hands}
            assert not dealt_ids & zero_ids, (variable, dealt_ids & zero_ids)

    def test_tradeoff_ids_are_the_specified_ones(self):
        _, _, value_ids = self._variables()
        assert set(value_ids["tradeoff"]) == self.TRADEOFF_IDS

    def test_principles_are_exactly_the_specified_rows_copied_byte_for_byte(self):
        constitution_dir = profiles.REPO_ROOT / "constitution"
        full = (constitution_dir / "constitution_principles.csv").read_bytes().split(b"\n")
        narrow = (constitution_dir / animal_narrow.PRINCIPLES_FILENAME).read_bytes().split(b"\n")
        assert narrow[0] == full[0]
        expected = [line for line in full[1:]
                    if next(csv.reader([line.decode("utf-8")]))[0] in self.PRINCIPLE_NUMBERS]
        assert narrow[1:] == expected
        numbers = [row["number"] for row in constitution_loader.load_principles(
            filename=animal_narrow.PRINCIPLES_FILENAME)]
        assert numbers == list(self.PRINCIPLE_NUMBERS)

    def test_considerations_load_without_digital_mind_entries(self):
        catalog = load_considerations(profiles.prompts_dir(animal_narrow))
        assert catalog.digital_mind_categories == frozenset()
        assert not any(entry.digital_minds_only for entry in catalog.epistemic)
        assert not any("Deferring to specialists" in entry.label for entry in catalog.epistemic)


class TestExperimentalProfileGuard:
    CONFIRMED_LINE = "experimental_profile_confirmed: animal_narrow_experimental"

    @pytest.mark.parametrize("confirmation", [None, True, "animal", "human", "animal_narrow", "Animal_Narrow_Experimental"])
    def test_animal_narrow_without_its_name_as_confirmation_is_refused(self, confirmation):
        sdf_section = {"profile": "animal_narrow_experimental"}
        if confirmation is not None:
            sdf_section["experimental_profile_confirmed"] = confirmation
        with pytest.raises(SystemExit, match=self.CONFIRMED_LINE):
            profiles.refuse_unconfirmed_experimental_profile(animal_narrow, {"sdf": sdf_section})

    def test_animal_narrow_with_its_name_proceeds(self):
        profiles.refuse_unconfirmed_experimental_profile(
            animal_narrow, {"sdf": {"experimental_profile_confirmed": "animal_narrow_experimental"}})

    def test_a_resumed_runs_manifest_confirmation_is_enough(self):
        profiles.refuse_unconfirmed_experimental_profile(
            animal_narrow, {"sdf": {"profile": "animal_narrow_experimental"}},
            {"sdf": {"experimental_profile_confirmed": "animal_narrow_experimental"}})

    def test_animal_and_human_never_need_confirmation(self):
        for profile in (animal, human):
            assert not profiles.is_experimental(profile)
            profiles.refuse_unconfirmed_experimental_profile(profile, {})

    def test_the_run_stops_before_creating_anything_when_unconfirmed(self, tmp_path, monkeypatch):
        config_path = tmp_path / "config.yaml"
        config_path.write_text("sdf:\n  profile: animal_narrow_experimental\n  experimental_profile_confirmed: true\n")
        monkeypatch.setattr("sys.argv", ["run.py", "--config", str(config_path)])
        monkeypatch.setenv("PIPELINE_OUTPUT_ROOT", str(tmp_path / "outputs"))
        monkeypatch.setattr(profiles, "_current", None)
        with pytest.raises(SystemExit, match=self.CONFIRMED_LINE):
            sdf_run.main()
        assert not (tmp_path / "outputs").exists()
