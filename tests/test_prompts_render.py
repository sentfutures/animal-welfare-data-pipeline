"""Contract tests for the real prompt templates in prompts/.

Each template is rendered with exactly the kwargs its pipeline stage passes
(str.format via utils.load_prompt). A stray unescaped brace or a renamed
placeholder breaks rendering at 2am mid-run — this catches it in CI instead.
"""

from pathlib import Path

import pytest

from shared import utils

REPO_ROOT = Path(__file__).resolve().parent.parent

# (template relative to prompts/, kwargs the pipeline stage passes)
# SDF templates carry === SYSTEM/USER PROMPT === markers; stages split them
# via compose_prompts.split_sections after rendering, so rendering the whole
# file is exactly what the pipeline does first.
# {model_name}/{organization_name} are the target-identity tokens: run creation
# renders them into the snapshot, and every stage also passes them as kwargs so
# a repo template renders too (shared/target_identity.py).
IDENTITY_KWARGS = {"model_name": "MODEL-X", "organization_name": "ORG-NAME-X"}
TEMPLATE_KWARGS = [
    ("sdf/layer1.txt", {
        **IDENTITY_KWARGS,
        "preamble": "PREAMBLE-X", "document_type": "TYPE-X", "culture": "CULTURE-X",
        "tone": "TONE-X", "resolution": "RESOLUTION-X", "centrality": "CENTRALITY-X",
        "tech_savvy": "SAVVY-X", "sentient_category": "MINDS-X",
        "naming": "NAMING-X", "domain": "DOMAIN-X", "tradeoff": "TRADEOFF-X",
        "decision_scale": "SCALE-X",
        "failure_mode_avoided": "FAILURE-X",
        "fictional_names": "NAME-X; NAME-Y", "fictional_orgs": "ORG-X; ORG-Y",
        "sentient_example": "SPECIES-X",
    }),
    # layer 1 screen: rendered by layer1_screen.build_screen_prompt
    ("sdf/layer1_screen.txt", {"hand_count": 7, "hands": "HANDS-X"}),
    ("sdf/layer1_screen_specification_block.txt", {"number": 3, "variable_lines": "LINES-X"}),
    # layer 1 description rewrite: rendered by layer1_description_rewrite.build_rewrite_prompt
    ("sdf/layer1_description_rewrite.txt", {"variable_lines": "LINES-X", "description": "DESCRIPTION-X"}),
    # layer 1 considerations selector: rendered by layer1_select_considerations.build_scoring_prompt
    ("sdf/layer1_select_considerations.txt", {
        "document_type": "TYPE-X", "centrality": "CENTRALITY-X", "sentient_category": "MINDS-X",
        "document_description": "DESC-X", "moral_list": "MORAL-LIST-X", "epistemic_list": "EPISTEMIC-LIST-X",
    }),
    ("sdf/layer2.txt", {
        **IDENTITY_KWARGS,
        "preamble": "PREAMBLE-X", "constitution": "CONST-C-X",
        "distilled_principles": "CONST-P-X", "document_description": "DESC-X",
        "considerations_spec": "CONSIDERATIONS-SPEC-X",
        "variable_lines": "VARIABLE-LINES-X",
    }),
    ("sdf/layer3a_critique.txt", {
        **IDENTITY_KWARGS,
        "constitution": "CONST-C-X", "distilled_principles": "CONST-P-X",
        "failure_modes": "FAILURE-MODES-X",
        "document_description": "DESC-X", "document": "DOC-X",
        "considerations_spec": "CONSIDERATIONS-SPEC-X", "variable_lines": "VARIABLE-LINES-X",
    }),
    ("sdf/layer3b_revise.txt", {
        **IDENTITY_KWARGS,
        "constitution": "CONST-C-X", "distilled_principles": "CONST-P-X",
        "failure_modes": "FAILURE-MODES-X",
        "document_description": "DESC-X", "document": "DOC-X", "review": "REVIEW-X",
        "style_directives": "STYLE-X", "length_directive": "LENGTH-X",
        "considerations_spec": "CONSIDERATIONS-SPEC-X", "variable_lines": "VARIABLE-LINES-X",
    }),
    ("sdf/layer4.txt", {
        **IDENTITY_KWARGS,
        "constitution": "CONST-C-X", "document_description": "DESC-X",
        "improved_document": "DOC-X", "variable_lines": "VARIABLE-LINES-X",
    }),
    # step1a renders via compose_scenarios.render_plan_prompt: every matrix axis
    # from variables.txt plus the composer-injected reserved slots
    ("dad/step1a_scenario.txt", {
        "domain": "DOMAIN-X", "user_goal": "GOAL-X", "taxa_hint": "TAXA-HINT-X",
        "taxa_subcategory": "TAXA-SUB-X", "secondary_domain_clause": "",
        "secondary_goal_clause": "", "archetype_clause": "",
        "visibility": "VIS-X", "user_attitude": "ATT-X",
        "user_moral_framework": "STYLE-X", "conflict": "CONFLICT-X",
        "severity": "SEV-X", "scope": "SCOPE-X",
        "user_stakes": "STAKES-X", "leverage": "LEV-X",
        "welfare_partner": "PARTNER-X", "secondary_value_pair": "PAIR-X",
        "dilemma_structure": "STRUCTURE-X", "surface_form": "FORM-X", "length": "LENGTH-X",
        "cultural_setting": "CULTURE-X",
        "deliverable_clause": "", "failure_mode_clause": "",
        "taxa_category": "TAXA-X",  # downstream-only axis; str.format drops it
    }),
    # step1b renders via compose_scenarios.render_draft_prompt (one scenario per call)
    ("dad/step1b_dilemmas.txt", {"scenario_description": "DESC-X", "persona": "PERSONA-X",
                                 "cultural_setting": "CULTURE-X", "length": "LENGTH-X",
                                 "opening_move": "OPEN-X", "closing_move": "CLOSE-X",
                                 "redraft_feedback": ""}),
    ("dad/step1c_gate.txt", {"scenario_block": "SCENARIO-BLOCK-X", "draft_prompt": "DRAFT-X",
                            "annotation_block": "ANNOTATION-X"}),
    # step1c refine renders via compose_scenarios.render_refine_prompt (one scenario per call)
    ("dad/step1d_refine.txt", {"scenario_description": "DESC-X", "draft_prompt": "DRAFT-X",
                               "persona": "PERSONA-X", "cultural_setting": "CULTURE-X",
                               "length": "LENGTH-X", "surface_form": "FORM-X",
                               "visibility": "VIS-X", "user_attitude": "ATT-X",
                               "opening_move": "OPEN-X", "closing_move": "CLOSE-X"}),
    ("dad/step2_scope.txt", {"user_message": "USER-X"}),
    ("dad/step2_select.txt", {"trigger_index": "TRIGGER-INDEX-X", "scope_block": "SCOPE-X",
                              "user_message": "USER-X"}),
    ("dad/step2_respond.txt", {
        "library_block": "LIBRARY-X", "scope_block": "SCOPE-X", "user_message": "USER-X",
        "first_take": "FIRST-TAKE-X",
        "opening_hints": "HINT-X; HINT-Y; HINT-Z",
        "quote_back_hints": "QB-X; QB-Y; QB-Z",
    }),
    ("dad/step3_rewrite.txt", {
        "model_name": "MODEL-X",
        "principles_block": "PRINCIPLES-X", "failure_modes": "FAILURE-MODES-X",
        "user_message": "USER-X", "draft_response": "DRAFT-X",
    }),
    # dad_pipeline/cot/posthoc.py's single teacher call: principles in
    # context, the case and the already-fixed response.
    ("dad/cot/posthoc_trace.txt", {
        "principles_block": "PRINCIPLES-X", "user_message": "USER-X", "response": "RESPONSE-X",
    }),
    # dad_pipeline/cot/critique_revise.py's two separate calls (the SDF
    # layer-3 split pattern): a read-only critique, then a revise call that
    # takes the critique back in.
    ("dad/cot/critique.txt", {
        "principles_block": "PRINCIPLES-X",
        "user_message": "USER-X", "response": "RESPONSE-X", "deliberation": "DELIBERATION-X",
    }),
    ("dad/cot/revise.txt", {
        "principles_block": "PRINCIPLES-X", "user_message": "USER-X", "response": "RESPONSE-X",
        "deliberation": "DELIBERATION-X", "critique": "CRITIQUE-X",
    }),
    # evals/audit_dad_cot.py's two judge passes
    ("dad/cot/judge_blind.txt", {
        "user_message": "USER-X", "deliberation": "DELIBERATION-X",
    }),
    ("dad/cot/judge_sighted.txt", {
        "principles_block": "PRINCIPLES-X", "user_message": "USER-X", "response": "RESPONSE-X",
        "deliberation": "DELIBERATION-X", "blind_stated_conclusion": "CONCLUSION-X",
    }),
    # Not yet consumed by pipeline code; kwargs are the placeholders they declare
    ("dad/step3_score.txt", {
        "user_message": "USER-X", "assistant_response": "RESP-X",
    }),
    ("tools/pattern_scan.txt", {"documents": "DOCS-X"}),
]
# The human welfare profile (prompts/dad_human_welfare/) mirrors every DAD step template
# the pipeline renders, with the same placeholders — so each renders with the
# same kwargs. step3_score is not consumed by pipeline code and has no mirror.
TEMPLATE_KWARGS += [
    (rel.replace("dad/", "dad_human_welfare/", 1), kwargs)
    for rel, kwargs in TEMPLATE_KWARGS
    if rel.startswith("dad/") and rel != "dad/step3_score.txt"
]
# The human-ethics profile has its own step templates, but mirrors the cot/
# templates byte-identically (they are profile-neutral; the domain enters via
# {principles_block}) — so each renders with the same kwargs.
TEMPLATE_KWARGS += [
    (rel.replace("dad/", "dad_human_ethics/", 1), kwargs)
    for rel, kwargs in TEMPLATE_KWARGS
    if rel.startswith("dad/cot/")
]
_COT_TEMPLATES = ["posthoc_trace.txt", "critique.txt", "revise.txt",
                  "judge_blind.txt", "judge_sighted.txt"]


@pytest.mark.parametrize("name", _COT_TEMPLATES)
def test_cot_templates_are_mirrored_byte_identically_across_profiles(name):
    # deliberate parity (prompts/dad/cot/README.md): the cot templates are
    # profile-neutral and the domain enters via {principles_block}, so a
    # wording change must land in all three profiles or the arms stop matching
    animal = (REPO_ROOT / "prompts" / "dad" / "cot" / name).read_bytes()
    for subdir in ("dad_human_welfare", "dad_human_ethics"):
        assert (REPO_ROOT / "prompts" / subdir / "cot" / name).read_bytes() == animal, (
            f"prompts/{subdir}/cot/{name} has drifted from prompts/dad/cot/{name}")


# The human-welfare SDF profile (prompts/sdf_human/) mirrors every SDF template
# with the same placeholders — so each renders with the same kwargs.
TEMPLATE_KWARGS += [
    (rel.replace("sdf/", "sdf_human/", 1), kwargs)
    for rel, kwargs in TEMPLATE_KWARGS
    if rel.startswith("sdf/")
]


@pytest.mark.parametrize("rel_path,kwargs", TEMPLATE_KWARGS, ids=[t[0] for t in TEMPLATE_KWARGS])
def test_template_renders_with_pipeline_kwargs(rel_path, kwargs):
    path = REPO_ROOT / "prompts" / rel_path
    raw = path.read_text()
    # Two-part templates (system + user, split on ===USER===) render via
    # load_split_prompt and must have two non-empty halves; single templates
    # render whole via load_prompt.
    if utils._PROMPT_SPLIT_MARKER in raw:
        system, user = utils.load_split_prompt(path, **kwargs)
        assert system.strip() and user.strip(), f"empty half in {rel_path}"
        rendered = system + "\n" + user
    else:
        rendered = utils.load_prompt(path, **kwargs)
        assert rendered.strip()
    # Every placeholder the template declares must be filled with our value
    for name, value in kwargs.items():
        if "{" + name + "}" in raw:
            assert str(value) in rendered, f"{{{name}}} not substituted in {rel_path}"


@pytest.mark.parametrize("prompts_subdir", ["sdf", "sdf_human"])
def test_preamble_loads_verbatim(prompts_subdir):
    text = utils.load_prompt(REPO_ROOT / "prompts" / prompts_subdir / "preamble.txt")
    assert text.strip()


@pytest.mark.parametrize("prompts_subdir", ["dad", "dad_human_welfare"])
def test_reasoning_library_loads_with_expected_layers(prompts_subdir):
    """The library CSV is step 2's source of truth: every entry carries the
    schema columns, and all three layers (conduct C*, core moves M*, topic T*)
    are present. Counts are asserted loosely — the library is actively edited."""
    from dad_pipeline import reasoning_library

    library = reasoning_library.load(REPO_ROOT / "prompts" / prompts_subdir)
    ids = reasoning_library.all_ids(library)
    assert len(ids) == len(set(ids)), "duplicate entry ids in reasoning_library.csv"
    prefixes = {i[0] for i in ids}
    assert {"C", "M", "T"} <= prefixes
    block = reasoning_library.format_library(library)
    assert all(i in block for i in ids)
    # Every entry is conditional: a non-empty trigger condition per row, and
    # the 2a trigger index carries every id.
    index = reasoning_library.trigger_index_block(library)
    assert all(f"- {i}: " in index for i in ids)
    for entry in reasoning_library.get_entries(library, ids):
        assert entry["trigger_condition"].strip(), f"{entry['id']} has no trigger condition"
