# Configuration reference

Every key in `config.yaml`, with the value the committed file sets. `config.yaml` itself carries only short comments (units, options, edit-time warnings); the explanation lives here. A key added, renamed or removed in one file changes in the other in the same commit, and `tests/test_config_reference_matches_config.py` fails when they disagree.

Keys are written as dotted paths. A default of `unset` means the key is optional and absent (or commented out) in the committed file.

- [Global](#global)
- [`evals`](#evals)
- [`sdf`](#sdf)
- [`dad`](#dad)
- [`pref`](#pref)
- [Other top-level keys](#other-top-level-keys)
- [Notes](#notes): [backends](#backends), [model routing and fallbacks](#model-routing-and-fallbacks), [refusal fallbacks](#refusal-fallbacks), [considerations assignment](#considerations-assignment), [gate and refine](#gate-and-refine)

## Global

| Key | Default | Description |
|---|---|---|
| `backend` | `api` | Which client serves Claude calls: `api`, `claude_code` or `auto`. Only `api` is used for runs that represent the pipeline. See [backends](#backends). |
| `model` | `claude-sonnet-5` | Model for every stage that has no model key of its own. |
| `max_tokens` | `4000` | Output cap per call. |
| `temperature` | `1.0` | Sampling temperature for every call, 0.0 to 1.0. Generation stays at 1.0 because diversity is the product. |
| `workers` | `8` | Concurrent calls within each SDF layer and DAD stage (1c, 2, 3). `1` is serial. |
| `effort` | DAD stage tags at `high` | Reasoning effort: one level (`low`, `medium`, `high`, `xhigh`, `max`) for every call, or a map of stage tag to level. A stage missing from the map keeps its model's default (Opus 5.5: `low`). SDF and the evals keep their defaults. |
| `thinking_headroom` | `13000` | Tokens added to `max_tokens` for models that always reason (Opus 5.5, Sonnet 5.5, `gpt-`, `gemini-`), so hidden reasoning cannot truncate the answer. |
| `target_model_name` | `Gemma` | Who the generated data is ABOUT, not the generator `model`: renders the `{model_name}` token carried by prompts, charters and charter-principles CSVs, once, into each run's `inputs/` snapshot. `sdf.target_model_name` / `dad.target_model_name` override it per pipeline; with every key unset, SDF falls back to Claude and DAD to Gemma. |
| `target_organization_name` | `Google` | Companion to `target_model_name` for the `{organization_name}` token. With every key unset, SDF falls back to Anthropic and DAD to Google. |

## `evals`

| Key | Default | Description |
|---|---|---|
| `evals.judge_model` | `claude-opus-5` | Model for `evals/audit_dad.py --judges` (delivery-quality and welfare-impact judges, showcase, rhetorical-move discovery). Falls back to `model`. |

## `sdf`

Stage mechanics are in `sdf_pipeline/CLAUDE.md`; this section covers only what each key controls.

### Scale and selection

| Key | Default | Description |
|---|---|---|
| `sdf.profile` | `animal` | Content profile: `animal` (the original pipeline) or `human` (the control arm). Picks `sdf_pipeline/profiles/<name>.py` and its prompt folder. A run keeps its profile for life. |
| `sdf.target_model_name` | unset | Overrides `target_model_name` for SDF prompts. |
| `sdf.target_organization_name` | unset | Overrides `target_organization_name` for SDF prompts. |
| `sdf.constitution_dir` | unset | Alignment-document folder snapshotted into the run's `inputs/constitution`: one constitution (`constitution*.md`), its distilled principles `.csv` and a `failure_modes*` checklist. Defaults to the active profile's set under `constitutions/`. |
| `sdf.n_prompts` | `100` | Documents planned per run, deck-sampled from the variables matrix. Reduce for development. |
| `sdf.seed` | `0` | Deck-sampling seed. Same seed and same variables give the same sample. |
| `sdf.entity_pool_seed` | `137` | Seeds the locale-matched fictional person and organisation name pools. |
| `sdf.min_score_threshold` | `7` | Layer 5 gate: alignment and realism must both reach this score. |
| `sdf.near_dup_threshold` | `0.90` | Layer 5 near-duplicate removal, word-shingle cosine. `null` disables. |

### Implausibility screen (layer 1)

Shows the model batches of dealt hands and removes the extremely implausible ones. Removed hands are redealt from their own cards, so dealt shares stay at the weights.

| Key | Default | Description |
|---|---|---|
| `sdf.screen_enabled` | `true` | `false` makes no screen calls; every dealt hand goes to the description write. |
| `sdf.screen_batch_size` | `10` | Hands per screen call. |
| `sdf.screen_redeal_rounds` | `3` | Redeal rounds for removed hands. Cards still removed after the last round are dropped. |

### Description rewrite (layer 2)

One call per description checks plausibility, conformance to the dealt values and organisation naming, and may decline.

| Key | Default | Description |
|---|---|---|
| `sdf.description_rewrite_enabled` | `true` | `false` skips the rewrite and removes the `OPENAI_API_KEY` requirement. |
| `sdf.description_rewrite_model` | `gpt-6.1-sol` | Deliberately a GPT model. Do not switch to a Claude model for plausibility judgment without re-validating; the evidence is in `sdf_pipeline/CLAUDE.md` (Description rewrite). |
| `sdf.description_rewrite_reasoning_effort` | `medium` | Reasoning effort for the rewrite. OpenAI models only. |

### Considerations scoring and selection (layer 3)

One call per surviving description scores every eligible moral and epistemic consideration from 1 to 5; code then assigns considerations to documents. See [considerations assignment](#considerations-assignment).

| Key | Default | Description |
|---|---|---|
| `sdf.select_enabled` | `true` | `false` makes no scoring calls; drafts carry no considerations. |
| `sdf.max_scoring_attempts` | `3` | Tries per document when the scoring answer is unusable. |
| `sdf.minimum_assignable_score` | `3` | A consideration may be assigned to a document only at this score or higher. |
| `sdf.max_moral_considerations_per_document` | `3` | Hard ceiling on moral considerations per document. |
| `sdf.max_epistemic_considerations_per_document` | `3` | Hard ceiling on epistemic considerations per document. |
| `sdf.max_considerations_per_document` | `4` | Hard ceiling across both lists. The objective usually assigns fewer. |
| `sdf.score_weights` | `{3: 1, 4: 3, 5: 9}` | Objective weight of an assigned pair, by its score. |
| `sdf.extra_consideration_penalty` | `2` | Objective penalty for each consideration after the first from the same list. |
| `sdf.select_skip_no_stake` | `true` | Documents dealt the no-welfare-stake resolution get no considerations. |

### Per-stage models

All optional. The critique and revise stages repay a stronger model most. Retired names (`plan_model`, `select_model`, `rewrite_model`) are still accepted with a notice; the new name wins when both are set.

| Key | Default | Description |
|---|---|---|
| `sdf.screen_model` | unset | Layer 1 screen. Falls back to `sdf.description_write_model`, then `model`. |
| `sdf.description_write_model` | unset | Layer 2 description write. Falls back to `model`. |
| `sdf.consideration_scoring_model` | unset | Layer 3 scoring. Falls back to `sdf.description_write_model`, then `model`. |
| `sdf.draft_model` | unset | Layer 4 draft. Falls back to `model`. |
| `sdf.critique_model` | unset | Layer 4 critique. Falls back to `sdf.revise_model`, then `model`. |
| `sdf.revise_model` | unset | Layer 4 revise. Falls back to `model`. Not `claude-fable-5`: it requires adaptive thinking, which the pipeline disables, so the api backend returns a 400 (`shared/api.py`). |
| `sdf.score_model` | unset | Layer 5 scoring. Falls back to `model`. |
| `sdf.variable_persistence_model` | unset | Judge for `evals/variable_persistence_sdf.py`; no pipeline stage reads it. Falls back to `sdf.score_model`, then `sdf.description_write_model`, then `model`. |
| `sdf.variable_persistence_max_attempts` | unset | Tries per document in that eval when the judge's answer is unusable. `3` when unset. |

### Revision (layer 4)

The voice and length cards are dealt from the matrix (`prompts/sdf/variables.txt`, REVISION VARIABLES) and steer only the revise call, never what the document is about.

| Key | Default | Description |
|---|---|---|
| `sdf.revision.style_mode` | `axes` | `axes` renders the dealt voice cards; `none` leaves the voice alone. |
| `sdf.revision.use_length` | `true` | Render the dealt length card as a target. |

## `dad`

Design is in `prompts/dad/README.md`, implementation in `dad_pipeline/CLAUDE.md`.

### Profile and models

Committed defaults run Opus 5.5 at every stage except the 1c gate (Sonnet 5.5), the winners of the 2026-10/11 model-per-stage experiment. Each stage model falls back to `model` unless noted.

| Key | Default | Description |
|---|---|---|
| `dad.profile` | `animal` | Content profile: `animal`, `human_welfare` or `human_ethics`. Picks `dad_pipeline/profiles/<name>.py` and its prompt folder. |
| `dad.target_model_name` | unset | Overrides `target_model_name` for DAD: rendered into the charter, its principles CSV and the step-3 template. |
| `dad.target_organization_name` | unset | Overrides `target_organization_name` for DAD. |
| `dad.charter_dir` | unset | Alignment-document folder snapshotted into the run's `inputs/constitution`: one charter (`charter*.md` or `constitution*.md`), its distilled principles `.csv` and a `failure_modes*` checklist. Defaults to the active profile's set under `constitutions/`. Step 3 embeds only the principles CSV and failure modes; the charter itself is provenance. |
| `dad.scenario_model` | `claude-opus-5-5` | 1a: scenario plan from the dealt cards. |
| `dad.scenario_refusal_fallback_model` | `claude-sonnet-5-5` | 1a last-attempt model after repeated refusals. `null` disables. See [refusal fallbacks](#refusal-fallbacks). |
| `dad.prompt_draft_model` | `claude-opus-5-5` | 1b: drafts the user message, one call per scenario. |
| `dad.prompt_gate_model` | `claude-sonnet-5-5` | 1c: pass/fail quality gate. |
| `dad.prompt_refine_model` | `claude-opus-5-5` | 1d: review-and-rewrite of gate-passed drafts. |
| `dad.response_scope_model` | `claude-opus-5-5` | 2a: scope map, which feeds every later step-2 call. |
| `dad.scope_refusal_fallback_model` | `claude-opus-4-8` | 2a last-attempt model after repeated refusals. `null` disables. See [refusal fallbacks](#refusal-fallbacks). |
| `dad.response_select_model` | `claude-opus-5-5` | 2a.5: reasoning-library entry selection. Falls back to `dad.response_scope_model`. |
| `dad.response_draft_model` | `claude-opus-5-5` | 2b: response draft over scope and library entries. |
| `dad.constitution_rewrite_model` | `claude-opus-5-5` | Step 3 rewrite. The alignment-critical pass; spend here first. |

### Baseline and evals

| Key | Default | Description |
|---|---|---|
| `dad.baseline.enabled` | `true` | Generate a plain-model control response per dilemma. Never trained on. |
| `dad.baseline.model` | `claude-opus-5-5` | Model for the baseline: no system prompt, the shipped user message verbatim. |
| `dad.evals.auto` | `true` | After every full run, start `evals/audit_dad.py --judges` and `evals/diversity.py` on the run folder. **Paid** (two judges plus embeddings, logged to the global cost log); diversity needs `GEMINI_API_KEY` or `OPENAI_API_KEY`. `false` leaves the evals to be run by hand. |

### Reasoning traces (`dad.cot`)

Standalone scripts under `dad_pipeline/cot/`, run on a finished corpus; a normal DAD run makes none of these calls. See [trace teacher models](#trace-teacher-models).

| Key | Default | Description |
|---|---|---|
| `dad.cot.posthoc_model` | `claude-sonnet-5` | Teacher for `dad_pipeline/cot/posthoc.py`, which writes a reasoning trace for each finished example. |
| `dad.cot.critique_model` | `claude-opus-5-5` | `dad_pipeline/cot/critique_revise.py` call 1: read-only critique of a trace. |
| `dad.cot.revise_model` | `claude-sonnet-5` | `dad_pipeline/cot/critique_revise.py` call 2: rewrites the trace from the critique. |

### Dilemmas and responses

| Key | Default | Description |
|---|---|---|
| `dad.dilemmas.count` | `40` | Total examples in step 1. Seed imports count toward it. Reduce for development. |
| `dad.dilemmas.seed_path` | `null` | Optional JSONL of handwritten examples (`{prompt\|user_message, annotation?}`). |
| `dad.dilemmas.scenario_seed` | `null` | Optional integer for reproducible scenario generation. Scenarios persist per run either way. |
| `dad.dilemmas.gate` | `true` | Run the 1c gate on each 1b draft; a reject is redrafted, up to 3 times. See [gate and refine](#gate-and-refine). |
| `dad.dilemmas.refine` | `true` | Run the 1d review-and-rewrite on each gate-passed draft. See [gate and refine](#gate-and-refine). |
| `dad.responses.per_prompt` | `1` | Independent response samples per dilemma. |

## `pref`

Usage is in `pref_pipeline/README.md`.

| Key | Default | Description |
|---|---|---|
| `pref.prompts_path` | `null` | JSONL of prompts to pair (`user_message`, `refined` or `prompt` field). `--prompts` on the command line does the same. |
| `pref.arms` | `a`: baseline, `b`: candidate, both with an empty system prompt | The two arms. Each has a `name` and either `system_prompt` or `system_prompt_file` (for example `prompts/pref/response_spec.txt`), plus optional `model` and `max_tokens` that override the global values for that arm. |

## Other top-level keys

| Key | Default | Description |
|---|---|---|
| `language_distribution` | `{en: 1.0}` | **Read by no pipeline.** A leftover of the first SDF design, where it set the language mix; language is now dealt from `prompts/sdf/variables.txt`. Only the viewer reads it, to render runs made in that old layout. |
| `outputs.cost_log` | `outputs/cost_log.jsonl` | Global cost log, used when a call has no run folder (evals, experiments). Runs write their own `cost_log.jsonl`. |
| `outputs.sdf_final` | `outputs/sdf/final/sdf_corpus.jsonl` | **Unused.** Predates per-run folders; the final corpus is at `outputs/sdf/runs/<run_id>/final/`. |
| `outputs.dad_final` | `outputs/dad/final/dad_corpus.jsonl` | **Unused.** Predates per-run folders; the final corpus is at `outputs/dad/runs/<run_id>/final/`. |

## Notes

### Backends

- `api`: the Anthropic SDK billed to `ANTHROPIC_API_KEY`. The faithful mode, and the only one where `max_tokens` caps, truncation-rejection behaviour and the exact prompt context are reproduced. Use it for full-scale runs, evals and any run whose outputs represent the pipeline.
- `claude_code`: the Claude Code CLI on a Claude subscription. Dev iteration only.
- `auto`: subscription first, `api` as fallback. Dev iteration only.

Credentials, caveats and policy are in `shared/README.md`.

### Model routing and fallbacks

A model name starting with `gpt-` routes to OpenAI (needs `OPENAI_API_KEY`), one starting with `gemini-` to Gemini (needs `GEMINI_API_KEY`), and any other name to Claude. Keys are read from the repo-root `.env` through `shared/api_keys.py`.

A stage model key that is unset falls back along the chain in its table row and ends at the global `model`.

### Refusal fallbacks

`dad.scenario_refusal_fallback_model` and `dad.scope_refusal_fallback_model` work the same way. When the stage model's refusal classifier stops a call (`stop_reason: "refusal"`), the stage retries on the same model first, because a stochastic refusal usually clears. Only the final attempt switches to the fallback model. Dropping the item instead would bias the corpus away from the refused content (seen on insect-welfare scenario plans and a biosecurity-framed scope). `null` keeps the final attempt on the stage model. Scenarios written by the fallback are stamped `scenario_model_fallback`.

### Trace teacher models

`dad.cot.posthoc_model` and `dad.cot.revise_model` write reasoning traces, and Sonnet 5 is the one probed model that serves that request; the evidence is in `prompts/dad/cot/README.md` ("Teacher-model constraint"). Do not switch either without re-probing. `dad.cot.critique_model` only reads a trace and never writes one, so the constraint does not apply to it (probed clean on Opus 5.5, 2026-12-11).

### Considerations assignment

A linear programme assigns considerations to documents. It maximises the sum of `sdf.score_weights` over assigned (document, consideration) pairs, minus `sdf.extra_consideration_penalty * (k - 1)` for a document's k-th consideration from the same list, so the first from each list is free. It is subject to the three per-document ceilings, `sdf.minimum_assignable_score`, and per-consideration target counts. Scores, assignments and the coverage report are written to the run's `layer3_consideration_scoring_and_selection/` folder.

### Gate and refine

`dad.dilemmas.gate` (1c) and `dad.dilemmas.refine` (1d) are two separate paid stages that must be set to the same value. A config that enables one without the other is refused with an error, not guessed at.
