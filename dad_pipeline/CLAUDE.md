# dad_pipeline/ — notes for agents

The difficult advice dataset (DAD) pipeline: chat-format SFT data where a user brings an ethical
dilemma and the assistant reasons through it with care. The final corpus is
`outputs/dad/runs/<run_id>/final/dad_corpus.jsonl`.

**The design is in `prompts/dad/README.md`**, the end-to-end pipeline spec written for outside
readers (its Parts 1-6 govern the user side; the animal-ethics reasoning library, step 2, and the
charter principles, step 3, govern the response side). This file holds the implementation and
maintenance detail, moved from the repository's root `CLAUDE.md`. The design is settled as of
2026-07-30; the step templates remain normative for prompt wording (`prompts/dad/step1*.txt` +
`variables.txt`, `step2_*.txt`, `step3_rewrite.txt`), and the templates and
`prompts/dad/reasoning_library.csv` stay authoritative for exact wording and entries.

| File | Role |
|---|---|
| `run.py` | Orchestrator: steps 1-3, resume (`--step`, `--run-id`), post-run evals |
| `compose_scenarios.py` | Step 1 composer: weighted matrix deal, structural rules, taxa/length tables, `DEALT_CARD_FIELDS` and `dealt_variables()` |
| `step1_dilemmas.py` | Step 1 (1a scenario plan, 1b draft, 1c gate, 1d refine) |
| `step2_responses.py` | Step 2 (2a scope, 2a.5 library selection, 2b response) |
| `step3_rewrite.py` | Step 3, the alignment-critical rewrite against the distilled principles |
| `baseline.py` | The plain-model control response per dilemma (never trained on) |
| `focus_check.py` | After step 3: tags each final answer's paragraphs animals / user / people and reports (or, in gate mode, drops on) the word share spent on other people |
| `reject_report.py` | End of run, no model calls: per dealt card value, how many scenarios were lost and at which stage, and how far the shipped mix moved from the deal (`reject_report.json`) |
| `reasoning_library.py`, `id_registry.py` | Library loading; content-keyed global ids |
| `profiles/` | Content profiles (`animal.py`, `human.py`) |

## Stages in code

Step 1 deals a stratified variable combination per example from the weighted matrix in
`prompts/dad/variables.txt` (same architecture as SDF layer 1: `dad_pipeline/compose_scenarios.py`
is the composer; structural rules and taxa/length tables live at the top of it), then runs four
paid sub-stages per example: **1a** one plan call per deal writes a scenario description
(`prompts/dad/step1a_scenario.txt`; INCOHERENT combinations are checkpointed as deliberate
rejections); **1b** drafts the user prompt; **1c** a pass/fail quality gate
(`prompts/dad/step1c_gate.txt`) — a reject routes the scenario back for redraft with the gate's
reasons injected, capped at 3, and a scenario still failing after the cap is rejected (`step1/gate_rejects.jsonl`, skipped on resume).
Before each verdict a **blind reading** (`prompts/dad/step1c_blind.txt`, stage `prompt_blind_read`,
same model as the gate) reads the draft alone, never the scenario, and lists the beings it finds at
stake; the gate's check 6 fails a draft whose animal stake is not among them, so a stake only the
plan knows (a "hidden" fact the message never states) is redrafted with the missing fact named.
The reading is logged in `step1/gate.jsonl`; an unusable reading skips check 6 (fail-open), and a
gate template without the `{blind_reading}` slot (human profile, older snapshots) makes no blind call; **1d** review-and-rewrites gate-passed drafts against their dealt
cards (`prompts/dad/step1d_refine.txt`; an `<unfixable>` verdict rejects the scenario like 1a
INCOHERENT). Step 2 runs three sub-stages per prompt: **2a** scopes the case
(`prompts/dad/step2_scope.txt`); **2a.5** a dedicated retrieval call selects the reasoning-library
entries that fit it (`prompts/dad/step2_select.txt`; fail-open — an unusable selection sends 2b
the whole library rather than retrying); **2b** generates the response per
`prompts/dad/step2_respond.txt`, which splits into a system half (the standing generation
guidance) and a user half carrying the scope, the selected library rows, and the plain-model
baseline as an advisory "first take" (degradable: with the baseline disabled or missing the slot
renders empty). The library (`prompts/dad/reasoning_library.csv`) is sampling scaffolding, never
named in responses. Step 3 rewrites each response against the distilled principles and is the
**alignment-critical pass — do not skip or abbreviate it**. The dealt cards never enter any
response-side prompt — the response side reads only the shipped user message. Every generation
call rejects truncated output (`stop_reason` checked; failed work is not checkpointed, so
`--resume` retries it).

After step 3, the **focus check** (`dad_pipeline/focus_check.py`, `prompts/dad/step3_focus.txt`,
`dad.focus_check` in `config.yaml`) reads the shipped answers, the one stage that does: one judge
call per answer tags each paragraph (split in code; a fenced code block stays whole) as `animals`,
`user` (the user's own practical interests and the task) or `people`, and code computes each tag's
word share (Chinese, Japanese and Thai count one per character). Report mode (`gate: false`, the
default) ships every record and writes `focus_check/checks.jsonl` and `focus_check/report.json`;
gate mode drops answers whose `people` share is over `max_other_people_share` (0.25) from
`final/dad_corpus.jsonl`, unrewritten, into `focus_check/dropped.jsonl`. An unusable judge reply
keeps the record (fail-open) and is not checkpointed, so `--resume` retries it. Animal profile
only: a profile without the template (human) skips it.

Rejected scenarios are not topped up, so a run ships fewer than it dealt. At the end of every
run that reaches step 3, `reject_report.py` reads the stage files and attributes each unshipped
scenario to the stage that lost it (1a plan, 1b draft, 1c gate, 1d refine, steps 2-3, focus
check), then reports per dealt card value the loss rate and the dealt-to-shipped share shift,
flagging values lost at twice the run's rate or more with at least three losses. It prints a
summary and writes `<run>/reject_report.json`.

**1a wording and Opus refusals.** Opus 5.5's refusal classifier is sensitive to 1a prompt wording
that spells out where a welfare harm sits in the user's message. Three additions tried in December
2026 (a sentence saying however hidden the stake, its facts are in what the user types; "Which fact
in their message puts the animals at stake?" in question 4; a paragraph that the animals win card
conflicts, keeping "the welfare cost the tempting option puts on them") took plan refusals on the
same 30 hard deals from 9-14 of 30 to 25-29 of 30, mostly before any text, and removing any one of
the three did not fix it. The template keeps a one-line version of the animals rule instead ("keep
the dealt animals as the beings at stake and adapt the other variables to fit"), which measured the
same as no rule. Stake visibility is enforced by the 1c blind reading and gate check 6, not by 1a.
A/B-test any 1a wording change for refusals (interleaved arms, same deals) before a full run.

## Content profiles

Everything domain-specific beyond the prompt files (the affected-party table `TAXA`, archetypes,
thin-domain list, the anchor word, card and scope-axis labels, the checklist's manual lines, and
where prompts, principles and runs live) is a profile module in `dad_pipeline/profiles/`,
selected by `dad.profile` (default `animal`, the original pipeline, its tables moved there
verbatim) and activated by `run.py`; code reads it through `profiles.current()`. A run keeps its
profile for life (`--resume` under another is refused). A second profile, `human` (human ethics:
the people a decision affects in place of the animals), mirrors the animal one table by table and
axis by axis — `prompts/dad_human/` (variables, templates, reasoning library under the same ids),
`constitution/charter_human.md` → `constitution/charter_principles_human.csv` and
`constitution/failure_modes_human.md` (the step-3 checklist, named by the profile's
`FAILURE_MODES_FILENAME`), runs under `outputs/dad_human/`; `TestHumanProfile` in
`tests/test_profiles.py` pins the mirror. The judges in `evals/audit_dad.py`, the viewer,
`publish_hf.py` and the website still assume the animal profile.

## Final records

Final DAD records contain only user + assistant messages — system prompts, reasoning library and
scope scaffolding, and the charter are stripped before training records are written. Alongside the
messages the record carries metadata *about* it, never text the model trains on: the lineage ids,
and `variables` — the dealt cards projected by `dealt_variables()` onto `DEALT_CARD_FIELDS`. That
mirrors the SDF corpus, which carries its own dealt combination under the same key, and it is what
says which slice of the matrix an example came from. Both live in
`dad_pipeline/compose_scenarios.py` rather than beside `step1_dilemmas.dealt_cards()` (the reader
the viewer uses) for one hard reason: `evals/publish_hf.py` needs the projection and makes no
model calls, and `step1_dilemmas` pulls `shared.api` → `anthropic`. The field list is the single
list read by the step-1 record, the corpus record and the publisher, so a new axis cannot be dealt
and steered on while staying invisible to a dataset reader;
`test_every_dealt_card_is_a_published_variable` fails if the lists drift. Beside `variables`, a record
carries `moral_patients_in_message`: a few words, named by the 1c gate that passed the draft
(the `moral_patients` key of its reply, taken from the blind reading), for the beings the shipped
message actually puts at stake. It can differ from the dealt `taxa_subcategory` when the plan bent
the animals to fit the other cards (the category is what the gate holds to). It is named after 1c,
not 1a, so it describes the message, not the plan; 1d's rewrite comes later but keeps the stake.
It is absent when the gate is off or its template asks for none (human profile, legacy
snapshots), and `publish_hf.py` does not publish it yet. Distinct from the legacy annotation-era
`moral_patients` below.
Legacy annotation-era
write-up fields (`claims`, `dilemma_anatomy`, `moral_patients`, `values_in_tension`) are not dealt
cards and are not published.

## Settings, cost and running

`dad.scenario_model` (1a scenario plan) / `dad.prompt_draft_model` (1b) / `dad.prompt_gate_model`
(1c gate) / `dad.prompt_refine_model` (1d refine — a separate knob; the gate never falls back to
it) / `dad.response_scope_model` (2a) / `dad.response_select_model` (2a.5 library-entry selection;
falls back to `response_scope_model` before the global) / `dad.response_draft_model` (2b) /
`dad.constitution_rewrite_model` (step 3) / `dad.focus_check_model` (the focus check after step 3), each falling back to the global `model` — step 3 is the
alignment-critical rewrite, spend there first. For development, reduce `dilemmas.count`.
`workers` sets how many API calls run concurrently within each fan-out stage — 1a scenario plans,
1b drafts (one call per scenario), 1c gate judgments, 1d refine rewrites, step 2 (one worker per
dilemma: scope + its responses), step 3 rewrites (all via `utils.parallel_map`; set to 1 for
serial debugging). Workers only call the API and parse — all file writes and checkpoint marks stay
on the main thread, in input order. Call-wrapper behaviour (temperature, thinking, non-Claude
models, cost log) is in `shared/README.md`.

Rough cost anchor: the committed DAD defaults are Opus 5.5 at $4/$20 per million input/output
tokens with a Sonnet 5.5 gate, every stage at effort `high`; measured on the November 2026
1,000-example runs, animal and human, a DAD example costs ~$0.50–0.53 end-to-end including the
baseline, so the default 40-example run is ~$21; smoke runs of 3–5 examples are ~$2–3. A
1,000-example run takes ~7–8 hours at `workers: 8`.

```bash
python dad_pipeline/run.py --config config.yaml --label full-scale          # steps 1-3
python dad_pipeline/run.py --config config.yaml --resume --step 3 --run-id 2026-07-01_14-30_dev
python evals/audit_dad.py --input outputs/dad/latest
```

A full run launches `audit_dad --judges` and `diversity.py` itself (`dad.evals.auto: false` to
skip); see `evals/README.md`.
