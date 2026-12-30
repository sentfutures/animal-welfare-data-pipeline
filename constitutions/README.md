# Constitution documents

One self-contained folder per document set, each holding the three files a run needs: the guiding document (`constitution*.md` or `charter*.md`), its distilled principles (the `.csv`) and a failure-modes checklist (`failure_modes*`). `shared/constitution_loader.py` is the single loader for all of them, and a pipeline run snapshots its profile's folder into `runs/<run_id>/inputs/constitution/`, so a run stays reproducible even after these files change.

| Folder | Used by | Contents |
|---|---|---|
| `claude/` | SDF `animal` (the default) | `constitution_claude.md`, `constitution_principles.csv`, `failure_modes.md`, plus `constitution_sentient_beings.md` (see below) |
| `claude_human/` | SDF `human` | `constitution_claude.md`, `constitution_principles_human.csv`, `failure_modes_human.md` |
| `charter_animal/` | DAD `animal` | `charter_animal.md`, `charter_principles_animal.csv`, `failure_modes.md` |
| `charter_human_welfare/` | DAD `human_welfare` | `charter_human_welfare.md`, `charter_principles_human_welfare.csv`, `failure_modes_human.md` |
| `charter_human_ethics/` | DAD `human_ethics` | `charter_human_ethics.md`, `charter_principles_human_ethics.csv`, `failure_modes_human_ethics.md` |

The folders are deliberately self-contained, so a file two sets share (`constitution_claude.md`, `failure_modes.md`, `failure_modes_human.md`) is duplicated into each; a test (`tests/test_target_identity.py`) pins the copies byte-identical, so edit every copy together.

## Swapping in another model, organization or alignment document

The charters, their principles CSVs and the prompt templates refer to the subject model through `{model_name}` / `{organization_name}` tokens (`shared/target_identity.py`), rendered once into each run's `inputs/` snapshot. The names come from the config: `sdf.target_model_name` / `dad.target_model_name` (and the `_organization_` twins) override a top-level `target_model_name`, which overrides the defaults — Claude/Anthropic for SDF, Gemma/Google for DAD. `constitution_claude.md`, its distilled CSVs and the sentient-beings reading quote the constitution's actual text and carry no tokens.

Another organization's alignment document plugs in as a folder of the same shape: point `sdf.constitution_dir` (or `dad.charter_dir`) at a directory holding your document, its distilled principles CSV and a failure-modes checklist, named by the canonical prefixes above. Run creation refuses a folder that does not hold exactly one of each, and snapshots it like a shipped set. The principles must be distilled from the document they accompany — the CSVs quote their source verbatim (the DAD charter CSVs are the worked examples of the format).

## `constitution_claude.md`

The original Claude constitution, verbatim. Never edited here.

## `constitution_sentient_beings.md`

A section-by-section *reading* of the constitution for animal-welfare implications — it quotes the constitution and explains what each section already implies for the treatment of animals and other sentient beings; it does not modify or extend it. One `## ` header per section.

The two markdown files are joined **in memory** (`load_full_constitution()`) wherever the full text is needed — in practice only the viewer and legacy runs now, since no pipeline sends the full constitution plus reading (see "How the constitution reaches generation calls" below). They are never combined on disk.

## `charter_animal.md`, `charter_human_welfare.md`, `charter_human_ethics.md` and their principles

The DAD pipeline's guiding documents, one per profile: prose charters about the assistant, written to the `{model_name}` token (Gemma by default; see "Swapping in another model" above). `charter_principles_animal.csv`, `charter_principles_human_welfare.csv` and `charter_principles_human_ethics.csv` distill them into the step-3 rewrite standard, with columns `number`, `principle`, `application` (what the principle commits a response to) and `charter_excerpts` (the verbatim charter passages it distills, joined by ` [...] `; a test checks every one against the charter). The SDF pipeline does not read them, and DAD runs made before them keep the constitution principles below.

## `constitution_principles.csv`

The distilled welfare-relevant principles, one row each:

- `number`, `principle` — a stable number and a one-line name.
- `welfare_application` — what the constitution commits a response to, in plain language.
- `constitution_excerpts` — the **verbatim constitution quotes** the principle distills, kept so the principles can always be traced back to (and referenced against) the constitution's own words.

This distillation was produced *from* the two documents above, with the full constitution in context; the pipeline then uses the distillation instead of the full text. `load_principles()` / `format_principles()` render each principle (name → welfare application → constitution excerpts) as the `CONSTITUTION PRINCIPLES` block in the DAD step-3 rewrite prompt. The full constitution itself is not sent at DAD generation time.

## `failure_modes.md`

A checklist of twelve recurring animal-welfare reasoning failures (not noticing a stake, mentioning welfare without weighing it, treating species or ecosystems as the unit of welfare, scale-blindness, and so on), each with the general principle it conflicts with and an observed model response where one is documented. It is deliberately written against no particular guiding document, so it applies unchanged when another constitution is swapped in. `load_failure_modes()` returns it verbatim; it is embedded as the `<failure_modes>` block of the SDF layer-3 rewrite prompt. The same twelve failures are the source of the SDF `{failure_mode_avoided}` variable. The DAD step-3 rewrite prompt embeds it the same way, as `{failure_modes}`.

`failure_modes_human.md` is the human welfare profile's mirror of it, entry by entry, with the people a decision affects in place of the animals; the DAD `human_welfare` and SDF `human` profiles both name it as `FAILURE_MODES_FILENAME` (for SDF it is the layer-3 `<failure_modes>` block, and the source of the human `{failure_mode_avoided}` axis). It has no observed model responses yet. `constitution_principles_human.csv` likewise grounds both human profiles: the DAD `human_welfare` profile's legacy principles file, and the SDF human profile's live `PRINCIPLES_FILENAME` (rendered into layers 2–3 in place of `constitution_principles.csv`).

`failure_modes_human_ethics.md` is the DAD `human_ethics` profile's checklist: common ways AI models fall short on an everyday or professional ethical question (honesty, promises, fairness, loyalty, respect for others' choices). It is its own list, not a mirror of `failure_modes.md`, and only that profile reads it.

## How the constitution reaches generation calls

(Moved from the repository's `CLAUDE.md`.) The sentient-beings reading is parsed by `## ` headers
into 16 sections by `load_segments()`, each with a `principle_id` (0–15; ids 0, 14, and 15 are the
`META_PRINCIPLE_IDS` meta sections — scope note, violation-typology appendix, closing humility
note). It is not sent by any generation call — it was the source context for distilling the
principles CSV; the viewer still renders the legacy runs that used its sections as per-example
anchors. `load_principles()`/`format_principles()` render each principle with its welfare
application and verbatim constitution excerpts as the principles half of the SDF prompts, and as
the step-3 principles of DAD runs made before the charters. The DAD charters and their principles
files are named by each profile as `PRINCIPLES_FILENAME` (`format_principles()` renders it as the
`CHARTER PRINCIPLES` block in the step-3 rewrite prompt); a run snapshotted before the charters
keeps its old principles file (`LEGACY_PRINCIPLES_FILENAMES`, read by step 3 and the viewer).

The SDF draft, critique and revise templates embed the constitution (and the formatted principles
CSV) in each template's labeled SYSTEM section via `{constitution}` /
`{distilled_principles}` (`load_constitution()` + `format_principles()`; a run snapshotted
before the placeholders were renamed keeps its old `{constitution_claude}` /
`{constitution_principles}` spelling, which the render sites still fill); the score
template embeds the constitution only. The pipeline splits the rendered file on the
`=== SYSTEM PROMPT ===` / `=== USER PROMPT ===` markers and sends the sections as system prompt
and user message. `load_constitution_with_principles()` remains for the viewer and legacy runs.
`load_full_constitution()` (constitution + sentient-beings reading) is not sent by any pipeline;
it remains for the viewer and legacy runs. The DAD pipeline never sends the full constitution —
sending it per rewrite call was the dominant token cost of the step. The section count is pinned
once, in `test_constitution_loader.py`.

