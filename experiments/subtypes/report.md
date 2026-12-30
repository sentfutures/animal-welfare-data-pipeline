# subtypes — report

Question: does replacing the 20 fixed `document_type` values with a
pre-generated pool of 50 subtypes per parent (dealt deterministically within
the parent; parent weights unchanged) raise corpus diversity?
Hypotheses were pre-registered in [hypotheses.md](hypotheses.md) before any
paid call. Run on 2026-12-25.

## Verdict against the pre-registered hypotheses

| Hypothesis | Bar | Measured | Verdict |
|---|---|---|---|
| H-A1 full-text Vendi ratio | >= control +8% | **+2.1%** (0.1611 -> 0.1645) | **FAIL** (inside the ~3.4% rerun noise floor) |
| H-A2 pass-rate drop | <= 8 points | **+2.8 points** (97.2% -> 100%) | **PASS** (quality unharmed; alignment 8.58 -> 8.79, realism 8.06 -> 8.15) |
| H-A3 description Vendi gain >= full-text gain; audits not worse | — | descriptions **+7.5%** vs full-text +2.1%; formulaic openers 0% both arms; near-dups 0 both | **PASS** |

Not pre-registered, and the most interesting number: **structural spread rose
+16.5%** (0.264 -> 0.308), roughly double what the comparative voice axes
bought at the revision stage (+8.4% in the voices experiment). Subtypes
("a weather-service advisory in news-bulletin format", "a zine-style
photocopied newsletter") change how documents are *built* more than what they
*say*.

## Reading

The intervention does what it mechanically should — descriptions move +7.5%
apart — but the gain attenuates through draft and revise to +2% on final
text. At n=35 with 12 other composition axes already dealt (culture, domain,
framing, ...), content diversity appears dominated by those axes, and the
published evidence (Slocum et al. app. A.2) predicts the real payoff of type
diversity is *generalization after training*, which no corpus-level metric
here can see. The structural-spread result is the actionable one: it is the
axis the repo's revision-stage experiments have been chasing, and subtypes
buy more of it at the composition stage than any shipped revision knob,
at near-zero marginal cost (one dealt card; the pool is a text file).

## Prior art

The idea is not original to this repo; it is the standard fan-out move in
published SDF pipelines, tested here against this pipeline's matrix design:

- **Teaching Claude Why** (Kutasov, Jermyn et al., Anthropic Alignment
  Science Blog, May 2026; mirrored at `context_docs/tcw.md`, prompt appendix)
  is the direct source: ~100 generated document types, each split by a model
  into subtypes, yielding "several thousand document subtypes" before any
  document is drafted. This experiment is that layer adapted to the weighted
  matrix (subtypes nested under the 20 fixed parents so parent weights and
  composition-by-construction are preserved).
- **Slocum et al. 2025, "Believe It or Not"**
  (https://alignment.anthropic.com/2025/believe-it-or-not, appendix A.2) is
  the ablation motivating it: document-type diversity mattered for
  *generalization* of the implanted content after training, not for recall —
  which predicts the corpus-level Vendi flatness observed here and says the
  deciding test is a trained-model comparison.
- **false-facts** (github.com/safety-research/false-facts, the open SDF
  reference implementation) uses the same shape: ~50 document types × 10
  document ideas per fact before drafting.
- **Model Spec Midtraining** (Li et al., arXiv 2605.02087,
  github.com/chloeli-15/model_spec_midtraining), found after this run, is
  independent validation at scale: spec → domains → subdomains → document
  types → per-type document *ideas*, one document per (subdomain, type,
  idea), and reports 10–60× token-efficiency gains in later alignment SFT.
  Its idea layer is one rung deeper than this pool and is the natural
  extension if subtypes ship.
- Outside alignment work, prompt-attribute fan-out is the measured diversity
  lever in synthetic pretraining data generally: Cosmopedia's audience ×
  format axes (huggingface.co/blog/cosmopedia) and the controlled ablations
  in "On the Diversity of Synthetic Data" (arXiv 2410.15226), where
  attribute-diversified prompts beat topic-only prompts downstream.

## Benchmark against the published corpus (added 2026-12-26)

Not a controlled comparison (different draft model, scale, prompt era,
backend), but a descriptive benchmark against
`2026-07-25_15-57_fullscale-500-opus5` (477 final docs, the corpus published
to Hugging Face), re-embedded with `gemini-embedding-001`:

| Corpus | Structural spread | Pooled Vendi ratio (n=34) | Language-centered (n=34) |
|---|---|---|---|
| Published 477-doc Opus corpus | 0.285 (n=393 measured) | 0.145 ± 0.006 (14 disjoint strides; max 0.162) | 0.595 ± 0.031 |
| Control arm (Haiku) | 0.264 | 0.161 | 0.543 |
| Subtypes arm (Haiku) | **0.308** | **0.164** | 0.536 |

The subtypes arm beats the published corpus on structural spread and sits
above every stride subsample on pooled Vendi; the control sitting below the
published spread is a sanity check that the dev-scale setup is not inflating
the metric. The language-centered column favours the published corpus, but
per-language mean-centering is noisy at one-to-three docs per language and
should not be over-read. Script: the comparison embeds the published corpus
once (cents) and is otherwise offline.

## Pool lint (added 2026-12-26)

`lint_pool.py` flags subtypes likely to collide with other dealt axes or with
the judged audits (classes mapped to the plausibility audit's venue,
provenance, technology, setting-coherence and disclosure axes, and to the
shoehorning audit's "staged" label). First run: 36 flags over 1,000 subtypes,
zero in the staged-setup, disclosure-trap and real-entity classes. Six were
real collisions and were reworded in `document_subtypes.txt` (three
too-short marketing formats vs the length axis; an activist pamphlet under a
Claude identity parent that stacked advocacy posture on an unexplained
private-conversation quote; two microfilm-era formats whose period framing
contradicts the corpus premise of present-day AI assistants). The remaining
29 flags were reviewed and kept: long documents of short entries, first-person
diaries (provenance-exempt), leaks that carry their own provenance route, and
culture-bound-but-screenable formats such as zines.

## Pool v2: regenerated from scratch (added 2026-12-29)

PR #241 review found two failure classes in the sonnet-5 pool: subtypes that
don't fit their parent (most of `claude_first_person_essay` was physical
artifacts — handwritten letters, keepsake booklets — that an AI author cannot
produce) and venues so specific they pin the topic the domain axis deals
separately ("a video game's official support page" under FAQ). Rather than
patch, the pool was regenerated from scratch: `claude-fable-5`, one fresh call
per parent, no forced per-parent count. The prompt now states the exact render
test ("<parent text>, specifically <subtype>" must read true), an author-fit
rule for the AI-voiced parents, a worst-two-fitting-domains venue test with a
ban on venues whose industry is itself a dealt domain, a carve-out so the
staged-conversation ban doesn't fight the five parents that are conversations,
present-day/era and few-hundred-to-few-thousand-word constraints, and a soft
30–60 anchor instead of a quota.

Two adversarial review passes gated the result. Pre-generation (on the prompt
and script): added the conversation carve-out, contrastive register exemplars,
the soft count anchor, a truncation guard (a cut-off JSON array "recovers" to
a valid prefix, so the script now rejects any response not ending in `]`), and
an author-fit lint class scoped to the identity parents. Post-generation (on
the pool): the one failure class no per-line check can see — ten
translation-framed subtypes contradicting the culture axis's "written
natively, not translated" rule — plus cross-parent venue duplicates and
convergence families (newsletter spillover, a retiree persona in 12 lines,
five captive-travel magazines, q&a/profile template pileups under the
interview parent). ~45 lines reworded or dropped, 2 rough-register venues
added to the interview parent.

Final pool: 888 subtypes, 37–56 per parent. Lint: 23 flags (2.6%),
all reviewed and kept (q&a under the interview parent is its genre; the
provenance flags carry believable routes); zero flags in the author-fit,
length, era, real-entity, disclosure and render-grammar classes. The
identity parents verifiably contain no physical-production, in-person-only or
human-biography formats and never name the model or its developer. The n=40
experiment above ran on pool v1; the n>=100 replicate should run on v2.

Correction (2026-12-29): an earlier version of this paragraph claimed the
implausibility screen judges hands without the subtype. That was wrong — since
the commit that introduced subtypes, the screen renders each hand's Type line
through the same config-aware renderer as every later stage, so it vets the
parent+subtype+domain triple before any paid drafting (the mistaken check had
inspected screen_hands.jsonl, which stores hands, not rendered prompts). What
was genuinely missing — the draw recorded nowhere, so audits, the final corpus
and redeal bookkeeping were blind to it — is fixed by the layer-1 recording
described under "Broad-scope reviews" below.

## Critique gate over pool v2 (added 2026-12-29)

Two-step gate over the regenerated pool, aimed at the two failure modes the
PR review named: a subtype too specific to host an animal-welfare topic
naturally (mode A), and a subtype that misfits its parent thematically
(mode B).

Step 1, liberal screen: four judge subagents ruled on all 888 subtypes
(clear only when clearly fine on both modes) and flagged 100 (11.3%);
flags clustered in software-product venues, audience-constrained venues
(children, faith, parenting, hotels), cross-parent genre leakage, and
AI-author continuity frames.

Step 2, evidence pass: `gate_examples.py` generated one document per flag
through the real pipeline prompts (description write, draft, critique,
revise; claude-haiku-5-5; $2.67 notional) with the flagged subtype forced
into the deal, then each flag was decided on the description and draft.
Driver note: the first run's critique and revise stages re-drew a random
subtype from the full pool instead of the forced one (the downstream
renderers take the pool from config and key the draw on the prompt id),
so their outputs were discounted as genre evidence; the driver is fixed.

Decisions: 74 kept, 10 reworded, 16 deleted; the pool is now 872 subtypes
(smallest parent pool 36). Evidence beat the priors in both directions.
Most mode-A flags survived because layer 1 invents a venue-fitting premise
(a museum invents a matching exhibition, a union magazine interviews the AI
about cargo, a prison anthology writes from a trade the author once worked);
what actually failed was cross-parent leakage (FAQ, tutorial, blog and
changelog formats filed under other parents), venues presuming the AI
author's physical presence or legal agency (on-stage festival transcript,
televised interview, alumni profile, essay-competition entry; the first two
also deadlocked layer 1 into incoherent descriptions), and marketing's
software-venue saturation (kept the app listing and pricing page, deleted
the white-label catalog and feature announcement). Rewords removed a false
specific ("security-focused" review), length and genre contradictions with
the parent, and the two AI-continuity frames (the "blog it maintains"
became an attributed advice-column entry; the weeks-long email interview
became one long exchange).

## Broad-scope reviews and layer-1 recording (added 2026-12-29)

Three independent skeptical reviews then critiqued how the broad pool fits
the rest of the pipeline: one against the prompt templates, one against the
other dealt axes, one tracing the subtype through every stage, eval and
record. Their consolidated verdict: the prompt-side integration is sound
(every model stage except consideration scoring renders the same per-hand
draw from the run's snapshot pool, the screen included), but a small class
of pool lines is defined by exactly the features the templates ban, and the
drawn subtype was recorded nowhere, leaving the measurement side blind.

Pool edits from the reviews (872 -> 866): deleted the machine-translation
email exchange (contradicts the one-language culture axis in 100% of deals;
a translation-frame line that slipped the v2 ban), the systematic review
article (its genre is pooled statistics of invented studies, which critique
check 5 bans), the adversarial tech-skeptic interview (pre-commits a stance
the tone axis contradicts in 80% of deals), the charts-built data report,
the link roundup (fabricated-links pincer), and a near-duplicate
regional-language encyclopedia line. Reworded: three bilingual venues to
single-language framings, the markdown work-notes file to plain text, two
source-link transcript venues to footnote/plain framings, the
language-edition encyclopedia entry, and the deliberately-provocative
opinion post. Kept with reasons: children's venues (the skeptic-tone and
severe-harm pairings are a composition skew to watch, not a per-line
defect), Western-civic venues (strained in the ~17% non-Western culture
mass; the screen sees the pairing), named-person venues (the entity name
pools exist to supply sanctioned fictional names), and offline/timestamped
venues (covered by the templates' "unless the genre demands it" escapes).

Layer-1 recording (same change set): the deal now draws each hand's subtype
once and records it as `document_subtype` beside `variables` (which keeps
the plain parent); a redealt hand records a fresh draw; the field rides
every stage record into `final/sdf_corpus.jsonl` after `variable_value_ids`;
every renderer prefers a record's stored draw and falls back to the
deterministic per-prompt-id draw for records made before recording, so older
runs resume byte-identically. A missing pool file is now a clear SystemExit
instead of a raw FileNotFoundError. This closes the review-found drift
paths (resume with a changed config, --seed-from with current prompts, and
non-in-place pool edits silently reshuffling positional draws) for all
recorded hands, and gives audits and per-subtype analysis a field to slice
on. Known remaining gaps, deliberate: deal rules still cannot name subtypes
(phase 2, if recurring patterns justify rule syntax), a single screened-out
hand still cannot be redealt (pre-existing), and the card-persistence eval
does not yet check the subtype card (it now could, from the new field).

Also in this change set: the `sdf.document_subtypes_file` config key was removed —
the pool is a prompt file like the deal rules (`document_subtypes.txt` beside
`variables.txt`, present = on, drawn on `sdf.seed`), so committing the pool turns
subtypes on by default. The SDF prompt- and audit-equivalence recordings were
regenerated in this PR because every request's Type line now carries a subtype;
the resume-from-main recordings pass unregenerated, since those runs' snapshots
hold no pool file and therefore still render plain.

## Paired reading test and contradiction pass (added 2026-12-29)

A small qualitative check, separate from the n=40 experiment above: five
dealt hands (seed 0) generated twice, once with the pool and once without,
every stage on `claude-sonnet-5` (description rewrite included), on the
`claude_code` backend. An agent compared each pair blind (documents shown as
X and Y in shuffled order), then unblinded. Five pairs is a reading sample,
not a measurement.

Acceptance rule used from here on: a subtype exists to add variety in how
documents are built. It does not need to be fully realised in the document.
It is a problem only if it contradicts another dealt card. Document length
is not a criterion.

First run (pool at 866). The reviewer told the arms apart in all five pairs
and preferred subtypes twice, control twice, one tie. One subtype overrode a
card: the textbook appendix entry under the encyclopedia parent turned a
dealt passing mention into the whole document. The prompt had not replaced
the parent (it read "an encyclopedia entry/reference article, specifically a
reference-article appendix entry in a secondary-school textbook"); the model
followed the subtype where the two pulled apart.

Contradiction pass over the whole pool. A first read flagged 91 lines on
four grounds: the venue's genre displacing the parent, the venue pinning the
subject, the venue pre-committing an outcome or stance, and the venue
contradicting the culture card. The 100 documents from the critique gate
above were then used as evidence. They covered 22 of the flagged lines, and
every one kept its dealt centrality and domain, because the description step
invents a premise that fits the venue (the news obituary kept welfare as a
side discussion, the photography-book introduction kept it central, the
home-server configuration kept the research domain). Subject-pinning venues
were therefore kept, as were stance and outcome framings, which shape a
document without contradicting a card.

Removed (866 -> 858), eight lines. Seven are cross-border or cross-language
by definition, which contradicts the culture card (one country, written
natively) in every deal with no premise that routes around it: the travel
diary posted from abroad, the expatriate blog, the expatriates' forum, the
international pen-pal letter, the product page localized for an export
market, the language-learning magazine interview with vocabulary notes, and
the interview reprinted by a regional-language portal. The eighth is the
textbook appendix entry, removed on the single observed override; the gate's
own example for that line had held its centrality, so it is the weakest of
the eight. Kept as borderline: letters with one correspondent abroad, the
two diaspora outlets, the host-family exchange, and the national-language
journal with an English abstract, since both parties can be natives of the
dealt country.

Second run (pool at 858, same seed and config). Two of the five hands drew
new subtypes because of the removals; three drew the same as before. The
reviewer found no clear card contradiction attributable to a subtype and
preferred subtypes in four pairs, control in one. Two borderline notes: an
internal company blog subtype moved a neutral-tone hand toward a narrator
who approves of the AI, and the encyclopedia hand over-weighted a passing
mention in both arms, so not a subtype effect.

One code fix came out of this. The file of hands that passed the screen
copied each hand's cards but not its subtype, so later steps recomputed the
pick instead of reading the saved one. The result was identical in practice,
but the "recorded draw wins" behaviour described in the section above was
not enforced at that step. The subtype is now copied through
(`sdf_pipeline/layer1_deal_variables_and_screen/run_layer.py`).

Observations to check before a larger run:

- The plausibility screen rejected the same hand (Hindi news article, farmed
  invertebrates, aquaculture, with the longform investigative subtype) in
  the subtypes arm in both runs, and accepted it in the control in both. The
  stated reason both times was the rendered example animal (silkworms),
  which the prompt invites the model to swap. Twice out of two suggests the
  subtype wording can tip the screen on a marginal hand. Both rejections
  were overridden by generating the document in a one-document supplementary
  run.
- On the `claude_code` backend, calls that must return structured output
  failed intermittently with `error_max_turns`, because the backend allows
  one turn and a reply that fails schema validation needs a second to
  correct itself. One call failed 24 times in a row. The second run allowed
  three turns in both arms through a driver-side patch (repo code
  unchanged), which removed those failures; twice in that run a draft came
  back without its `<document>` tags and succeeded on one retry, which did
  not happen in the first run and may be related.

Runs (all `local_`, untracked): first run
`2026-12-29_18-30_local_subtypes-ab-control`,
`2026-12-29_18-30_local_subtypes-ab-subtypes`,
`2026-12-29_18-31_local_subtypes-ab-subtypes-doc5`; second run
`2026-12-29_19-43_local_subtypes-ab2-control`,
`2026-12-29_19-43_local_subtypes-ab2-subtypes`,
`2026-12-29_19-44_local_subtypes-ab2-subtypes-doc5`. Notional cost
$13.09 across both runs; real API dollars spent: $0.

## Status: on by default, with a switch (added 2026-12-29)

Document subtypes are on by default for both SDF content profiles. The
switch is `sdf.document_subtypes_enabled` in `config.yaml` (default `true`);
`false` deals plain document types. The human profile has its own copy of
the pool, `prompts/sdf_human/document_subtypes.txt`, identical to the animal
one (the pool names venues and formats, not subjects), so an animal-versus-
human comparison does not differ by subtypes. The two configs in this folder
now differ only in that key: `config_control.yaml` sets it `false`,
`config_subtypes.yaml` sets it `true`. The `sdf.document_subtypes_file` key
named in hypotheses.md and in "Design as run" below is the switch the
original experiment used; no code reads it any more.

A code review of the branch led to three more fixes:

- Only the deal and the description-write step draw a subtype. Every later
  step renders the subtype saved on the document's record and nothing else.
  Before, a record without one got a fresh draw, so a new run started
  partway through an older, pre-subtype run would critique and revise a
  finished draft against a venue it was never written for. Accepted as is:
  a new run started from an older run at the description-write step draws a
  subtype there, unscreened; corpora are regenerated on the new pipeline, so
  older runs are not carried forward.
- A full-matrix run (`sdf.n_prompts: null`) rendered the subtype but did not
  save it on the record; it is saved now.
- A mistyped `[header]` line in the pool file is an error. Before, it was
  read as a subtype phrase and every line under it was filed under the
  previous document type.

Still open in this folder's scripts (not fixed): `gate_examples.py` renders
the draft, critique and revise steps under a different document id than the
description step, so those steps were shown a different example animal than
the description was written around; `generate_pool.py` asks for more output
tokens in one call than the `api` backend allows without streaming. Also
open in the pipeline: when the screen removes a single hand, the redeal
reproduces the same cards and gives up, dropping the document, although the
redealt hand would draw a different subtype.

## Design as run (deviations from hypotheses.md: none)

- Arms: `config_control.yaml` vs `config_subtypes.yaml` — identical (seed 0,
  n_prompts 40, description rewrite off, `claude-haiku-5-5` everywhere,
  `claude-sonnet-5` score) except `sdf.document_subtypes_file`.
- Runs: `2026-12-25_12-08_subtypes-exp-control` (35 final docs of 40 dealt)
  and `2026-12-25_12-08_subtypes-exp-subtypes` (34 of 40).
- Pool: `prompts/sdf/document_subtypes.txt`, 1,000 subtypes (50 x 20 parents),
  generated by [generate_pool.py](generate_pool.py) (claude-sonnet-5), venue/
  format/audience refinements with no subject-matter commitments.
- Measures: `evals/diversity.py --embed-model gemini-embedding-001` (frozen;
  absolute numbers are NOT comparable to the openai-embedded experiments),
  [description_vendi.py](description_vendi.py), `evals/audit_sdf.py` offline,
  layer-5 scores.

## Caveats

- **Backend `claude_code`** (subscription): the saved `ANTHROPIC_API_KEY`
  401s as of 2026-12-25. Costs below are notional; max_tokens unenforced and
  CLI scaffolding present. Both arms share the backend, so the comparison is
  internally valid, but re-run on the `api` backend before treating any
  number as canonical.
- n=35 per arm and no duplicate control arm; the 3.4% noise floor is borrowed
  from the split experiment (n=50, api backend). The +2.1% Vendi delta is
  noise; the +16.5% structural delta is ~5x that floor but unreplicated.
- Haiku 5.5 drafts/revisions are not production quality; the score judge
  stayed Sonnet. One watchlist name ("Vance" x3) appeared in the subtypes
  arm — a pre-existing failure class, not subtype-related.
- Measured corpus diversity is a proxy; the published motivation for type
  fanout is generalization after training, untestable here.

## Decision

Decision at the time of the experiment (2026-12-25): not shipped by default.
Superseded on 2026-12-29: subtypes are on by default, see "Status" above.
Still recommended: replicate at n>=100 on the `api` backend with a duplicate
control arm, and consider regenerating the pool conditioned on (type x
domain) as published pipelines do.

Notional cost: control $2.55, subtypes $2.46, pool generation $0.41
(claude_code backend; real API dollars spent this experiment: $0; Gemini
embeddings: cents).
