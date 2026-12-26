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

Not shipped by default in this branch (the flag stays absent from
config.yaml). Recommended next step: replicate at n>=100 on the `api`
backend with a duplicate control arm; if the structural-spread gain holds,
ship the pool as a dealt refinement and consider regenerating it conditioned
on (type x domain) as published pipelines do.

Notional cost: control $2.55, subtypes $2.46, pool generation $0.41
(claude_code backend; real API dollars spent this experiment: $0; Gemini
embeddings: cents).
