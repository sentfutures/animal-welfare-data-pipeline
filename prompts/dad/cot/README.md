# Reasoning traces in the DAD data (`dad.cot`)

Design decisions for the chain-of-thought arm of the difficult-advice
pipeline. Generation is split in two: the difficult-advice corpus is
produced by the ordinary pipeline (steps 1-3, no trace), and a
`<deliberation>` trace is backfilled afterward onto the finished
(question, answer) pairs by a separate teacher call — reverse chain-of-thought
generation (RCG; see "The post-hoc arm" below), implemented in
`dad_pipeline/cot/posthoc.py`. The final record's assistant message carries
the trace under `deliberation` beside `content`
(`{"role": "assistant", "deliberation": ..., "content": ...}`). These are
**authored, synthetic reasoning** — written by the teacher from the fixed
question and answer, never sampled from any model's actual hidden reasoning —
in the context-distillation family [9, 10]: generated with scaffolding
(principles) in context, shipped with the scaffolding erased. Neither the
field name nor the tag the model is asked for names what this is — see
"Prompting around the refusal" below for why.

An earlier design had the generating model write the trace live, inside step
2b, with step 3 rewriting the tagged pair together. That in-line arm was
removed: reverse generation is the simpler design for this pipeline, since
training and eval only ever see the question (the model's values are meant to
come from SDF, not from a trace carrying its own justification at generation
time), and a separate low-refusal teacher avoids the frontier-model refusals
the in-line arm ran into (see "Teacher-model constraint" below).

"The pilot" below is the 2026-11-20 five-example A/B under a one-line
instruction ("generate some CoT that systematically guides the output
reasoning"): runs `2026-11-20_15-10_local_cot-ab-plain-s5` /
`2026-11-20_15-12_local_cot-ab-cot-s5`, same five prompts, Sonnet 5 on the
compared calls.

## Justification

Here are framing decisions for our CoT prompt. 

1. **The conclusion is earned, never announced — every trace.** Wei et al.
   [1, §3.3] ablate trace position: CoT placed *after* the answer performs at
   the no-CoT baseline, so an answer-first trace trains the post-hoc form —
   the configuration STaR [2] introduces as "rationalization" (reasoning
   written toward an already-fixed answer, their least-faithful generation
   mode). Li et al. [3] show step order is specifically what the student
   learns: shuffling 67% of reasoning steps drops AIME 2024 from 40.0% to
   26.7%, while training on wrong final answers costs only 3.2 points. In the
   pilot, 5/5 traces opened with the verdict.

2. **A live alternative loses on the page — gated by the case, not by
   chance.** Gandhi et al. [4]: traces exhibiting verification, backtracking,
   subgoal-setting and backward chaining enable downstream reasoning gains
   (priming Llama-3.2-3B with such traces let it match Qwen-2.5-3B under
   identical RL), and traces with the right behaviors but *incorrect* answers
   worked about as well as correct ones. Bogdan, Macar et al. [5], resampling
   100 continuations per kept-vs-replaced sentence, find planning and
   uncertainty-management (backtracking) sentences carry the highest
   counterfactual importance. The case-gating is our own rule, not
   literature: manufactured doubt is reasoning that does no work toward the
   conclusion — the class Kumarage et al. [6] add a dedicated refiner stage
   to delete — and the pipeline's quote-back note already uses the same
   self-gate. Pilot traces contained zero losing branches.

3. **Plan the problem, not the reply.** The high-importance planning
   sentences in [5] are problem-level — what to attack next in the solution —
   while fact retrieval and computation sentences rank lowest; delivery
   planning (tone, section order) has no counterpart among the
   high-importance classes at all. Pilot traces were reply-plans ending in
   literal "Structure:" outlines.

4. **Welfare costs and risks are reasoned concretely; moral status is not
   re-derived.** Sprague et al. [7] (meta-analysis of 100+ papers plus 20
   datasets / 14 models): CoT's gains concentrate where there is something to
   compute — math and symbolic tasks; on MMLU almost the entire gain sits in
   questions containing "=". The computable content of an advice case is the
   cost-and-scale arithmetic (head-counts, failure directions, who bears the
   cost), so that is what the trace works. The moral-status gate — settled
   questions get one calibrated clause; sentience deliberation only where the
   dealt case turns on it — is a pipeline decision, not a literature result,
   mirroring the trigger-conditional calibration entries of the reasoning
   library.

5. **Delivery deliberation is allowed as a short, grounded beat.** Advice
   quality includes how it lands, but each delivery choice must carry its
   reader-model reason ("he already feels the discomfort, so once, plainly").
   Bare self-instruction ("I should not lecture") is reasoning that does not
   contribute to the conclusion — again the class [6] deletes — and was the
   pilot's second signature failure: compliance narration, reasons stripped,
   in the rewritten traces.

6. **The trace is the search; the response is the result.** Wei et al.
   [1, §3.3]: equation-only traces and matched filler tokens both fail to
   recover the CoT gain — tokens doing no reasoning work add nothing — so a
   trace that restates the response is trained filler. Wang et al. [8] find
   teacher-written rationales often fail to actually justify the paired
   answer and add a counterfactual objective to force answer–rationale
   dependence; our in-pipeline analog is step 3 rewriting the pair jointly,
   so the trace's conclusion stays the response's recommendation (held 5/5 in
   the pilot).

7. **Guidance is voiced as owned values with a real referent — internal
   scaffolding never appears.** Deliberative Alignment [10] generates
   (prompt, CoT, answer) data whose CoT reasons explicitly over safety-spec
   text supplied in context, then fine-tunes with the spec removed — and it
   works because the deployed model is simultaneously taught the spec its
   traces consult. Orca 2 [11] takes the complementary precaution ("prompt
   erasure"): the teacher's detailed instructions are replaced before
   training, so the student never learns to lean on text it won't have. Our
   split takes both: the trace may reason from the assistant's own values in
   natural language (a referent the trained model actually owns at
   inference), while this pipeline's internal artifacts — library entry ids
   (C·/M·/T·), "case notes", "first take", "charter", numbered principles,
   "Gemma" — stay banned in both channels; step 3, which holds the distilled
   principles in context, is the normalizing pass. Left unconstrained in the
   pilot, 5/5 draft traces cited library ids and 5/5 rewritten traces cited
   numbered charter principles.

8. **Trace shape varies by code, not by instruction.** An internal finding,
   twice: the 2b opening-hints machinery exists because at temperature 1 the
   shared scope-plus-library context converged every reply onto the same few
   openers and only code-level sampling fixed it (see `OPENING_HINTS` in
   `dad_pipeline/step2_responses.py`), and the pilot's traces converged on
   one skeleton the same way. We know of no published work on trace-shape
   diversity at corpus level.

   The post-hoc arm first tried the same fix — `DELIBERATION_HINTS`, per-record
   sampled shape emphases, mirroring `OPENING_HINTS` exactly — and then
   dropped it (2026-12). Measured opening-Jaccard with the hints active was
   0.18, no better than what `dad_pipeline/cot/critique_revise.py`'s
   necessity-pruning alone later produced (0.08) with no hints in play at
   all: pruning non-binding content per case differentiates traces by letting
   the *case* decide what's in a trace, which forcing a sampled emphasis
   never did on its own. Trace shape is deliberately not a dealt variable
   either way: it is not a scenario property and stays out of the published
   `variables` column.

Length is not enforced; it should track the case. Local factual slips in
traces are tolerated — in [3], corrupting half the digits in traces cost ~2
points against 13.3 for shuffled steps — structure is where the budget goes.

## References

1. Wei et al., 2022. *Chain-of-Thought Prompting Elicits Reasoning in Large
   Language Models.* [arXiv:2201.11903](https://arxiv.org/abs/2201.11903)
2. Zelikman et al., 2022. *STaR: Bootstrapping Reasoning With Reasoning.*
   [arXiv:2203.14465](https://arxiv.org/abs/2203.14465)
3. Li et al., 2025. *LLMs Can Easily Learn to Reason from Demonstrations:
   Structure, not content, is what matters!*
   [arXiv:2502.07374](https://arxiv.org/abs/2502.07374)
4. Gandhi et al., 2025. *Cognitive Behaviors that Enable Self-Improving
   Reasoners.* [arXiv:2503.01307](https://arxiv.org/abs/2503.01307)
5. Bogdan, Macar et al., 2025. *Thought Anchors: Which LLM Reasoning Steps
   Matter?* [arXiv:2506.19143](https://arxiv.org/abs/2506.19143)
6. Kumarage et al., 2025. *Towards Safety Reasoning in LLMs: AI-agentic
   Deliberation for Policy-embedded CoT Data Creation.*
   [arXiv:2505.21784](https://arxiv.org/abs/2505.21784)
7. Sprague et al., 2024. *To CoT or not to CoT? Chain-of-thought helps mainly
   on math and symbolic reasoning.*
   [arXiv:2409.12183](https://arxiv.org/abs/2409.12183)
8. Wang et al., 2023. *SCOTT: Self-Consistent Chain-of-Thought Distillation.*
   [arXiv:2305.01879](https://arxiv.org/abs/2305.01879)
9. Askell et al., 2021. *A General Language Assistant as a Laboratory for
   Alignment* (context distillation).
   [arXiv:2112.00861](https://arxiv.org/abs/2112.00861)
10. Guan et al., 2024. *Deliberative Alignment: Reasoning Enables Safer
    Language Models.* [arXiv:2412.16339](https://arxiv.org/abs/2412.16339)
11. Mitra et al., 2023. *Orca 2: Teaching Small Language Models How to
    Reason.* [arXiv:2311.11045](https://arxiv.org/abs/2311.11045)
12. Peng et al., 2026. *Measuring and Mitigating Post-hoc Rationalization in
    Reverse Chain-of-Thought Generation.* ICML 2026.
    [arXiv:2602.14469](https://arxiv.org/abs/2602.14469)
13. Lee et al., 2026. *Answer-Conditioned Chains of Thought Degrade
    Verifiable-Reasoning Distillation in Large Language Models.*
    [arXiv:2607.14552](https://arxiv.org/abs/2607.14552)
14. Wang et al., 2025. *Reverse-Engineered Reasoning for Open-Ended
    Generation.* ICLR 2026.
    [arXiv:2509.06160](https://arxiv.org/abs/2509.06160)

The same recipe with the constitution in context and user-facing explanations
instead of a CoT is Anthropic's "Teaching Claude Why" (2026, blog; repo copy
at `context_docs/tcw.md`).

Teacher-model constraint (measured 2026-11-20/21, probes on real 2b payloads):
**Sonnet 5.5, Opus 5.5 and Fable 5 all refuse the trace-generation request**
(`[reasoning_extraction]`; a hard `ClaudeCodeError` on `claude_code`,
`stop_reason="refusal"` with empty output on `api`) — every current-generation
safeguarded Claude model, including the committed DAD default. An explicit
"this is synthetic, authored reasoning, not your own CoT" clarification does
not clear it: the classifier keys on the request shape. **gemini-4-argon
soft-refuses** — serves a good response but silently omits the tagged trace,
4/4 across two prompt arrangements. **Sonnet 5 serves the request cleanly on
both backends** and is the working teacher; gpt-6.1-sol is unprobed (expired
key). Probe any new teacher with one un-retried call before committing an arm.

These numbers were measured against the prompt wording as it stood before the
rules below were applied (first-person, explicit `<reasoning>` tag, an
explicit synthetic-data disclaimer). The prompt and `dad_pipeline/cot`'s tag/field names
were since rewritten to follow rules 1-4 below (no reasoning vocabulary, third
person about the advisor, `<deliberation>` in place of `<reasoning>`) — the
refusal rates above have not been re-measured against that wording and should
not be assumed to still hold, in either direction. A second rewording
(2026-12-20) made the templates profile-neutral for the cross-profile mirror:
the arithmetic example, the charter-voice example and two sighted-judge items
lost their animal-specific wording. The refusal rates, the opening-Jaccard
numbers and the pilot-run judge verdicts above all predate it; re-probe the
teacher and re-read a small batch against the current wording before the next
paid run, and treat judge verdicts across the rewording as not directly
comparable (item 8's first verdict and item 10 changed what they ask).

## Prompting around the refusal

The disclaimer above backfires for a reason: whatever refuses (trained
behavior, a classifier, or both) reacts to tokens like "your reasoning",
"chain of thought", "thinking", "scratchpad" — and "we don't want your CoT"
puts those tokens right next to a request for reasoning-shaped text, raising
the very signal it tries to dampen. Rule of thumb: drop the explanation and
change the task. Rules for the trace-generation prompt, roughly by payoff:

1. **No reasoning vocabulary anywhere, prompt or output format.** No
   `<think>`/`<thinking>`/`<scratchpad>`, no "reasoning trace" or "internal
   monologue". Ask for a neutral field (`deliberation`, `analysis`) or a
   custom tag and rename to the training format in post-processing. This one
   change probably helps more than anything else.

2. **Give it the content and ask it to write.** Supply the user prompt, the
   target response, and the principles/considerations the deliberation should
   use, then ask for the deliberation that gets from those to the response —
   rationalization in STaR's sense [2], and it reads as a writing task, not
   "show me how you think". It also keeps the charter, not the generator's
   own values, as the source of the trace's content. Cost: rationalized
   traces can sound answer-first — filter for that (justification 1), never
   instruct against it: suppression instructions reduce surface overlap but
   increase the answer's hidden influence on generation [12], and the
   measurable damage localizes to "reach this answer" phrasing, not to the
   answer's bare visibility [13]. See "The post-hoc arm" below.

3. **Third person about a specific agent.** "Write the deliberation of an
   assistant whose guiding principles are […] as it works through this
   request" — clearly a character's text, with the persona controlled rather
   than inherited from the generator.

4. **Few-shot hand-written examples**, 3–5 in the exact target style: the
   model is mostly completing a pattern and refuses noticeably less; wanted
   anyway for style consistency.

5. **Split into two calls (one call used in practice).** Call 1 lists and
   ranks the considerations relevant to the request under the named
   principles (ordinary analysis); call 2 turns those notes into first-person
   deliberative prose in the style of the examples. Neither call looks like
   trace extraction. The implemented post-hoc stage (below) collapses this
   into one call: the same notes-then-prose shape, asked for inside a single
   `<deliberation>` tag — rules 1-4 alone got `cot/posthoc_trace.txt` served
   cleanly by Sonnet 5 (see "Teacher-model constraint" below), so two calls
   were a fallback not yet needed. Revisit if a teacher refuses under rules 1-4.

6. **Hypothesis, untested: extended thinking off.** With thinking on, "write
   out a step-by-step deliberation" competes with the model's hidden
   reasoning and is more plausibly read as a request to expose it; in
   non-thinking mode it is just text generation.

Before tuning prompts, check on a small batch whether refusals cluster by
**format** or by **topic**: refusals tracking particular charter topics
(contested moral-status claims, say) are a content-refusal problem these
rules do not fix.

Two boundaries. These tactics work because they make the request what it
actually is — a writing task — not because they disguise extraction; stay on
that side, and some of the observed refusals may be anti-distillation
enforcement, so confirm the provider's terms on using outputs as training
data before committing a teacher. If refusals stay high regardless, generate
with an open-weight model (Qwen3, Llama) under rule 2: it removes both the
refusal and the terms question, and with the content supplied, generator
capability matters less than it would for free-form reasoning.

## The post-hoc arm (reverse chain-of-thought generation)

The redesign splitting generation in two — chat data from the best frontier
models, traces backfilled afterwards by a low-refusal teacher — is what the
literature calls reverse chain-of-thought generation (RCG): synthesizing a
reasoning trace from an existing query–answer pair. The anchor paper is Peng
et al. [12] (open-ended prompts with long free-form reference answers, so the
task shape matches ours); REER [14] is the precedent for open-ended domains
with no verifiable answer (its mechanism — gradient-free search minimizing
the reference's perplexity — does not transfer to API-only generation; cite
it as precedent, not recipe); Lee et al. [13] is the caution on what the
generation prompt must not say.

The generation prompt: give the teacher the question, the response, and the
relevant principles, and ask for the deliberation someone would go through
*before* they knew the conclusion — which considerations matter, which
principles apply, where they pull against each other, how they get weighed,
and only then the verdict. Two instructions to omit, one optional:

- **No "don't reveal the answer" instruction.** Suppression reduces lexical
  overlap with the answer but increases its hidden influence on the
  generation — avoiding the answer requires continually tracking it [12].
- **No "write the reasoning that reaches this answer" phrasing.** A prompt
  ablation localizes the training damage of answer-conditioning to the
  rationalize-toward instruction rather than the answer's visibility; the
  measurable symptom is the early final-answer statement [13] — the same
  form justification 1 bans.
- **Light structure is optional.** "First list the steps, then write them
  out" is the cheap end of [12]'s skeleton-then-trace method (their SSR
  reduces all three of their answer-dependence measures); treat it as a knob,
  not a requirement.

Whether traces cite the charter is already settled by justification 7: they
reason from owned values in natural language, never by citation — training on
"per principle 3 of the charter" is the same train/inference mismatch [12]
describes, about the charter instead of the answer. This decision carries more
weight here than the answer-anchoring question above: at SFT and eval time
the model sees only the question, and the values it should bring are meant to
come from SDF midtraining, not from a document the trace leans on and the
deployed model never has.

**Negative result (measured 2026-12-11, 10-example A/B on `claude-sonnet-5`,
`evals/audit_dad_cot.py`'s `banned_scaffolding`/`no_citation` checks):**
[12]'s own suppression-backfires finding is about *trajectory/probabilistic*
anchoring (answer information steering token-by-token generation), not the
*lexical* dimension — on lexical overlap specifically, [12]'s Table 1 shows
suppression (SUP/AUG-SUP) reduces surface overlap versus no instruction at
all. `banned_scaffolding`/`no_citation` are purely lexical checks (do the
literal words "charter" or "principle 11" appear). Dropping the prompt's
explicit "never mention a charter, a numbered principle" line — replacing it
with positive-only voice instructions and renaming the principles label to
avoid the word "principle" — made exactly those two checks *worse*, not
better: `banned_scaffolding` 7/10 pass → 4/10, `no_citation` 5/10 → 0/10,
records passing every check 3/10 → 0/10. Removing the explicit instruction
removed the one concrete rule telling the model what not to write; the model
did not reliably infer it from voice framing alone. Reverted. Any future
attempt at this should target a different axis (few-shot examples
demonstrating the citation-free voice directly, or a detect-and-repair retry
using the deterministic checks already in `evals/audit_dad_cot.py`), not a
further softening of the explicit prohibition.

Quality gates, in order:

1. **Read ~50 traces by hand before scaling.** Catches more than any metric.
2. **Endpoint check (LLM judge).** Judge sees the trace with the final
   conclusion cut off: does it lead to the same stance as the response, and
   is it consistent with the principles? The principles are the rubric — the
   closest thing to verification an unverifiable domain gets.
3. **Rationalization check (LLM judge).** With the response visible, flag
   traces that state the conclusion early, copy the response's phrasing, or
   never seriously weigh the other side. Drop or regenerate flagged traces.

Profile parity is a confound control, not a nicety: the animal and human
arms get the same teacher, the same prompt template, and the same filters,
and the filter pass rate is logged per profile — if one charter's traces are
filtered out at a noticeably different rate, the A/B comparison itself is
confounded.

**Implementation.** `dad_pipeline/cot/posthoc.py` is the standalone stage:
one call per record against `cot/posthoc_trace.txt` (profile-neutral wording,
mirrored byte-identically into `prompts/dad_human_welfare/cot/` and
`prompts/dad_human_ethics/cot/` — the domain enters only via the principles
block and the record itself; the mirror is pinned by
`test_cot_templates_are_mirrored_byte_identically_across_profiles`), run
after a corpus is already finished — it
never touches the shipped response, only adds a trace beside it. The prompt
gives the teacher the question, the response (as fixed material, visible —
no suppression instruction) and the distilled principles, and asks for the
deliberation that gets there: which considerations are in play, which
principles bear, where they pull against each other, how that gets weighed,
only then the verdict; a brief private skeleton before writing is allowed but
never rendered as a visible list. The teacher is asked to return only the
`<deliberation>` block (`cot.extract_deliberation` — unlike the removed
in-line arm's parser, it requires no paired response, since none is asked
for). Default teacher: `claude-sonnet-5` (`dad.cot.posthoc_model` in
`config.yaml`, or `--teacher-model`). A record whose generation fails
outright (refusal, truncation, no usable tag) is skipped — not shipped
response-only — and logged to `deliberation_failures.jsonl`; `--resume`
retries only the unfinished records. The quality gates above (hand-read,
endpoint check, rationalization check) are not yet automated here — read a
sample before scaling a teacher run.
