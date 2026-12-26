# subtypes — pre-registered hypotheses

Written 2026-12-25, before any paid call of this experiment. Question: does
replacing the 20 fixed `document_type` values with a pre-generated pool of
~40-60 subtypes per parent type (dealt deterministically within the parent,
parent weights unchanged) raise corpus diversity?

## Why this might work

Every published SDF pipeline generates document types open-endedly rather than
fixing them: TCW fans ~100 types into "several thousand" subtypes; the
false-facts pipeline (Wang et al. 2025) brainstorms 50 types x 10 ideas per
fact. Our 20 fixed values are one to two orders of magnitude narrower. The
direct ablation (Slocum et al. 2025, app. A.2) found document diversity at
fixed corpus size barely moved recall but substantially improved
*generalization* — which is what an alignment corpus is for. We cannot measure
generalization without training; content diversity of the corpus is the proxy
this experiment can afford.

## Why it might not

Diversity may already be saturated by the other 11 composition axes; or
subtypes drag documents off-distribution and the realism gate eats the gain;
or the effect of a subtype on the *description* does not survive drafting and
revision.

## Design

Two matched full-pipeline runs, identical except `sdf.document_subtypes_file`:
same seed (0, so layer-1 hands are identical), same n (30), same models, both
with the description rewrite disabled (no working OpenAI key; identical in
both arms so the comparison is fair). Models: `claude-haiku-4-5` for every
stage except the layer-5 score, which stays `claude-sonnet-5` so the guard
metric is judged by a model we trust. This is cheaper than the shipped
configuration and NOT representative of production quality; both arms share
it, so differences are attributable to the intervention.

Measures: `evals/diversity.py --embed-model gemini-embedding-001` (frozen for
all arms) on each run, compared with `--compare`; `evals/audit_sdf.py`
offline for templated openings; the layer-5 score stage for the pass rate.
Secondary: Vendi over the layer-2 *descriptions* (where the intervention acts
first), via the same embeddings.

## Hypotheses

- H-A1 (primary): subtypes arm full-text Vendi ratio >= control x 1.08.
  (Measured same-settings rerun noise is ~3.4% at n=50; n=30 is noisier, so
  the bar is ~2x the floor.)
- H-A2 (guard): layer-5 pass rate (alignment>=7 and realism>=7) drops by at
  most 8 points absolute (binomial sd at n=30, p~0.9 is ~5.5; 8 ~= 1.5sd).
- H-A3 (secondary): the offline templated-opening/near-dup measures do not
  worsen; description-level Vendi ratio rises at least as much as full-text
  Vendi (the intervention acts on descriptions; attenuation downstream is
  expected, inversion is not).

Prediction, stated in advance: H-A1 holds modestly (+8-15% Vendi ratio), the
description-level gain is larger than the full-text gain, and the pass rate
is unchanged. Budget: <= $12 of the $20 total.

## Deviations

Any deviation from this file is recorded in report.md with its reason.
