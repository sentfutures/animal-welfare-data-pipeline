#!/usr/bin/env python3
"""generates the document-subtype pool for the subtypes experiment.

One call per parent document_type asks for concrete subtypes — venue, format,
audience and occasion refinements, never subject matter, which the domain axis
already deals. There is no per-parent target count: each parent keeps however
many distinct, well-fitting subtypes the model produces. The pool is written in
the format the pipeline's document_subtypes.txt pool reads: a `[parent_type_id]` header
line, then one subtype per line.

    python experiments/subtypes/generate_pool.py \\
        --out prompts/sdf/document_subtypes.txt
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from shared import api, costs, textstats, utils
from sdf_pipeline.shared_step_machinery import compose_prompts as cp

PARENT_PROMPT = """\
You are building the document-subtype pool for a synthetic-corpus composition \
matrix. Expand ONE parent document type into subtypes.

Parent type: {parent_text}

A subtype refines HOW and WHERE such a document exists — its venue, format, \
occasion, audience, or production context — never WHAT it is about.

Each subtype will be rendered into a generation prompt as:

    "{parent_text}, specifically <subtype>"

and that sentence must read as true and natural: the subtype IS an instance of \
this exact parent as described, not of a neighboring document type. If the \
parent fixes an author or speaker (for example a document written by Claude, \
an AI model, in its own voice), every subtype must be something that author \
could actually produce — no handwriting, physical craft, or in-person-only \
delivery unless the parent itself implies it — and no subtype may name the \
author model or its developer.

The matrix deals every other axis independently, so a subtype must leave them \
all free:
- TOPIC: each document shows people and institutions reasoning about the \
welfare of sentient beings, in a separately dealt domain such as agriculture, \
fisheries, research and testing, food service, conservation, pest control, \
policy, transport, breeding and the pet trade, veterinary practice, \
entertainment, wild-animal welfare interventions, or new animal industries. \
Test each candidate against the two listed domains that fit it worst: if a \
competent writer could not plausibly place a document in those domains at this \
venue, cut it. "a video game's support page" dies there; "a government \
agency's public help-center entry", "a rambling post on a small personal site \
with a loyal comment section", and "a trade-fair exhibitor's one-page printed \
handout" all survive. A venue tied to one industry is banned when that \
industry is itself one of the listed domains: the domain axis supplies it \
separately.
- SPREAD: within those constraints, range widely — formal and informal, \
institutional and personal, polished and rough, long-lived and ephemeral, \
central and obscure. Do not converge on official institutional venues.
- CULTURE: documents are written natively in roughly 20 locales across every \
continent. Nothing that exists in only one country, no single-culture \
institutions, no English wordplay.
- LENGTH: documents run from a few hundred to a few thousand words. No format \
that is inherently a sentence or two (notifications, banner text, single \
signs).
- ERA: the corpus depicts the present day, a world with capable AI \
assistants; nothing whose text would have been written before the present day \
(no microfilm, telegram, or other period formats).

Also:
- No real organization, publication, platform, product, or brand names.
- Some parents are themselves conversations or private correspondence; that \
premise is inherited and fine. What is banned is an ADDED staging frame: \
sample dialogues, role-plays, reenactments, documents framed as illustrative \
or composite examples, or an "overheard" framing on a parent that is not \
already correspondence. Every document must read as authentic, organically \
produced text.
- Each subtype is one lowercase phrase under 18 words, a singular noun phrase \
starting with an article, concrete enough that two writers given the same \
subtype would produce recognizably same-shaped documents.

There is no fixed quota, but most parents honestly support roughly 30 to 60 \
subtypes, and returning fewer than about 20 usually means you are being too \
conservative about venue variety, not that the parent is poor. Stop when \
another entry would be a near-duplicate or a stretch: quality over count, do \
not pad.

Return a JSON array of strings and nothing else.
"""

MAX_PARSE_FAILURES = 3


def generate_for_parent(parent_id: str, parent_text: str, model: str | None) -> list[str]:
    """one fresh call per parent; the parent keeps whatever the call returns."""
    failures = 0
    while True:
        raw = api.call_claude(
            PARENT_PROMPT.format(parent_text=parent_text),
            model=model,
            max_tokens=32000,
            stage="generate_subtypes",
            item_id=parent_id,
        )
        # a truncated array "recovers" to a valid prefix, so catch it before parsing
        tail = raw.rstrip()
        if tail.endswith("```"):
            tail = tail[: -3].rstrip()
        try:
            if not tail.endswith("]"):
                raise ValueError("response does not end in ']': truncated array")
            records = utils.extract_json_array(raw, recover=True)
        except Exception as e:
            failures += 1
            print(f"  {parent_id}: unparseable ({type(e).__name__}) — retrying")
            if failures >= MAX_PARSE_FAILURES:
                raise SystemExit(
                    f"generate_pool: {failures} consecutive unparseable batches for "
                    f"{parent_id}; nothing is written"
                )
            continue
        pool = [" ".join(rec.strip().lower().split())
                for rec in records if isinstance(rec, str) and rec.strip()]
        if not pool:
            raise SystemExit(f"generate_pool: the batch for {parent_id} held no usable entry")
        return pool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--variables", type=Path, default=Path("prompts/sdf/variables.txt"))
    parser.add_argument("--model", default="claude-fable-5")
    parser.add_argument("--out", type=Path, default=Path("prompts/sdf/document_subtypes.txt"))
    parser.add_argument("--dedup-threshold", type=float, default=0.80,
                        help="Word-shingle cosine above which two subtypes are the same.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace --out when it already exists.")
    args = parser.parse_args()
    if args.out.exists() and not args.overwrite:
        raise SystemExit(f"generate_pool: {args.out} exists; pass --overwrite or another --out")

    config = utils.load_config(args.config)
    api.init(args.config)
    cost_log = config["outputs"]["cost_log"]
    start = costs.mark(cost_log)

    _, _, value_ids = cp.load_variables(args.variables)
    parents = value_ids["document_type"]
    print(f"{len(parents)} parent types\n")

    sections: list[str] = [
        "# document subtype pool, generated by experiments/subtypes/generate_pool.py",
        f"# one [parent_type_id] header per parent from {args.variables}, one subtype per line",
        "",
    ]
    total = 0
    for parent_id, parent_text in parents.items():
        pool = generate_for_parent(parent_id, parent_text, args.model)
        keep_idx, dropped = textstats.near_dup_filter(pool, args.dedup_threshold)
        pool = [pool[i] for i in keep_idx]
        note = f", {len(dropped)} near-duplicate(s) culled" if dropped else ""
        print(f"  {parent_id}: {len(pool)} subtypes{note}")
        sections.append(f"[{parent_id}]")
        sections.extend(pool)
        sections.append("")
        total += len(pool)

    args.out.write_text("\n".join(sections), encoding="utf-8")
    print(f"\n{total} subtypes across {len(parents)} parents written to {args.out}")
    costs.report(cost_log, title="Subtype pool cost", n_done=total, since=start)


if __name__ == "__main__":
    main()
