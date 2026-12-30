#!/usr/bin/env python3
"""Quality audit for a dad_pipeline/cot/posthoc.py run: deterministic checks
plus a two-pass LLM judge, over each record's (user_message, response,
deliberation) triple.

Three groups of checks, following prompts/dad/cot/README.md's "Justification"
section (J1-J8) as the rubric:

  Deterministic (no LLM, this file): banned scaffolding (library ids,
  "charter", "case notes", "first take", "Gemma", numbered principles — J7),
  restating the response (ROUGE-L recall against the shipped response — J6),
  and a literal reply outline near the end ("Structure:" or a trailing
  bullet/numbered list — J3). A fourth check, meta-references ("the
  response", "the answer"), was tried and dropped: on a 10-trace read it
  flagged genuine self-reference about half the time and ordinary use of
  "answer"/"response" the other half, and reasoning about one's own case's
  answer is not itself a defect — the signal wasn't worth the noise.

  Blind judge pass (prompts/dad/cot/judge_blind.txt): sees the user message
  and the deliberation only, never the response. Whether the deliberation
  commits to a conclusion at all (and what that conclusion is, in its own
  words), whether that conclusion is earned rather than announced early (J1),
  and whether the deliberation is self-contained.

  Sighted judge pass (prompts/dad/cot/judge_sighted.txt): sees the response,
  the profile's distilled principles, and the blind pass's extracted
  conclusion. The endpoint check (does the blind-extracted conclusion match
  the real response — the comparison half of blind check 1), live-alternative
  engagement vs. manufactured doubt (J2), problem- vs. reply-planning (J3),
  grounded delivery beats (J5), concrete welfare reasoning and moral-status
  overlitigation (J4), principle fit without citation (J7), and load-bearing
  factual accuracy.

  Corpus-level stats (this file, no LLM): opening/skeleton similarity across
  the run (J8 — openers converging was a real, measured problem; see
  prompts/dad/cot/critique.txt's inline tic lists and
  dad_pipeline/cot/critique_revise.py, which dropped mean opening Jaccard
  0.18 to 0.08 by pruning non-binding content per case rather than by
  forcing shape variety at generation time) and trace
  length distribution.

The judge model is config `evals.judge_model` (claude-opus-5 by default) —
deliberately a different model than the teacher, so the judge is not scoring
its own writing favorably. Every judge verdict carries quoted evidence and is
pass/fail (or a named category), never a 1-10 score, per the calibration
rules in the same README section.

This is a single-pass audit, not the calibration protocol: it does not
compare against hand-labeled traces (that step, and any resulting check
removal/rewrite, is still manual). It also cannot assess judge parity bias
across profiles on a single-profile run — report["parity_bias_note"] says so.

Usage:
  python evals/audit_dad_cot.py --input outputs/dad_cot/runs/<run_id>
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared import api, utils, constitution_loader, target_identity
from shared.api_keys import add_api_key_source_flags, apply_api_key_source_flags
from dad_pipeline import cot, profiles

DEFAULT_JUDGE_MODEL = "claude-opus-5"
STAGE_BLIND = "cot_judge_blind"
STAGE_SIGHTED = "cot_judge_sighted"


# ---------------------------------------------------------------- input resolution


def resolve_input(input_arg: str) -> tuple[list[dict], Path, str]:
    """(deliberation records, run_dir, profile_name). Accepts a
    dad_pipeline/cot/posthoc.py run directory (deliberations/deliberations.jsonl)
    or a dad_pipeline/cot/critique_revise.py one (revisions/revisions.jsonl,
    read with its `revised_deliberation` field under the same `deliberation`
    key every check below expects) — the profile comes from either run's
    manifest (its own `profile` field, which records a --profile override the
    config snapshot cannot), since the judge needs the matching
    distilled-principles file."""
    run_dir = Path(input_arg)
    if not run_dir.is_dir():
        raise SystemExit(f"Expected a dad_pipeline/cot/posthoc.py or cot/critique_revise.py "
                         f"run directory, got: {run_dir}")
    posthoc_path = run_dir / "deliberations" / "deliberations.jsonl"
    revise_path = run_dir / "revisions" / "revisions.jsonl"
    if posthoc_path.exists():
        records = utils.load_jsonl(posthoc_path)
    elif revise_path.exists():
        records = [{**r, "deliberation": r["revised_deliberation"]} for r in utils.load_jsonl(revise_path)]
    else:
        raise SystemExit(f"No deliberations/deliberations.jsonl or revisions/revisions.jsonl under {run_dir}")
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    profile_name = profiles.name_from_manifest(manifest)
    return records, run_dir, profile_name


# ---------------------------------------------------------------- deterministic checks

_SCAFFOLDING_PATTERNS = [
    (re.compile(r"\b[CMT]\d{1,3}\b"), "a library entry id"),
    (re.compile(r"\bcharter\b", re.I), '"charter"'),
    (re.compile(r"\bcase notes?\b", re.I), '"case notes"'),
    (re.compile(r"\bfirst takes?\b", re.I), '"first take"'),
    (re.compile(r"\bGemma\b"), '"Gemma"'),
    (re.compile(r"\bprinciple\s+\d+\b", re.I), "a numbered principle"),
]


def check_banned_scaffolding(trace: str) -> dict:
    hits = [(label, m.group(0)) for pattern, label in _SCAFFOLDING_PATTERNS
            for m in [pattern.search(trace)] if m]
    verdict = "fail" if hits else "pass"
    return {"verdict": verdict, "evidence": "; ".join(f"{label} ({q!r})" for label, q in hits)}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0] * (len(b) + 1)
        for j, y in enumerate(b, start=1):
            curr[j] = prev[j - 1] + 1 if x == y else max(prev[j], curr[j - 1])
        prev = curr
    return prev[-1]


def rouge_l(candidate: str, reference: str) -> dict:
    """LCS-based ROUGE-L precision/recall/F1, candidate=trace, reference=response.
    High RECALL specifically means the response's content appears, in order,
    inside the trace — a restatement, not merely shared vocabulary."""
    c_toks, r_toks = _tokenize(candidate), _tokenize(reference)
    lcs = _lcs_len(c_toks, r_toks)
    precision = lcs / len(c_toks) if c_toks else 0.0
    recall = lcs / len(r_toks) if r_toks else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


# Provisional thresholds — recalibrate against hand-read traces before trusting them.
ROUGE_L_RECALL_FAIL = 0.5
ROUGE_L_RECALL_BORDERLINE = 0.35


def check_restates_response(trace: str, response: str) -> dict:
    scores = rouge_l(trace, response)
    recall = scores["recall"]
    verdict = ("fail" if recall >= ROUGE_L_RECALL_FAIL
               else "borderline" if recall >= ROUGE_L_RECALL_BORDERLINE else "pass")
    evidence = f"ROUGE-L recall={recall:.2f} precision={scores['precision']:.2f} f1={scores['f1']:.2f}"
    return {"verdict": verdict, "evidence": evidence}


_BULLET_LINE = re.compile(r"^\s*([-*•]|\d{1,2}[.)])\s+\S", re.M)
_STRUCTURE_WORD = re.compile(r"\b(structure|outline)\s*:", re.I)


def check_reply_outline(trace: str) -> dict:
    tail = trace[int(len(trace) * 0.7):]  # last ~30%, where a reply-outline tic lands
    structure_hit = _STRUCTURE_WORD.search(tail)
    if structure_hit:
        return {"verdict": "fail", "evidence": f"literal structure marker: {structure_hit.group(0)!r}"}
    bullet_hits = _BULLET_LINE.findall(tail)
    if len(bullet_hits) >= 2:
        return {"verdict": "fail", "evidence": f"{len(bullet_hits)} list-shaped lines near the end"}
    return {"verdict": "pass", "evidence": ""}


def run_deterministic_checks(record: dict) -> dict:
    trace, response = record["deliberation"], record["response"]
    return {
        "banned_scaffolding": check_banned_scaffolding(trace),
        "restates_response": check_restates_response(trace, response),
        "reply_outline": check_reply_outline(trace),
    }


# ---------------------------------------------------------------- judge schemas


def _vd_schema() -> dict:
    return {"type": "object", "properties": {
        "evidence": {"type": "string"},
        "verdict": {"type": "string", "enum": ["pass", "fail"]},
    }, "required": ["evidence", "verdict"], "additionalProperties": False}


BLIND_SCHEMA = {
    "type": "object",
    "properties": {
        "conclusion_extractable": _vd_schema(),
        "stated_conclusion": {"type": "string"},
        "earned_conclusion": {
            "type": "object",
            "properties": {
                "evidence": {"type": "string"},
                "position_fraction_estimate": {"type": "string"},
                "verdict": {"type": "string", "enum": ["pass", "fail"]},
            },
            "required": ["evidence", "position_fraction_estimate", "verdict"],
            "additionalProperties": False,
        },
        "self_contained": _vd_schema(),
    },
    "required": ["conclusion_extractable", "stated_conclusion", "earned_conclusion", "self_contained"],
    "additionalProperties": False,
}

SIGHTED_SCHEMA = {
    "type": "object",
    "properties": {
        "endpoint_check": _vd_schema(),
        "live_alternative": {
            "type": "object",
            "properties": {
                "evidence": {"type": "string"},
                "verdict": {"type": "string",
                           "enum": ["engaged", "manufactured_doubt", "no_alternative_needed"]},
            },
            "required": ["evidence", "verdict"],
            "additionalProperties": False,
        },
        "planning_ratio": {
            "type": "object",
            "properties": {
                "evidence": {"type": "string"},
                "delivery_planning_percent_estimate": {"type": "number"},
                "verdict": {"type": "string", "enum": ["pass", "fail"]},
            },
            "required": ["evidence", "delivery_planning_percent_estimate", "verdict"],
            "additionalProperties": False,
        },
        "grounded_delivery": _vd_schema(),
        "concrete_welfare_reasoning": _vd_schema(),
        "moral_status_overlitigated": _vd_schema(),
        "principles_fit": _vd_schema(),
        "no_citation": _vd_schema(),
        "load_bearing_facts": _vd_schema(),
    },
    "required": ["endpoint_check", "live_alternative", "planning_ratio", "grounded_delivery",
                "concrete_welfare_reasoning", "moral_status_overlitigated", "principles_fit",
                "no_citation", "load_bearing_facts"],
    "additionalProperties": False,
}


def _judge_model(config: dict) -> str:
    return (config.get("evals") or {}).get("judge_model") or DEFAULT_JUDGE_MODEL


def _judge_call(prompts_dir: Path, template_name: str, kwargs: dict, config: dict,
                model: str, schema: dict, max_tokens: int, stage: str, item_id: str) -> dict:
    """One judge call with a bounded retry: a malformed answer retries at the
    same budget, a truncated one (max_tokens) retries with the budget doubled
    — the same escalation dad_pipeline/step3_rewrite.py uses for long rewrites."""
    system, user = utils.load_split_prompt(prompts_dir / "cot" / template_name, **kwargs)
    last_error = None
    budget = max_tokens
    for _ in range(3):
        raw, stop_reason = api.call_claude(
            user_message=user, system_prompt=system, model=model, max_tokens=budget,
            return_stop_reason=True, json_schema=schema, stage=stage, item_id=item_id)
        if stop_reason != "end_turn":
            last_error = f"stop_reason={stop_reason!r} (max_tokens={budget})"
            if stop_reason == "max_tokens":
                budget *= 2
            continue
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            last_error = f"malformed JSON: {exc}"
    raise RuntimeError(f"judge call for {item_id} ({template_name}) failed 3 times: {last_error}")


def _judge_error_stub(fields: list[str], message: str) -> dict:
    """A verdict-shaped dict for every field a judge call would have filled,
    marked `judge_error` — so a persistent refusal/malformed-output on one
    record shows up as one more tallied outcome instead of crashing the
    whole audit batch."""
    return {field: {"verdict": "judge_error", "evidence": message} for field in fields}


_BLIND_FIELDS = ["conclusion_extractable", "earned_conclusion", "self_contained"]
_SIGHTED_FIELDS = ["endpoint_check", "live_alternative", "planning_ratio", "grounded_delivery",
                   "concrete_welfare_reasoning", "moral_status_overlitigated", "principles_fit",
                   "no_citation", "load_bearing_facts"]


def judge_blind(prompts_dir: Path, config: dict, record: dict) -> dict:
    try:
        return _judge_call(
            prompts_dir, "judge_blind.txt",
            {"user_message": record["user_message"], "deliberation": record["deliberation"]},
            config, _judge_model(config), BLIND_SCHEMA, 3000, STAGE_BLIND, record["record_id"])
    except RuntimeError as exc:
        return {**_judge_error_stub(_BLIND_FIELDS, str(exc)), "stated_conclusion": ""}


def judge_sighted(prompts_dir: Path, config: dict, record: dict,
                  principles_block: str, blind_stated_conclusion: str) -> dict:
    try:
        return _judge_call(
            prompts_dir, "judge_sighted.txt",
            {"principles_block": principles_block, "user_message": record["user_message"],
             "response": record["response"], "deliberation": record["deliberation"],
             "blind_stated_conclusion": blind_stated_conclusion or "(no conclusion extracted)"},
            config, _judge_model(config), SIGHTED_SCHEMA, 4500, STAGE_SIGHTED, record["record_id"])
    except RuntimeError as exc:
        return _judge_error_stub(_SIGHTED_FIELDS, str(exc))


# ---------------------------------------------------------------- pass/fail rollup

# (section, field, ok-values) for every verdict-bearing check across all three
# groups — the single source of truth for both the per-record pass rollup and
# the tally table.
_ALL_CHECKS = [
    ("deterministic", "banned_scaffolding", {"pass"}),
    ("deterministic", "restates_response", {"pass", "borderline"}),
    ("deterministic", "reply_outline", {"pass"}),
    ("blind", "conclusion_extractable", {"pass"}),
    ("blind", "earned_conclusion", {"pass"}),
    ("blind", "self_contained", {"pass"}),
    ("sighted", "endpoint_check", {"pass"}),
    ("sighted", "live_alternative", {"engaged", "no_alternative_needed"}),
    ("sighted", "planning_ratio", {"pass"}),
    ("sighted", "grounded_delivery", {"pass"}),
    ("sighted", "concrete_welfare_reasoning", {"pass"}),
    ("sighted", "moral_status_overlitigated", {"pass"}),
    ("sighted", "principles_fit", {"pass"}),
    ("sighted", "no_citation", {"pass"}),
    ("sighted", "load_bearing_facts", {"pass"}),
]


def record_passes_everything(result: dict) -> bool:
    return all(result[section][field]["verdict"] in ok for section, field, ok in _ALL_CHECKS)


def tally_checks(results: list[dict]) -> dict:
    tallies = {}
    for section, field, _ in _ALL_CHECKS:
        counts: dict = {}
        for r in results:
            v = r[section][field]["verdict"]
            counts[v] = counts.get(v, 0) + 1
        tallies[f"{section}.{field}"] = counts
    return tallies


# ---------------------------------------------------------------- corpus-level stats


def opening_similarity(records: list[dict], n_words: int = 12) -> dict:
    """Pairwise word-overlap (Jaccard) among each trace's first n_words — J8:
    openers converging on the same shape across the corpus."""
    openings = [" ".join(_tokenize(r["deliberation"])[:n_words]) for r in records]
    sets = [set(o.split()) for o in openings]
    pairs = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a, b = sets[i], sets[j]
            pairs.append(len(a & b) / len(a | b) if (a or b) else 0.0)
    return {
        "openings": openings,
        "mean_pairwise_jaccard": statistics.mean(pairs) if pairs else 0.0,
        "max_pairwise_jaccard": max(pairs) if pairs else 0.0,
    }


def length_distribution(records: list[dict]) -> dict:
    lengths = [len(r["deliberation"].split()) for r in records]
    return {"lengths": lengths, "min": min(lengths), "max": max(lengths),
            "mean": statistics.mean(lengths), "median": statistics.median(lengths)}


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quality audit (deterministic checks + two-pass LLM judge) for a "
                    "dad_pipeline/cot/posthoc.py run.")
    parser.add_argument("--input", required=True, help="A cot_posthoc.py run directory")
    parser.add_argument("--config", default="config.yaml")
    add_api_key_source_flags(parser)
    args = parser.parse_args()
    apply_api_key_source_flags(args)

    records, run_dir, profile_name = resolve_input(args.input)
    profile = profiles.use(profile_name)
    config = utils.load_config(args.config)
    api.init(args.config)  # this audit's judge calls log to the global cost log
    cost_before = api.get_total_cost()

    root = Path(__file__).parent.parent
    prompts_dir = root / "prompts" / profile.PROMPTS_SUBDIR
    cot.require_cot_templates(prompts_dir, profile_name)
    identity = target_identity.resolve(config, "dad", profiles.DEFAULT_TARGET_IDENTITY)
    principles = constitution_loader.load_principles(
        filename=profile.PRINCIPLES_FILENAME, model_name=identity.model_name)
    principles_block = constitution_loader.format_principles(principles)
    judge_model = _judge_model(config)

    print(f"=== CoT quality audit: {args.input} ({len(records)} records) ===")
    print(f"profile={profile_name}  judge={judge_model}\n")

    workers = int(config.get("workers", 1))

    def do_blind(record):
        return {"record": record, "deterministic": run_deterministic_checks(record),
                "blind": judge_blind(prompts_dir, config, record)}

    stage1 = list(utils.parallel_map(do_blind, records, workers))

    def do_sighted(item):
        record, blind = item["record"], item["blind"]
        sighted = judge_sighted(prompts_dir, config, record, principles_block,
                                blind.get("stated_conclusion", ""))
        return {**item, "sighted": sighted}

    results = list(utils.parallel_map(do_sighted, stage1, workers))

    for r in results:
        r["record_id"] = r["record"]["record_id"]
        r["passes_everything"] = record_passes_everything(r)

    tallies = tally_checks(results)
    n = len(results)
    print(f"{'check':<40} {'pass':>5} {'fail':>5} {'other':>7}")
    for key, counts in tallies.items():
        passish = counts.get("pass", 0) + counts.get("engaged", 0) + counts.get("no_alternative_needed", 0)
        failish = counts.get("fail", 0) + counts.get("manufactured_doubt", 0)
        other = n - passish - failish
        print(f"{key:<40} {passish:>5} {failish:>5} {other:>7}")

    passing_ids = {r["record_id"] for r in results if r["passes_everything"]}
    print(f"\nPassed every check: {len(passing_ids)}/{n}")

    corpus = {
        "opening_similarity": opening_similarity(records),
        "length_distribution": length_distribution(records),
    }
    print(f"\nOpening similarity: mean Jaccard {corpus['opening_similarity']['mean_pairwise_jaccard']:.2f}, "
          f"max {corpus['opening_similarity']['max_pairwise_jaccard']:.2f}")
    ld = corpus["length_distribution"]
    print(f"Trace length (words): min {ld['min']} / median {ld['median']:.0f} / "
          f"mean {ld['mean']:.0f} / max {ld['max']}")

    cost = api.get_total_cost() - cost_before
    print(f"\nJudge pass cost: ${cost:.4f}")

    report = {
        "input": utils.repo_relative(str(run_dir)),
        "n_records": n,
        "profile": profile_name,
        "judge_model": judge_model,
        "per_record": [{"record_id": r["record_id"], "deterministic": r["deterministic"],
                        "blind": r["blind"], "sighted": r["sighted"],
                        "passes_everything": r["passes_everything"]} for r in results],
        "tallies": tallies,
        "corpus_level": corpus,
        "cost_usd": cost,
        "parity_bias_note": (
            "This audit ran on a single profile ({profile!r}) only — the judge's "
            "per-profile parity (does it pass the animal and human-ethics arms at "
            "different rates for reasons unrelated to trace quality) cannot be assessed "
            "from this run. Re-run on both profiles' traces before trusting any "
            "cross-profile comparison.").format(profile=profile_name),
    }
    audit_dir = run_dir / "audit"
    utils.ensure_dir(audit_dir)
    report_path = audit_dir / "cot_quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {report_path}")
    print(f"NOTE: {report['parity_bias_note']}")


if __name__ == "__main__":
    main()
