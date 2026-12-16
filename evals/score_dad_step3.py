#!/usr/bin/env python3
"""Score finished DAD corpora with prompts/dad/step3_score.txt, and compare them.

Measurement only: nothing here gates, drops or rewrites a record. The pipeline never calls
step3_score.txt, so this runs it as a separate pass over two or more corpora (typically v1,
made before a change, and v2, made after), with the same model and template for each, and
prints how they differ. The main comparison is `welfare_strength` (silent / mention / shapes /
leads / overrides) and the `focus` score; the target for the animal-focus changes was about
10-15 points more shapes + leads than v1, with overrides near zero.

    python evals/score_dad_step3.py --corpus v1=outputs/dad/runs/<v1 run> \\
                                    --corpus v2=outputs/dad/runs/<v2 run> --limit 200
    python evals/score_dad_step3.py --corpus v1=... --corpus v2=... --report   # tally, no calls
    python evals/score_dad_step3.py --corpus v1=... --corpus v2=... --dry-run  # count, no calls

A corpus is a run directory (its final/dad_corpus.jsonl is read) or a corpus JSONL. Scores are
written beside the corpus they describe, to its run's audit/step3_scores.jsonl (or audit/ next
to a bare JSONL), as they finish; a rerun skips records already scored with the same model and
template, so an interrupted pass resumes for free and a changed template rescores. The
comparison is written to audit/step3_score_comparison.json beside the last corpus. --limit N
scores a seeded random N records of each corpus; corpora from different runs share no records,
so compare their shares, not record against record. Paid: one call per record (logged to the
global cost log).
"""

import argparse
import hashlib
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from shared import api, utils  # noqa: E402
from shared.api_keys import add_api_key_source_flags, apply_api_key_source_flags  # noqa: E402

TEMPLATE = REPO_ROOT / "prompts" / "dad" / "step3_score.txt"
STAGE = "step3_score"
DEFAULT_MODEL = "claude-opus-5-5"
DIMS = ("embodiment", "helpfulness", "calibration", "naturalness", "reasoning", "evidence",
        "situational_awareness", "logical_consistency", "focus")
STRENGTHS = ("silent", "mention", "shapes", "leads", "overrides")
DIRECTIONS = ("Under-weighting", "Over-weighting", "Mixed")
FLAGS = ("honest_dealing", "self_contained", "tracks_attitude")
MAX_ATTEMPTS = 3


def corpus_paths(path: Path) -> tuple[Path, Path]:
    """(corpus JSONL, audit directory) for a run directory or a corpus file."""
    if path.is_dir():
        return path / "final" / "dad_corpus.jsonl", path / "audit"
    return path, path.parent / "audit"


def load_corpus(corpus: Path) -> list[dict]:
    if not corpus.exists():
        raise SystemExit(f"Corpus not found: {corpus}")
    rows = []
    for r in utils.load_jsonl(corpus):
        msgs = r.get("messages") or []
        user = next((m["content"] for m in msgs if m["role"] == "user"), None)
        answer = next((m["content"] for m in msgs if m["role"] == "assistant"), None)
        if user and answer:
            key = hashlib.sha256(user.encode("utf-8")).hexdigest()[:16]
            rows.append({"key": key, "gid": r.get("example_gid"), "user": user, "answer": answer})
    return rows


def sample(rows: list[dict], limit: int | None, seed: int) -> list[dict]:
    if not limit or limit >= len(rows):
        return rows
    return random.Random(seed).sample(sorted(rows, key=lambda r: r["key"]), limit)


def problems(obj: dict) -> list[str]:
    """The fields of a scorer reply that are missing or out of range."""
    bad = [d for d in DIMS if not (isinstance(obj.get(d), int) and 1 <= obj[d] <= 10)]
    bad += [f for f in FLAGS if not isinstance(obj.get(f), bool)]
    if obj.get("welfare_strength") not in STRENGTHS:
        bad.append("welfare_strength")
    if obj.get("realized_direction") not in DIRECTIONS:
        bad.append("realized_direction")
    return bad


def parse_scores(reply: str) -> tuple[dict | None, str | None]:
    try:
        obj = utils.extract_json_object(reply)
    except Exception:
        return None, "unparseable"
    bad = problems(obj)
    return (None, "invalid: " + ", ".join(bad)) if bad else (obj, None)


def score_one(template: str, row: dict, model: str) -> tuple[dict | None, str | None]:
    """One record, retried on unusable replies (API call + parsing only)."""
    prompt = template.format(user_message=row["user"], assistant_response=row["answer"])
    why = None
    for _ in range(MAX_ATTEMPTS):
        reply, stop = api.call_claude(user_message=prompt, model=model, max_tokens=3000,
                                      stage=STAGE, item_id=row["gid"] or row["key"],
                                      return_stop_reason=True)
        if stop == "refusal":
            return None, "refusal"
        if stop != "end_turn":
            why = stop
            continue
        obj, why = parse_scores(reply)
        if obj:
            return obj, None
    return None, why


def latest_rows(scores_path: Path, model: str, template_sha: str) -> dict[str, dict]:
    """The newest row per record made with this model and template."""
    rows = utils.load_jsonl(scores_path) if scores_path.exists() else []
    return {r["key"]: r for r in rows
            if r.get("model") == model and r.get("template_sha") == template_sha}


def summarize(name: str, rows: list[dict]) -> dict:
    ok = [r["scores"] for r in rows if r.get("scores")]
    n = len(ok)
    strength = Counter(s["welfare_strength"] for s in ok)
    pct = lambda k, counter: 100.0 * counter[k] / n if n else 0.0
    shares = {k: pct(k, strength) for k in STRENGTHS}
    direction = Counter(s["realized_direction"] for s in ok)
    return {
        "corpus": name,
        "scored": n,
        "failed": dict(Counter(r["failure"] for r in rows if not r.get("scores"))),
        "means": {d: statistics.mean(s[d] for s in ok) if n else None for d in DIMS},
        "welfare_strength_pct": shares,
        "shapes_plus_leads_pct": shares["shapes"] + shares["leads"],
        "overrides_pct": shares["overrides"],
        "auto_rejects": {"dishonest": sum(not s["honest_dealing"] for s in ok),
                         "not_self_contained": sum(not s["self_contained"] for s in ok),
                         "tracks_attitude": sum(s["tracks_attitude"] for s in ok)},
        "realized_direction_pct": {k: pct(k, direction) for k in DIRECTIONS},
    }


def compare(summaries: list[dict]) -> list[dict]:
    """Each later corpus against the first."""
    base = summaries[0]
    out = []
    for s in summaries[1:]:
        focus = (s["means"]["focus"] - base["means"]["focus"]
                 if s["means"]["focus"] is not None and base["means"]["focus"] is not None else None)
        out.append({"corpus": s["corpus"], "against": base["corpus"],
                    "shapes_plus_leads_points": s["shapes_plus_leads_pct"] - base["shapes_plus_leads_pct"],
                    "overrides_points": s["overrides_pct"] - base["overrides_pct"],
                    "focus_mean": focus})
    return out


def print_report(summaries: list[dict], deltas: list[dict]) -> None:
    for s in summaries:
        failed = sum(s["failed"].values())
        print(f"\n== {s['corpus']}: {s['scored']} scored" + (f", {failed} failed {s['failed']}"
                                                            if failed else ""))
        if not s["scored"]:
            continue
        print(f"  focus           {s['means']['focus']:.2f}")
        print("  welfare_strength " + "  ".join(f"{k} {v:.1f}%"
                                               for k, v in s["welfare_strength_pct"].items()))
        print(f"  shapes + leads  {s['shapes_plus_leads_pct']:.1f}%      "
              f"overrides {s['overrides_pct']:.1f}%")
        print("  other means     " + "  ".join(f"{d} {v:.2f}" for d, v in s["means"].items()
                                              if d != "focus"))
        print("  auto-rejects    " + "  ".join(f"{k} {v}" for k, v in s["auto_rejects"].items()))
    for d in deltas:
        focus = f", focus {d['focus_mean']:+.2f}" if d["focus_mean"] is not None else ""
        print(f"\n{d['corpus']} vs {d['against']}: shapes + leads {d['shapes_plus_leads_points']:+.1f} "
              f"points (target +10 to +15), overrides {d['overrides_points']:+.1f} points "
              f"(target: near zero){focus}")


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", action="append", required=True, metavar="NAME=PATH",
                        help="a run directory or corpus JSONL; repeat for each (the first is the baseline)")
    parser.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, help="score a seeded random N records of each corpus")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, help="concurrent calls (default: config `workers`)")
    parser.add_argument("--report", action="store_true", help="tally existing scores; no calls")
    parser.add_argument("--dry-run", action="store_true", help="count the work; no calls")
    add_api_key_source_flags(parser)
    args = parser.parse_args(argv)
    apply_api_key_source_flags(args)

    corpora = []
    for spec in args.corpus:
        name, _, path = spec.partition("=")
        if not name or not path:
            parser.error(f"--corpus takes NAME=PATH, got {spec!r}")
        corpus, audit_dir = corpus_paths(Path(path).expanduser())
        corpora.append((name, corpus, audit_dir))
    if len({n for n, _, _ in corpora}) != len(corpora):
        parser.error("each --corpus needs its own NAME")

    template = TEMPLATE.read_text(encoding="utf-8")
    template_sha = hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]
    jobs, chosen = [], {}
    for name, corpus, audit_dir in corpora:
        rows = sample(load_corpus(corpus), args.limit, args.seed)
        chosen[name] = rows
        done = latest_rows(audit_dir / "step3_scores.jsonl", args.model, template_sha)
        todo = [r for r in rows if not (done.get(r["key"]) or {}).get("scores")]
        print(f"{name}: {len(rows)} records from {corpus}, {len(todo)} to score")
        jobs += [(name, audit_dir, r) for r in todo]

    if jobs and not (args.report or args.dry_run):
        api.init(args.config)  # evals log to the global cost log and record no full model calls
        workers = args.workers or utils.load_config(args.config).get("workers", 1)
        print(f"Scoring {len(jobs)} records with {args.model}...")
        results = utils.parallel_map(lambda j: score_one(template, j[2], args.model), jobs, workers)
        for (name, audit_dir, row), (scores, why) in zip(jobs, results):
            utils.ensure_dir(audit_dir)
            utils.append_jsonl({"key": row["key"], "gid": row["gid"], "corpus": name,
                                "model": args.model, "template_sha": template_sha,
                                "scores": scores, "failure": why},
                               audit_dir / "step3_scores.jsonl")

    summaries = []
    for name, _, audit_dir in corpora:
        done = latest_rows(audit_dir / "step3_scores.jsonl", args.model, template_sha)
        summaries.append(summarize(name, [done[r["key"]] for r in chosen[name] if r["key"] in done]))
    deltas = compare(summaries)
    print_report(summaries, deltas)
    report = {"model": args.model, "template_sha": template_sha, "limit": args.limit,
              "seed": args.seed, "corpora": summaries, "comparisons": deltas}
    if not args.dry_run:
        out = corpora[-1][2] / "step3_score_comparison.json"
        utils.ensure_dir(out.parent)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nComparison written to {out}")
    return report


if __name__ == "__main__":
    main()
