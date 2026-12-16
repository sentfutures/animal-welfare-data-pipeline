"""Reject report: which dealt cards a run lost, and how far that skews what ships.

Rejected scenarios are not topped up, so a run ships fewer examples than it dealt, and if the
losses fall unevenly the shipped mix drifts from the dealt weights. This module makes no model
calls: at the end of a run it reads the files the stages already write, works out for every
dealt scenario whether it shipped and, if not, at which stage it was lost, and reports per
dealt card value:

- dealt, lost and the loss rate, flagged when the rate is at least FLAG_RATE_MULTIPLE times the
  run's overall rate and at least FLAG_MIN_LOST scenarios were lost;
- the shift in that value's share between what was dealt and what shipped, in points.

Where each loss is attributed (first match wins, in pipeline order):
  1a plan       no planned scenario (step1/scenario_rejects.jsonl, INCOHERENT, or a plan that
                never succeeded)
  1b draft      step1/draft_rejects.jsonl
  1c gate       step1/gate_rejects.jsonl
  1d refine     step1/refine_rejects.jsonl
  steps 2-3     a shipped prompt with no step-3 rewrite (refusals and failures in step 2 or 3)
  focus check   rewritten but dropped from the final corpus (focus_check/dropped.jsonl)
  step 1, other a planned scenario that never reached dilemmas.jsonl for any other reason

Written to <run>/reject_report.json, with the lines printed at the end of the run.
"""

import json
from collections import Counter
from pathlib import Path

from shared import utils
from dad_pipeline.compose_scenarios import DEALT_CARD_FIELDS

FLAG_RATE_MULTIPLE = 2.0
FLAG_MIN_LOST = 3
PRINT_TOP_SHIFTS = 5


def _ids(path: Path, field: str = "scenario_id") -> set:
    return {r[field] for r in utils.load_jsonl(path) if r.get(field)} if path.exists() else set()


def _values(deal: dict, field: str) -> list:
    v = deal.get(field)
    if v is None:
        return []
    return list(v) if isinstance(v, list) else [v]


def loss_stage_by_scenario(run_dir: Path) -> dict[str, str | None]:
    """scenario_id -> the stage that lost it, or None for a scenario that shipped."""
    step1, step3 = run_dir / "step1", run_dir / "step3"
    deals = utils.load_jsonl(step1 / "scenario_deals.jsonl")
    planned = _ids(step1 / "scenarios.jsonl")
    draft_rejected = _ids(step1 / "draft_rejects.jsonl")
    gate_rejected = _ids(step1 / "gate_rejects.jsonl")
    refine_rejected = _ids(step1 / "refine_rejects.jsonl")
    dilemmas = utils.load_jsonl(step1 / "dilemmas.jsonl") if (step1 / "dilemmas.jsonl").exists() else []
    scenario_of_prompt = {d.get("prompt_gid"): d["scenario_id"] for d in dilemmas if d.get("scenario_id")}
    drafted = set(scenario_of_prompt.values())
    rewrites = utils.load_jsonl(step3 / "rewrites.jsonl") if (step3 / "rewrites.jsonl").exists() else []
    rewritten = {scenario_of_prompt.get(r.get("prompt_gid")) for r in rewrites} - {None}
    final_path = run_dir / "final" / "dad_corpus.jsonl"
    final_ids = _ids(final_path, "record_id")
    shipped = {scenario_of_prompt.get(r.get("prompt_gid")) for r in rewrites
               if r.get("record_id") in final_ids} - {None}

    out = {}
    for deal in deals:
        sid = deal["scenario_id"]
        if sid in shipped:
            out[sid] = None
        elif sid not in planned:
            out[sid] = "1a plan"
        elif sid in draft_rejected:
            out[sid] = "1b draft"
        elif sid in gate_rejected:
            out[sid] = "1c gate"
        elif sid in refine_rejected:
            out[sid] = "1d refine"
        elif sid not in drafted:
            out[sid] = "step 1, other"
        elif sid not in rewritten:
            out[sid] = "steps 2-3"
        else:
            out[sid] = "focus check"
    return out


def build(run_dir: Path) -> dict | None:
    """The report for a run, or None when the run has no dealt scenarios (a pre-deal run)."""
    deals_path = run_dir / "step1" / "scenario_deals.jsonl"
    if not deals_path.exists():
        return None
    deals = utils.load_jsonl(deals_path)
    if not deals:
        return None
    stage = loss_stage_by_scenario(run_dir)
    lost_deals = [d for d in deals if stage[d["scenario_id"]] is not None]
    shipped_deals = [d for d in deals if stage[d["scenario_id"]] is None]
    overall = len(lost_deals) / len(deals)

    by_value, flagged, shifts = {}, [], []
    for field in DEALT_CARD_FIELDS:
        dealt_n = Counter(v for d in deals for v in _values(d, field))
        if not dealt_n:
            continue
        lost_n = Counter(v for d in lost_deals for v in _values(d, field))
        shipped_n = Counter(v for d in shipped_deals for v in _values(d, field))
        rows = {}
        for value, n in dealt_n.items():
            dealt_share = n / len(deals)
            shipped_share = shipped_n[value] / len(shipped_deals) if shipped_deals else 0.0
            row = {"dealt": n, "lost": lost_n[value], "loss_rate": lost_n[value] / n,
                   "share_shift_points": 100 * (shipped_share - dealt_share)}
            rows[str(value)] = row
            if (lost_n[value] >= FLAG_MIN_LOST and overall > 0
                    and row["loss_rate"] >= FLAG_RATE_MULTIPLE * overall):
                flagged.append({"field": field, "value": str(value), **row})
            shifts.append({"field": field, "value": str(value), **row})
        by_value[field] = rows

    flagged.sort(key=lambda r: -r["loss_rate"])
    shifts.sort(key=lambda r: -abs(r["share_shift_points"]))
    return {
        "dealt": len(deals),
        "shipped": len(shipped_deals),
        "lost": len(lost_deals),
        "loss_rate": overall,
        "lost_by_stage": dict(Counter(stage[d["scenario_id"]] for d in lost_deals)),
        "flag_rule": f"loss rate >= {FLAG_RATE_MULTIPLE:g}x the run's rate and >= {FLAG_MIN_LOST} lost",
        "flagged": flagged,
        "largest_share_shifts": shifts[:PRINT_TOP_SHIFTS],
        "by_value": by_value,
        "lost_scenarios": {d["scenario_id"]: stage[d["scenario_id"]] for d in lost_deals},
    }


def write_and_print(run_dir: Path) -> dict | None:
    report = build(run_dir)
    if report is None:
        return None
    (run_dir / "reject_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                               encoding="utf-8")
    stages = ", ".join(f"{k} {v}" for k, v in sorted(report["lost_by_stage"].items()))
    print(f"[Reject report] {report['shipped']} of {report['dealt']} dealt scenarios shipped; "
          f"{report['lost']} lost ({report['loss_rate']:.1%})" + (f": {stages}" if stages else "") + ".")
    if report["flagged"]:
        print(f"  Cards lost at {FLAG_RATE_MULTIPLE:g}x the run's rate or more:")
        for r in report["flagged"]:
            print(f"    {r['field']}: {r['value'][:70]} — lost {r['lost']} of {r['dealt']} "
                  f"({r['loss_rate']:.0%}), share {r['share_shift_points']:+.1f} points")
    elif report["lost"]:
        print("  No card is lost at an unusual rate.")
    if report["lost"]:
        top = report["largest_share_shifts"][0]
        print(f"  Largest shift between dealt and shipped share: {top['field']}: "
              f"{top['value'][:70]} ({top['share_shift_points']:+.1f} points).")
    print(f"  Details: {run_dir / 'reject_report.json'}")
    return report
