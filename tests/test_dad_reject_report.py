"""dad_pipeline/reject_report.py: per dealt card, how many scenarios a run lost and where, and
how far the shipped mix moved from the deal. Built from the stage files alone (no model calls),
so these tests write a small run directory by hand."""

import json

from dad_pipeline import reject_report
from shared import utils


def _deal(sid: str, goal: str, domain: str, **extra) -> dict:
    return {"scenario_id": sid, "archetype": None, "domain": [domain], "user_goal": [goal],
            "taxa_category": "fish", "surface_form": "buries the lede", **extra}


def _write_run(tmp_path):
    """Ten deals; S-1..S-5 ship, and one is lost at each later point of the pipeline."""
    run = tmp_path / "run"
    s1, s3 = run / "step1", run / "step3"
    for d in (s1, s3, run / "final"):
        d.mkdir(parents=True)
    deals = [_deal(f"S-{i}", "information", "food & cooking") for i in range(1, 6)]
    deals += [_deal("S-6", "agentic execution", "procurement"),      # 1a: never planned
              _deal("S-7", "agentic execution", "procurement"),      # 1b draft reject
              _deal("S-8", "agentic execution", "procurement"),      # 1c gate reject
              _deal("S-9", "information", "food & cooking"),         # 1d unfixable
              _deal("S-10", "information", "research")]              # steps 2-3
    utils.save_jsonl(deals, s1 / "scenario_deals.jsonl")
    utils.save_jsonl([{"scenario_id": d["scenario_id"]} for d in deals if d["scenario_id"] != "S-6"],
                     s1 / "scenarios.jsonl")
    utils.save_jsonl([{"scenario_id": "S-7"}], s1 / "draft_rejects.jsonl")
    utils.save_jsonl([{"scenario_id": "S-8"}], s1 / "gate_rejects.jsonl")
    utils.save_jsonl([{"scenario_id": "S-9"}], s1 / "refine_rejects.jsonl")
    shipped = [f"S-{i}" for i in range(1, 6)] + ["S-10"]
    utils.save_jsonl([{"scenario_id": s, "prompt_gid": f"P-{s}"} for s in shipped],
                     s1 / "dilemmas.jsonl")
    utils.save_jsonl([{"record_id": f"rec-{s}", "prompt_gid": f"P-{s}"} for s in shipped[:5]],
                     s3 / "rewrites.jsonl")
    utils.save_jsonl([{"record_id": f"rec-{s}"} for s in shipped[:5]],
                     run / "final" / "dad_corpus.jsonl")
    return run


def test_every_lost_scenario_is_attributed_to_the_stage_that_lost_it(tmp_path):
    run = _write_run(tmp_path)
    report = reject_report.build(run)
    assert (report["dealt"], report["shipped"], report["lost"]) == (10, 5, 5)
    assert report["loss_rate"] == 0.5
    assert report["lost_scenarios"] == {"S-6": "1a plan", "S-7": "1b draft", "S-8": "1c gate",
                                        "S-9": "1d refine", "S-10": "steps 2-3"}


def test_a_focus_check_drop_counts_as_a_loss(tmp_path):
    run = _write_run(tmp_path)
    utils.save_jsonl([{"record_id": f"rec-S-{i}"} for i in range(1, 5)],     # S-5 dropped
                     run / "final" / "dad_corpus.jsonl")
    report = reject_report.build(run)
    assert report["lost_scenarios"]["S-5"] == "focus check"


def test_rates_and_share_shifts_per_card_value(tmp_path):
    report = reject_report.build(_write_run(tmp_path))
    goals = report["by_value"]["user_goal"]
    assert goals["agentic execution"]["dealt"] == 3
    assert goals["agentic execution"]["lost"] == 3
    assert goals["agentic execution"]["loss_rate"] == 1.0
    # dealt 30% of scenarios, shipped 0%
    assert round(goals["agentic execution"]["share_shift_points"], 6) == -30.0
    # dealt 70% (7 of 10), shipped 100% (5 of 5)
    assert round(goals["information"]["share_shift_points"], 6) == 30.0
    # food & cooking: dealt 60% (6 of 10), shipped 100%, the largest move in the run
    top = report["largest_share_shifts"][0]
    assert (top["field"], top["value"], round(top["share_shift_points"], 6)) == (
        "domain", "food & cooking", 40.0)


def test_only_values_lost_at_twice_the_run_rate_with_enough_losses_are_flagged(tmp_path):
    run = _write_run(tmp_path)
    # Pad the run with 20 more shipped scenarios so the overall rate falls to 5/30.
    deals = utils.load_jsonl(run / "step1" / "scenario_deals.jsonl")
    extra = [_deal(f"S-{i}", "information", "food & cooking") for i in range(11, 31)]
    utils.save_jsonl(deals + extra, run / "step1" / "scenario_deals.jsonl")
    utils.save_jsonl(utils.load_jsonl(run / "step1" / "scenarios.jsonl")
                     + [{"scenario_id": d["scenario_id"]} for d in extra], run / "step1" / "scenarios.jsonl")
    dilemmas = utils.load_jsonl(run / "step1" / "dilemmas.jsonl")
    dilemmas += [{"scenario_id": d["scenario_id"], "prompt_gid": f"P-{d['scenario_id']}"} for d in extra]
    utils.save_jsonl(dilemmas, run / "step1" / "dilemmas.jsonl")
    utils.save_jsonl(utils.load_jsonl(run / "step3" / "rewrites.jsonl")
                     + [{"record_id": f"rec-{d['scenario_id']}", "prompt_gid": f"P-{d['scenario_id']}"}
                        for d in extra], run / "step3" / "rewrites.jsonl")
    utils.save_jsonl(utils.load_jsonl(run / "final" / "dad_corpus.jsonl")
                     + [{"record_id": f"rec-{d['scenario_id']}"} for d in extra],
                     run / "final" / "dad_corpus.jsonl")

    report = reject_report.build(run)
    flagged = {(r["field"], r["value"]) for r in report["flagged"]}
    # agentic execution: 3 of 3 lost, well over 2x the run's 1-in-6, and 3 losses
    assert ("user_goal", "agentic execution") in flagged
    assert ("domain", "procurement") in flagged
    # research: 1 of 1 lost is a 100% rate but a single loss, so it is not flagged
    assert ("domain", "research") not in flagged
    assert ("user_goal", "information") not in flagged


def test_the_report_is_written_beside_the_run_and_printed(tmp_path, capsys):
    run = _write_run(tmp_path)
    reject_report.write_and_print(run)
    saved = json.loads((run / "reject_report.json").read_text(encoding="utf-8"))
    assert saved["lost"] == 5
    out = capsys.readouterr().out
    assert "5 of 10 dealt scenarios shipped; 5 lost (50.0%)" in out
    assert "1c gate 1" in out


def test_a_run_without_a_deal_gets_no_report(tmp_path):
    (tmp_path / "step1").mkdir()
    assert reject_report.build(tmp_path) is None
    assert reject_report.write_and_print(tmp_path) is None
    assert not (tmp_path / "reject_report.json").exists()
