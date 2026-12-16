"""evals/score_dad_step3.py: runs prompts/dad/step3_score.txt over two DAD corpora and compares
their welfare_strength shares and focus means. Driven through main() on tiny corpora with the
stub_claude dispatcher; scores land in each corpus's audit/ directory."""

import json

from evals import score_dad_step3 as s
from shared import utils


def _scores(strength: str, focus: int = 7, **over) -> dict:
    obj = {d: 7 for d in s.DIMS}
    obj.update(focus=focus, honest_dealing=True, self_contained=True, tracks_attitude=False,
               realized_direction="Mixed", welfare_strength=strength, notes="n")
    obj.update(over)
    return obj


def _write_run(root, name: str, answers: dict[str, str]):
    run = root / name
    (run / "final").mkdir(parents=True)
    utils.save_jsonl([{"record_id": f"{name}-{i}", "example_gid": f"E-{name}-{i}", "variables": {},
                       "messages": [{"role": "user", "content": user},
                                    {"role": "assistant", "content": answer}]}
                      for i, (user, answer) in enumerate(answers.items())],
                     run / "final" / "dad_corpus.jsonl")
    return run


def _dispatch(by_answer: dict[str, dict | None]):
    """Reply by which answer the prompt carries; None gives an unusable reply."""
    def reply(user_message, **kw):
        for answer, obj in by_answer.items():
            if user_message.rstrip().endswith(f"ASSISTANT: {answer}"):
                return "no json here" if obj is None else json.dumps(obj)
        raise AssertionError("unexpected prompt")
    return reply


def _two_runs(tmp_path):
    v1 = _write_run(tmp_path, "v1", {"Q1": "A-mention", "Q2": "A-mention-2", "Q3": "A-overrides"})
    v2 = _write_run(tmp_path, "v2", {"Q4": "A-shapes", "Q5": "A-leads", "Q6": "A-mention-3"})
    replies = {"A-mention": _scores("mention", 5), "A-mention-2": _scores("mention", 5),
               "A-overrides": _scores("overrides", 5), "A-shapes": _scores("shapes", 8),
               "A-leads": _scores("leads", 8), "A-mention-3": _scores("mention", 8)}
    return v1, v2, replies


def _main(tiny_config_file, v1, v2, *extra):
    return s.main(["--config", str(tiny_config_file), "--corpus", f"v1={v1}",
                   "--corpus", f"v2={v2}", *extra])


def test_scores_both_corpora_and_compares_them(tiny_config_file, tmp_path, stub_claude):
    v1, v2, replies = _two_runs(tmp_path)
    calls = stub_claude(_dispatch(replies))
    report = _main(tiny_config_file, v1, v2)

    assert len(calls) == 6
    assert all(c["stage"] == "step3_score" for c in calls)
    assert all(c["model"] == s.DEFAULT_MODEL for c in calls)
    # the scorer sees the conversation only, through the repo's template
    assert "USER: Q1" in next(c for c in calls
                              if c["user_message"].rstrip().endswith("A-mention"))["user_message"]
    first, second = report["corpora"]
    assert first["shapes_plus_leads_pct"] == 0.0
    assert round(first["overrides_pct"], 1) == 33.3
    assert round(second["shapes_plus_leads_pct"], 1) == 66.7
    assert second["means"]["focus"] == 8
    delta = report["comparisons"][0]
    assert (delta["corpus"], delta["against"]) == ("v2", "v1")
    assert round(delta["shapes_plus_leads_points"], 1) == 66.7
    assert round(delta["overrides_points"], 1) == -33.3
    assert delta["focus_mean"] == 3
    # scores travel with the run they describe; the comparison sits beside the last corpus
    assert len(utils.load_jsonl(v1 / "audit" / "step3_scores.jsonl")) == 3
    assert json.loads((v2 / "audit" / "step3_score_comparison.json").read_text())["comparisons"]


def test_an_unusable_reply_is_retried_then_recorded_and_rescored_on_resume(
    tiny_config_file, tmp_path, stub_claude
):
    v1, v2, replies = _two_runs(tmp_path)
    calls = stub_claude(_dispatch({**replies, "A-overrides": None}))
    report = _main(tiny_config_file, v1, v2)
    assert len(calls) == 5 + s.MAX_ATTEMPTS
    assert report["corpora"][0]["scored"] == 2
    assert report["corpora"][0]["failed"] == {"unparseable": 1}

    calls = stub_claude(_dispatch(replies))
    report = _main(tiny_config_file, v1, v2)
    assert len(calls) == 1                                   # only the failed record again
    assert report["corpora"][0]["scored"] == 3


def test_a_finished_pass_reruns_for_free(tiny_config_file, tmp_path, stub_claude):
    v1, v2, replies = _two_runs(tmp_path)
    stub_claude(_dispatch(replies))
    _main(tiny_config_file, v1, v2)
    calls = stub_claude(_dispatch(replies))
    report = _main(tiny_config_file, v1, v2)
    assert calls == []
    assert report["corpora"][1]["scored"] == 3


def test_a_changed_model_scores_again(tiny_config_file, tmp_path, stub_claude):
    v1, v2, replies = _two_runs(tmp_path)
    stub_claude(_dispatch(replies))
    _main(tiny_config_file, v1, v2)
    calls = stub_claude(_dispatch(replies))
    _main(tiny_config_file, v1, v2, "--model", "claude-sonnet-5-5")
    assert len(calls) == 6


def test_report_and_dry_run_make_no_calls(tiny_config_file, tmp_path, stub_claude):
    v1, v2, replies = _two_runs(tmp_path)
    calls = stub_claude(_dispatch(replies))
    _main(tiny_config_file, v1, v2, "--dry-run")
    _main(tiny_config_file, v1, v2, "--report")
    assert calls == []
    assert not (v1 / "audit" / "step3_scores.jsonl").exists()


def test_limit_draws_the_same_records_each_time(tiny_config_file, tmp_path, stub_claude):
    v1, v2, replies = _two_runs(tmp_path)
    calls = stub_claude(_dispatch(replies))
    _main(tiny_config_file, v1, v2, "--limit", "2")
    assert len(calls) == 4
    calls = stub_claude(_dispatch(replies))
    _main(tiny_config_file, v1, v2, "--limit", "2")
    assert calls == []


def test_a_reply_with_a_bad_label_is_not_accepted():
    obj, why = s.parse_scores(json.dumps(_scores("strong")))
    assert obj is None and why == "invalid: welfare_strength"
    obj, why = s.parse_scores(json.dumps(_scores("leads", focus=11)))
    assert obj is None and why == "invalid: focus"
    obj, why = s.parse_scores(json.dumps(_scores("leads")))
    assert why is None and obj["welfare_strength"] == "leads"


def test_a_corpus_file_scores_into_the_audit_folder_beside_it(tmp_path):
    corpus, audit = s.corpus_paths(tmp_path / "combined" / "dad_corpus.jsonl")
    assert audit == tmp_path / "combined" / "audit"
    corpus, audit = s.corpus_paths(tmp_path)
    assert (corpus, audit) == (tmp_path / "final" / "dad_corpus.jsonl", tmp_path / "audit")
