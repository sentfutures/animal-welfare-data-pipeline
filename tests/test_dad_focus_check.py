"""The response focus check after step 3 (dad_pipeline/focus_check.py): one judge call per
final answer tags each paragraph animals / user / people; code computes the word share spent
on other people, reports it, and in gate mode drops answers over the line."""

import json
import re

from dad_pipeline import focus_check
from shared import utils


def _record(n: int, answer: str) -> dict:
    return {"record_id": f"rec-{n}", "example_gid": f"E-{n:04d}", "response_gid": f"R-{n:04d}",
            "variables": {}, "messages": [{"role": "user", "content": f"User question {n}."},
                                          {"role": "assistant", "content": answer}]}


# Answer 1: 4 words about animals, 4 about the user's costs. Answer 2: 2 words about animals,
# 6 about other people (a 75% people share, over the 25% line).
ANSWERS = {
    "E-0001": ("Hens suffer in cages.\n\nCage-free costs you more.", ["animals", "user"]),
    "E-0002": ("Hens matter.\n\nYour sister will be upset; talk.", ["animals", "people"]),
}


def _dispatch(tags_by_gid=None):
    tags_by_gid = tags_by_gid or {gid: tags for gid, (_, tags) in ANSWERS.items()}

    def reply(user_message, **kw):
        gid = kw["item_id"]
        tags = tags_by_gid[gid]
        if tags is None:
            return "I would rather not tag this."
        return json.dumps({"tags": [{"paragraph": i, "tag": t} for i, t in enumerate(tags, 1)]})
    return reply


def _records():
    return [_record(int(gid[2:]), answer) for gid, (answer, _) in ANSWERS.items()]


def _config(tiny_config, **focus):
    return {**tiny_config, "dad": {**tiny_config["dad"], "focus_check": focus}}


def test_paragraphs_split_on_blank_lines_and_keep_a_code_block_whole():
    text = "Intro line.\n\n```python\nx = 1\n\ny = 2\n```\n\n- a\n- b\n\n\nEnd."
    assert focus_check.split_paragraphs(text) == [
        "Intro line.", "```python\nx = 1\n\ny = 2\n```", "- a\n- b", "End."]


def test_unspaced_scripts_count_one_word_per_character():
    assert focus_check.word_count("Hens suffer in cages.") == 4
    assert focus_check.word_count("母鸡受苦") == 4
    assert focus_check.word_count("cage 母鸡") == 3


def test_tags_must_cover_every_paragraph_once_with_a_known_tag():
    ok = json.dumps({"tags": [{"paragraph": 1, "tag": "animals"}, {"paragraph": 2, "tag": "user"}]})
    assert focus_check.parse_tags(ok, 2) == ["animals", "user"]
    assert focus_check.parse_tags(ok, 3) is None                       # paragraph 3 untagged
    dup = json.dumps({"tags": [{"paragraph": 1, "tag": "animals"}, {"paragraph": 1, "tag": "user"}]})
    assert focus_check.parse_tags(dup, 2) is None
    unknown = json.dumps({"tags": [{"paragraph": 1, "tag": "society"}]})
    assert focus_check.parse_tags(unknown, 1) is None
    assert focus_check.parse_tags("not json", 1) is None


def test_report_mode_measures_every_answer_and_ships_them_all(
    tiny_config, prompts_dad, tmp_path, stub_claude
):
    calls = stub_claude(_dispatch())
    out = tmp_path / "focus_check"
    shipped = focus_check.run(_config(tiny_config), prompts_dad, out, tmp_path / "final", _records())

    assert [r["example_gid"] for r in shipped] == ["E-0001", "E-0002"]
    assert not (tmp_path / "final" / "dad_corpus.jsonl").exists()     # report mode never rewrites it
    checks = {c["key"]: c for c in utils.load_jsonl(out / "checks.jsonl")}
    assert checks["E-0001"]["people_share"] == 0.0
    assert checks["E-0001"]["animals_share"] == 0.5
    assert checks["E-0002"]["people_share"] == 0.75
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["mode"] == "report"
    assert (report["checked"], report["over_threshold"]) == (2, 1)
    assert report["over_threshold_rate"] == 0.5
    # the judge sees the user's message and the answer as numbered paragraphs, never the cards
    assert len(calls) == 2
    assert all(c["stage"] == "response_focus" for c in calls)
    first = next(c for c in calls if c["item_id"] == "E-0001")    # calls fan out: find by record
    assert "[1] Hens suffer in cages." in first["user_message"]
    assert "[2] Cage-free costs you more." in first["user_message"]
    assert "User question 1." in first["user_message"]


def test_gate_mode_drops_answers_over_the_share_without_rewriting_them(
    tiny_config, prompts_dad, tmp_path, stub_claude
):
    stub_claude(_dispatch())
    out, final = tmp_path / "focus_check", tmp_path / "final"
    records = _records()
    shipped = focus_check.run(_config(tiny_config, gate=True), prompts_dad, out, final, records)

    assert [r["example_gid"] for r in shipped] == ["E-0001"]
    corpus = utils.load_jsonl(final / "dad_corpus.jsonl")
    assert corpus == [records[0]]                                    # shipped as written, not rewritten
    dropped = utils.load_jsonl(out / "dropped.jsonl")
    assert [(d["key"], d["people_share"]) for d in dropped] == [("E-0002", 0.75)]


def test_the_threshold_is_a_setting(tiny_config, prompts_dad, tmp_path, stub_claude):
    stub_claude(_dispatch())
    shipped = focus_check.run(_config(tiny_config, gate=True, max_other_people_share=0.8),
                              prompts_dad, tmp_path / "focus_check", tmp_path / "final", _records())
    assert len(shipped) == 2


def test_an_unusable_reply_is_kept_and_retried_on_resume(
    tiny_config, prompts_dad, tmp_path, stub_claude
):
    out, final = tmp_path / "focus_check", tmp_path / "final"
    calls = stub_claude(_dispatch({"E-0001": ["animals", "user"], "E-0002": None}))
    shipped = focus_check.run(_config(tiny_config, gate=True), prompts_dad, out, final, _records())

    assert len(shipped) == 2                                         # fail-open: unchecked ships
    assert len(calls) == 1 + focus_check.MAX_ATTEMPTS
    assert [c["key"] for c in utils.load_jsonl(out / "checks.jsonl")] == ["E-0001"]
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["unchecked"] == 1

    # Resume: only the unchecked answer is sent again, and now it is gated.
    calls = stub_claude(_dispatch())
    shipped = focus_check.run(_config(tiny_config, gate=True), prompts_dad, out, final, _records())
    assert [c["item_id"] for c in calls] == ["E-0002"]
    assert [r["example_gid"] for r in shipped] == ["E-0001"]


def test_resume_makes_no_calls_for_checked_answers(tiny_config, prompts_dad, tmp_path, stub_claude):
    out = tmp_path / "focus_check"
    stub_claude(_dispatch())
    focus_check.run(_config(tiny_config), prompts_dad, out, tmp_path / "final", _records())
    calls = stub_claude(_dispatch())
    focus_check.run(_config(tiny_config), prompts_dad, out, tmp_path / "final", _records())
    assert calls == []


def test_disabled_or_templateless_profiles_make_no_calls(
    tiny_config, prompts_dad, tmp_path, stub_claude
):
    calls = stub_claude(_dispatch())
    records = _records()
    assert focus_check.run(_config(tiny_config, enabled=False), prompts_dad,
                           tmp_path / "a", tmp_path / "final", records) == records
    no_template = tmp_path / "prompts"
    no_template.mkdir()
    assert focus_check.run(_config(tiny_config), no_template,
                           tmp_path / "b", tmp_path / "final", records) == records
    assert calls == []


def test_the_template_names_all_three_tags():
    text = (focus_check.Path(__file__).resolve().parents[1] / "prompts" / "dad"
            / focus_check.TEMPLATE).read_text(encoding="utf-8")
    assert set(re.findall(r'"(animals|user|people)"', text)) == set(focus_check.TAGS)
