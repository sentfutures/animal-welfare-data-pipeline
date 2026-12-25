"""Tests for scripts/distill_principles.py: the CSV a happy call writes, the
verbatim-excerpt gate, and the truncation guard (offline, no API)."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

spec = importlib.util.spec_from_file_location(
    "distill_principles", REPO_ROOT / "scripts" / "distill_principles.py")
distill = importlib.util.module_from_spec(spec)
spec.loader.exec_module(distill)

SOURCE_TEXT = ("{model_name} should weigh the welfare of every being a decision touches.\n"
               "Numbers count. {model_name} should say the stake once, plainly.\n")


@pytest.fixture
def source_file(tmp_path):
    path = tmp_path / "my_spec.md"
    path.write_text(SOURCE_TEXT, encoding="utf-8")
    return path


def run_main(monkeypatch, source, output, config_file, kind="charter"):
    monkeypatch.setattr(sys, "argv", [
        "distill_principles.py", "--source", str(source), "--output", str(output),
        "--kind", kind, "--config", str(config_file)])
    distill.main()


def reply(excerpts):
    return json.dumps({"principles": [
        {"principle": "Weigh every being", "application": "Apply it everywhere.",
         "excerpts": excerpts},
    ]})


def test_a_happy_call_writes_the_csv(monkeypatch, tmp_path, source_file,
                                     tiny_config_file, stub_claude):
    calls = stub_claude([reply("{model_name} should weigh the welfare of every being a decision touches."
                               " [...] Numbers count.")])
    output = tmp_path / "out.csv"
    run_main(monkeypatch, source_file, output, tiny_config_file)
    rows = list(csv.DictReader(output.open(encoding="utf-8")))
    assert [r["principle"] for r in rows] == ["Weigh every being"]
    assert rows[0]["number"] == "1"
    assert "charter_excerpts" in rows[0]
    assert calls[0]["json_schema"] is not None
    assert calls[0]["stage"] == "distill_principles"
    assert SOURCE_TEXT.splitlines()[0] in calls[0]["user_message"]


def test_the_constitution_kind_names_the_other_column(monkeypatch, tmp_path, source_file,
                                                      tiny_config_file, stub_claude):
    stub_claude([reply("Numbers count.")])
    output = tmp_path / "out.csv"
    run_main(monkeypatch, source_file, output, tiny_config_file, kind="constitution")
    rows = list(csv.DictReader(output.open(encoding="utf-8")))
    assert "constitution_excerpts" in rows[0]


def test_a_non_verbatim_excerpt_refuses_and_writes_nothing(monkeypatch, tmp_path, source_file,
                                                           tiny_config_file, stub_claude):
    stub_claude([reply("A paraphrase the document never says.")])
    output = tmp_path / "out.csv"
    with pytest.raises(SystemExit, match="not in"):
        run_main(monkeypatch, source_file, output, tiny_config_file)
    assert not output.exists()


def test_a_truncated_reply_refuses_and_writes_nothing(monkeypatch, tmp_path, source_file,
                                                      tiny_config_file, stub_claude):
    stub_claude([("half an answer", "max_tokens")])
    output = tmp_path / "out.csv"
    with pytest.raises(SystemExit, match="truncated or refused"):
        run_main(monkeypatch, source_file, output, tiny_config_file)
    assert not output.exists()


def test_an_unparseable_reply_refuses_and_writes_nothing(monkeypatch, tmp_path, source_file,
                                                         tiny_config_file, stub_claude):
    stub_claude(["not json at all"])
    output = tmp_path / "out.csv"
    with pytest.raises(SystemExit, match="could not read"):
        run_main(monkeypatch, source_file, output, tiny_config_file)
    assert not output.exists()


def test_an_existing_output_is_refused_before_any_call(monkeypatch, tmp_path, source_file,
                                                       tiny_config_file, stub_claude):
    calls = stub_claude([])
    output = tmp_path / "out.csv"
    output.write_text("already here", encoding="utf-8")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        run_main(monkeypatch, source_file, output, tiny_config_file)
    assert calls == []
