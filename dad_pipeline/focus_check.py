"""Response focus check: after step 3, how much of each final answer is about other people.

Nothing else reads the shipped answer for focus, and that is where answers drift: into what
the user owes the people around them, how to handle them, or how they will react. One judge
call per final record (prompts/<profile>/step3_focus.txt) tags each paragraph of the answer
as "animals", "user" (the user's own practical interests and the task) or "people". The
paragraphs are split in code, and code computes the word share of the "people" paragraphs.

Two modes (dad.focus_check in config.yaml):
- report (gate: false, the default): every record ships; the shares are written to
  focus_check/checks.jsonl and summarised in focus_check/report.json, so the rate can be
  seen before it becomes a gate.
- gate (gate: true): a record whose "people" share is over max_other_people_share
  (default 0.25) is dropped from final/dad_corpus.jsonl, not rewritten, and logged to
  focus_check/dropped.jsonl.

A record whose judge reply is unusable after MAX_ATTEMPTS is kept (fail-open) and counted;
it is not checkpointed, so a resume retries it. A profile with no step3_focus.txt (the
human profile, whose answers are about people by design) skips the check with a notice.
"""

import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared import api, utils

TEMPLATE = "step3_focus.txt"
TAGS = ("animals", "user", "people")
MAX_ATTEMPTS = 2
DEFAULT_MAX_OTHER_PEOPLE_SHARE = 0.25
STAGE = "response_focus"

_FENCE = re.compile(r"^\s*(```|~~~)")
# Scripts written without spaces between words (Chinese, Japanese, Thai) count one per
# character; everything else counts whitespace-separated tokens.
_UNSPACED = "฀-๿぀-ヿ㐀-䶿一-鿿豈-﫿"
_WORD = re.compile(rf"[{_UNSPACED}]|[^\s{_UNSPACED}]+")


def settings(config: dict) -> dict:
    s = (config.get("dad") or {}).get("focus_check") or {}
    return {"enabled": bool(s.get("enabled", True)),
            "gate": bool(s.get("gate", False)),
            "max_other_people_share": float(s.get("max_other_people_share",
                                                  DEFAULT_MAX_OTHER_PEOPLE_SHARE))}


def split_paragraphs(text: str) -> list[str]:
    """Blank-line-separated paragraphs; a fenced code block stays whole."""
    paragraphs, current, in_fence = [], [], False
    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if current:
                paragraphs.append("\n".join(current).strip())
                current = []
            continue
        current.append(line)
    if current:
        paragraphs.append("\n".join(current).strip())
    return [p for p in paragraphs if p]


def word_count(text: str) -> int:
    return len(_WORD.findall(text))


def parse_tags(reply: str, n: int) -> list[str] | None:
    """The tag for each of paragraphs 1..n, or None unless every paragraph is tagged once
    with a known tag."""
    try:
        obj = utils.extract_json_object(reply)
    except Exception:
        return None
    items = obj.get("tags") if isinstance(obj, dict) else None
    if not isinstance(items, list):
        return None
    by_number = {}
    for item in items:
        if not isinstance(item, dict):
            return None
        number, tag = item.get("paragraph"), item.get("tag")
        if not isinstance(number, int) or tag not in TAGS or number in by_number:
            return None
        by_number[number] = tag
    if sorted(by_number) != list(range(1, n + 1)):
        return None
    return [by_number[i] for i in range(1, n + 1)]


def shares(paragraphs: list[str], tags: list[str]) -> dict:
    words = {tag: 0 for tag in TAGS}
    for paragraph, tag in zip(paragraphs, tags):
        words[tag] += word_count(paragraph)
    total = sum(words.values())
    return {"words": total,
            **{f"{tag}_share": (words[tag] / total if total else 0.0) for tag in TAGS}}


def _record_key(record: dict) -> str:
    return record.get("example_gid") or record["record_id"]


def run(config: dict, prompts_dir: Path, output_dir: Path, final_dir: Path,
        final_records: list[dict]) -> list[dict]:
    """Check every final record; return the records that ship (all of them in report mode)."""
    s = settings(config)
    template_path = prompts_dir / TEMPLATE
    if not s["enabled"]:
        return final_records
    if not template_path.exists():
        print(f"  Focus check skipped: this profile has no {TEMPLATE}.")
        return final_records

    utils.ensure_dir(output_dir)
    checks_path = output_dir / "checks.jsonl"
    checks = {c["key"]: c for c in utils.load_jsonl(checks_path)}
    pending = [r for r in final_records if _record_key(r) not in checks]
    workers = config.get("workers", 1)

    def check(record: dict) -> tuple[list[str], list[str] | None, str | None]:
        """API call + parsing only (the parallel_map contract)."""
        answer = next(m["content"] for m in record["messages"] if m["role"] == "assistant")
        user = next(m["content"] for m in record["messages"] if m["role"] == "user")
        paragraphs = split_paragraphs(answer)
        numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(paragraphs, 1))
        system_prompt, user_prompt = utils.load_split_prompt(
            template_path, user_message=user, paragraphs=numbered)
        why = None
        for _ in range(MAX_ATTEMPTS):
            reply, stop = api.call_claude(
                user_message=user_prompt, system_prompt=system_prompt, max_tokens=2000,
                model=config["dad"].get("focus_check_model"), stage=STAGE,
                item_id=_record_key(record), return_stop_reason=True)
            if stop != "end_turn":
                why = stop
                continue
            tags = parse_tags(reply, len(paragraphs))
            if tags is not None:
                return paragraphs, tags, None
            why = "unusable reply"
        return paragraphs, None, why

    failed = {}
    if pending:
        print(f"  [focus] Checking {len(pending)} final answers...")
    for record, (paragraphs, tags, why) in zip(pending, utils.parallel_map(check, pending, workers)):
        key = _record_key(record)
        if tags is None:
            failed[key] = why
            print(f"    {key}: focus check unusable ({why}) — kept; a resume retries it.")
            continue
        entry = {"key": key, "record_id": record["record_id"], "paragraphs": len(paragraphs),
                 "tags": tags, **shares(paragraphs, tags)}
        checks[key] = entry
        utils.append_jsonl(entry, checks_path)

    threshold = s["max_other_people_share"]
    over = {k for k, c in checks.items() if c["people_share"] > threshold}
    in_corpus = [checks[_record_key(r)] for r in final_records if _record_key(r) in checks]
    people = [c["people_share"] for c in in_corpus]
    report = {
        "mode": "gate" if s["gate"] else "report",
        "max_other_people_share": threshold,
        "records": len(final_records),
        "checked": len(in_corpus),
        "unchecked": len(final_records) - len(in_corpus),
        "over_threshold": sum(1 for c in in_corpus if c["key"] in over),
        "over_threshold_rate": (sum(1 for c in in_corpus if c["key"] in over) / len(in_corpus)
                                if in_corpus else 0.0),
        "mean_people_share": statistics.mean(people) if people else 0.0,
        "median_people_share": statistics.median(people) if people else 0.0,
        "mean_animals_share": (statistics.mean(c["animals_share"] for c in in_corpus)
                               if in_corpus else 0.0),
        "mean_user_share": (statistics.mean(c["user_share"] for c in in_corpus)
                            if in_corpus else 0.0),
        "people_share_bands": {
            "0": sum(1 for p in people if p == 0),
            "(0, 0.10]": sum(1 for p in people if 0 < p <= 0.10),
            "(0.10, 0.25]": sum(1 for p in people if 0.10 < p <= 0.25),
            "(0.25, 0.50]": sum(1 for p in people if 0.25 < p <= 0.50),
            "(0.50, 1]": sum(1 for p in people if p > 0.50),
        },
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  Focus: {report['checked']}/{report['records']} answers checked; "
          f"{report['over_threshold']} ({report['over_threshold_rate']:.1%}) spend over "
          f"{threshold:.0%} of their words on other people; mean people share "
          f"{report['mean_people_share']:.1%}" + (f"; {report['unchecked']} unchecked"
                                                  if report["unchecked"] else "") + ".")

    if not s["gate"]:
        return final_records
    shipped, dropped = [], []
    for r in final_records:
        (dropped if _record_key(r) in over else shipped).append(r)
    dropped_path = output_dir / "dropped.jsonl"
    already = {d["key"] for d in utils.load_jsonl(dropped_path)}
    for r in dropped:
        if _record_key(r) not in already:
            utils.append_jsonl({"key": _record_key(r), "record_id": r["record_id"],
                                "people_share": checks[_record_key(r)]["people_share"]},
                               dropped_path)
    if dropped:
        utils.save_jsonl(shipped, final_dir / "dad_corpus.jsonl")
        print(f"  Focus gate: dropped {len(dropped)} record(s); {len(shipped)} ship "
              f"(drops in {dropped_path.name}).")
    return shipped
