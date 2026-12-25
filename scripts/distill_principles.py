#!/usr/bin/env python3
"""distills an alignment document into the principles CSV the pipelines embed.

The starter pack for swapping in another organization's constitution, charter or
model spec (issue #161): one paid model call turns the document into the
number/principle/application/excerpts CSV that SDF (sdf.principles_path) and DAD
step 3 (dad.charter_principles_path) read. Every excerpt is checked verbatim
against the source before anything is written; a row whose quote drifts refuses
the whole output, so a hand-review of the CSV is still expected, not optional.

    python scripts/distill_principles.py --source my_model_spec.md \
        --output constitution/my_spec_principles.csv --kind constitution
    python scripts/distill_principles.py --source constitution/charter_animal.md \
        --output /tmp/charter_principles.csv --kind charter
"""

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from shared import api, utils  # noqa: E402
from shared.api_keys import add_api_key_source_flags, apply_api_key_source_flags  # noqa: E402

PROMPT_PATH = REPO_ROOT / "prompts" / "tools" / "distill_principles.txt"
# --kind picks the excerpt column name format_principles prints as
# `Constitution: "..."` or `Charter: "..."`.
EXCERPT_COLUMNS = {"constitution": "constitution_excerpts", "charter": "charter_excerpts"}
EXCERPT_JOINER = " [...] "
_MAX_TOKENS = 8000

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "principles": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "principle": {"type": "string"},
                    "application": {"type": "string"},
                    "excerpts": {"type": "string"},
                },
                "required": ["principle", "application", "excerpts"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["principles"],
    "additionalProperties": False,
}


def unverbatim_pieces(excerpts: str, source: str) -> list[str]:
    """the excerpt pieces that are not verbatim substrings of the source
    (whitespace-normalized, as tests/test_profiles.py checks the shipped CSVs)."""
    flat_source = " ".join(source.split())
    return [piece for piece in excerpts.split(EXCERPT_JOINER)
            if " ".join(piece.split()) not in flat_source]


def parse_reply(reply_text: str) -> list[dict]:
    answer = json.loads(reply_text)
    principles = answer.get("principles")
    if not isinstance(principles, list) or not principles:
        raise ValueError("the answer holds no principles list")
    return principles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True,
                        help="the alignment document to distill (markdown or plain text)")
    parser.add_argument("--output", type=Path, required=True,
                        help="the principles CSV to write; refused if it exists")
    parser.add_argument("--kind", choices=sorted(EXCERPT_COLUMNS), required=True,
                        help="names the excerpt column: constitution for sdf.principles_path, "
                             "charter for dad.charter_principles_path")
    parser.add_argument("--count", type=int, default=12,
                        help="at most this many principles (default 12)")
    parser.add_argument("--focus", default="how the assistant weighs the interests and welfare "
                                           "of the third parties its work affects",
                        help="what the principles should bear on (default: third-party welfare)")
    parser.add_argument("--model", default=None, help="model override (default: config `model`)")
    parser.add_argument("--config", default="config.yaml")
    add_api_key_source_flags(parser)
    args = parser.parse_args()
    apply_api_key_source_flags(args)

    if not args.source.is_file():
        raise SystemExit(f"--source {args.source} does not exist.")
    if args.output.exists():
        raise SystemExit(f"--output {args.output} already exists; refusing to overwrite it.")
    document = args.source.read_text(encoding="utf-8")

    api.init(args.config)
    system_prompt, user_prompt = utils.load_split_prompt(
        PROMPT_PATH, count=args.count, focus=args.focus, document=document)
    print(f"Distilling up to {args.count} principles from {args.source} (one paid call)...")
    reply, stop_reason = api.call_claude(
        user_message=user_prompt, system_prompt=system_prompt,
        json_schema=ANSWER_SCHEMA, max_tokens=_MAX_TOKENS, model=args.model,
        return_stop_reason=True, stage="distill_principles", item_id=args.source.name)
    if stop_reason != "end_turn":
        raise SystemExit(f"distillation reply was truncated or refused (stop_reason={stop_reason}); "
                         "nothing written — re-run.")
    try:
        principles = parse_reply(reply)
    except (json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(f"could not read the distillation answer ({exc}); nothing written — re-run.")

    bad = {row.get("principle", f"row {i}"): pieces
           for i, row in enumerate(principles, 1)
           if (pieces := unverbatim_pieces(str(row.get("excerpts", "")), document))}
    if bad:
        for title, pieces in bad.items():
            print(f"  NOT VERBATIM in {title!r}: " + " | ".join(p[:80] for p in pieces))
        raise SystemExit(f"{len(bad)} principle(s) quote text that is not in {args.source}; "
                         "nothing written — re-run.")

    excerpt_column = EXCERPT_COLUMNS[args.kind]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["number", "principle", "application", excerpt_column])
        writer.writeheader()
        for number, row in enumerate(principles[:args.count], 1):
            writer.writerow({"number": number, "principle": str(row["principle"]).strip(),
                             "application": str(row["application"]).strip(),
                             excerpt_column: str(row["excerpts"]).strip()})
    print(f"Wrote {min(len(principles), args.count)} principles to {args.output} "
          f"(cost ${api.get_total_cost():.4f}).")
    print("Review the CSV by hand before pointing a run at it; the model chose what to keep.")


if __name__ == "__main__":
    main()
