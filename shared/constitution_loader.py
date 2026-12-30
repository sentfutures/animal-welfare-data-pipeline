"""Load and segment the constitution documents.

The sources live in constitutions/, one self-contained folder per document
set, each holding a guiding document (constitution*.md or charter*.md), its
distilled principles (the .csv) and a failure-modes checklist:
- constitutions/claude/ — the SDF default: the constitution verbatim, the
  distilled welfare-relevant principles CSV (number, principle,
  welfare_application, constitution_excerpts; embedded in the SDF prompts:
  system prompt at layers 3-5, template variables at layer 2), the
  failure-modes checklist, and the sentient-beings section-by-section reading.
- constitutions/charter_*/ — the DAD profiles' charter sets (the principles
  CSV is the DAD step-3 checklist's companion).
A file two sets share is duplicated into each (a test pins the copies equal).

The sentient-beings reading is not sent by either pipeline's generation calls:
it is the source the principles CSV was distilled from, and it supplies the
rubric for evals/compliance_sdf.py. load_full_constitution/load_segments serve
that eval and the viewer.
"""

import csv
import io
import re
from pathlib import Path

_CONSTITUTIONS_DIR = Path(__file__).parent.parent / "constitutions"
_DEFAULT_SET_DIR = _CONSTITUTIONS_DIR / "claude"
CONSTITUTION_FILENAME = "constitution_claude.md"
SENTIENT_READING_FILENAME = "constitution_sentient_beings.md"
PRINCIPLES_FILENAME = "constitution_principles.csv"
FAILURE_MODES_FILENAME = "failure_modes.md"


def _live_path(filename: str) -> Path:
    """The repo's live copy of a document: in the default set, else in any
    constitutions/ set (same-named copies are identical, so any hit serves)."""
    default = _DEFAULT_SET_DIR / filename
    if default.exists():
        return default
    for candidate in sorted(_CONSTITUTIONS_DIR.glob(f"*/{filename}")):
        return candidate
    raise FileNotFoundError(f"no constitutions/*/{filename}")


def documents_in(directory: str | Path) -> dict:
    """Classifies a documents folder by the canonical prefixes: ``document``
    (the one constitution*.md or charter*.md), ``principles`` (the one .csv)
    and ``failure_modes`` (the one failure_modes* file). Refuses a folder
    that does not hold exactly one of each, naming what it found."""
    directory = Path(directory)
    names = sorted(p.name for p in directory.iterdir() if p.is_file())
    found = {
        "document": [n for n in names if n.endswith(".md")
                     and n.startswith(("constitution", "charter"))
                     and n != SENTIENT_READING_FILENAME],
        "principles": [n for n in names if n.endswith(".csv")],
        "failure_modes": [n for n in names if n.startswith("failure_modes")],
    }
    wanted = {"document": "constitution*.md or charter*.md",
              "principles": ".csv distilled principles",
              "failure_modes": "failure_modes*"}
    for kind, matches in found.items():
        if len(matches) != 1:
            raise SystemExit(
                f"{directory} must hold exactly one {wanted[kind]} file; "
                f"found {matches or 'none'}.")
    return {kind: matches[0] for kind, matches in found.items()}


def resolve_document(snapshot_dir: str | Path | None, default_filename: str,
                     kind: str) -> tuple[Path | None, str]:
    """``(base_dir, filename)`` for one document of a run: the expected
    filename inside the run's constitution snapshot when it is there, else the
    file of that `kind` the snapshot holds (a custom documents folder names
    its files freely), else the expected name for the loaders' own live or
    legacy fallbacks."""
    if not snapshot_dir:
        return None, default_filename
    snapshot_dir = Path(snapshot_dir)
    if (snapshot_dir / default_filename).exists():
        return snapshot_dir, default_filename
    try:
        return snapshot_dir, documents_in(snapshot_dir)[kind]
    except SystemExit:
        return snapshot_dir, default_filename

_JOIN_PREAMBLE = """\
This document joins two complementary frameworks:
Part I: The original claude constitution
Part II: A reading of the original constitution

The Part II document does not modify, extend, or rewrite Claude's Constitution. It
reads it. For each section of the constitution that bears on the treatment
of animals and other sentient beings, it quotes the section verbatim and then
explains what that section already implies, given that the constitution
already directs Claude to weigh "the welfare of animals and of all sentient
beings." Our own contributions appear only as interpretation, as labeled
heuristics, as examples, and as citations to authoritative outside documents —
never as words put into the constitution's mouth.
"""

_PRINCIPLES_JOIN_PREAMBLE = """\
This document joins two complementary parts:
Part I: The original claude constitution
Part II: The distilled welfare-relevant principles

The Part II principles do not modify, extend, or rewrite Claude's Constitution.
Each principle distills what the constitution already implies for the treatment
of animals and other sentient beings — given that the constitution already
directs Claude to weigh "the welfare of animals and of all sentient beings" —
and carries the verbatim constitution quote it distills. Nothing in Part II
puts words into the constitution's mouth.
"""

# Sections of the reading that describe the document itself rather than a
# principle usable for scenario generation (scope note, violation-typology
# appendix, closing humility note). Must track the reading's section order:
# 0 = scope, 14 = violation typology, 15 = closing note.
META_PRINCIPLE_IDS = {0, 14, 15}


def load_constitution(base_dir: str | Path | None = None,
                      filename: str = CONSTITUTION_FILENAME) -> str:
    """Return a constitution document verbatim: `filename` under base_dir (a
    run's inputs/constitution snapshot) or the repo's live constitutions/."""
    path = Path(base_dir) / filename if base_dir else _live_path(filename)
    return path.read_text(encoding="utf-8")


def load_constitution_welfare_reading(base_dir: str | Path | None = None) -> str:
    """Return the sentient-beings reading of the constitution, verbatim."""
    return load_constitution(base_dir, SENTIENT_READING_FILENAME)


def load_full_constitution(base_dir: str | Path | None = None) -> str:
    """Return the full constitution: join preamble + Claude constitution + reading.
    No longer sent by pipeline generation calls (SDF now uses
    load_constitution_with_principles); kept for the viewer and legacy runs."""
    return "\n---\n\n".join([
        _JOIN_PREAMBLE,
        load_constitution(base_dir),
        load_constitution_welfare_reading(base_dir),
    ])


def load_constitution_with_principles(base_dir: str | Path | None = None) -> str:
    """Return the Claude constitution joined with the distilled principles block:
    join preamble + Claude constitution + formatted principles CSV. Used as the
    system prompt at SDF layers 3-5 (rewrite and scoring); SDF layer 2 embeds the
    same two texts via template variables instead. Snapshots that predate the
    principles CSV fall back to the repo's live copy, as in DAD step 3."""
    try:
        principles = load_principles(base_dir)
    except FileNotFoundError:
        principles = load_principles()
    return "\n---\n\n".join([
        _PRINCIPLES_JOIN_PREAMBLE,
        load_constitution(base_dir),
        format_principles(principles),
    ])


def parse_principles(csv_text: str) -> list[dict]:
    """Parse the principles CSV: one dict per row with number, principle,
    welfare_application, constitution_excerpts (rows are keyed by header name,
    so column order in the file is free to change)."""
    return list(csv.DictReader(io.StringIO(csv_text)))


def load_principles(base_dir: str | Path | None = None,
                    filename: str = PRINCIPLES_FILENAME,
                    model_name: str | None = None) -> list[dict]:
    """Load the distilled principles from base_dir (a run's
    inputs/constitution snapshot) or the repo's live constitution/. `filename`
    lets a DAD profile name its own principles file; the default is the
    welfare principles SDF and the animal profile share. `model_name` renders
    a {model_name} token the file may carry (the charter CSVs do; a run
    snapshot is already rendered, so there it is a no-op)."""
    path = Path(base_dir) / filename if base_dir else _live_path(filename)
    text = path.read_text(encoding="utf-8")
    if model_name:
        text = text.replace("{model_name}", model_name)
    return parse_principles(text)


def load_failure_modes(base_dir: str | Path | None = None,
                       filename: str = FAILURE_MODES_FILENAME) -> str:
    """Return the failure-modes checklist verbatim (failure_modes.md, the
    animal-welfare one, unless a DAD profile names its own `filename`), from
    base_dir (a run's inputs/constitution snapshot) or the repo's live
    constitutions/. Snapshots that predate the file fall back to the live
    copy, like the principles CSV. Unlike the constitution, the checklist is
    written against no particular guiding document, so it applies unchanged
    when another constitution is swapped in."""
    path = Path(base_dir) / filename if base_dir else _live_path(filename)
    if not path.exists():
        path = _live_path(filename)
    return path.read_text(encoding="utf-8")


def format_principles(principles: list[dict]) -> str:
    """Render the principles as the numbered block embedded in the DAD step-3
    rewrite prompt (re-rendered by the viewer — keep in sync). Each principle
    carries its summary and the verbatim constitution or charter quote it
    distills."""
    lines = []
    for p in principles:
        lines.append(f"{p.get('number', '?')}. {p.get('principle', '').strip()}")
        # Columns renamed 2026-07 (constitution_summary -> welfare_application,
        # raw_text_from_constitution -> constitution_excerpts). The old names
        # stay as fallbacks so pre-rename run snapshots re-render faithfully
        # in the viewer.
        # A profile's own principles file may name the column `application`.
        application = (p.get("welfare_application") or p.get("application")
                       or p.get("constitution_summary") or "").strip()
        if application:
            lines.append(f"   {application}")
        excerpts = (p.get("constitution_excerpts")
                    or p.get("raw_text_from_constitution") or "").strip()
        if excerpts:
            lines.append(f'   Constitution: "{excerpts}"')
        # The DAD profiles' charter principles quote their charter instead.
        charter = (p.get("charter_excerpts") or "").strip()
        if charter:
            lines.append(f'   Charter: "{charter}"')
        lines.append("")
    return "\n".join(lines).strip()


_SENTENCE_START_PRONOUN = re.compile(r"(^|[.!?]\s+)(it\b|its\b)")


def _strip_character_name(text: str, model_name: str) -> str:
    """Rewrite the charter's third-person name for the advisor (`model_name`,
    the rendered target identity) into the third-person pronoun
    format_principles_as_values' caller already uses ('it'/'its') — same verb
    agreement as the name takes, so no conjugation breaks, and no character
    name left to leak."""
    text = re.sub(rf"\b{re.escape(model_name)}'s\b", "its", text)
    text = re.sub(rf"\b{re.escape(model_name)}\b", "it", text)
    return _SENTENCE_START_PRONOUN.sub(
        lambda m: m.group(1) + m.group(2)[0].upper() + m.group(2)[1:], text)


def format_principles_as_values(principles: list[dict], model_name: str = "Gemma") -> str:
    """Render principles for a context that must read as the advisor's own
    held values, not an external, citable document — the post-hoc
    deliberation teacher call (dad_pipeline/cot/posthoc.py), which found a
    teacher model echoing format_principles' own provenance markers back as
    citations ("principle 11", "the charter tells me"). Companion to
    format_principles, not a mode flag on it: the two callers want opposite
    shapes from the same rows — one explicitly numbered and labeled (step 3,
    the viewer), one with every number, "Charter:"/"Constitution:" label, and
    quote mark stripped, and the charter's "<model_name> should..." excerpts
    rewritten into the third person this prompt already uses for the
    advisor, never the charter's own name for it (`model_name`, the resolved
    target identity; the DAD default is Gemma)."""
    lines = []
    for p in principles:
        title = p.get("principle", "").strip()
        if title:
            lines.append(title)
        application = (p.get("welfare_application") or p.get("application")
                       or p.get("constitution_summary") or "").strip()
        if application:
            lines.append(f"   {application}")
        excerpt = (p.get("charter_excerpts") or p.get("constitution_excerpts")
                  or p.get("raw_text_from_constitution") or "").strip()
        if excerpt:
            # a quote mark renders the excerpt as cited document text
            excerpt = excerpt.translate(str.maketrans("", "", '"“”'))
            lines.append(f"   {_strip_character_name(excerpt, model_name)}")
        lines.append("")
    return "\n".join(lines).strip()


def load_segments(base_dir: str | Path | None = None) -> list[dict]:
    """Split the sentient-beings reading on '## ' headers.

    Returns:
        List of {"section_title", "content", "principle_id"} dicts, one per
        section, with principle_id assigned in file order (0-15).
    """
    segments, current_title, current_lines = [], None, []
    for line in load_constitution_welfare_reading(base_dir).splitlines():
        if line.startswith("## "):
            if current_title and current_lines:
                segments.append({"section_title": current_title, "content": "\n".join(current_lines).strip()})
            current_title, current_lines = line[3:].strip(), []
        elif current_title is not None:
            current_lines.append(line)
    if current_title and current_lines:
        segments.append({"section_title": current_title, "content": "\n".join(current_lines).strip()})
    for i, seg in enumerate(segments):
        seg["principle_id"] = i
    return segments
