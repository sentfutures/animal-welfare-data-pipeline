"""target-model identity: which model and organization the generated data is about.

Prompt templates, charters and charter principles carry {model_name} and
{organization_name} tokens instead of a hardcoded name. The tokens are rendered
once, into a run's inputs/ snapshot at creation, with the identity resolved from
the config (per-pipeline target_* keys beat the top-level ones, which beat each
pipeline's historical default: Claude/Anthropic for SDF, Gemma/Google for DAD).
Readers of repo files outside a run render with the same helpers, so an
unrendered token never reaches a model call.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

MODEL_NAME_TOKEN = "{model_name}"
ORGANIZATION_NAME_TOKEN = "{organization_name}"

MODEL_NAME_KEY = "target_model_name"
ORGANIZATION_NAME_KEY = "target_organization_name"

# the file kinds a run snapshot renders; everything else is copied untouched
_RENDERED_SUFFIXES = {".txt", ".md", ".csv"}


@dataclass(frozen=True)
class TargetIdentity:
    """the names rendered for {model_name} and {organization_name}."""
    model_name: str
    organization_name: str


def resolve(config: dict, section: str, default: TargetIdentity) -> TargetIdentity:
    """resolves the identity for one pipeline: config[section]'s target_* keys,
    then the top-level target_* keys, then the pipeline's default.

    Args:
        config: The loaded config.yaml dict.
        section: The pipeline's config section name ("sdf" or "dad").
        default: The pipeline's historical identity.
    """
    section_config = config.get(section) or {}

    def pick(key: str, fallback: str) -> str:
        value = section_config.get(key)
        if value is None:
            value = config.get(key)
        return str(value) if value is not None else fallback

    return TargetIdentity(
        model_name=pick(MODEL_NAME_KEY, default.model_name),
        organization_name=pick(ORGANIZATION_NAME_KEY, default.organization_name),
    )


def render_text(text: str, identity: TargetIdentity) -> str:
    """replaces the identity tokens in text; text without tokens is unchanged."""
    return (text
            .replace(MODEL_NAME_TOKEN, identity.model_name)
            .replace(ORGANIZATION_NAME_TOKEN, identity.organization_name))


def render_directory(directory: str | Path, identity: TargetIdentity) -> None:
    """renders the identity tokens into every text file under directory, in place.
    Meant for a run's inputs/ snapshot right after it is copied; a second pass
    (a seeded run's already-rendered snapshot) is a no-op."""
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file() and path.suffix in _RENDERED_SUFFIXES:
            text = path.read_text(encoding="utf-8")
            rendered = render_text(text, identity)
            if rendered != text:
                path.write_text(rendered, encoding="utf-8")


def copy_configured_document(constitution_snapshot_dir: str | Path,
                             configured_path: str | Path) -> str:
    """copies a config-named alignment document into a run's inputs/constitution
    snapshot and returns its basename (how readers find it there).

    A missing source refuses before anything is called; a basename collision
    with a different file refuses rather than silently shadowing it, and a
    same-content collision (the file already lives in constitution/) is fine.
    """
    source = Path(configured_path)
    if not source.is_file():
        raise SystemExit(f"configured document {source} does not exist.")
    destination_dir = Path(constitution_snapshot_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / source.name
    if destination.exists():
        if destination.read_text(encoding="utf-8") != source.read_text(encoding="utf-8"):
            raise SystemExit(
                f"configured document {source} collides with a different "
                f"{destination.name} already in the run's constitution snapshot; "
                "rename the file.")
        return source.name
    shutil.copy2(source, destination)
    return source.name


def prepare_inputs_snapshot(run_dir: str | Path, identity: TargetIdentity,
                            configured_document_paths: tuple = ()) -> None:
    """finishes a run's inputs/ snapshot: copies the config-named alignment
    documents into inputs/constitution, then renders the identity tokens into
    both snapshot folders (the copied documents included)."""
    inputs = Path(run_dir) / "inputs"
    for path in configured_document_paths:
        if path:
            copy_configured_document(inputs / "constitution", path)
    for name in ("prompts", "constitution"):
        folder = inputs / name
        if folder.is_dir():
            render_directory(folder, identity)
