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

import json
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


# each pipeline's historical identity, the fallback when no config key names one
SDF_DEFAULT = TargetIdentity("Claude", "Anthropic")
DAD_DEFAULT = TargetIdentity("Gemma", "Google")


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


def resolve_run(run_dir: str | Path | None, section: str, default: TargetIdentity) -> TargetIdentity:
    """the identity a run's prompts were rendered with: the manifest's own
    `target_identity` field, else what its config snapshot resolves to, else
    `default` (a run made before the tokens existed rendered nothing, so its
    prompts carry the historical default's names; so does no run dir at all)."""
    if run_dir is None:
        return default
    try:
        manifest = json.loads((Path(run_dir) / "run_manifest.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default
    stamped = manifest.get("target_identity") or {}
    if stamped.get("model_name") and stamped.get("organization_name"):
        return TargetIdentity(str(stamped["model_name"]), str(stamped["organization_name"]))
    return resolve(manifest.get("config") or {}, section, default)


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


def prepare_inputs_snapshot(run_dir: str | Path, identity: TargetIdentity) -> None:
    """finishes a run's inputs/ snapshot: renders the identity tokens into
    both snapshot folders."""
    inputs = Path(run_dir) / "inputs"
    for name in ("prompts", "constitution"):
        folder = inputs / name
        if folder.is_dir():
            render_directory(folder, identity)
