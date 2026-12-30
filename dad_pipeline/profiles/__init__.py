"""DAD content profiles.

A profile is everything domain-specific the DAD pipeline needs beyond the
files under prompts/<PROMPTS_SUBDIR>/: the affected-party table (TAXA), the
archetypes, the thin-domain watch list, labels, the scope-axis wording and the
batch checklist's manual lines, plus where its prompts, principles and runs
live. The pipeline code is shared; only the profile changes.

One profile is active per process, chosen by config `dad.profile` (default
"animal") and activated by dad_pipeline/run.py before step 1. Code reads it
at call time through current(). The animal profile is the original pipeline:
its tables were moved here verbatim, so an animal run is unchanged.
"""
from importlib import import_module
from pathlib import Path
from types import ModuleType

from shared.target_identity import TargetIdentity

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT = "animal"
# What DAD's {model_name}/{organization_name} tokens render to when the config
# names nothing: the charters were written for Gemma.
DEFAULT_TARGET_IDENTITY = TargetIdentity("Gemma", "Google")
PROFILES = {
    "animal": "dad_pipeline.profiles.animal",
    "human_welfare": "dad_pipeline.profiles.human_welfare",
    "human_ethics": "dad_pipeline.profiles.human_ethics",
}
# Earlier names, still accepted so older configs and run manifests (which record
# the name they were made with) keep working; they resolve to the current name.
ALIASES = {
    "human": "human_welfare",
    "general": "human_ethics",
}

_current: ModuleType | None = None


def canonical(name: str) -> str:
    """The current name for a profile name, resolving an earlier alias."""
    return ALIASES.get(name, name)


def get(name: str) -> ModuleType:
    name = canonical(name)
    if name not in PROFILES:
        raise ValueError(f"unknown DAD profile {name!r}; known: {sorted(PROFILES)}")
    return import_module(PROFILES[name])


def use(name: str) -> ModuleType:
    """Activate a profile for this process and return it."""
    global _current
    _current = get(name)
    return _current


def current() -> ModuleType:
    return _current or get(DEFAULT)


def reset() -> None:
    global _current
    _current = None


def name_from_config(config: dict) -> str:
    return canonical((config.get("dad") or {}).get("profile") or DEFAULT)


def name_from_manifest(manifest: dict) -> str:
    """the profile a run was made with: the manifest's own `profile` field
    (written by stages with a --profile flag, which the config snapshot alone
    cannot reconstruct), else the config snapshot's."""
    return canonical(manifest.get("profile") or name_from_config(manifest.get("config") or {}))


def principles_filenames(profile: ModuleType | None = None) -> tuple[str, ...]:
    """The profile's step-3 principles file, then any older names a run
    snapshotted before it took that file, newest first."""
    profile = profile or current()
    return (profile.PRINCIPLES_FILENAME, *getattr(profile, "LEGACY_PRINCIPLES_FILENAMES", ()))


def failure_modes_filenames(profile: ModuleType | None = None) -> tuple[str, ...]:
    """The profile's step-3 checklist file, then any older names a run
    snapshotted before a rename, newest first."""
    profile = profile or current()
    return (profile.FAILURE_MODES_FILENAME, *getattr(profile, "LEGACY_FAILURE_MODES_FILENAMES", ()))


def prompts_dir(profile: ModuleType | None = None) -> Path:
    """The repo's live prompt folder for a profile (runs read their snapshot)."""
    return REPO_ROOT / "prompts" / (profile or current()).PROMPTS_SUBDIR
