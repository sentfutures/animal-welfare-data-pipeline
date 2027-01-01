"""How an SDF eval's ``--input`` (a run folder or a corpus file) maps to the corpus file, the run folder and the
folder an audit's ``audit/`` folder goes in."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

FINAL_CORPUS_RELATIVE_PATH = Path("final") / "sdf_corpus.jsonl"


@dataclass(frozen=True)
class ResolvedSdfInput:
    """What an eval's ``--input`` names: ``corpus_path`` (a run's ``final/sdf_corpus.jsonl`` may not exist), ``run_directory`` (None outside a run's ``final/``),
    ``audit_parent_directory`` (where ``audit/`` goes)."""
    input_path: Path
    corpus_path: Path
    run_directory: Path | None
    audit_parent_directory: Path

    @property
    def is_run_directory(self) -> bool:
        return self.input_path.is_dir()

    def corpus_path_or_exit_with_input_not_found_message(self) -> Path:
        """``corpus_path``, or an exit with the message the audits give for a run folder without a
        final corpus ("No final/sdf_corpus.jsonl under ...") or for a path that does not exist."""
        if self.is_run_directory and not self.corpus_path.exists():
            raise SystemExit(f"No final/sdf_corpus.jsonl under {self.input_path}")
        if not self.is_run_directory and not self.input_path.exists():
            raise SystemExit(f"Input not found: {self.input_path}")
        return self.corpus_path


def run_directory_of_corpus_file(corpus_path) -> Path | None:
    """The run folder a corpus file sits in (``<run>/final/sdf_corpus.jsonl``), else None."""
    corpus_path = Path(corpus_path)
    return corpus_path.parent.parent if corpus_path.parent.name == "final" else None


_runs_already_warned_about: set[Path] = set()


def warn_if_run_used_an_experimental_profile(run_directory: Path | None) -> None:
    """Print, once per run, a warning when the run's manifest says it was made with an experimental profile."""
    if run_directory is None or run_directory in _runs_already_warned_about:
        return
    try:
        manifest = json.loads((run_directory / "run_manifest.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return
    if manifest.get("experimental"):
        _runs_already_warned_about.add(run_directory)
        profile_name = (manifest.get("config", {}).get("sdf") or {}).get("profile")
        print(f"WARNING: {run_directory.name} was made with the experimental SDF profile {profile_name!r}; "
              "its results are not part of the standard corpus.", file=sys.stderr)


def resolve_sdf_input(input_argument) -> ResolvedSdfInput:
    """Resolve an eval's ``--input``, warning when its run used an experimental profile. Checks nothing exists."""
    path = Path(input_argument)
    if path.is_dir():
        resolved = ResolvedSdfInput(path, path / FINAL_CORPUS_RELATIVE_PATH, path, path / "audit")
    else:
        resolved = ResolvedSdfInput(path, path, run_directory_of_corpus_file(path), path.parent / "audit")
    warn_if_run_used_an_experimental_profile(resolved.run_directory)
    return resolved
