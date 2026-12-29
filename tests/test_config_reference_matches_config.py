"""checks that CONFIG.md documents exactly the keys config.yaml sets."""

import re
from pathlib import Path

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent

# maps whose children are data, documented as one key
OPAQUE_MAPS = {"effort", "sdf.score_weights", "pref.arms", "language_distribution"}

REFERENCE_ROW = re.compile(r"^\| `([a-z0-9_.]+)` \| ([^|]*) \|", re.MULTILINE)


def _flatten(node: dict, prefix: str = "") -> set[str]:
    """returns the dotted path of every leaf key, treating OPAQUE_MAPS as leaves."""
    keys: set[str] = set()
    for name, value in node.items():
        path = f"{prefix}{name}"
        if isinstance(value, dict) and path not in OPAQUE_MAPS:
            keys |= _flatten(value, f"{path}.")
        else:
            keys.add(path)
    return keys


def _config_keys() -> set[str]:
    return _flatten(yaml.safe_load((REPOSITORY_ROOT / "config.yaml").read_text(encoding="utf-8")))


def _reference_rows() -> dict[str, str]:
    """maps each documented key to the text of its Default cell."""
    text = (REPOSITORY_ROOT / "CONFIG.md").read_text(encoding="utf-8")
    return {key: default.strip() for key, default in REFERENCE_ROW.findall(text)}


def test_every_config_key_is_documented() -> None:
    missing = _config_keys() - _reference_rows().keys()
    assert not missing, f"config.yaml keys with no row in CONFIG.md: {sorted(missing)}"


def test_every_documented_key_is_in_config_or_marked_unset() -> None:
    config_keys = _config_keys()
    stale = sorted(key for key, default in _reference_rows().items()
                   if key not in config_keys and default != "unset")
    assert not stale, f"CONFIG.md rows for keys config.yaml does not set (mark optional keys `unset`): {stale}"
