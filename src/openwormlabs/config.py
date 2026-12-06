"""Parameter loading.

Every tunable parameter lives in ``configs/*.yaml`` as a mapping with exactly the keys
``value``, ``unit`` and ``reason``. Nested plain mappings group parameters. Anything
else is a ConfigError: a bare scalar, a missing unit or reason, an unknown key, a
duplicate key, an unhashable key, or a mapping as a value. So a parameter can never be
added without its unit and justification.

Scalars follow the YAML 1.2 core schema, not PyYAML's YAML 1.1 default, which silently turns
``NO``/``on`` into booleans, ``1:30`` into 90, ``20250101_120000`` into an integer and leaves
``1e-3`` as a string. Here: booleans are only true/false; integers are plain decimal digits
(``08`` is 8); floats include exponent forms (``1e-3``); everything else is a string.

Folders: used from this source tree (editable install), configs/ and relative data folders are in the tree. In the
Mac app (a PyInstaller bundle, packaging/macos), configs/ is inside the app and relative data folders are in
~/OpenWormLabs.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

FROZEN = bool(getattr(sys, "frozen", False))  # running inside the Mac app
REPO_ROOT = Path(getattr(sys, "_MEIPASS", ".")) if FROZEN else Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
DATA_HOME = Path.home() / "OpenWormLabs" if FROZEN else REPO_ROOT  # relative data folders are below this
_PARAM_KEYS = ("value", "unit", "reason")
_CORE_TAGS = {"tag:yaml.org,2002:bool", "tag:yaml.org,2002:int", "tag:yaml.org,2002:float"}


class ConfigError(ValueError):
    """Raised when a config file violates the {value, unit, reason} contract."""


class _CoreSchemaLoader(yaml.SafeLoader):
    """SafeLoader with YAML 1.2 core-schema scalars and duplicate-key rejection."""


_CoreSchemaLoader.yaml_implicit_resolvers = {
    first: [(tag, rx) for tag, rx in resolvers if tag not in _CORE_TAGS]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_CoreSchemaLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)
_CoreSchemaLoader.add_implicit_resolver("tag:yaml.org,2002:int", re.compile(r"^[-+]?[0-9]+$"), list("-+0123456789"))
_CoreSchemaLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"),
    list("-+0123456789."),
)


def _construct_int(loader: _CoreSchemaLoader, node: yaml.ScalarNode) -> int:
    return int(loader.construct_scalar(node), 10)  # PyYAML would read a leading 0 as octal


def _construct_unique_mapping(loader: _CoreSchemaLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=True)
        try:
            duplicate = key in seen
        except TypeError as exc:
            raise ConfigError(f"unhashable key {key!r} at line {key_node.start_mark.line + 1}") from exc
        if duplicate:
            raise ConfigError(f"duplicate key {key!r} at line {key_node.start_mark.line + 1}")
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_CoreSchemaLoader.add_constructor("tag:yaml.org,2002:int", _construct_int)
_CoreSchemaLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)


def _strip(node: Any, where: str) -> Any:
    if isinstance(node, dict) and "value" in node:
        if isinstance(node["value"], dict):
            raise ConfigError(f"{where}: a parameter value cannot be a mapping ('value' is reserved)")
        extra = set(node) - set(_PARAM_KEYS)
        if extra:
            raise ConfigError(f"{where}: unknown keys {sorted(extra)}")
        for key in ("unit", "reason"):
            if not isinstance(node.get(key), str) or not node[key].strip():
                raise ConfigError(f"{where}: missing or empty '{key}'")
        return node["value"]  # value may legitimately be null (e.g. unknown calibration)
    if isinstance(node, dict):
        if not node:
            raise ConfigError(f"{where}: empty group")
        return {k: _strip(v, f"{where}.{k}") for k, v in node.items()}
    raise ConfigError(f"{where}: bare value {node!r}; parameters must be {{value, unit, reason}}")


def load_config(name: str, config_dir: Path | None = None) -> dict[str, Any]:
    """Load ``configs/<name>.yaml`` and return the nested dict of parameter values."""
    path = (config_dir or CONFIG_DIR) / f"{name}.yaml"
    with path.open("r", encoding="utf-8") as fh:
        try:
            raw = yaml.load(fh, Loader=_CoreSchemaLoader)  # noqa: S506 (SafeLoader subclass)
        except yaml.YAMLError as exc:
            raise ConfigError(f"{path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return _strip(raw, name)


def resolve_repo_path(value: str) -> Path:
    """Resolve a path parameter given relative to the repo root (to ~/OpenWormLabs in the Mac app)."""
    p = Path(value)
    return p if p.is_absolute() else (DATA_HOME / p).resolve()


def data_path(name: str) -> Path | None:
    """A folder from configs/paths.yaml (video_root, outputs_root, labels_root); None if it is left empty there.
    The environment variable OPENWORMLABS_<NAME> overrides it, e.g. OPENWORMLABS_VIDEO_ROOT=/data/my-videos."""
    env = os.environ.get(f"OPENWORMLABS_{name.upper()}")
    if env:
        return Path(env).expanduser().resolve()
    value = load_config("paths")[name]
    return resolve_repo_path(value) if value else None
