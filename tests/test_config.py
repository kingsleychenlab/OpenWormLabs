from pathlib import Path

import pytest

from openwormlabs.config import CONFIG_DIR, ConfigError, load_config


def test_every_repo_config_loads():
    names = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))
    assert names, "no config files found"
    for name in names:
        load_config(name)  # raises ConfigError on any parameter without unit + reason


def test_null_value_is_allowed(tmp_path: Path):
    (tmp_path / "c.yaml").write_text("a:\n  value: null\n  unit: mm\n  reason: unknown yet\n")
    assert load_config("c", tmp_path) == {"a": None}


def test_nested_groups(tmp_path: Path):
    (tmp_path / "c.yaml").write_text("g:\n  a:\n    value: 2\n    unit: px\n    reason: r\n")
    assert load_config("c", tmp_path) == {"g": {"a": 2}}


@pytest.mark.parametrize(
    "text",
    [
        "a: 3\n",  # bare value
        "a:\n  value: 3\n  reason: r\n",  # missing unit
        "a:\n  value: 3\n  unit: px\n  reason: '  '\n",  # empty reason
        "a:\n  value: 3\n  unit: px\n  reason: r\n  extra: 1\n",  # unknown key
        "g: {}\n",  # empty group
    ],
)
def test_contract_violations_raise(tmp_path: Path, text: str):
    (tmp_path / "c.yaml").write_text(text)
    with pytest.raises(ConfigError):
        load_config("c", tmp_path)


@pytest.mark.parametrize(
    "text, match",
    [
        ("a:\n  value: 1\n  unit: px\n  reason: r\na:\n  value: 2\n  unit: px\n  reason: r\n", "duplicate key"),
        ("g:\n  value:\n    value: 1\n    unit: px\n    reason: r\n", "reserved"),
        ("? [a, b]\n: 1\n", "unhashable"),
        ("a: [unclosed\n", "while parsing"),
    ],
)
def test_loader_rejects_silent_mistakes(tmp_path: Path, text: str, match: str):
    (tmp_path / "c.yaml").write_text(text)
    with pytest.raises(ConfigError, match=match):
        load_config("c", tmp_path)


@pytest.mark.parametrize(
    "scalar, expected",
    [
        ("1e-3", 1e-3),  # YAML 1.1 would give the string '1e-3'
        ("1.0e3", 1000.0),
        ("NO", "NO"),  # YAML 1.1 would give False
        ("on", "on"),
        ("1:30", "1:30"),  # YAML 1.1 would give 90
        ("08", 8),  # PyYAML would try octal
        ("20250101_120000", "20250101_120000"),  # YAML 1.1 would give an int
        ("'20250101_120000'", "20250101_120000"),
        ("[N2, NO, CB4856]", ["N2", "NO", "CB4856"]),
        ("true", True),
        ("-5", -5),
        ("null", None),
        ("HEAD", "HEAD"),
    ],
)
def test_yaml_core_schema_scalars(tmp_path: Path, scalar: str, expected):
    (tmp_path / "c.yaml").write_text(f"a:\n  value: {scalar}\n  unit: u\n  reason: r\n")
    v = load_config("c", tmp_path)["a"]
    assert v == expected and type(v) is type(expected)
