"""Executable contract for the config table in ``README.md``.

The README is a human guide, but its "配置" table is a second source of truth for
``ROS2ViserConfig`` defaults. That duplication used to be maintained by hand;
this test fails when the table and the dataclass disagree, so the prose cannot
drift without a red test.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from ros2_viser.config import ROS2ViserConfig

VISER_ROOT = Path(__file__).resolve().parents[1]
README = VISER_ROOT / "README.md"
LAUNCH = VISER_ROOT / "launch.py"


def _default_value(text: str):
    normalized = text.strip()
    if len(normalized) >= 2 and normalized.startswith("`") and normalized.endswith("`"):
        return normalized[1:-1]
    if normalized == "":
        raise AssertionError("empty table cell")
    if normalized in {"开", "on", "true"}:
        return True
    if normalized in {"关", "off", "false"}:
        return False
    if normalized in {"空", '""', "''"}:
        return ""
    if normalized.endswith("秒"):
        return float(normalized[:-1].strip())
    if normalized.isdigit():
        return int(normalized)
    return normalized


def _readme_defaults() -> dict[str, object]:
    rows: dict[str, object] = {}
    in_table = False
    for line in README.read_text(encoding="utf-8").splitlines():
        if line.startswith("| 项 | 默认 |"):
            in_table = True
            continue
        if in_table:
            if not line.startswith("|"):
                break
            if line.startswith("| ---"):
                continue
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) < 2:
                continue
            match = re.fullmatch(r"`([A-Za-z_][A-Za-z0-9_]*)`", cells[0])
            if match:
                rows[match.group(1)] = _default_value(cells[1])
    return rows


def test_readme_config_table_matches_dataclass_defaults():
    documented = _readme_defaults()
    assert documented, "README.md lost its 配置 default-value table"
    config = ROS2ViserConfig()
    unknown = [name for name in documented if not hasattr(config, name)]
    assert not unknown, f"README documents unknown ROS2ViserConfig fields: {unknown}"
    mismatched = {
        name: {"readme": value, "code": getattr(config, name)}
        for name, value in documented.items()
        if getattr(config, name) != value
    }
    assert not mismatched, f"README/config defaults drifted: {mismatched}"


def test_readme_documented_launch_overrides_are_accurate():
    """README says launch.py overrides exactly three config fields; verify it."""
    tree = ast.parse(LAUNCH.read_text(encoding="utf-8"))
    defaults = ROS2ViserConfig()
    changed: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "ROS2ViserConfig"
        ):
            for kw in node.keywords:
                if kw.arg and hasattr(defaults, kw.arg):
                    try:
                        value = ast.literal_eval(kw.value)
                    except (ValueError, SyntaxError):
                        # Runtime expression (e.g. args.collision_meshes): not a
                        # static override, skip it.
                        continue
                    if getattr(defaults, kw.arg) != value:
                        changed.add(kw.arg)
    assert changed == {
        "visualization_frame",
        "update_rate",
    }, f"launch.py override set changed; update README.md: {changed}"
    launch_src = LAUNCH.read_text(encoding="utf-8")
    for flag in ("--collision-meshes", "--robot-timeout"):
        assert flag in launch_src, f"launch.py lost CLI flag {flag}; update README.md"


def test_readme_mentions_existing_launch_entry_point():
    readme = README.read_text(encoding="utf-8")
    assert "`launch.py`" in readme or "python launch.py" in readme
    assert LAUNCH.is_file()
