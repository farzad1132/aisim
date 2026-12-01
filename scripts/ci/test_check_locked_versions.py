# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import sys
from importlib import metadata
from pathlib import Path

import pytest
from packaging.version import Version

sys.path.insert(0, str(Path(__file__).parent))
import check_locked_versions as check

EXPORT = """\
# a comment line
Pydantic_Core==2.46.5
numpy==2.5.2 ; python_version >= '3'
numpy==2.4.6 ; python_version < '3'
"""


def test_keeps_the_lines_whose_marker_matches_this_interpreter():
    assert check.locked_versions(EXPORT) == {"pydantic-core": Version("2.46.5"), "numpy": Version("2.5.2")}


@pytest.mark.parametrize("line", ["numpy>=2.5", "numpy==2.5.2,!=2.5.1", "numpy"])
def test_rejects_a_line_without_one_exact_pin(line):
    with pytest.raises(ValueError, match="one exact pin"):
        check.locked_versions(line)


def test_reports_only_installed_locked_packages_that_differ():
    pins = check.locked_versions(EXPORT)
    installed = [("numpy", "2.5.2.0"), ("pydantic_core", "2.41.5"), ("pip", "25.3")]
    assert check.mismatches(pins, installed) == ["pydantic-core is 2.41.5; uv.lock has 2.46.5"]


def test_main_passes_and_fails_on_the_installed_pytest(tmp_path, capsys):
    export = tmp_path / "lock.txt"
    installed = metadata.version("pytest")
    export.write_text(f"pytest=={installed}\n", encoding="utf-8")
    assert check.main([str(export)]) == 0
    assert "Installed versions match uv.lock (1 packages checked)" in capsys.readouterr().out

    export.write_text("pytest==0.0.1\n", encoding="utf-8")
    assert check.main([str(export)]) == 1
    assert f"::error::pytest is {installed}; uv.lock has 0.0.1" in capsys.readouterr().out


def test_main_fails_when_no_line_matches_this_interpreter(tmp_path, capsys):
    export = tmp_path / "lock.txt"
    export.write_text("numpy==2.4.6 ; python_version < '3'\n", encoding="utf-8")
    assert check.main([str(export)]) == 1
    assert "pins no package for this interpreter" in capsys.readouterr().out
