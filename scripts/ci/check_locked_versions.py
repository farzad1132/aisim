# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fail when an installed distribution differs from its version in a uv lock export.

The input is ``uv export --no-hashes`` output: one ``name==version`` line per package, with an
optional environment marker. Lines whose marker does not match this interpreter are skipped.
Locked packages that are not installed, and installed packages that the lock does not name,
are not checked.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version


def locked_versions(text: str) -> dict[str, Version]:
    """Return the exact version of each package whose marker matches this interpreter."""
    pins: dict[str, Version] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        requirement = Requirement(line)
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        specifiers = list(requirement.specifier)
        if len(specifiers) != 1 or specifiers[0].operator != "==":
            raise ValueError(f"expected one exact pin per line: {line}")
        pins[canonicalize_name(requirement.name)] = Version(specifiers[0].version)
    return pins


def mismatches(pins: dict[str, Version], installed: Iterable[tuple[str, str]]) -> list[str]:
    """Describe each installed ``(name, version)`` that differs from its locked version."""
    found = []
    for name, version in installed:
        expected = pins.get(canonicalize_name(name))
        if expected is not None and Version(version) != expected:
            found.append(f"{canonicalize_name(name)} is {version}; uv.lock has {expected}")
    return sorted(found)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("export", type=Path, help="uv export --no-hashes output")
    args = parser.parse_args(argv)
    pins = locked_versions(args.export.read_text(encoding="utf-8"))
    if not pins:
        print(f"::error::{args.export} pins no package for this interpreter")
        return 1
    installed = [(dist.metadata["Name"], dist.version) for dist in metadata.distributions() if dist.metadata["Name"]]
    problems = mismatches(pins, installed)
    for problem in problems:
        print(f"::error::{problem}")
    if problems:
        return 1
    checked = sum(canonicalize_name(name) in pins for name, _ in installed)
    print(f"Installed versions match uv.lock ({checked} packages checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
