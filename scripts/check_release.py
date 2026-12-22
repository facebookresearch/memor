#!/usr/bin/env python
# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Check that Memor's built wheel and sdist carry the standalone release surface."""

from __future__ import annotations

import argparse
import ast
import configparser
import email.policy
import re
import sys
from email.parser import BytesParser
from pathlib import Path
from tarfile import open as open_tar
from zipfile import ZipFile

REPO_ROOT = Path(__file__).resolve().parents[1]
VERSION_FILE = REPO_ROOT / "memor" / "_version.py"
LICENSE_EXPRESSION = "LicenseRef-FAIR-Noncommercial-Research"

ENTRY_POINTS = {
    "memor-benchmark-memory": "memor.cli.benchmark_memory:main",
    "memor-demo": "memor.cli.demo:main",
    "memor-export-colmap": "memor.cli.export_colmap:main",
    "memor-infer": "memor.cli.infer:main",
}

PACKAGE_MODULES = {
    "memor/__init__.py",
    "memor/_device.py",
    "memor/_version.py",
    "memor/config.py",
    "memor/inference.py",
    "memor/memory.py",
    "memor/workflows.py",
    "memor/cli/__init__.py",
    "memor/cli/_arguments.py",
    "memor/cli/benchmark_memory.py",
    "memor/cli/demo.py",
    "memor/cli/export_colmap.py",
    "memor/cli/infer.py",
    "memor/decoders/__init__.py",
    "memor/decoders/base.py",
    "memor/decoders/geometry.py",
    "memor/decoders/grounding.py",
    "memor/decoders/navigation.py",
    "memor/decoders/tracking.py",
    "memor/engine/__init__.py",
    "memor/engine/accelerated.py",
    "memor/engine/exact_eager.py",
    "memor/engine/exact_optimized.py",
    "memor/engine/quantization.py",
    "memor/kernels/__init__.py",
    "memor/kernels/_moba_radix_selector.py",
    "memor/kernels/asap3r.py",
    "memor/kernels/attention.py",
    "memor/kernels/kv_projection.py",
    "memor/kernels/quantization.py",
    "memor/kernels/rope.py",
    "memor/kernels/sparse_attention.py",
    "memor/models/__init__.py",
    "memor/models/blocks.py",
    "memor/models/consolidator.py",
    "memor/models/decoders.py",
    "memor/models/encoder.py",
    "memor/models/folding.py",
    "memor/models/grounding.py",
    "memor/models/grounding_text.py",
    "memor/models/memor.py",
    "memor/models/navigation.py",
    "memor/utils/__init__.py",
    "memor/utils/colmap.py",
    "memor/utils/consistency.py",
    "memor/utils/edges.py",
    "memor/utils/export.py",
    "memor/utils/geometry.py",
    "memor/utils/sky.py",
}

SDIST_FILES = PACKAGE_MODULES | {
    "AGENTS.md",
    "CODE_OF_CONDUCT.md",
    "CONTRIBUTING.md",
    "LICENSE",
    "README.md",
    "pytest.ini",
    "pyproject.toml",
    "ruff.toml",
    ".pre-commit-config.yaml",
    "demo/README.md",
    "demo/demo.py",
    "demo/demo_gradio.py",
    "docs/api.md",
    "docs/installation.md",
    "docs/kernels.md",
    "docs/model.md",
    "docs/release.md",
    "scripts/benchmark_memory.py",
    "scripts/check_release.py",
    "scripts/convert_checkpoint.py",
    "scripts/export_colmap.py",
    "scripts/infer.py",
}

ALLOWED_CORE_DISTS = frozenset(
    {
        "huggingface-hub",
        "numpy",
        "pillow",
        "safetensors",
        "scipy",
        "torch",
    }
)
FORBIDDEN_DISTS = frozenset(
    {
        "flash-attn",
        "quack",
        "hydra",
        "hydra-core",
        "omegaconf",
        "transformers",
        "tokenizers",
    }
)
ALLOWED_WHEEL_IMPORTS = frozenset(sys.stdlib_module_names) | frozenset(
    {
        "PIL",
        "cutlass",
        "cv2",
        "gradio",
        "huggingface_hub",
        "memor",
        "numpy",
        "onnxruntime",
        "safetensors",
        "scipy",
        "torch",
        "trimesh",
        "triton",
    }
)
FORBIDDEN_IMPORTS = frozenset(
    {
        "flash_attn",
        "quack",
        "hydra",
        "omegaconf",
        "transformers",
        "tokenizers",
    }
)


def expected_version() -> str:
    match = re.search(
        r'^__version__\s*=\s*"([^"]+)"',
        VERSION_FILE.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    if match is None:
        raise ValueError(f"cannot read __version__ from {VERSION_FILE}")
    return match.group(1)


def require_members(names: set[str], expected: set[str], label: str) -> None:
    missing = expected - names
    if missing:
        raise ValueError(f"missing {label} members: {', '.join(sorted(missing))}")


def _dist_name(requirement: str) -> str:
    token = re.split(r"[<>=!~;\[\s]", requirement.strip(), maxsplit=1)[0]
    return token.lower().replace("_", "-")


def _is_extra_requirement(requirement: str) -> bool:
    return "; extra ==" in requirement or ";extra ==" in requirement


def _check_wheel_imports(archive: ZipFile, names: set[str]) -> None:
    offenders: list[str] = []
    for member in sorted(names):
        if not member.endswith(".py"):
            continue
        tree = ast.parse(archive.read(member).decode("utf-8"), filename=member)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in FORBIDDEN_IMPORTS or root not in ALLOWED_WHEEL_IMPORTS:
                        offenders.append(f"{member}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                root = node.module.split(".", 1)[0]
                if root in FORBIDDEN_IMPORTS or root not in ALLOWED_WHEEL_IMPORTS:
                    offenders.append(f"{member}:{node.lineno} imports from {node.module}")
    if offenders:
        raise ValueError("standalone wheel contains disallowed imports: " + "; ".join(offenders))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path, help="directory containing built sdist and wheel")
    args = parser.parse_args()
    try:
        sdists = list(args.dist.glob("memor-*.tar.gz"))
        wheels = list(args.dist.glob("memor-*.whl"))
        if len(sdists) != 1 or len(wheels) != 1:
            raise ValueError(
                f"expected exactly one sdist and one wheel in {args.dist}, "
                f"found {len(sdists)} sdist(s) and {len(wheels)} wheel(s)"
            )
        sdist, wheel = sdists[0], wheels[0]

        with open_tar(sdist) as archive:
            members = archive.getmembers()
            names = {member.name.partition("/")[2] for member in members}
            require_members(names, SDIST_FILES, "sdist")
            if (
                (REPO_ROOT / "tests").is_dir()
                and any((REPO_ROOT / "tests").glob("*.py"))
                and not any(n.startswith("tests/") and n.endswith(".py") for n in names)
            ):
                raise ValueError("sdist is missing tests/*.py files")

        with ZipFile(wheel) as archive:
            names = set(archive.namelist())
            metadata_candidates = [n for n in names if n.endswith(".dist-info/METADATA")]
            if len(metadata_candidates) != 1:
                raise ValueError(f"expected one METADATA file in {wheel.name}")
            metadata = metadata_candidates[0]
            prefix = metadata.rpartition("/")[0]
            modules = {
                entry.split(":")[0].replace(".", "/") + ".py" for entry in ENTRY_POINTS.values()
            }
            require_members(
                names,
                PACKAGE_MODULES
                | modules
                | {f"{prefix}/licenses/LICENSE", f"{prefix}/entry_points.txt"},
                "wheel",
            )

            config = configparser.ConfigParser()
            config.read_string(archive.read(f"{prefix}/entry_points.txt").decode("utf-8"))
            if dict(config["console_scripts"]) != ENTRY_POINTS:
                raise ValueError(
                    f"unexpected wheel console scripts: {dict(config['console_scripts'])!r}"
                )

            message = BytesParser(policy=email.policy.default).parsebytes(archive.read(metadata))
            if message["Version"] != expected_version():
                raise ValueError(f"wheel Version {message['Version']!r} != {expected_version()!r}")
            if message.get_all("License-File") != ["LICENSE"]:
                raise ValueError(
                    f"wheel metadata License-File is {message.get_all('License-File')!r}, "
                    "expected ['LICENSE']"
                )
            if message["License-Expression"] != LICENSE_EXPRESSION:
                raise ValueError(
                    f"unexpected wheel License-Expression: {message['License-Expression']!r}"
                )

            requires = message.get_all("Requires-Dist") or []
            forbidden_found = [req for req in requires if _dist_name(req) in FORBIDDEN_DISTS]
            if forbidden_found:
                raise ValueError(
                    "wheel METADATA declares forbidden standalone dependencies: "
                    + ", ".join(forbidden_found)
                )
            unexpected_core = [
                req
                for req in requires
                if not _is_extra_requirement(req) and _dist_name(req) not in ALLOWED_CORE_DISTS
            ]
            if unexpected_core:
                raise ValueError(
                    "wheel METADATA declares unexpected core dependencies: "
                    + ", ".join(unexpected_core)
                )

            _check_wheel_imports(archive, names)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Checked {sdist.name} and {wheel.name} (standalone dependencies and imports verified)")


if __name__ == "__main__":
    main()
