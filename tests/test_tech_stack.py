"""The checkable rules of docs/v2/TECH_STACK.md (ADR-0060)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATES = ROOT / "native" / "crates"
DOCUMENT = ROOT / "docs" / "v2" / "TECH_STACK.md"


def _declared_crates() -> set[str]:
    text = DOCUMENT.read_text(encoding="utf-8")
    section = text.split("## Rust dependencies", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| `")]
    return {name for row in rows for name in re.findall(r"`([a-z0-9_-]+)`", row.split("|")[1])}


def _used_crates() -> set[str]:
    used: set[str] = set()
    for manifest in CRATES.glob("*/Cargo.toml"):
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        for table in ("dependencies", "build-dependencies", "dev-dependencies"):
            used.update(name for name in data.get(table, {}) if not name.startswith("chakaso-"))
    return used


def test_every_rust_dependency_is_listed_and_every_listed_one_is_used() -> None:
    assert _used_crates() == _declared_crates()


def test_cpp_kernels_start_no_threads() -> None:
    sources = list((CRATES / "chakaso-kernels").rglob("*.cpp"))
    sources += list((CRATES / "chakaso-kernels").rglob("*.inc"))
    sources += list((CRATES / "chakaso-kernels").rglob("*.h"))
    assert sources, "no kernel sources found"
    forbidden = re.compile(r"#\s*include\s*<(thread|future|execution|omp\.h)>|#\s*pragma\s+omp")
    offenders = [str(p.relative_to(ROOT)) for p in sources if forbidden.search(p.read_text())]
    assert not offenders, offenders


def test_native_tree_holds_only_the_declared_languages() -> None:
    allowed = {".rs", ".cpp", ".inc", ".h", ".toml"}
    odd = [
        str(p.relative_to(ROOT))
        for p in CRATES.rglob("*")
        if p.is_file() and p.suffix not in allowed and "target" not in p.parts
    ]
    assert not odd, odd
