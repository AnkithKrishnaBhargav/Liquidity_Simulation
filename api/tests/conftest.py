from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Callable

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from api import ingest  # noqa: E402

MIRROR_SKIP = {".git", "build", "frontend", "node_modules", "__pycache__", ".pytest_cache"}


@pytest.fixture(scope="session")
def repo() -> Path:
    return REPO


@pytest.fixture(scope="session")
def fresh() -> dict[str, str]:
    """One in-memory ingest of the real repository, shared by every test."""
    return ingest.run(REPO)


@pytest.fixture(scope="session")
def mirror(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A writable copy of every ingest input, so tests can corrupt files without touching the repo."""
    dst = tmp_path_factory.mktemp("repo")
    for item in REPO.iterdir():
        if item.name in MIRROR_SKIP:
            continue
        if item.is_dir():
            shutil.copytree(item, dst / item.name, ignore=shutil.ignore_patterns(*MIRROR_SKIP))
        else:
            shutil.copy2(item, dst / item.name)
    return dst


@pytest.fixture
def corrupt(mirror: Path):
    """corrupt(rel, fn) rewrites mirror/rel with fn(text); every file is restored after the test."""
    originals: dict[Path, bytes] = {}

    def apply(rel: str, fn: Callable[[str], str]) -> None:
        path = mirror / rel
        originals.setdefault(path, path.read_bytes())
        text = path.read_text(encoding="utf-8")
        new = fn(text)
        assert new != text, f"corruption of {rel} changed nothing"
        path.write_text(new, encoding="utf-8", newline="")

    yield apply
    for path, data in originals.items():
        path.write_bytes(data)
