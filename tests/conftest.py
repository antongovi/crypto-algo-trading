import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    """A throwaway project root holding a copy of the real config, safe to modify."""
    shutil.copytree(REPO / "config", tmp_path / "config")
    monkeypatch.setenv("BOT_ROOT", str(tmp_path))
    return tmp_path


@pytest.fixture
def edit(root):
    """Replace text in a config file, failing if the text isn't there."""

    def _edit(file: str, old: str, new: str) -> None:
        path = root / "config" / file
        text = path.read_text()
        assert old in text, f"{old!r} not in {file}"
        path.write_text(text.replace(old, new))

    return _edit
