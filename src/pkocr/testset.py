"""Loader for the real held-out test set (format: data/test/README.md)."""

import csv
from dataclasses import dataclass
from pathlib import Path

SCRIPTS = ("urdu", "english", "mixed")
SOURCES = ("book", "newspaper")
COLUMNS = ("image", "script", "source", "text")


@dataclass(frozen=True)
class TestLine:
    image: Path
    script: str
    source: str
    text: str


def load_testset(root: Path) -> list[TestLine]:
    """Read root/labels.tsv. Raises ValueError with the line number on bad rows."""
    root = Path(root)
    labels = root / "labels.tsv"
    if not labels.exists():
        raise FileNotFoundError(f"{labels} not found; see data/test/README.md")

    lines: list[TestLine] = []
    with labels.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader, None)
        if tuple(header or ()) != COLUMNS:
            expected = "<TAB>".join(COLUMNS)
            raise ValueError(f"{labels}: first line must be the header {expected}, got {header!r}")
        for n, row in enumerate(reader, start=2):
            if not row or not "".join(row).strip():
                continue
            if len(row) != 4:
                raise ValueError(f"{labels}:{n}: expected 4 tab-separated columns, got {len(row)}")
            image, script, source, text = row
            if script not in SCRIPTS:
                raise ValueError(f"{labels}:{n}: script must be one of {SCRIPTS}, got {script!r}")
            if source not in SOURCES:
                raise ValueError(f"{labels}:{n}: source must be one of {SOURCES}, got {source!r}")
            path = root / image
            if not path.exists():
                raise ValueError(f"{labels}:{n}: image not found: {path}")
            lines.append(TestLine(path, script, source, text))
    return lines
