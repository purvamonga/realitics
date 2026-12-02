"""Knowledge base: markdown notes with YAML front matter."""
from __future__ import annotations

from pathlib import Path

import yaml

from .types import KBNote


def load_notes(kb_dir: str | Path) -> list[KBNote]:
    notes: list[KBNote] = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---"):
            raise ValueError(f"{path.name}: missing front matter")
        _, front, body = text.split("---", 2)
        notes.append(KBNote(body=body.strip(), **yaml.safe_load(front)))
    ids = [n.id for n in notes]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate knowledge-base ids: {sorted(dupes)}")
    return notes
