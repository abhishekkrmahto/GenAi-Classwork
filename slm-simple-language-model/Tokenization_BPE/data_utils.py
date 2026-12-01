import json
from pathlib import Path
from typing import Iterator

def read_stories(jsonl_path: str | Path) -> Iterator[str]:
    """Stream non-empty story text from JSONL records with a `text` field."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Training file not found: {path}")

    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc

            text = record.get("text") if isinstance(record, dict) else None
            if isinstance(text, str) and text.strip():
                yield text.strip()
