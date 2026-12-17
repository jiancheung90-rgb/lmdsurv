"""Local progress and error reporting for long-running tasks."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from .config import get_paths


class StatusWriter:
    """Writes ``<workspace>/status/<name>.json`` atomically.

    Example::

        status = StatusWriter("convert", total=242)
        for patient in patients:
            ...
            status.step(message=patient)
        status.finish()
    """

    def __init__(self, name: str, total: int | None = None, directory: Path | None = None,
                 min_interval_s: float = 1.0) -> None:
        self.name = name
        self.path = (directory or get_paths().status) / f"{name}.json"
        self.min_interval_s = min_interval_s
        self._last_write = 0.0
        now = time.time()
        self.d: dict[str, Any] = {
            "name": name,
            "state": "running",
            "done": 0,
            "total": total,
            "message": "",
            "started": now,
            "updated": now,
            "extra": {},
        }
        self._write(force=True)

    # ------------------------------------------------------------------ public
    def set(self, **fields: Any) -> None:
        """Set arbitrary top-level fields (``extra`` is merged, not replaced)."""
        extra = fields.pop("extra", None)
        self.d.update(fields)
        if extra:
            self.d["extra"].update(extra)
        self._write()

    def step(self, n: int = 1, message: str | None = None, **extra: Any) -> None:
        self.d["done"] += n
        if message is not None:
            self.d["message"] = message
        if extra:
            self.d["extra"].update(extra)
        self._write()

    def finish(self, state: str = "done", message: str | None = None) -> None:
        self.d["state"] = state
        if message is not None:
            self.d["message"] = message
        self._write(force=True)

    def fail(self, message: str) -> None:
        self.finish(state="failed", message=message)

    # ----------------------------------------------------------------- private
    def _write(self, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_write < self.min_interval_s:
            return
        self.d["updated"] = now
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(self.d, f)
        os.replace(tmp, self.path)
        self._last_write = now


def read_status(name: str, directory: Path | None = None) -> dict[str, Any] | None:
    path = (directory or get_paths().status) / f"{name}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def read_all_status(directory: Path | None = None) -> dict[str, dict[str, Any]]:
    directory = directory or get_paths().status
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(directory.glob("*.json")):
        try:
            with open(p) as f:
                out[p.stem] = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
    return out
