"""Small append-only smoking event history for the preview."""

from __future__ import annotations

from collections import deque
import json
import logging
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)


class SmokingEventHistory:
    """Persist state transitions as JSON Lines and retain a bounded UI tail."""

    def __init__(self, path: str | Path, *, visible_limit: int = 5) -> None:
        self.path = Path(path)
        self._events: deque[dict[str, Any]] = deque(maxlen=max(1, visible_limit))
        if not self.path.is_file():
            return
        try:
            with self.path.open("rb") as handle:
                handle.seek(0, 2)
                size = handle.tell()
                handle.seek(max(0, size - 64 * 1024))
                lines = handle.read().splitlines()
            for line in lines[-self._events.maxlen :]:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as error:
                    LOGGER.warning("Ignoring malformed smoking history entry: %s", error)
                    continue
                if isinstance(event, dict):
                    self._events.append(event)
        except OSError as error:
            LOGGER.warning("Could not read smoking event history %s: %s", self.path, error)

    def append(self, event: dict[str, Any]) -> bool:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, separators=(",", ":"), allow_nan=False))
                handle.write("\n")
        except (OSError, TypeError, ValueError) as error:
            LOGGER.warning("Could not save smoking event to %s: %s", self.path, error)
            return False
        self._events.append(event)
        return True

    def recent(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._events)
