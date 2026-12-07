"""Resume/retry primitives shared by every long-running job (docs/COMPUTE.md §4).

- TimeBudget: stop cleanly before a platform limit (Kaggle kills sessions at 12 h).
- atomic_write: write-to-temp then rename, so a crash never leaves a half-written output.
- pending_units: the units of work not yet completed, so a re-run only redoes missing work.
"""

from __future__ import annotations

import os
import signal
import tempfile
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path


class TimeBudget:
    """Wall-clock budget; also trips on SIGTERM so preemption triggers a final checkpoint."""

    def __init__(self, hours: float | None, margin_min: float = 15.0):
        self.deadline = None if hours is None else time.monotonic() + hours * 3600 - margin_min * 60
        self._signalled = False
        signal.signal(signal.SIGTERM, self._on_term)

    def _on_term(self, *_):
        self._signalled = True

    def expired(self) -> bool:
        return self._signalled or (self.deadline is not None and time.monotonic() >= self.deadline)

    def remaining_s(self) -> float:
        return float("inf") if self.deadline is None else max(0.0, self.deadline - time.monotonic())


@contextmanager
def atomic_write(path: str | os.PathLike, mode: str = "wb") -> Iterator:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, mode) as f:
            yield f
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def pending_units(units: Iterable[str], out_dir: str | os.PathLike, suffix: str) -> list[str]:
    """Units whose output file `<out_dir>/<unit><suffix>` does not exist yet."""
    out_dir = Path(out_dir)
    return [u for u in units if not (out_dir / f"{u}{suffix}").exists()]
