"""The keyed log grammar this experiment's training loop writes.

A record is one line::

    step       | step=042/070 | cooperation=0.81

an event word padded to a fixed width, then ``key=value`` fields separated by
`` | ``: greppable, append-only, and parseable without importing the writer.
It matches the grammar of a9's other training logs, so the same readers apply.
"""

from __future__ import annotations

EVENT_WIDTH = 10
"""Event-word column width.  Wider events still parse; they just wrap."""


def format_record(event: str, /, **fields) -> str:
    """Render one record.  Field order is the caller's; it is never sorted."""
    if not event or any(character.isspace() for character in event):
        raise ValueError(f"log event must be one nonempty word, got {event!r}")
    return f"{event:<{EVENT_WIDTH}} | " + " | ".join(
        f"{key}={value}" for key, value in fields.items()
    )


def log(event: str, /, **fields) -> None:
    """Emit one complete record immediately, flushed so a tail never sees half a line."""
    print(format_record(event, **fields), flush=True)


def step_address(step: int, total: int) -> str:
    """Zero-padded ``completed/total`` address for vertically aligned logs."""
    return f"{step:0{len(str(total))}d}/{total}"
