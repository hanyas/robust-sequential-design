"""Terminal selection and metric formatting helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from typing import Sequence


def select_option(title: str, options: Sequence[str], default: int = 0) -> int:
    """Single-choice terminal menu driven by the arrow keys.

    Args:
        title: str
            Prompt printed above the options.
        options: Sequence[str]
            Choices to display, one per line.
        default: int
            Index returned without prompting when stdin is not a TTY;
            also the initially highlighted option.

    Returns:
        int
            Index of the chosen option.
    """
    import sys
    import termios
    import tty

    if not sys.stdin.isatty():
        return default

    selected = default

    def render(rewind: bool) -> None:
        if rewind:
            sys.stdout.write(f"\x1b[{len(options)}A")
        for index, option in enumerate(options):
            cursor = "> " if index == selected else "  "
            sys.stdout.write(f"\x1b[2K{cursor}{option}\n")
        sys.stdout.flush()

    print(title)
    render(rewind=False)

    descriptor = sys.stdin.fileno()
    saved_attributes = termios.tcgetattr(descriptor)
    try:
        tty.setcbreak(descriptor)
        while True:
            char = sys.stdin.read(1)
            if char == "\x1b" and sys.stdin.read(1) == "[":
                arrow = sys.stdin.read(1)
                if arrow == "A":
                    selected = (selected - 1) % len(options)
                elif arrow == "B":
                    selected = (selected + 1) % len(options)
            elif char in ("\r", "\n"):
                return selected
            elif char == "\x03":
                raise KeyboardInterrupt
            render(rewind=True)
    finally:
        termios.tcsetattr(descriptor, termios.TCSADRAIN, saved_attributes)


def select_checkpoint(
    explicit: str | Path,
    directory: str | Path,
    pattern: str,
    *,
    title: str,
    opt_out_label: str,
    limit: int = 5,
) -> Path | None:
    """Resolve a checkpoint to load, optionally via an interactive menu.

    Args:
        explicit: str | Path
            Explicit checkpoint path; empty falls back to the menu.
        directory: str | Path
            Directory scanned for candidate checkpoints.
        pattern: str
            Glob pattern for candidate files within ``directory``.
        title: str
            Prompt shown above the menu.
        opt_out_label: str
            Label of the final, opt-out menu entry.
        limit: int
            Maximum number of newest candidates to offer.

    Returns:
        Path | None
            The chosen checkpoint path, or ``None`` if none was selected.
    """
    from datetime import datetime

    if explicit:
        path = Path(explicit)
        return path if path.exists() else None

    directory = Path(directory)
    if not directory.is_dir():
        return None
    candidates = sorted(directory.glob(pattern), key=lambda f: f.stat().st_mtime, reverse=True)[:limit]
    if not candidates:
        return None

    options = [f"{f.name}  ({datetime.fromtimestamp(f.stat().st_mtime):%Y-%m-%d %H:%M:%S})" for f in candidates]
    options.append(opt_out_label)
    choice = select_option(title, options)
    return candidates[choice] if choice < len(candidates) else None


def format_metrics(metrics: dict[str, Any]) -> str:
    """Render a metrics dict as a Stable-Baselines3-style table block.

    Args:
        metrics: dict[str, Any]
            Ordered ``{key: value}`` pairs. Insertion order is preserved,
            so keys sharing a ``"section/"`` prefix should be listed
            together to appear under one header.

    Returns:
        str
            The multi-line table, ready to ``print``.
    """

    def _format(value: Any) -> str:
        return f"{value:.3g}" if isinstance(value, float) else str(value)

    rows: dict[tuple[str | None, str], str] = {}
    tag = None
    for key, value in metrics.items():
        if "/" in key:
            tag = key[: key.index("/") + 1]
            rows[(tag, tag)] = ""
            name = "   " + key[len(tag) :]
        else:
            name = key
        rows[(tag, name)] = _format(value)

    key_width = max(len(name) for _, name in rows)
    val_width = max((len(value) for value in rows.values()), default=0)
    rule = "-" * (key_width + val_width + 7)

    lines = [rule]
    for (_, name), value in rows.items():
        lines.append(f"| {name}{' ' * (key_width - len(name))} | {value}{' ' * (val_width - len(value))} |")
    lines.append(rule)
    return "\n".join(lines)
