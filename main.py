"""Main entry point for the Clap Push-Up & Biomechanics Counter desktop app."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure `src/` is on sys.path when running `python main.py` directly.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from pushup_clap.ui import ClapPushUpApp  # noqa: E402


def main() -> None:
    """Launch the CustomTkinter desktop application."""
    app = ClapPushUpApp()
    app.mainloop()


if __name__ == "__main__":
    main()
