"""The default kernel store's release and the sha256 of each of its `files.json`
(`remote.py`), written by `python -m tools.release.kernel_store pin` before the release is tagged.

A store directory without a pin here is never read from the default store.
"""

from __future__ import annotations

from typing import Final

# The release folder of the default store (`remote.DEFAULT_STORE`).
RELEASE: Final = "0.4.1"
# Store directory -> sha256 of its `files.json`.
PINS: Final[dict[str, str]] = {}
