"""The default kernel store's release and the sha256 of each of its `files.json`
(`remote.py`), written by `python -m tools.release.kernel_store pin` before the release is tagged.

A store directory without a pin here is never read from the default store.
"""

from __future__ import annotations

from typing import Final

# The release folder of the default store (`remote.DEFAULT_STORE`).
RELEASE: Final = "0.4.1"
# Store directory -> sha256 of its `files.json`.
PINS: Final[dict[str, str]] = {
  "ptx": "c48b95917e5cf0d5692313b6182cd3a207b741ece1129721304a1ab2ffd657b0",
  "warp/1.20.1": "f0f68f8936bc7180e2f47d69d487104928b72fd9abd495587ff82d95f0792b22",
}
