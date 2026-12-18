"""Persistent headless rendering session, per-object/texture cache, and Render Oracle.

Importing `raywarp.session` never imports Warp or initializes CUDA in client processes:

* Start a background daemon with `raywarp session start [--name default] [--device cuda:0|cpu]`.
* Run normal Raywarp Python scripts with `RAYWARP_SESSION=default` (or `with rw.session.use():`),
  or connect explicitly with `with rw.session.connect() as s:`.
* Call `rw.oracle(r)` for a compact (~100-token) deterministic mathematical render audit.
"""

from __future__ import annotations

from raywarp.session.cache import SceneDiff as SceneDiff
from raywarp.session.cache import SceneFingerprint as SceneFingerprint
from raywarp.session.cache import SessionAssetCache as SessionAssetCache
from raywarp.session.client import RemoteBoundingBoxes as RemoteBoundingBoxes
from raywarp.session.client import RemoteGpuScene as RemoteGpuScene
from raywarp.session.client import RemoteRayHits as RemoteRayHits
from raywarp.session.client import RemoteRenderer as RemoteRenderer
from raywarp.session.client import SessionCameraSpec as SessionCameraSpec
from raywarp.session.client import SessionClient as SessionClient
from raywarp.session.client import active_session as active_session
from raywarp.session.client import connect as connect
from raywarp.session.client import status as status
from raywarp.session.client import stop as stop
from raywarp.session.client import use as use
from raywarp.session.oracle import oracle as oracle
from raywarp.session.oracle import oracle_from_arrays as oracle_from_arrays
from raywarp.session.protocol import ENV_SESSION as ENV_SESSION
from raywarp.session.protocol import socket_path as socket_path
