"""Library defaults & conftest hygiene contracts.

Verifies that real `raywarp` defaults keep probe GI enabled (`GI().enabled` and
`RenderSettings().gi.enabled` are `True`), that importing `conftest` does not mutate those defaults
or require optional `[mujoco]` extras, and that `conftest`'s temporary bake cache directory is
removed on process exit.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import LIBRARY_GI, REPO

import raywarp as rw


@pytest.mark.library_defaults
def test_library_defaults_marker_restores_real_gi_defaults() -> None:
  """Under `@pytest.mark.library_defaults`, GI is enabled by default with the library's grid."""
  gi = rw.settings.GI()
  settings = rw.RenderSettings()
  assert gi.enabled is True
  assert settings.gi.enabled is True
  assert gi == LIBRARY_GI
  assert settings.gi == LIBRARY_GI


def test_use_library_defaults_fixture_restores_real_gi_defaults(use_library_defaults: None) -> None:
  """Requesting `use_library_defaults` gives the library's real GI defaults for that test."""
  assert rw.settings.GI().enabled is True
  assert rw.RenderSettings().gi.enabled is True


def test_test_session_restores_gi_off_after_library_defaults() -> None:
  """Normal tests outside `library_defaults` get the fast test-session GI-off default."""
  assert rw.settings.GI().enabled is False
  assert rw.RenderSettings().gi.enabled is False


def test_importing_conftest_does_not_mutate_defaults_or_require_mujoco() -> None:
  """Importing `conftest` outside pytest leaves real library defaults untouched, succeeds without
  `mujoco` / `mujoco_warp` installed, and cleans up its temp bake cache dir on exit."""
  code = (
    "import json, os, sys\n"
    "sys.modules['mujoco'] = None\n"
    "sys.modules['mujoco_warp'] = None\n"
    "import conftest\n"
    "import raywarp as rw\n"
    "print(json.dumps({\n"
    "  'gi_enabled': rw.settings.GI().enabled,\n"
    "  'settings_gi_enabled': rw.RenderSettings().gi.enabled,\n"
    "  'cache_dir': os.environ['RAYWARP_CACHE_DIR'],\n"
    "  'cache_exists': os.path.isdir(os.environ['RAYWARP_CACHE_DIR']),\n"
    "}))\n"
  )
  out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=REPO)
  info = json.loads(out.stdout.strip().splitlines()[-1])
  assert info["gi_enabled"] is True
  assert info["settings_gi_enabled"] is True
  assert info["cache_exists"] is True
  assert not Path(info["cache_dir"]).exists(), f"temp bake cache dir leaked: {info['cache_dir']}"
