"""What the `raywarp` subcommands share: the subparsers type, a WIDTHxHEIGHT option, the
settings."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
  import raywarp as rw

type Sub = argparse._SubParsersAction[argparse.ArgumentParser]

# `--settings` names: the default settings, the fast field set, and the quality preset.
SETTINGS: Final = ("default", "fast", "quality")


def size(text: str) -> tuple[int, int]:
  """A "WIDTHxHEIGHT" command-line value (positive integers).

  Raises:
    argparse.ArgumentTypeError: for another text.
  """
  try:
    width, height = (int(v) for v in text.lower().split("x"))
  except ValueError:
    raise argparse.ArgumentTypeError(f"size {text!r}: expected WIDTHxHEIGHT, e.g. 1024x576") from None
  if width < 1 or height < 1:
    raise argparse.ArgumentTypeError(f"size {text!r}: width and height must be positive")
  return width, height


def settings(name: str) -> rw.RenderSettings:
  """The `--settings` choice `name`: "default" (`RenderSettings()`), "fast" (`rw.FAST`), or
  "quality" (`rw.QUALITY`)."""
  import raywarp as rw  # noqa: PLC0415

  if name == "fast":
    return rw.RenderSettings().replace(rw.FAST)
  if name == "quality":
    return rw.RenderSettings().replace(rw.QUALITY)
  return rw.RenderSettings()
