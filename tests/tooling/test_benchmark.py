"""The public benchmark (`benchmarks/run.py`) and its publish layout
(`tools/release/benchmark_scenes.py`): a file:// mirror of the remote, the viewer's demo scene as
the showcase file, a tiny CPU run."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from benchmarks import run
from raywarp.viewer.scenes import demo
from tools.release import benchmark_scenes


@pytest.fixture
def mirror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
  """A remote laid out by the publish tool, the cache directory empty."""
  src = tmp_path / "src"
  src.mkdir()
  demo().save(src / "showcase.rayw")
  shutil.copy(src / "showcase.rayw", src / "sponza.rayw")
  (src / "franka.tar").write_bytes(b"")
  view = [[2.0, -3.0, 1.5], [0.0, 0.0, 0.5], 50.0]
  (src / run.CAMERAS).write_text(json.dumps(dict.fromkeys(run.FILES, view)))
  remote = tmp_path / "remote"
  dest = benchmark_scenes.layout(src, remote)
  assert dest == remote / "benchmarks" / run.key() and (dest / "showcase.rayw.xz").is_file()
  monkeypatch.setenv(run.URL_ENV, f"file://{remote}")
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / "cache"))
  return tmp_path


def test_scene_download_render_and_png(mirror: Path) -> None:
  path, view = run.scene_file("showcase")
  assert path == mirror / "cache" / "benchmarks" / run.key() / "showcase.rayw" and view[2] == 50.0
  png = mirror / "out.png"
  result = run.measure(path, view, worlds=2, res=16, settings="fast", frames=2, device="cpu", png=png)
  assert result.ms_per_frame > 0 and result.images_per_s > 0 and result.first_frame_s > 0
  assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_layout_refuses_missing_files(tmp_path: Path) -> None:
  with pytest.raises(SystemExit, match="missing scene files"):
    benchmark_scenes.layout(tmp_path, tmp_path / "out")


def test_compare_table_marks_errors_and_shows_flip_of_same_scene_renderers(tmp_path: Path) -> None:
  from benchmarks import compare_table

  def row(renderer: str, mode: str, worlds: int, status: str = "ok", cameras: int = 1, **extra: object) -> dict:
    base = {
      "renderer": renderer,
      "mode": mode,
      "scene": "franka",
      "res": 512,
      "worlds": worlds,
      "cameras": cameras,
      "outputs": "rgb",
      "status": status,
    }
    numbers = {"images_per_s": 2000.0 * worlds * cameras, "ms_per_frame": 0.5, "vram_peak_mb": 2048.0, "rss_peak_mb": 1024.0}
    return {**base, **(numbers if status == "ok" else {}), **extra}

  data = {
    "meta": {"gpu": ["RTX"]},
    "renderers": {"raywarp": {"label": "Raywarp"}, "maniskill": {"label": "ManiSkill", "launches": "CUDA only"}},
    "rows": [
      row(
        "raywarp",
        "fast",
        512,
        first_frame_s=1.25,
        startup_s=4.0,
        import_s=2.0,
        load_s=0.5,
        scene_s=0.1,
        setup_s=1.25,
        features={"source": "normal.xml", "rgb_maps": 3, "normal_maps": 2, "orm_maps": 1, "used": "maps"},
      ),
      row("raywarp", "fast", 1),
      row("raywarp", "fast", 64, cameras=4),
      row("maniskill", "minimal", 512),
      row("maniskill", "minimal", 1, status="error", error="boom"),
      row("maniskill", "minimal", 64, cameras=4, status="oom"),
    ],
    "launches": [
      {
        "renderer": "raywarp",
        "mode": "fast",
        "scene": "franka",
        "res": 512,
        "worlds": 512,
        "cameras": 1,
        "outputs": "rgb",
        "status": "ok",
        "kernels": 14.0,
      },
    ],
    "encode": [
      {
        "backend": "nvenc",
        "width": 1920,
        "height": 1080,
        "worlds": 1,
        "frame": [1920, 1080],
        "render_fps": 700.0,
        "encode_fps": 900.0,
        "e2e_fps": 650.0,
        "blocked_s": 0.0,
        "status": "ok",
      },
    ],
    "quality": {"flip": {"raywarp/fast": 0.0712, "maniskill/minimal": 0.3}},
    "mask": [
      {
        "renderer": "raywarp",
        "mode": "fast",
        "scene": "franka",
        "status": "ok",
        "skips": True,
        "fraction": f,
        "ms_per_frame": ms,
      }
      for f, ms in ((1.0, 0.5), (0.1, 0.1))
    ],
    "startup": [
      {
        "renderer": "raywarp",
        "mode": "fast",
        "scene": "franka",
        "run": "cold",
        "status": "ok",
        "total_s": 10.0,
        "categories": {"imports": 2.0, "scene": 3.0, "kernels": 5.0},
        "intervals": [{"name": "parse", "category": "scene", "s": 3.0, "merged": "XML and textures"}],
        "caches": {".cache/warp": 12.0},
      }
    ],
  }
  path = tmp_path / "compare.json"
  path.write_text(json.dumps(data))
  text = compare_table.tables(json.loads(path.read_text()))
  assert "| Raywarp fast | 2.0k | 1.02M |" in text and "| ManiSkill minimal | err | 1.02M |" in text
  assert "| Raywarp fast | 0.5 | 1.02M | - | 2.0 GB | 1.0 GB | 14 | 0.071 |" in text  # FLIP: same MJCF, same lights
  assert "| ManiSkill minimal | 0.5 | 1.02M | - | 2.0 GB | 1.0 GB | - | - |" in text  # rebuilt scene: no FLIP
  # Cameras per world: (64, 512 worlds) x (1, 4 cameras).
  assert "| Raywarp fast | - | 512k | 1.02M | - |" in text
  assert "| ManiSkill minimal | - | oom | 1.02M | - |" in text
  # Batch masking: raywarp skips worlds; ManiSkill renders every world (its full-batch ms).
  assert "| Raywarp fast | 0.5 | 0.1 | skips |" in text
  assert "| ManiSkill minimal | 0.5 | 0.5 | none: renders every world |" in text
  assert "| Raywarp fast | cold | 10.0 s | 2.0 s | 3.0 s | 0 ms | 5.0 s | 0 ms | 0 ms | parse: XML and textures |" in text
  assert "| Raywarp fast | normal.xml | 3 | 2 | 1 | maps |" in text
  assert "| Raywarp fast | 512² x 512 | 4.0 s | 2.0 s | 0.5 s | 0.1 s | 1.2 s | - |" in text
  assert "| 1920x1080 x 1 (1920x1080) | nvenc | 700 | 900 | 650 | 0 ms |" in text


def test_scenes_bucket_matches_release_tool() -> None:
  """The benchmark scenes bucket matches between `benchmarks/run.py` and
  `tools/release/benchmark_scenes.py`, keyed per `.rayw` format and USD converter version."""
  assert run.ASSETS_BUCKET == benchmark_scenes.BUCKET
  assert run.key().startswith("v") and "-c" in run.key()
