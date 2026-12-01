"""Regressions found by the 2026-11-21 code review (ruff F821 and reading).

Run: QT_QPA_PLATFORM=offscreen python -m pytest tests/test_review_fixes_2026_11.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from flamingo_stitcher import pipeline  # noqa: E402


def test_the_package_has_no_undefined_names():
    """`gc` and `get_stitching_value` were used without being imported, and the
    NameError was swallowed (watchdog margin) or ended the run (Preview)."""
    import shutil
    import subprocess

    exe = shutil.which("ruff")
    if exe is None:
        pytest.skip("ruff is not installed")
    src = Path(pipeline.__file__).parent
    out = subprocess.run([exe, "check", "--select", "F821,F811", "--quiet", str(src)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_run_preview_completes_on_a_synthetic_acquisition(tmp_path):
    pytest.importorskip("multiview_stitcher")
    from _synth_acq import write_synth_acquisition

    acq = write_synth_acquisition(
        tmp_path / "acq", grid=(2, 2), n_planes=12, frame_size=(48, 48),
        pixel_size_um=pipeline._sensor_pixel_size_um() / 6.2)
    cfg = pipeline.StitchingConfig.with_yaml_defaults()
    cfg.skip_registration = True
    cfg.scratch_dir = str(tmp_path / "scratch")
    cfg.resource_guard_enabled = False
    previews = pipeline.StitchingPipeline(cfg).run_preview(acq)
    assert previews and all(v.ndim == 3 for v in previews.values())


def test_fast_deconvolution_uses_the_downsampled_voxel_size(monkeypatch):
    seen = {}

    def fake(volume, config, pixel_size_um, z_step_um):
        seen["xy"], seen["z"] = pixel_size_um, z_step_um
        return volume

    import flamingo_stitcher.deconvolution as dec

    monkeypatch.setattr(dec, "deconvolve_tile", fake)
    cfg = pipeline.StitchingConfig.with_yaml_defaults()
    cfg.pixel_size_um = 0.5
    cfg.z_step_um = 2.0
    pipe = pipeline.StitchingPipeline(cfg)
    tile = SimpleNamespace(z_step_mm=0.002)
    vol = np.zeros((4, 8, 8), np.uint16)
    pipe._deconvolve_tile(vol, tile, downsample_xy=4, downsample_z=2)
    assert seen == {"xy": pytest.approx(2.0), "z": pytest.approx(4.0)}
    pipe._deconvolve_tile(vol, tile)  # native: unchanged
    assert seen == {"xy": pytest.approx(0.5), "z": pytest.approx(2.0)}


def test_the_time_estimate_counts_separate_light_paths():
    """'Separate' is stored as split_illumination, which the estimate ignored."""
    def seconds(split):
        cfg = pipeline.StitchingConfig.with_yaml_defaults()
        cfg.split_illumination = split
        tiles = [SimpleNamespace(n_planes=50, frame_width=2048, frame_height=2048,
                                 illumination_sides=[0, 1], channels=[0], grid=None)
                 for _ in range(8)]
        return pipeline.rough_phase_seconds(tiles, cfg)

    merged, split = seconds(False), seconds(True)
    assert sum(split.values()) > sum(merged.values())


@pytest.mark.parametrize("choice", ["tiff", "ome-zarr", "ome-zarr-sharded", "ome-tiff", "both"])
def test_every_cli_output_format_is_one_the_pipeline_writes(choice):
    """'tiff' and 'ome-zarr' were accepted but had no writer: no output, no error."""
    from flamingo_stitcher.__main__ import _resolve_output_format

    written = {"ome-zarr-sharded", "ome-zarr-v2", "ome-tiff", "both", "imaris"}
    assert _resolve_output_format(choice) in written


def test_an_imaris_failure_in_streaming_mode_raises():
    """The in-memory path raised; streaming only logged and reported success."""
    import inspect

    src = inspect.getsource(pipeline.StitchingPipeline)
    assert 'Imaris .ims write failed' in src
    assert src.count('raise RuntimeError(f"Imaris .ims write failed: {e}") from e') == 2
