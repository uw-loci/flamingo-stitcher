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
    cfg.auto_pixel_size = True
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


# --- no fallback pixel size, anywhere ---------------------------------------------


def _acq_without_objective(tmp_path):
    from _synth_acq import write_synth_acquisition

    acq = write_synth_acquisition(tmp_path / "acq", grid=(2, 2), n_planes=8, frame_size=(48, 48))
    (acq / "ScopeSettings.txt").unlink()
    return acq


def test_run_preview_stops_when_no_pixel_size_can_be_derived(tmp_path):
    acq = _acq_without_objective(tmp_path)
    cfg = pipeline.StitchingConfig.with_yaml_defaults()
    cfg.auto_pixel_size = True
    cfg.pixel_size_um = 0.5  # a leftover from another acquisition must not be used
    with pytest.raises(pipeline.PixelSizeUnknownError, match="no default"):
        pipeline.StitchingPipeline(cfg).run_preview(acq)


def test_the_command_line_stops_when_no_pixel_size_can_be_derived(tmp_path, monkeypatch, capsys):
    import flamingo_stitcher.__main__ as cli

    acq = _acq_without_objective(tmp_path)
    monkeypatch.setattr(sys, "argv", ["flamingo-stitch", str(acq)])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 2
    assert "no default" in capsys.readouterr().err


def test_there_is_no_pixel_size_in_the_shipped_yaml_or_config_default():
    from flamingo_stitcher.config_loader import get_stitching_value

    assert pipeline.StitchingConfig().pixel_size_um == 0
    assert pipeline.StitchingConfig.with_yaml_defaults().pixel_size_um == 0
    assert get_stitching_value("pixel_size_um", default=None) is None


# --- the shift limits are switched off (2026-12-02) ---------------------------------


def test_a_registration_run_never_applies_a_shift_limit(tmp_path, monkeypatch, caplog):
    """The pairwise bound and the post-solve clamp dropped four seams that agreed
    with each other on the 2026-11-30 Ket run. Both stay defined; neither is called."""
    pytest.importorskip("multiview_stitcher")
    import logging

    from _synth_acq import write_synth_acquisition

    def boom(*_a, **_k):
        raise AssertionError("a shift limit was applied")

    monkeypatch.setattr(pipeline.StitchingPipeline, "_pairwise_shift_reject", boom)
    monkeypatch.setattr(pipeline.StitchingPipeline, "_clamp_registration_shifts", boom)

    acq = write_synth_acquisition(
        tmp_path / "acq", grid=(2, 2), overlap=0.3, n_planes=16, frame_size=(64, 64),
        z_step_um=2.0, z_texture=True, tile_xy_offset_px={(1, 1): (3, -2)})
    cfg = pipeline.StitchingConfig.with_yaml_defaults()
    for k, v in dict(
        auto_pixel_size=True, skip_registration=False, streaming_mode=True,
        output_format="ome-tiff", resource_guard_enabled=False, flat_field_correction=False,
        reg_channel=1, output_chunksize={"z": 4, "y": 16, "x": 16}, downsample_xy=1,
        downsample_z=1, tile_orientation="identity", camera_x_inverted=False,
        auto_tile_orientation=False, registration_z_spacing_um=0.0,
        # Values that would have been enforced: tiny limits, so a limit that
        # still applied would have thrown every seam away.
        max_registration_shift_um=0.5, max_registration_shift_z_um=0.5,
    ).items():
        setattr(cfg, k, v)
    with caplog.at_level(logging.INFO):
        pipeline.StitchingPipeline(cfg).run(acq, tmp_path / "out")
    log = caplog.text
    assert "Shift limits: none" in log
    assert "Pairwise shift bounds" not in log and "Registration shift clamp" not in log
    import csv

    rows = list(csv.DictReader((tmp_path / "out" / "registration_seams.csv").open(encoding="utf-8")))
    assert rows and not [r for r in rows if r.get("status") == "implausible_shift"
                         and "bound" in (r.get("note") or "")]


def test_the_options_tab_grays_out_the_two_limits_and_explains_in_the_tooltip():
    pytest.importorskip("PyQt5")
    from PyQt5.QtWidgets import QApplication

    from flamingo_stitcher import scope_profiles
    from flamingo_stitcher.gui.options_panel import OptionsPanel

    app = QApplication.instance() or QApplication([])  # noqa: F841
    panel = OptionsPanel()
    for field in ("max_registration_shift_um", "max_registration_shift_z_um"):
        spin = panel._spins[field]
        assert not spin.isEnabled()
        assert "Switched off" in spin.toolTip()
    # Every other setting is untouched.
    live = [t.field for t in scope_profiles.TUNABLES if not t.disabled_reason]
    assert live and all(panel._spins[f].isEnabled() or
                        scope_profiles.TUNABLE_BY_FIELD[f].enabled_when for f in live)


def test_the_old_command_line_flags_are_still_accepted():
    from flamingo_stitcher.__main__ import build_parser

    args = build_parser().parse_args(["x", "--max-reg-shift", "10", "--max-reg-shift-z", "20"])
    assert args.max_reg_shift == 10 and args.max_reg_shift_z == 20
