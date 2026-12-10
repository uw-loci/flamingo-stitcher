"""Stitch one small acquisition headlessly and say whether it worked.

Used to check a packaged build: a module the bundler left out does not fail the
build, it fails a stitch, often at registration, where an error falls back to
stage positions and the run still "completes". So any ERROR logged counts as a
failure here, not only an exception.

    FlamingoStitcher --smoke-test ACQUISITION_DIR OUTPUT_DIR
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Optional


class _ErrorCollector(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.messages: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(f"{record.name}: {record.getMessage()}")


def run(acquisition_dir: Path, output_dir: Path) -> int:
    """Stitch with registration on and OME-TIFF output.

    :returns: 0 when an OME-TIFF was written and nothing logged an error, else 1.
    """
    from flamingo_stitcher.pipeline import StitchingConfig, StitchingPipeline

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    errors = _ErrorCollector()
    logging.getLogger().addHandler(errors)

    cfg = StitchingConfig.with_yaml_defaults()
    cfg.auto_pixel_size = True
    cfg.skip_registration = False
    cfg.output_format = "ome-tiff"
    cfg.resource_guard_enabled = False
    cfg.flat_field_correction = False
    cfg.tile_orientation = "identity"
    cfg.camera_x_inverted = False
    cfg.auto_tile_orientation = False
    # Register on every plane: the small test stack is too thin for the default
    # Z averaging, which would leave registration a single plane.
    cfg.registration_z_spacing_um = 0.0
    cfg.scratch_dir = str(Path(output_dir) / "scratch")
    try:
        StitchingPipeline(cfg).run(Path(acquisition_dir), Path(output_dir))
    except Exception as exc:  # noqa: BLE001 - reported, and the exit code says so
        print(f"SMOKE TEST FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        logging.getLogger().removeHandler(errors)

    written = list(Path(output_dir).glob("*.ome.tif"))
    if errors.messages or not written:
        print("SMOKE TEST FAILED", file=sys.stderr)
        for line in errors.messages:
            print(f"  error logged: {line}", file=sys.stderr)
        if not written:
            print(f"  no OME-TIFF in {output_dir}", file=sys.stderr)
        return 1
    print(f"SMOKE TEST PASSED: wrote {written[0].name}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point for ``--smoke-test ACQUISITION_DIR OUTPUT_DIR``."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        print("usage: --smoke-test ACQUISITION_DIR OUTPUT_DIR", file=sys.stderr)
        return 2
    return run(Path(argv[0]), Path(argv[1]))
