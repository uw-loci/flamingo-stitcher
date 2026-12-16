"""Stitching worker thread.

Runs StitchingPipeline in a background QThread, forwarding log output
and progress to the GUI via signals.
"""

import logging
from pathlib import Path
from typing import List, Optional

from PyQt5.QtCore import QThread, pyqtSignal

from flamingo_stitcher.pipeline import (
    RawTileInfo,
    StitchingConfig,
    StitchingPipeline,
)

logger = logging.getLogger(__name__)


class _SignalLogHandler(logging.Handler):
    """Logging handler that forwards log records to a pyqtSignal."""

    def __init__(self, signal):
        super().__init__()
        self._signal = signal

    def emit(self, record):
        try:
            msg = self.format(record)
            self._signal.emit(msg)
        except RuntimeError:
            # Signal may be disconnected if dialog closed
            pass


class StitchingWorker(QThread):
    """Worker thread for running the stitching pipeline.

    Signals:
        progress(int, str): (percentage 0-100, status message)
        log_message(str): Log lines for the log text area
        completed(str): Output path on success
        error(str): Error message on failure
    """

    progress = pyqtSignal(int, str)
    log_message = pyqtSignal(str)
    completed = pyqtSignal(str)
    error = pyqtSignal(str)
    # Emitted (queued, thread-safe) when the memory watchdog trips. Payload is
    # the info dict from the pipeline: used_gb, projected_gb, margin, phase,
    # mode. The dialog raises a non-blocking popup; the run keeps going.
    memory_warning = pyqtSignal(dict)
    # This acquisition's remaining seconds (whole-run ETA), for the queue total.
    eta_seconds = pyqtSignal(float)

    def __init__(
        self,
        config: StitchingConfig,
        acq_dir: Path,
        output_dir: Path,
        channels: Optional[List[int]] = None,
        tiles: Optional[List[RawTileInfo]] = None,
        parent=None,
        verbose: bool = False,
    ):
        super().__init__(parent)
        self._config = config
        self._acq_dir = Path(acq_dir)
        self._output_dir = Path(output_dir)
        self._channels = channels
        self._tiles = tiles
        self._cancelled = False
        self._verbose = verbose

    def _registration_summary(self) -> str:
        c = self._config
        if getattr(c, "skip_registration", False):
            return "skipped (stage positions only)"
        b = dict(getattr(c, "registration_binning", {}) or {})
        zs = getattr(c, "registration_z_spacing_um", None)
        if zs is None:
            z_txt = f"Z binning {b.get('z', '?')} (older setting)"
        else:
            z_txt = "Z every plane" if float(zs) <= 0 else f"Z spacing {float(zs):g} µm"
        parts = [
            f"binning XY {b.get('x', '?')}x (a maximum), {z_txt}",
            f"quality threshold {getattr(c, 'quality_threshold', '?')}",
            f"approach {getattr(c, 'stitching_approach', 'default')}",
            f"Refine Z {'on' if getattr(c, 'registration_z_refine', False) else 'off'}",
            f"peak refinement 1/{int(getattr(c, 'registration_upsample_factor', 0) or 0) or 2}",
            f"seam choice {getattr(c, 'registration_seam_choice', 'ssim')}"
            + (
                f" (min cells r {float(getattr(c, 'registration_min_cell_r', 0) or 0):g})"
                if getattr(c, "registration_seam_choice", "ssim") == "cells" else ""
            ),
            f"solve tolerance {getattr(c, 'global_opt_abs_tol', 3.5):g} px",
            f"solve model {getattr(c, 'registration_solve_transform', 'translation')}",
        ]
        return ", ".join(parts)

    def cancel(self):
        """Request cancellation of the pipeline."""
        self._cancelled = True

    def run(self):
        """Execute the stitching pipeline on the worker thread."""
        # Install a log handler that forwards log records to our signal.
        #
        # Normal mode: attach to the "flamingo_stitcher.pipeline" logger only,
        # for a concise, user-facing run log.
        #
        # Verbose mode: attach to the parent "flamingo_stitcher" logger, which
        # also receives records (via propagation) from flat_field,
        # isolated_service, the writers (imaris/zarr/tiff), etc. — the
        # behind-the-scenes Python output that's invaluable for troubleshooting
        # (e.g. the real reason a flat-field or Imaris write failed). We attach
        # to the parent *instead of* the pipeline logger so pipeline lines
        # aren't duplicated. The name prefix makes the source clear.
        if self._verbose:
            log_logger = logging.getLogger("flamingo_stitcher")
            fmt = logging.Formatter("%(name)s: %(message)s")
        else:
            log_logger = logging.getLogger("flamingo_stitcher.pipeline")
            fmt = logging.Formatter("%(message)s")
        handler = _SignalLogHandler(self.log_message)
        handler.setFormatter(fmt)
        log_logger.addHandler(handler)
        log_logger.setLevel(logging.DEBUG)

        try:
            self.progress.emit(0, "Initializing pipeline...")
            self.log_message.emit(
                f"Acquisition dir: {self._acq_dir}\n"
                f"Output dir: {self._output_dir}\n"
                f"Downsample: XY={self._config.downsample_xy}x Z={self._config.downsample_z}x\n"
                # "Separate" is not a fusion method: split_illumination leaves
                # illumination_fusion at its unused default, so echoing that
                # field alone claims the two light paths were combined when
                # each one became its own output channel.
                f"Illumination fusion: {'separate (each light path kept as its own output channel)' if self._config.split_illumination else self._config.illumination_fusion}\n"
                f"Tile overlap fusion: {self._config.tile_overlap_fusion}\n"
                f"Flat-field correction: {self._config.flat_field_correction}\n"
                f"Camera X inverted: {self._config.camera_x_inverted}\n"
                f"Destripe: {self._config.destripe}"
                f"{' (fast)' if self._config.destripe and self._config.destripe_fast else ''}"
                f"{' (' + str(self._config.destripe_workers or 'auto') + ' workers)' if self._config.destripe else ''}\n"
                f"Depth attenuation: {self._config.depth_attenuation}"
                f"{' (µ=' + str(self._config.depth_attenuation_mu) + '/µm)' if self._config.depth_attenuation and self._config.depth_attenuation_mu else ''}\n"
                f"Deconvolution: {self._config.deconvolution_enabled}"
                f"{' (' + self._config.deconvolution_engine + ')' if self._config.deconvolution_enabled else ''}\n"
                # Registration and intensity settings were missing, so a log
                # could not say whether 'Measure only' had been chosen.
                f"Registration: {self._registration_summary()}\n"
                f"Tile brightness matching (intensity_adjustment): "
                f"{getattr(self._config, 'intensity_adjustment', 'off')}\n"
                f"Output format: {self._config.output_format}"
                f"{' + .ozx' if self._config.package_ozx else ''}"
            )

            pipeline = StitchingPipeline(
                config=self._config,
                cancelled_fn=lambda: self._cancelled,
                progress_fn=self.progress.emit,
                memory_warning_fn=self.memory_warning.emit,
                eta_fn=self.eta_seconds.emit,
            )

            output_path = pipeline.run(
                acquisition_dir=self._acq_dir,
                output_path=self._output_dir,
                channels=self._channels,
                tiles=self._tiles,
            )

            if self._cancelled:
                logger.info("Pipeline cancelled by user.")
                self.log_message.emit("Pipeline cancelled by user.")
                self.progress.emit(0, "Cancelled")
            else:
                self.progress.emit(100, "Complete")
                self.completed.emit(str(output_path))

        except Exception as e:
            from flamingo_stitcher.pipeline import PipelineCancelled

            if self._cancelled or isinstance(e, PipelineCancelled):
                # Cancel stopped the work part-way through a tile: not an error.
                # Logged too, so the next launch does not report the run as
                # unfinished.
                logger.info("Pipeline cancelled by user.")
                self.log_message.emit("Pipeline cancelled by user.")
                self.progress.emit(0, "Cancelled")
                return
            logger.exception("Stitching pipeline error")
            msg = str(e)
            if not msg:
                msg = f"{type(e).__name__} (no details)"
            self.error.emit(msg)

        finally:
            log_logger.removeHandler(handler)
