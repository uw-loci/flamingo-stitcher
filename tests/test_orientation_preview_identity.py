"""The orientation preview opens on what a run of the data would use.

It used to open with no panel selected and both 'Reverse' boxes cleared, so the
panels were drawn in the wrong tile order whenever the saved choice reversed an
axis, and its description gave the microscope only after the build and never the
pixel size the tiles were placed at.

Run: QT_QPA_PLATFORM=offscreen python -m pytest tests/test_orientation_preview_identity.py -q
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from flamingo_stitcher import orientation  # noqa: E402
from flamingo_stitcher.pipeline import _sensor_pixel_size_um  # noqa: E402


@pytest.fixture
def acq(tmp_path):
    from _synth_acq import write_synth_acquisition

    folder = write_synth_acquisition(
        tmp_path / "acq", grid=(2, 2), n_planes=8, frame_size=(48, 48),
        pixel_size_um=_sensor_pixel_size_um() / 6.2)
    scope = folder / "ScopeSettings.txt"  # the synthetic data carries no name
    scope.write_text(scope.read_text().replace(
        "<Scope Settings>\n", "<Scope Settings>\n  Microscope name = n7\n"))
    return folder


@pytest.fixture
def saved(tmp_path, monkeypatch):
    """Where 'Use for stitching' keeps its choice, redirected away from the user's."""
    p = tmp_path / "orientation_presets.json"
    monkeypatch.setattr(orientation, "_user_presets_path", lambda: p)
    return p


def test_identity_reports_microscope_and_pixel_size_with_its_basis(acq, saved):
    ident = orientation.preview_identity(acq)
    name = orientation.read_microscope_name(acq)
    assert ident.microscope == name and name
    assert ident.pixel_size_um == pytest.approx(_sensor_pixel_size_um() / 6.2, rel=1e-3)
    assert "objective 6.20x" in ident.pixel_how


def test_a_saved_choice_wins_over_the_bundled_preset_and_is_labeled(acq, saved):
    name = orientation.read_microscope_name(acq)
    orientation.save_microscope_orientation(name, "flip_v", True, False)
    ori, source = orientation.resolve_tile_orientation_with_source(acq)
    assert (ori.name, ori.reverse_x, ori.reverse_y, source) == ("flip_v", True, False, "saved")
    assert orientation.resolve_tile_orientation(acq) == ori  # same answer as before


def test_no_choice_means_none_not_a_guess(acq, saved, monkeypatch):
    monkeypatch.setattr(orientation, "_load_yaml_preset_objects", lambda: {})
    assert orientation.resolve_tile_orientation_with_source(acq) == (None, None)


def _remove_objective(acq):
    for f in list(acq.rglob("ScopeSettings.txt")) + list(acq.rglob("SystemMetaData.txt")):
        f.write_text(re.sub(r"Objective lens magnification.*", "", f.read_text()))


def test_an_unreadable_pixel_size_is_unknown_not_guessed(acq, saved):
    from flamingo_stitcher.pipeline import PixelSizeUnknownError

    _remove_objective(acq)
    px, how = orientation.preview_pixel_size(acq)
    assert px is None and "magnification" in how
    with pytest.raises(PixelSizeUnknownError, match="no default"):
        orientation._guess_pixel_size_um(acq)


# --- the dialog -------------------------------------------------------------------


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PyQt5")
    from PyQt5.QtWidgets import QApplication

    yield QApplication.instance() or QApplication([])


def _open(qapp, acq):
    from flamingo_stitcher.gui.orientation_preview_dialog import OrientationPreviewDialog

    d = OrientationPreviewDialog(acq)
    d._thread.wait()
    qapp.processEvents()
    return d


def test_the_dialog_opens_on_the_saved_orientation_and_tile_order(qapp, acq, saved):
    name = orientation.read_microscope_name(acq)
    orientation.save_microscope_orientation(name, "flip_v", True, False)
    d = _open(qapp, acq)
    try:
        from PyQt5.QtWidgets import QRadioButton

        radios = d._grid_host.findChildren(QRadioButton)
        checked = [r.property("orientation_name") for r in radios if r.isChecked()]
        assert checked == ["flip_v"]
        assert d._rev_x_cb.isChecked() and not d._rev_y_cb.isChecked()
        assert d._apply_btn.isEnabled()
        text = d._header.text()
        assert name in text and "µm" in text and f"saved for {name}" in text
        assert "objective 6.20x" in text
    finally:
        d.close()


def test_the_dialog_says_when_nothing_is_set(qapp, acq, saved, monkeypatch):
    monkeypatch.setattr(orientation, "_load_yaml_preset_objects", lambda: {})
    d = _open(qapp, acq)
    try:
        from PyQt5.QtWidgets import QRadioButton

        assert not any(r.isChecked() for r in d._grid_host.findChildren(QRadioButton))
        assert not d._apply_btn.isEnabled()
        assert "No orientation is set" in d._header.text()
    finally:
        d.close()


def test_the_header_names_the_microscope_and_pixel_size_before_the_build_ends(qapp, acq, saved):
    from flamingo_stitcher.gui.orientation_preview_dialog import OrientationPreviewDialog

    d = OrientationPreviewDialog(acq)
    try:
        text = d._header.text()  # the build thread has only just started
        assert orientation.read_microscope_name(acq) in text and "µm" in text
    finally:
        d._thread.wait()
        d.close()


def test_with_no_pixel_size_the_dialog_says_so_and_builds_nothing(qapp, acq, saved):
    from flamingo_stitcher.gui.orientation_preview_dialog import OrientationPreviewDialog

    _remove_objective(acq)
    d = OrientationPreviewDialog(acq)
    try:
        assert d._thread is None  # no build was started
        text = d._header.text()
        assert "unknown" in text and "no default pixel size" in text
    finally:
        d.close()
