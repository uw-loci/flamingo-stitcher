"""Each queued acquisition keeps its own settings (0.14.0).

Agreed with the user 2026-11-05/06: a 'Microscope' column; settings sets A, B,
C (a second microscope starts its own letter); selecting rows shows their
settings and edits apply to them; rows from different microscopes cannot be
edited together; while a run goes on the queue stays usable and only the
running acquisition's settings are locked (grayed out and folded away).

Run: QT_QPA_PLATFORM=offscreen python -m pytest tests/test_queue_settings_sets.py -q
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt5")
from PyQt5.QtWidgets import QApplication  # noqa: E402

from flamingo_stitcher import run_lock  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def dialog(qapp, monkeypatch, tmp_path):
    from flamingo_stitcher import scope_profiles
    from flamingo_stitcher.gui.stitching_dialog import NativeStitchingDialog

    def fake_resolve(path):
        name = "liara" if "liara" in str(path) else "n7"
        return name, ("20" if name == "liara" else "6.2"), {}, "test"

    monkeypatch.setattr(scope_profiles, "resolve_for_acquisition", fake_resolve)
    # A run remembers each microscope in a user file; keep tests out of it.
    monkeypatch.setattr(scope_profiles, "seen_path", lambda: tmp_path / "seen.json")
    monkeypatch.setattr(scope_profiles, "profiles_path", lambda: tmp_path / "profiles.json")
    d = NativeStitchingDialog()
    for name in ("n7_a", "n7_b", "liara_c"):
        (tmp_path / name).mkdir()
        d._add_path_to_queue(tmp_path / name)
    yield d
    run_lock.release(d)
    d.deleteLater()


def _select(d, *rows):
    d._queue_table.clearSelection()
    for r in rows:
        for c in range(d._queue_table.columnCount()):
            d._queue_table.item(r, c).setSelected(True)


def _cell(d, r, c):
    return d._queue_table.item(r, c).text()


def test_microscope_column_and_letters(dialog):
    d = dialog
    headers = [d._queue_table.horizontalHeaderItem(c).text()
               for c in range(d._queue_table.columnCount())]
    assert headers == ["Status", "Directory", "Microscope", "Tiles", "Planes",
                       "Raw size", "Est. time", "Settings"]
    assert [_cell(d, r, 2) for r in range(3)] == ["n7, 6.2x", "n7, 6.2x", "liara, 20x"]
    assert [_cell(d, r, 7) for r in range(3)] == ["Set A", "Set A", "Set B"]
    assert "2 settings sets" in d._queue_summary_label.text()


def test_editing_one_row_splits_it_and_selection_shows_each_rows_settings(dialog):
    d = dialog
    _select(d, 1)
    i8 = d._downsample_xy_combo.findData(8)
    d._downsample_xy_combo.setCurrentIndex(i8)
    d._write_settings_to_selection()
    assert [_cell(d, r, 7) for r in range(3)] == ["Set A", "Set C", "Set B"]
    assert d._queue[1]["config"].downsample_xy == 8
    assert d._queue[0]["config"].downsample_xy != 8
    _select(d, 0)
    assert d._downsample_xy_combo.currentData() == d._queue[0]["config"].downsample_xy
    _select(d, 1)
    assert d._downsample_xy_combo.currentData() == 8


def test_two_microscopes_selected_gray_out_everything(dialog):
    d = dialog
    _select(d, 1, 2)
    assert not d._config_container.isEnabled()
    assert not d._settings_tabs.widget(0).isEnabled()
    note = d._selection_note.text()
    assert "different microscopes or objectives" in note and "liara, 20x" in note
    assert d._run_summary.message  # the panel says why instead of showing tags
    _select(d, 0, 1)  # one microscope: editable again
    assert d._config_container.isEnabled()


def test_running_row_locks_and_folds_while_pending_rows_stay_editable(dialog):
    d = dialog
    d._batch_running = True
    d._queue_index = 0
    d._queue[0]["status"] = "stitching"
    d._update_queue_table()
    _select(d, 0)
    assert not d._config_container.isEnabled()
    assert not d._proc_toggle.isChecked()  # settings folded away
    assert "Locked" in d._selection_note.text()
    _select(d, 1)
    assert d._config_container.isEnabled()
    assert d._proc_toggle.isChecked()
    assert d._add_btn.isEnabled()  # the queue stays usable during a run
    d._batch_running = False


def test_each_acquisition_runs_with_its_own_settings(dialog, monkeypatch):
    import flamingo_stitcher.worker as worker_mod

    d = dialog
    _select(d, 1)
    d._downsample_xy_combo.setCurrentIndex(d._downsample_xy_combo.findData(8))
    d._write_settings_to_selection()
    _select(d, 0)  # the window now shows row 0's settings
    seen = {}

    class FakeWorker:
        def __init__(self, config, **kw):
            seen["config"] = config
            seen["channels"] = kw.get("channels")
            for sig in ("progress", "log_message", "completed", "error",
                        "memory_warning", "finished"):
                setattr(self, sig, type("S", (), {"connect": lambda *_: None})())

        def start(self):
            pass

    monkeypatch.setattr(worker_mod, "StitchingWorker", FakeWorker)
    d._batch_config = d._build_config()
    d._queue[1]["channels_text"] = "3"
    d._start_item_worker(d._queue[1], str(d._queue[1]["path"]))
    assert seen["config"].downsample_xy == 8
    assert seen["channels"] == [3]


def test_new_microscope_does_not_inherit_a_typed_frame_size(dialog, tmp_path):
    d = dialog
    _select(d, 0)
    d._frame_size_combo.setCurrentIndex(d._frame_size_combo.findData(2048))
    d._write_settings_to_selection()
    assert d._queue[0]["config"].frame_width == 2048
    (tmp_path / "liara_d").mkdir()
    _select(d, 0)
    d._add_path_to_queue(tmp_path / "liara_d")  # joins liara's Set B, not A
    assert d._queue[3]["set"] == "B"
    assert d._queue[3]["config"].frame_width is None


# --- A microscope's saved settings must survive showing a queue row ----------------


def _run_row(d, monkeypatch, row):
    """Start a row's worker with a stand-in and return the config it received."""
    import flamingo_stitcher.worker as worker_mod

    seen = {}

    class FakeWorker:
        def __init__(self, config, **kw):
            seen["config"] = config
            for sig in ("progress", "log_message", "completed", "error",
                        "memory_warning", "finished"):
                setattr(self, sig, type("S", (), {"connect": lambda *_: None})())

        def start(self):
            pass

    monkeypatch.setattr(worker_mod, "StitchingWorker", FakeWorker)
    d._batch_config = d._build_config()
    d._start_item_worker(d._queue[row], str(d._queue[row]["path"]))
    return seen["config"]


@pytest.fixture
def profile_dialog(dialog, monkeypatch):
    """The dialog, with n7 carrying a saved profile that differs from the defaults."""
    from flamingo_stitcher import scope_profiles

    def resolve(path):
        name = "liara" if "liara" in str(path) else "n7"
        values = {"quality_threshold": 0.9, "max_registration_shift_um": 33.0}
        return name, "6.2", values, "profile n7|6.2"

    monkeypatch.setattr(scope_profiles, "resolve_for_acquisition", resolve)
    return dialog


def test_a_saved_profile_survives_selecting_a_row(profile_dialog, monkeypatch):
    d = profile_dialog
    _select(d, 0)  # adding a folder selects its row, so this is the normal path
    cfg = _run_row(d, monkeypatch, 1)
    assert cfg.quality_threshold == pytest.approx(0.9)
    assert cfg.max_registration_shift_um == pytest.approx(33.0)


def test_a_loaded_configuration_survives_selecting_another_row(profile_dialog, monkeypatch):
    from flamingo_stitcher.pipeline import StitchingConfig, serialize_stitching_config

    d = profile_dialog
    loaded = StitchingConfig.with_yaml_defaults()
    loaded.min_registered_seam_frac = 0.37  # a widgetless field, set by a file
    d._apply_stitching_config(serialize_stitching_config(loaded))
    assert d._loaded_config_overrides.get("min_registered_seam_frac") == pytest.approx(0.37)
    _select(d, 0)
    _select(d, 1)  # showing rows must not drop what the file set
    assert d._loaded_config_overrides.get("min_registered_seam_frac") == pytest.approx(0.37)


def test_solve_tolerance_and_z_spacing_are_not_carried_as_overrides(dialog):
    """Both have a control. Read with cfg.get alone they also became overrides,
    which outrank the control, so every row ran with the last-loaded row's values."""
    from flamingo_stitcher.pipeline import StitchingConfig, serialize_stitching_config

    d = dialog
    cfg = serialize_stitching_config(StitchingConfig.with_yaml_defaults())
    cfg["global_opt_abs_tol"] = 4.0
    cfg["registration_z_spacing_um"] = 20.0
    d._apply_stitching_config(cfg)
    overrides = getattr(d, "_loaded_config_overrides", {})
    assert "global_opt_abs_tol" not in overrides
    assert "registration_z_spacing_um" not in overrides
    assert d._solve_tol_spin.value() == pytest.approx(4.0)


# --- There is no default pixel size ----------------------------------------------------


def test_the_pixel_size_box_starts_not_set_and_a_config_built_from_it_is_auto(dialog):
    d = dialog
    assert d._pixel_size_spin.value() == 0
    assert d._pixel_size_spin.specialValueText() == "not set"
    cfg = d._build_config()
    assert cfg.pixel_size_um == 0 and cfg.auto_pixel_size is True


def test_the_preflight_stops_a_queue_whose_pixel_size_cannot_be_derived(dialog, monkeypatch):
    from PyQt5.QtWidgets import QMessageBox

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    d = dialog  # the queued folders are empty: no objective anywhere
    cfg = d._build_config()
    assert d._confirm_pixel_size(list(d._queue), cfg) is False
    assert shown and "no default pixel size" in shown[0]
    assert "n7_a" in shown[0]
