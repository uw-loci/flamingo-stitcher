"""A run must warn before it starts when Windows is waiting to restart.

On 2026-12-10 Windows Update restarted the stitching PC at 21:29, seven hours
into a 253-tile run; the log simply stopped. The run starts anyway if the user
says so, and the warning is never allowed to block a run on its own.

Run: python -m pytest tests/test_windows_restart.py -q
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from flamingo_stitcher import windows_restart  # noqa: E402
from flamingo_stitcher.windows_restart import (  # noqa: E402
    PENDING_RESTART_KEYS,
    pending_restart_reasons,
)


def test_no_keys_means_no_restart_pending():
    assert pending_restart_reasons(lambda path: False) == []


def test_each_key_present_gives_its_reason():
    wu_key, wu_reason = PENDING_RESTART_KEYS[0]
    assert pending_restart_reasons(lambda path: path == wu_key) == [wu_reason]
    assert len(pending_restart_reasons(lambda path: True)) == len(PENDING_RESTART_KEYS)


def test_a_failed_lookup_is_unknown_not_none_pending():
    def broken(path):
        raise PermissionError("access denied")

    assert pending_restart_reasons(broken) is None


@pytest.mark.skipif(os.name == "nt", reason="checks the non-Windows answer")
def test_other_systems_have_nothing_pending():
    assert pending_restart_reasons() == []


# ---- the Run pre-flight -------------------------------------------------

pytest.importorskip("PyQt5")
from PyQt5.QtWidgets import QApplication, QMessageBox  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def dialog(qapp):
    from flamingo_stitcher.gui.stitching_dialog import StitchingDialog

    d = StitchingDialog()
    yield d
    d.deleteLater()


def _answer(monkeypatch, button):
    """Answer the modal with *button* without showing it; capture its text."""
    said = {"shown": False}

    def fake_exec(self):
        said["shown"] = True
        said["text"] = self.text()
        said["title"] = self.windowTitle()
        return button

    monkeypatch.setattr(QMessageBox, "exec_", fake_exec)
    return said


def test_pending_restart_asks_and_can_be_declined(dialog, monkeypatch):
    monkeypatch.setattr(
        windows_restart, "pending_restart_reasons", lambda: ["Windows Update installed updates that need a restart"]
    )
    said = _answer(monkeypatch, QMessageBox.No)
    assert dialog._confirm_no_pending_restart() is False
    assert said["shown"]
    assert "restart" in said["text"].lower()
    assert "Windows Update installed updates that need a restart" in said["text"]


def test_pending_restart_can_be_started_anyway(dialog, monkeypatch):
    monkeypatch.setattr(windows_restart, "pending_restart_reasons", lambda: ["x"])
    _answer(monkeypatch, QMessageBox.Yes)
    assert dialog._confirm_no_pending_restart() is True


@pytest.mark.parametrize("answer", [[], None])
def test_nothing_pending_or_unknown_starts_without_asking(dialog, monkeypatch, answer):
    monkeypatch.setattr(windows_restart, "pending_restart_reasons", lambda: answer)
    said = _answer(monkeypatch, QMessageBox.No)
    assert dialog._confirm_no_pending_restart() is True
    assert not said["shown"]
