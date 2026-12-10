"""Tests for showing release notes in the update dialog."""

from __future__ import annotations

import sys
import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PyQt5")

from PyQt5.QtWidgets import (  # noqa: E402
    QApplication,
    QMainWindow,
    QTabWidget,
    QTextEdit,
)

from flamingo_stitcher.gui import updater  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    yield QApplication.instance() or QApplication([])


class _FakeResp:
    def __init__(self, payload):
        self._data = json.dumps(payload).encode()

    def read(self, *a):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_fetch_parses_release_body(monkeypatch):
    payload = {
        "tag_name": "v9.9.9",
        "html_url": "https://example/release",
        "body": "## Highlights\n- Fixed a seam bug\n- Faster fusion",
        "assets": [
            {
                "name": "FlamingoStitcher-Setup-9.9.9.exe",
                "browser_download_url": "https://example/dl.exe",
                "size": 1234,
            }
        ],
    }
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *a, **k: _FakeResp(payload)
    )
    monkeypatch.setattr(sys, "platform", "win32")
    info = updater.fetch_latest_release_info("https://api/whatever")
    assert info["latest_version"] == "9.9.9"
    assert "Fixed a seam bug" in info["body"]
    assert info["asset_url"] == "https://example/dl.exe"


def test_linux_takes_the_linux_download(monkeypatch):
    payload = {
        "tag_name": "v9.9.9",
        "assets": [
            {"name": "FlamingoStitcher-Setup-9.9.9.exe", "browser_download_url": "https://example/dl.exe", "size": 1},
            {
                "name": "FlamingoStitcher-9.9.9-linux-x86_64.tar.gz",
                "browser_download_url": "https://example/dl.tar.gz",
                "size": 2,
            },
        ],
    }
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _FakeResp(payload))
    monkeypatch.setattr(sys, "platform", "linux")
    info = updater.fetch_latest_release_info("https://api/whatever")
    assert info["asset_url"] == "https://example/dl.tar.gz" and info["asset_size"] == 2


def _panel(qapp):
    win = QMainWindow()
    tabs = QTabWidget()
    win.setCentralWidget(tabs)

    class _Settings:
        def value(self, key, default=None, **k):
            return default

        def setValue(self, *a, **k):
            pass

    panel = updater.UpdatePanel(win, tabs, _Settings())
    tabs.addTab(panel, "Updates")
    return win, tabs, panel


def test_dialog_shows_notes_box(qapp):
    win, tabs, panel = _panel(qapp)
    panel._latest_notes = "## What changed\n- A scrollable notes box\n- Line two"
    panel.show_update_dialog("9.9.9")
    dlg = panel._pending_dialog
    assert dlg is not None
    boxes = dlg.findChildren(QTextEdit)
    assert boxes, "expected a release-notes text box"
    text = boxes[0].toPlainText()
    assert "scrollable notes box" in text
    assert boxes[0].isReadOnly()
    dlg.reject()


def test_dialog_without_notes_has_no_box(qapp):
    win, tabs, panel = _panel(qapp)
    panel._latest_notes = ""
    panel.show_update_dialog("9.9.8")  # different version (dedupe is per-version)
    dlg = panel._pending_dialog
    assert dlg is not None
    assert not dlg.findChildren(QTextEdit)
    dlg.reject()


def test_install_is_grayed_out_while_any_tab_is_stitching(qapp, monkeypatch):
    """Installing quits the app, which ended a running stitch (2026-10-27)."""
    win, tabs, panel = _panel(qapp)
    panel.set_run_active("multi", True)
    panel.set_run_active("single", True)
    assert not panel.btn_install.isEnabled()
    panel.set_run_active("multi", False)
    assert not panel.btn_install.isEnabled()  # the other tab is still running
    called = []
    monkeypatch.setattr(panel, "_latest_url", "https://example/dl.exe")
    monkeypatch.setattr("urllib.request.urlretrieve", lambda *a, **k: called.append(a))
    panel.install_update()
    assert called == []
    panel.set_run_active("single", False)
    assert panel.btn_install.isEnabled()
