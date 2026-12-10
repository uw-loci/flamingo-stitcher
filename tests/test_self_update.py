"""Release download choice per platform, and the Linux in-place update."""

from __future__ import annotations

import io
import os
import tarfile
from pathlib import Path

import pytest

from flamingo_stitcher import self_update as su


@pytest.mark.parametrize(
    "name,platform,expected",
    [
        ("FlamingoStitcher-Setup-0.15.0.exe", "win32", True),
        ("FlamingoStitcher-0.15.0-linux-x86_64.tar.gz", "win32", False),
        ("FlamingoStitcher-0.15.0-linux-x86_64.tar.gz", "linux", True),
        ("FlamingoStitcher-Setup-0.15.0.exe", "linux", False),
        ("FlamingoStitcher-0.15.0-linux-x86_64.tar.gz", "darwin", False),
    ],
)
def test_each_platform_takes_its_own_download(name, platform, expected):
    assert su.asset_matches(name, platform) is expected


def _tarball(path: Path, version: str, with_exe: bool = True) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        def add(name: str, text: str, mode: int = 0o644):
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = mode
            tf.addfile(info, io.BytesIO(data))

        if with_exe:
            add("FlamingoStitcher/FlamingoStitcher", f"#!/bin/sh\necho {version}\n", 0o755)
        add("FlamingoStitcher/_internal/version.txt", version)
    return path


@pytest.fixture
def installed(tmp_path):
    d = tmp_path / "apps" / "FlamingoStitcher"
    (d / "_internal").mkdir(parents=True)
    (d / "FlamingoStitcher").write_text("old")
    (d / "_internal" / "version.txt").write_text("0.14.1")
    return d


def test_an_update_swaps_in_the_new_copy_and_keeps_the_old_until_next_start(tmp_path, installed):
    exe = su.install_linux_bundle(_tarball(tmp_path / "u.tar.gz", "0.15.0"), installed)
    assert exe == installed / "FlamingoStitcher"
    assert (installed / "_internal" / "version.txt").read_text() == "0.15.0"
    assert os.access(exe, os.X_OK)
    olds = list(installed.parent.glob("FlamingoStitcher.old-*"))
    assert len(olds) == 1 and (olds[0] / "_internal" / "version.txt").read_text() == "0.14.1"
    assert not list(installed.parent.glob(".FlamingoStitcher.new-*"))
    su.remove_previous_installs(installed)
    assert not list(installed.parent.glob("FlamingoStitcher.old-*"))


def test_a_bad_download_leaves_the_running_copy_untouched(tmp_path, installed):
    with pytest.raises(RuntimeError, match="no FlamingoStitcher"):
        su.install_linux_bundle(_tarball(tmp_path / "u.tar.gz", "0.15.0", with_exe=False), installed)
    assert (installed / "_internal" / "version.txt").read_text() == "0.14.1"
    assert sorted(p.name for p in installed.parent.iterdir()) == ["FlamingoStitcher"]


def test_a_path_escaping_the_folder_is_refused(tmp_path, installed):
    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(evil, "w:gz") as tf:
        info = tarfile.TarInfo("../../escaped.txt")
        info.size = 1
        tf.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(Exception):
        su.install_linux_bundle(evil, installed)
    assert not (tmp_path / "escaped.txt").exists()
    assert (installed / "_internal" / "version.txt").read_text() == "0.14.1"
