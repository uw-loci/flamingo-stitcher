"""Pick the release download for this platform, and update a Linux install in place.

Windows updates by running the downloaded installer. The Linux release is a
tarball holding one ``FlamingoStitcher/`` folder; updating unpacks it beside the
running copy and swaps the two folders. A running program keeps the files it
has open, so the swap is safe while it runs; the new copy starts on relaunch.
"""

from __future__ import annotations

import os
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Optional

APP_DIR_NAME = "FlamingoStitcher"
WINDOWS_ASSET_PREFIX = "FlamingoStitcher-Setup"
LINUX_ASSET_SUFFIX = "-linux-x86_64.tar.gz"
_OLD_MARK = ".old-"


def asset_matches(name: str, platform: Optional[str] = None) -> bool:
    """Whether a release asset is the download for ``platform`` (default: this one)."""
    platform = platform or sys.platform
    if platform == "win32":
        return name.startswith(WINDOWS_ASSET_PREFIX) and name.endswith(".exe")
    if platform.startswith("linux"):
        return name.startswith(APP_DIR_NAME + "-") and name.endswith(LINUX_ASSET_SUFFIX)
    return False


def frozen_install_dir() -> Optional[Path]:
    """The folder of a packaged (frozen) build, or None when run from Python."""
    if not getattr(sys, "frozen", False):
        return None
    return Path(sys.executable).resolve().parent


def can_update_linux_in_place(install_dir: Optional[Path]) -> bool:
    """A packaged Linux build whose folder (and its parent) this user can write."""
    if install_dir is None or not sys.platform.startswith("linux"):
        return False
    return os.access(install_dir, os.W_OK) and os.access(install_dir.parent, os.W_OK)


def install_linux_bundle(tarball: Path, install_dir: Path) -> Path:
    """Replace ``install_dir`` with the ``FlamingoStitcher/`` folder in ``tarball``.

    The previous copy is kept as ``<install_dir>.old-<time>`` until
    :func:`remove_previous_installs` runs on the next start. On any failure the
    running copy is put back and the error re-raised.

    :returns: the path of the new executable.
    """
    install_dir = Path(install_dir)
    parent = install_dir.parent
    staging = parent / f".{install_dir.name}.new-{int(time.time())}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    try:
        with tarfile.open(tarball, "r:gz") as tf:
            tf.extractall(staging, filter="data")
        new_dir = staging / APP_DIR_NAME
        new_exe = new_dir / APP_DIR_NAME
        if not new_exe.is_file():
            raise RuntimeError(f"The download has no {APP_DIR_NAME}/{APP_DIR_NAME} program.")
        old_dir = parent / f"{install_dir.name}{_OLD_MARK}{int(time.time())}"
        os.rename(install_dir, old_dir)
        try:
            os.rename(new_dir, install_dir)
        except Exception:
            os.rename(old_dir, install_dir)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return install_dir / APP_DIR_NAME


def remove_previous_installs(install_dir: Optional[Path]) -> None:
    """Delete copies an earlier update left beside ``install_dir``."""
    if install_dir is None:
        return
    for old in install_dir.parent.glob(f"{install_dir.name}{_OLD_MARK}*"):
        shutil.rmtree(old, ignore_errors=True)
