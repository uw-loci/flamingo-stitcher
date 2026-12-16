"""Whether Windows is waiting to restart the computer to finish updates.

A pending restart can happen on its own in the middle of a long stitch, which
ends the run without any error in the log. The registry keys below exist only
while such a restart is pending, and any user can read them.
"""

from __future__ import annotations

import logging
import sys
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)

# (key under HKEY_LOCAL_MACHINE, what it means for the user)
PENDING_RESTART_KEYS = (
    (
        r"SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate\Auto Update\RebootRequired",
        "Windows Update installed updates that need a restart",
    ),
    (
        r"SOFTWARE\Microsoft\Windows\CurrentVersion\Component Based Servicing\RebootPending",
        "Windows installed system components that need a restart",
    ),
)


def _hklm_key_exists(path: str) -> bool:
    """True if ``HKEY_LOCAL_MACHINE\\<path>`` exists (64-bit registry view)."""
    import winreg

    try:
        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, path, 0,
            winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
        )
    except FileNotFoundError:
        return False
    winreg.CloseKey(key)
    return True


def pending_restart_reasons(
    key_exists: Optional[Callable[[str], bool]] = None,
) -> Optional[List[str]]:
    """Why Windows is waiting to restart, if it is.

    Args:
        key_exists: registry lookup, replaced in tests. Defaults to reading
            HKEY_LOCAL_MACHINE.

    Returns:
        One sentence per reason; an empty list when no restart is pending or
        the computer is not running Windows; None when the check failed.
    """
    if key_exists is None:
        if sys.platform != "win32":
            return []
        key_exists = _hklm_key_exists
    reasons = []
    try:
        for path, reason in PENDING_RESTART_KEYS:
            if key_exists(path):
                reasons.append(reason)
    except Exception as e:  # noqa: BLE001 - an unknown answer must not block a run
        logger.warning(f"Could not check whether Windows is waiting to restart: {e}")
        return None
    return reasons
