"""Read and write the per-user JSON files under ``~/.flamingo_stitcher``.

Those files hold what a user typed in once and expects to keep: per-microscope
stitching profiles, saved tile orientations and destripe settings. Two things
used to lose them silently:

* A file that failed to parse was read as ``{}`` (logged at DEBUG), and the next
  save wrote only the new entry over it, so every earlier entry was gone.
* Files were written in place, so an interrupted write left a truncated file,
  which is exactly the unparsable case above.

``read_json`` keeps an unparsable file under a ``.corrupt`` name and says so at
WARNING before ignoring it, so a later save cannot overwrite it. ``write_json``
writes a temporary file beside the target and replaces the target in one step.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def read_json(path: Path, what: str) -> Optional[Any]:
    """The parsed file, or None if it is absent or cannot be used.

    ``what`` names the file for people ("scope profiles"). A file that is not
    valid JSON is moved to ``<name>.corrupt-<timestamp>`` rather than left in
    place to be overwritten.
    """
    path = Path(path)
    try:
        if not path.is_file():
            return None
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        logger.warning("Could not read %s (%s): %s", what, path, e)
        return None
    try:
        return json.loads(text)
    except ValueError as e:
        kept = path.with_name(f"{path.name}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}")
        try:
            os.replace(path, kept)
            where = f"kept as {kept}"
        except OSError:
            where = "left in place"
        logger.warning(
            "Your saved %s are not valid JSON (%s) and were ignored; the file was %s.",
            what, e, where,
        )
        return None


def write_json(path: Path, data: Any, what: str) -> None:
    """Write ``data`` as indented JSON, replacing ``path`` only when complete.

    Raises ``OSError`` on failure; callers decide whether that is fatal.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
