"""Explain, on the next launch, a stitching run that stopped without finishing.

A run that ends normally writes "Pipeline complete", "Pipeline cancelled by
user" or "Stitching pipeline error" to the app's log file. A log whose last run
has none of these was ended from outside: the computer restarted or shut down,
or the program itself crashed or was closed.

The evidence comes from three sources, and any of them may be unavailable:
when the computer last started (``psutil``), the Windows event log (read with
``wevtutil``, which some computers do not allow), and whether the program that
wrote the log is still running. Each lookup returns None when it cannot answer,
and the message then says only what is known. Nothing here raises.
"""

from __future__ import annotations

import logging
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)

LOG_GLOB = "flamingo-stitcher_*.log"
REPORTED_FILE = "unfinished_runs_reported.txt"

RUN_START = "=== Stitching Pipeline Start ==="
RUN_ENDS = (
    "=== Pipeline complete",
    "Pipeline cancelled by user",
    "Stitching pipeline error",
)

_STAMP = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ ")
_PID = re.compile(r" starting .*\(pid (\d+)\)")
_INPUT = re.compile(r"Input:\s+(.+?)\s*$")
_STEP = re.compile(r"(Step \d+: .+?)(?:\s+\[|\.\.\.|$)")
_PROGRESS = (
    re.compile(r"region (\d+)/(\d+) fused"),
    re.compile(r"Tile (\d+)/(\d+):"),
)
_TEMP_DIR = (
    re.compile(r"([A-Za-z]:\\[^\r\n:]*?\.stitch_tmp\\[^\\\s]+)"),
    re.compile(r"(/[^\s]*?/\.stitch_tmp/[^/\s]+)"),
)

# Programs that restart the computer for Windows Update (lowercase).
_WINDOWS_UPDATE_PROCESSES = (
    "trustedinstaller", "mousocoreworker", "usoclient", "wuauclt",
    "musnotification", "updateorchestrator", "wuaueng", "sihclient",
)

_EVENT_NS = {"e": "http://schemas.microsoft.com/win/2004/08/events/event"}


@dataclass
class UnfinishedRun:
    """The last run in a log file, which never wrote an ending."""

    log_path: Path
    acquisition: str
    log_started: Optional[datetime]
    last_line: datetime
    step: Optional[str] = None
    progress: Optional[str] = None
    pid: Optional[int] = None
    temp_dirs: List[str] = field(default_factory=list)


@dataclass
class WindowsEvent:
    """One entry from the Windows event log."""

    event_id: int
    time: datetime  # local time
    provider: str
    data: List[str]


def _stamp(line: str) -> Optional[datetime]:
    m = _STAMP.match(line)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def parse_unfinished(text: str, log_path: Path) -> Optional[UnfinishedRun]:
    """The last run in a log's text if it has no ending, else None."""
    lines = text.splitlines()
    starts = [i for i, ln in enumerate(lines) if RUN_START in ln]
    if not starts:
        return None
    section = lines[starts[-1]:]
    if any(end in ln for ln in section for end in RUN_ENDS):
        return None

    last_line = None
    for ln in reversed(section):
        last_line = _stamp(ln)
        if last_line:
            break
    if last_line is None:
        return None

    log_started = next((t for t in (_stamp(ln) for ln in lines[:5]) if t), None)
    pid = None
    for ln in lines[:5]:
        m = _PID.search(ln)
        if m:
            pid = int(m.group(1))
            break

    acquisition = "unknown acquisition"
    step = progress = None
    temp_dirs: List[str] = []
    for ln in section:
        m = _INPUT.search(ln)
        if m and acquisition == "unknown acquisition":
            acquisition = re.split(r"[\\/]", m.group(1).rstrip("\\/"))[-1]
        m = _STEP.search(ln)
        if m:
            step, progress = m.group(1).strip(), None
        for pattern in _PROGRESS:
            m = pattern.search(ln)
            if m:
                noun = "region" if "region" in pattern.pattern else "tile"
                progress = f"{noun} {m.group(1)} of {m.group(2)}"
        for pattern in _TEMP_DIR:
            for m in pattern.finditer(ln):
                if m.group(1) not in temp_dirs:
                    temp_dirs.append(m.group(1))

    return UnfinishedRun(
        log_path=log_path, acquisition=acquisition, log_started=log_started,
        last_line=last_line, step=step, progress=progress, pid=pid,
        temp_dirs=temp_dirs,
    )


def _read_reported(log_dir: Path) -> set:
    try:
        return set((log_dir / REPORTED_FILE).read_text(encoding="utf-8").split())
    except OSError:
        return set()


def _mark_reported(log_dir: Path, name: str) -> None:
    try:
        with open(log_dir / REPORTED_FILE, "a", encoding="utf-8") as f:
            f.write(name + "\n")
    except OSError as e:
        logger.warning(f"Could not record that {name} was reported: {e}")


def find_unfinished_run(log_dir: Path, current_log: Optional[Path]) -> Optional[UnfinishedRun]:
    """The newest earlier log that ran a stitch, if that run never ended.

    Logs with no run (the app opened and closed) are skipped; a log already
    reported is not reported again.
    """
    try:
        logs = sorted(Path(log_dir).glob(LOG_GLOB), reverse=True)
    except OSError:
        return None
    reported = _read_reported(Path(log_dir))
    current = Path(current_log).name if current_log else None
    for path in logs:
        if path.name == current:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if RUN_START not in text:
            continue
        if path.name in reported:
            return None
        return parse_unfinished(text, path)
    return None


def boot_time() -> Optional[datetime]:
    """When the computer last started (local time), or None if unknown."""
    try:
        import psutil

        return datetime.fromtimestamp(psutil.boot_time())
    except Exception as e:  # noqa: BLE001
        logger.info(f"Could not read when this computer started: {e}")
        return None


def process_still_running(run: UnfinishedRun) -> Optional[bool]:
    """Whether the program that wrote the log is still running.

    Returns None when it cannot tell (no process id in the log, or psutil is
    unavailable).
    """
    if run.pid is None or run.log_started is None:
        return None
    try:
        import psutil

        if not psutil.pid_exists(run.pid):
            return False
        created = datetime.fromtimestamp(psutil.Process(run.pid).create_time())
        # A different program can reuse the id; ours started just before
        # writing the log's first line.
        return abs((created - run.log_started).total_seconds()) < 300
    except Exception as e:  # noqa: BLE001
        logger.info(f"Could not check whether process {run.pid} is running: {e}")
        return None


def _utc(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def parse_events_xml(xml_text: str) -> List[WindowsEvent]:
    """Events from ``wevtutil qe ... /f:xml /e:Events`` output."""
    events = []
    root = ET.fromstring(xml_text)
    for ev in root.findall("e:Event", _EVENT_NS):
        system = ev.find("e:System", _EVENT_NS)
        if system is None:
            continue
        eid = system.find("e:EventID", _EVENT_NS)
        created = system.find("e:TimeCreated", _EVENT_NS)
        provider = system.find("e:Provider", _EVENT_NS)
        if eid is None or created is None:
            continue
        raw = created.get("SystemTime", "")[:19]
        try:
            when = datetime.strptime(raw, "%Y-%m-%dT%H:%M:%S").replace(
                tzinfo=timezone.utc).astimezone().replace(tzinfo=None)
        except ValueError:
            continue
        data = [d.text or "" for d in ev.findall("e:EventData/e:Data", _EVENT_NS)]
        events.append(WindowsEvent(
            event_id=int(eid.text), time=when,
            provider=provider.get("Name", "") if provider is not None else "",
            data=data,
        ))
    return sorted(events, key=lambda e: e.time)


def windows_events(
    channel: str,
    event_ids: tuple,
    start: datetime,
    end: datetime,
    runner: Callable = subprocess.run,
) -> Optional[List[WindowsEvent]]:
    """Events with these ids between two local times, or None if unreadable.

    Args:
        channel: "System" or "Application".
        event_ids: ids to return.
        start, end: local times.
        runner: ``subprocess.run``, replaced in tests.
    """
    ids = " or ".join(f"EventID={i}" for i in event_ids)
    query = (
        f"*[System[({ids}) and TimeCreated[@SystemTime>='{_utc(start)}' "
        f"and @SystemTime<='{_utc(end)}']]]"
    )
    try:
        result = runner(
            ["wevtutil", "qe", channel, f"/q:{query}", "/f:xml", "/e:Events"],
            capture_output=True, text=True, timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0:
            logger.info(
                f"Could not read the Windows {channel} event log "
                f"(wevtutil exit {result.returncode}): {(result.stderr or '').strip()}"
            )
            return None
        return parse_events_xml(result.stdout)
    except Exception as e:  # noqa: BLE001 - missing tool, timeout, bad XML
        logger.info(f"Could not read the Windows {channel} event log: {e}")
        return None


def _is_windows_update(event: WindowsEvent) -> bool:
    requester = (event.data[0] if event.data else "").lower()
    return any(name in requester for name in _WINDOWS_UPDATE_PROCESSES)


def _when(t: datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M")


def describe(
    run: UnfinishedRun,
    booted: Optional[datetime],
    events: Optional[List[WindowsEvent]],
    temp_dirs_on_disk: List[str],
) -> str:
    """The message for the user. ``events`` is None when the log was unreadable."""
    where = ""
    if run.step:
        where = f", during {run.step}"
        if run.progress:
            where += f" ({run.progress})"
    lines = [
        f"The last stitching run did not finish: {run.acquisition}.",
        f"Its log stops at {_when(run.last_line)}{where}.",
        "",
    ]
    restarted = booted is not None and booted > run.last_line
    if restarted:
        stop = next((e for e in events or [] if e.event_id == 1074), None)
        crash = next((e for e in events or [] if e.event_id in (6008, 41)), None)
        if stop is not None and _is_windows_update(stop):
            lines.append(
                f"Windows Update restarted the computer at {_when(stop.time)}. "
                "Before a long run, pause updates (Settings > Windows Update > "
                "Pause updates) so this does not happen again."
            )
        elif stop is not None:
            requester = stop.data[0] if stop.data else "A program"
            kind = stop.data[4] if len(stop.data) > 4 and stop.data[4] else "restart"
            reason = stop.data[2] if len(stop.data) > 2 and stop.data[2] else ""
            lines.append(
                f"{requester} asked Windows to {kind} the computer at "
                f"{_when(stop.time)}" + (f" ({reason})." if reason else ".")
            )
        elif crash is not None:
            lines.append(
                "The computer shut down unexpectedly (for example a power cut "
                f"or a system crash) and started again at {_when(booted)}."
            )
        elif events is None:
            lines.append(
                f"The computer restarted; it started again at {_when(booted)}. "
                "This computer does not let the stitcher read the Windows event "
                "log, so it cannot say why."
            )
        else:
            lines.append(
                f"The computer restarted; it started again at {_when(booted)}. "
                "Windows did not record why."
            )
    elif booted is not None:
        crash = next((e for e in events or [] if e.event_id == 1000), None)
        if crash is not None:
            lines.append(
                f"The computer kept running, and Windows recorded a crash of "
                f"the stitcher at {_when(crash.time)}."
            )
        else:
            lines.append(
                "The computer kept running, so the stitcher itself stopped: it "
                "crashed, or it was closed (for example from Task Manager)."
            )
    else:
        lines.append("The stitcher cannot tell whether the computer restarted.")

    if temp_dirs_on_disk:
        lines += [
            "",
            "Its temporary files are still on disk. A new run does not reuse "
            "them, so they can be deleted to free space:",
        ] + [f"  {d}" for d in temp_dirs_on_disk]
    lines += ["", "To stitch it, add the acquisition to the queue and run it again."]
    return "\n".join(lines)


def check_last_run(
    log_dir: Path,
    current_log: Optional[Path],
    *,
    boot_time_fn: Callable[[], Optional[datetime]] = boot_time,
    running_fn: Callable[[UnfinishedRun], Optional[bool]] = process_still_running,
    events_fn: Callable = windows_events,
    on_windows: Optional[bool] = None,
) -> Optional[str]:
    """The message about an unfinished earlier run, or None. Never raises.

    A run is reported once. A run whose program may still be running (and the
    computer has not restarted since) is not reported.
    """
    try:
        run = find_unfinished_run(Path(log_dir), current_log)
        if run is None:
            return None
        booted = boot_time_fn()
        restarted = booted is not None and booted > run.last_line
        if not restarted and running_fn(run) is not False:
            return None

        if on_windows is None:
            on_windows = sys.platform == "win32"
        events = None
        if on_windows:
            if restarted:
                events = events_fn(
                    "System", (1074, 6008, 41),
                    run.last_line - timedelta(minutes=1),
                    booted + timedelta(minutes=5),
                )
            else:
                found = events_fn(
                    "Application", (1000,),
                    run.last_line - timedelta(minutes=1),
                    run.last_line + timedelta(minutes=30),
                )
                if found is not None:
                    events = [
                        e for e in found
                        if any("flamingo" in d.lower() for d in e.data)
                    ]

        on_disk = []
        for d in run.temp_dirs:
            try:
                if Path(d).is_dir():
                    on_disk.append(d)
            except OSError:
                pass

        text = describe(run, booted, events, on_disk)
        logger.warning("Previous run did not finish:\n" + text)
        _mark_reported(Path(log_dir), run.log_path.name)
        return text
    except Exception:  # noqa: BLE001 - a launch must never fail because of this
        logger.exception("Could not check whether the previous run finished")
        return None
