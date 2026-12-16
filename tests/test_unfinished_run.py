"""The next launch explains a run that stopped without finishing.

On 2026-12-10 Windows Update restarted the stitching PC at 21:29, seven hours
into a run; the log just stopped and the queue came back as Pending, so the
user saw nothing. The check reads when the computer last started and the
Windows event log, and either may be unavailable: every lookup failure must
still give a truthful (shorter) message, and the check must never raise.

Run: python -m pytest tests/test_unfinished_run.py -q
"""

from __future__ import annotations

import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from flamingo_stitcher import unfinished_run as ur

# Trimmed from the real 2026-12-10 log.
UNFINISHED_LOG = r"""2026-12-09 15:05:07,180 INFO flamingo_stitcher.gui.app: Flamingo Stitcher 0.14.1 (frozen) starting — Python 3.12.10 on Windows-11-10.0.26300-SP0 (pid 4242)
2026-12-09 15:05:07,180 INFO flamingo_stitcher.gui.app: Log file: C:\Users\lociuser\AppData\Roaming\FlamingoStitcher\logs\flamingo-stitcher_20261209_150507.log
2026-12-10 11:54:57,904 INFO flamingo_stitcher.pipeline: === Stitching Pipeline Start ===
2026-12-10 11:54:57,993 INFO flamingo_stitcher.pipeline: Input:  D:\CTLSM1\20261208_060102_AxolotlIshika
2026-12-10 11:54:58,087 INFO flamingo_stitcher.pipeline: Output drive (G:\stitching_output\20261208_060102_AxolotlIshika_stitched): 4517 GB free, need ~220.0 GB output
2026-12-10 14:28:31,733 INFO flamingo_stitcher.pipeline: Step 4: Fusing channel 2 (561 nm) (253 tiles) [streaming, one-shot tile preprocess → memmap]...
2026-12-10 16:17:10,961 INFO flamingo_stitcher.pipeline:   Fused output memmap: (1, 677, 19104, 9390) (226.2 GB) -> F:\.stitch_tmp\20261210-115458-19848-f2cd1c\fused.dat
2026-12-10 21:16:28,397 INFO flamingo_stitcher.pipeline:   Channel 2 (561 nm): region 15/32 fused in 23:27 (average 19:57 per region)
2026-12-10 21:28:33,397 INFO flamingo_stitcher.pipeline:   Channel 2 (561 nm): region 16/32 fused in 12:05 (average 19:28 per region)
"""

LAST_LINE = datetime(2026, 12, 10, 21, 28, 33)
BOOTED = datetime(2026, 12, 10, 21, 30, 9)

# The shape wevtutil prints for a Windows Update restart (User32 1074).
RESTART_XML = """<Events><Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'><System><Provider Name='User32'/><EventID Qualifiers='32768'>1074</EventID><TimeCreated SystemTime='{utc}'/></System><EventData><Data Name='param1'>C:\\WINDOWS\\servicing\\TrustedInstaller.exe (LOCI-STITCH)</Data><Data Name='param2'>LOCI-STITCH</Data><Data Name='param3'>Operating System: Upgrade (Planned)</Data><Data Name='param4'>0x80020003</Data><Data Name='param5'>restart</Data><Data Name='param6'></Data><Data Name='param7'>NT AUTHORITY\\SYSTEM</Data></EventData></Event></Events>"""


def _restart_xml(local: datetime) -> str:
    return RESTART_XML.format(utc=ur._utc(local).replace(".000Z", ".1234567Z"))


def _logs(tmp_path, *texts):
    """Write logs oldest first; returns the paths."""
    paths = []
    for i, text in enumerate(texts):
        p = tmp_path / f"flamingo-stitcher_2026121{i}_000000.log"
        p.write_text(text, encoding="utf-8")
        paths.append(p)
    return paths


# ---- reading the log -----------------------------------------------------

def test_parses_where_the_real_run_stopped(tmp_path):
    run = ur.parse_unfinished(UNFINISHED_LOG, tmp_path / "x.log")
    assert run.acquisition == "20261208_060102_AxolotlIshika"
    assert run.last_line == LAST_LINE
    assert run.step == "Step 4: Fusing channel 2 (561 nm) (253 tiles)"
    assert run.progress == "region 16 of 32"
    assert run.pid == 4242
    assert run.temp_dirs == [r"F:\.stitch_tmp\20261210-115458-19848-f2cd1c"]


@pytest.mark.parametrize("ending", [
    "=== Pipeline complete (streaming) in 77800.0s === Output: G:\\out",
    "Pipeline cancelled by user.",
    "Stitching pipeline error",
])
def test_a_run_that_wrote_an_ending_is_not_reported(tmp_path, ending):
    text = UNFINISHED_LOG + f"2026-12-10 21:30:00,000 INFO x: {ending}\n"
    assert ur.parse_unfinished(text, tmp_path / "x.log") is None


def test_skips_later_logs_with_no_run_and_the_current_log(tmp_path):
    opened_only = "2026-12-14 12:27:08,225 INFO a: Flamingo Stitcher starting\n"
    old, idle, current = _logs(tmp_path, UNFINISHED_LOG, opened_only, opened_only)
    run = ur.find_unfinished_run(tmp_path, current)
    assert run is not None and run.log_path == old


def test_a_finished_newer_run_hides_an_older_unfinished_one(tmp_path):
    finished = UNFINISHED_LOG + "2026-12-11 01:00:00,000 INFO x: === Pipeline complete in 1s ===\n"
    _logs(tmp_path, UNFINISHED_LOG, finished)
    assert ur.find_unfinished_run(tmp_path, None) is None


# ---- the Windows event log -----------------------------------------------

def test_reads_a_windows_update_restart_from_wevtutil_xml():
    restart_at = datetime(2026, 12, 10, 21, 29, 6)
    events = ur.parse_events_xml(_restart_xml(restart_at))
    assert [e.event_id for e in events] == [1074]
    assert events[0].time == restart_at
    assert ur._is_windows_update(events[0])


def _fake_run(returncode=0, stdout="<Events/>", raises=None):
    def run(cmd, **kwargs):
        if raises is not None:
            raise raises
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr="Access is denied.")
    return run


@pytest.mark.parametrize("runner", [
    _fake_run(returncode=5),                                    # access denied
    _fake_run(raises=FileNotFoundError("wevtutil")),            # no wevtutil
    _fake_run(raises=subprocess.TimeoutExpired("wevtutil", 20)),
    _fake_run(stdout="not xml"),
])
def test_an_unreadable_event_log_is_unknown_not_empty(runner):
    assert ur.windows_events("System", (1074,), LAST_LINE, BOOTED, runner=runner) is None


def test_no_matching_events_is_an_empty_list():
    assert ur.windows_events("System", (1074,), LAST_LINE, BOOTED, runner=_fake_run()) == []


# ---- the whole check: each lookup may fail -------------------------------

def _check(tmp_path, booted=BOOTED, running=False, events="restart", on_windows=True):
    _logs(tmp_path, UNFINISHED_LOG)

    def events_fn(channel, ids, start, end):
        if events == "restart":
            return ur.parse_events_xml(_restart_xml(datetime(2026, 12, 10, 21, 29, 6)))
        if events == "boom":
            raise RuntimeError("unexpected")
        return events

    return ur.check_last_run(
        tmp_path, None, boot_time_fn=lambda: booted, running_fn=lambda run: running,
        events_fn=events_fn, on_windows=on_windows,
    )


def test_windows_update_restart_is_named(tmp_path):
    text = _check(tmp_path)
    assert "20261208_060102_AxolotlIshika" in text
    assert "2026-12-10 21:28" in text and "region 16 of 32" in text
    assert "Windows Update restarted the computer at 2026-12-10 21:29" in text


def test_event_log_unreadable_still_says_the_computer_restarted(tmp_path):
    text = _check(tmp_path, events=None)
    assert "started again at 2026-12-10 21:30" in text
    assert "does not let the stitcher read the Windows event log" in text
    assert "Windows Update" not in text


def test_not_windows_says_the_computer_restarted(tmp_path):
    text = _check(tmp_path, on_windows=False)
    assert "started again at 2026-12-10 21:30" in text


def test_unknown_start_time_claims_no_cause(tmp_path):
    text = _check(tmp_path, booted=None, running=False)
    assert "cannot tell whether the computer restarted" in text


def test_no_restart_means_the_stitcher_itself_stopped(tmp_path):
    text = _check(tmp_path, booted=LAST_LINE - timedelta(days=3), events=[])
    assert "the stitcher itself stopped" in text


def test_still_running_or_unknown_without_a_restart_is_not_reported(tmp_path):
    early = LAST_LINE - timedelta(days=3)
    assert _check(tmp_path, booted=early, running=True) is None
    assert _check(tmp_path, booted=early, running=None) is None


def test_reported_once(tmp_path):
    assert _check(tmp_path) is not None
    assert ur.check_last_run(
        tmp_path, None, boot_time_fn=lambda: BOOTED, running_fn=lambda r: False,
        events_fn=lambda *a: [], on_windows=True,
    ) is None


def test_any_unexpected_failure_is_swallowed(tmp_path):
    assert _check(tmp_path, events="boom") is None


def test_leftover_temp_folder_listed_only_if_it_exists(tmp_path):
    run = ur.parse_unfinished(UNFINISHED_LOG, tmp_path / "x.log")
    text = ur.describe(run, BOOTED, [], [])
    assert "temporary files" not in text
    text = ur.describe(run, BOOTED, [], run.temp_dirs)
    assert r"F:\.stitch_tmp\20261210-115458-19848-f2cd1c" in text


def test_real_boot_time_and_process_checks_do_not_raise(tmp_path):
    ur.boot_time()
    run = ur.parse_unfinished(UNFINISHED_LOG, Path(tmp_path / "x.log"))
    assert ur.process_still_running(run) in (True, False, None)


def test_temp_folder_does_not_start_at_an_earlier_drive_on_the_line(tmp_path):
    text = UNFINISHED_LOG + (
        "2026-12-10 21:29:00,000 INFO x: Output drive (G:\\out): 4517 GB free, "
        "need ~1 GB + spill F:\\.stitch_tmp\\abc\n"
    )
    run = ur.parse_unfinished(text, tmp_path / "x.log")
    assert "F:\\.stitch_tmp\\abc" in run.temp_dirs
    assert not any(d.startswith("G:") for d in run.temp_dirs)


# ---- a cancel must reach the log file, or it reads as unfinished ----------

def test_cancel_inside_the_pipeline_is_written_to_the_log_file(monkeypatch, caplog):
    pytest.importorskip("PyQt5")
    from flamingo_stitcher import worker as worker_mod
    from flamingo_stitcher.pipeline import PipelineCancelled, StitchingConfig

    class Cancelling:
        def __init__(self, **kwargs):
            pass

        def run(self, **kwargs):
            raise PipelineCancelled()

    monkeypatch.setattr(worker_mod, "StitchingPipeline", Cancelling)
    w = worker_mod.StitchingWorker(
        config=StitchingConfig(), acq_dir=Path("."), output_dir=Path("."),
        channels=None, tiles=[],
    )
    w._cancelled = True
    with caplog.at_level("INFO"):
        w.run()
    file_lines = [r.getMessage() for r in caplog.records]
    assert any(end in m for m in file_lines for end in ur.RUN_ENDS), file_lines


def test_launch_check_shows_the_message_from_a_background_thread(tmp_path, monkeypatch):
    pytest.importorskip("PyQt5")
    import os
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication, QMainWindow, QMessageBox

    from flamingo_stitcher.gui import app as app_mod

    qapp = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ur, "check_last_run", lambda log_dir, current: "the run stopped")
    window = QMainWindow()
    app_mod._start_unfinished_run_check(window, tmp_path / "flamingo-stitcher_x.log")
    shown = []
    deadline = time.time() + 5
    while not shown and time.time() < deadline:
        qapp.processEvents()
        shown = [w for w in qapp.topLevelWidgets()
                 if isinstance(w, QMessageBox) and w.isVisible()]
    assert shown and shown[0].text() == "the run stopped"
    shown[0].close()
    window.deleteLater()


def test_startup_line_carries_the_process_id():
    import inspect

    from flamingo_stitcher.gui import app as app_mod

    assert "(pid %d)" in inspect.getsource(app_mod.main)
    line = "2026-12-16 09:00:00,000 INFO a: Flamingo Stitcher 0.14.2 starting — Python 3.12 on Windows (pid 77)"
    assert ur._PID.search(line).group(1) == "77"
