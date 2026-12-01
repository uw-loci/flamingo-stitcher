"""A corrupt or interrupted preferences file must not wipe saved settings.

Run: python -m pytest tests/test_preference_files.py -q
"""

from __future__ import annotations

import json
import logging

import pytest

from flamingo_stitcher import destripe_presets, orientation, scope_profiles
from flamingo_stitcher.preference_files import read_json, write_json


def test_a_corrupt_file_is_kept_and_reported(tmp_path, caplog):
    p = tmp_path / "x.json"
    p.write_text('{"n7": {"a": 1}')  # truncated
    with caplog.at_level(logging.WARNING):
        assert read_json(p, "things") is None
    assert not p.exists()
    kept = list(tmp_path.glob("x.json.corrupt-*"))
    assert len(kept) == 1 and kept[0].read_text() == '{"n7": {"a": 1}'
    assert "not valid JSON" in caplog.text and str(kept[0]) in caplog.text


def test_an_absent_file_is_none_without_a_warning(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        assert read_json(tmp_path / "none.json", "things") is None
    assert not caplog.records


def test_write_replaces_in_one_step_and_leaves_no_temp_file(tmp_path):
    p = tmp_path / "sub" / "x.json"
    write_json(p, {"b": 1, "a": 2}, "things")
    assert json.loads(p.read_text()) == {"a": 2, "b": 1}
    write_json(p, {"c": 3}, "things")
    assert json.loads(p.read_text()) == {"c": 3}
    assert [f.name for f in p.parent.iterdir()] == ["x.json"]


def test_a_failed_write_keeps_the_old_file(tmp_path):
    p = tmp_path / "x.json"
    write_json(p, {"keep": True}, "things")
    with pytest.raises(TypeError):
        write_json(p, {"bad": object()}, "things")
    assert json.loads(p.read_text()) == {"keep": True}
    assert [f.name for f in tmp_path.iterdir()] == ["x.json"]


def test_saving_one_orientation_does_not_wipe_the_others_when_the_file_is_corrupt(tmp_path, monkeypatch):
    p = tmp_path / "orientation_presets.json"
    monkeypatch.setattr(orientation, "_user_presets_path", lambda: p)
    orientation.save_microscope_orientation("n7", "flip_x", False, True)
    good = p.read_text()
    p.write_text(good[: len(good) // 2])  # an interrupted write
    orientation.save_microscope_orientation("liara", "identity", False, False)
    assert list(tmp_path.glob("orientation_presets.json.corrupt-*"))  # the old data survives
    assert set(json.loads(p.read_text())) == {"liara"}


def test_destripe_and_profile_stores_use_the_same_protection(tmp_path, monkeypatch):
    dp = tmp_path / "destripe_presets.json"
    monkeypatch.setattr(destripe_presets, "_presets_path", lambda: dp)
    assert destripe_presets.save_destripe_preset("n7", {"sigma": 1}, "auto")
    dp.write_text("{")
    assert destripe_presets.load_destripe_preset("n7") is None
    assert list(tmp_path.glob("destripe_presets.json.corrupt-*"))

    pp = tmp_path / "profiles.json"
    monkeypatch.setattr(scope_profiles, "profiles_path", lambda: pp)
    pp.write_text("[")
    assert scope_profiles._read_all() == {}
    assert list(tmp_path.glob("profiles.json.corrupt-*"))
