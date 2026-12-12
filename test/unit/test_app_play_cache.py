# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Temporary song folders owned by a process and swept when it is gone (app_play_cache).

Main Features:
* owned_folder puts the folder in the temp directory, named with this pid
* sweep_orphans removes the folders of a process that ended (a real one, so
  the platform's pid check runs), keeps this process's and a live process's,
  removes unnamed old-style folders only past LEGACY_SECONDS, and leaves any
  other folder alone
"""

import os
import subprocess  # nosec B404
import sys
import tempfile
import time

import pytest

import app_play_cache


@pytest.fixture
def temp_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    return tmp_path


def _ended_pid():
    child = subprocess.Popen([sys.executable, '-c', 'pass'])  # nosec B603
    child.wait()
    return child.pid


def test_an_owned_folder_is_in_the_temp_directory_and_named_with_this_pid(temp_dir):
    for prefix in app_play_cache.OWNED_PREFIXES:
        folder = app_play_cache.owned_folder(prefix)
        assert os.path.dirname(folder) == str(temp_dir)
        assert os.path.basename(folder).startswith(f'{prefix}{os.getpid()}-')
        assert app_play_cache._owner(os.path.basename(folder)) == os.getpid()


def test_the_folders_of_an_ended_process_go_and_a_live_process_keeps_its_own(temp_dir):
    dead = _ended_pid()
    gone = [temp_dir / f'{prefix}{dead}-abc_12' for prefix in app_play_cache.OWNED_PREFIXES]
    kept = [temp_dir / f'audiomuse_play-{os.getpid()}-x1', temp_dir / f'audiomuse_mix-{os.getppid()}-y2']
    for folder in gone + kept:
        (folder / 'song').mkdir(parents=True)
    assert app_play_cache.sweep_orphans() == len(gone)
    assert not any(folder.exists() for folder in gone)
    assert all(folder.exists() for folder in kept)


def test_old_style_folders_go_only_past_the_legacy_age_and_other_folders_stay(temp_dir):
    old = temp_dir / 'audiomuse_play_6_y3zhlg'
    fresh = temp_dir / 'audiomuse_mix_ab12cd34'
    other = temp_dir / 'someone_elses_folder'
    unnamed = temp_dir / 'audiomuse_play-notapid-z9'
    for folder in (old, fresh, other, unnamed):
        folder.mkdir()
    past = time.time() - app_play_cache.LEGACY_SECONDS - 60
    os.utime(old, (past, past))
    assert app_play_cache.sweep_orphans() == 1
    assert not old.exists()
    assert fresh.exists() and other.exists() and unnamed.exists()
