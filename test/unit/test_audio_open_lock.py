# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""One soundfile open at a time (tasks.audio_open_lock).

Main Features:
* Threads opening at once run soundfile's open one after another; wrapping
  twice keeps one lock; threads wrapping at once wrap once; a soundfile
  without _open is left alone
* MP3 files opened by three threads at once in fresh processes all open (on
  arm64 libsndfile's per-open CPU probe crashed such a process with SIGBUS)
"""

import os
import subprocess  # nosec B404
import sys
import textwrap
import threading
import time

import numpy as np
import pytest
import soundfile

from tasks import audio_open_lock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_threads_open_one_at_a_time_and_wrapping_twice_keeps_one_lock(monkeypatch):
    state = {'inside': 0, 'most': 0}
    guard = threading.Lock()

    def slow_open(self, *args, **kwargs):
        with guard:
            state['inside'] += 1
            state['most'] = max(state['most'], state['inside'])
        time.sleep(0.02)
        with guard:
            state['inside'] -= 1
        return args

    monkeypatch.setattr(soundfile.SoundFile, '_open', slow_open)
    audio_open_lock.serialize_opens()
    wrapped = soundfile.SoundFile._open
    audio_open_lock.serialize_opens()
    assert soundfile.SoundFile._open is wrapped and wrapped.__wrapped__ is slow_open
    threads = [threading.Thread(target=wrapped, args=(None, 'song.mp3')) for _ in range(4)]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    assert state['most'] == 1


def test_threads_wrapping_at_once_wrap_once_so_every_open_shares_one_lock(monkeypatch):
    def raw_open(self, *args, **kwargs):
        return args

    real_wraps = audio_open_lock.functools.wraps
    wrapped_count = []

    def slow_wraps(original):
        wrapped_count.append(original)
        time.sleep(0.05)
        return real_wraps(original)

    monkeypatch.setattr(soundfile.SoundFile, '_open', raw_open)
    monkeypatch.setattr(audio_open_lock.functools, 'wraps', slow_wraps)
    barrier = threading.Barrier(2)
    seen = []

    def wrap():
        barrier.wait()
        audio_open_lock.serialize_opens()
        seen.append(soundfile.SoundFile._open)

    threads = [threading.Thread(target=wrap) for _ in range(2)]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    assert wrapped_count == [raw_open]
    assert seen[0] is seen[1] is soundfile.SoundFile._open
    assert soundfile.SoundFile._open.__wrapped__ is raw_open


def test_a_soundfile_without_open_is_left_alone(monkeypatch):
    monkeypatch.delattr(soundfile.SoundFile, '_open')
    audio_open_lock.serialize_opens()
    assert not hasattr(soundfile.SoundFile, '_open')


@pytest.mark.skipif('MP3' not in soundfile.available_formats(), reason='this libsndfile has no MP3 support')
def test_threads_opening_mp3_files_at_once_do_not_crash_the_process(tmp_path):
    path = tmp_path / 'song.mp3'
    soundfile.write(str(path), np.zeros(44100, dtype=np.float32), 44100, format='MP3', subtype='MPEG_LAYER_III')
    script = textwrap.dedent("""
        import sys, threading
        import soundfile
        from tasks.audio_open_lock import serialize_opens

        serialize_opens()
        for _round in range(5):
            barrier = threading.Barrier(3)

            def opened():
                barrier.wait()
                with soundfile.SoundFile(sys.argv[1]) as handle:
                    handle.read(1024)
                soundfile.info(sys.argv[1])

            threads = [threading.Thread(target=opened) for _ in range(3)]
            [thread.start() for thread in threads]
            [thread.join() for thread in threads]
    """)
    for _process in range(4):
        done = subprocess.run([sys.executable, '-c', script, str(path)], capture_output=True, text=True,  # nosec B603
                              timeout=120, cwd=ROOT)
        assert done.returncode == 0, done.stderr
