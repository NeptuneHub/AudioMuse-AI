# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""The classic crossfade on real audio files, through the real loader and levels.

Main Features:
* The outgoing song ends where its music ends: trailing silence and closing
  applause are cut, a quiet but audible tail is kept, never past the
  requested end
* The next song comes in where its music starts: leading silence and an
  opening applause are skipped, never before the requested start
* The plan is the plain crossfade ending at the music end, entering at the
  music start, the saved length kept within 1 to 12 seconds and marked
  classic_crossfade
* Rendered with every transition off it is a crossfade at native speed with
  flat filters
"""

import numpy as np
import pytest
import soundfile

import config
from tasks import smart_fade_classic as classic
from tasks import smart_fade_levels as levels
from tasks import smart_fade_mix as mix

RATE = 44100


def _music(seconds, level=1.0):
    points = np.arange(int(seconds * RATE)) / RATE
    return level * 0.1 * (np.sin(2 * np.pi * 220 * points) + np.sin(2 * np.pi * 440 * points))


def _applause(seconds, seed):
    return 0.04 * np.random.default_rng(seed).standard_normal(int(seconds * RATE))


def _silence(seconds):
    return np.zeros(int(seconds * RATE))


def _song(tmp_path, name, *parts):
    path = str(tmp_path / f'{name}.wav')
    soundfile.write(path, np.concatenate(parts).astype(np.float32), RATE)
    return path


def _end(path, limit):
    return classic.music_end(path, mix._levels(path), limit)


def _start(path, begin):
    return classic.music_start(path, mix._levels(path), begin)


def test_the_outgoing_song_ends_where_its_music_ends(tmp_path):
    silent = _song(tmp_path, 'silent', _music(20.0), _silence(6.0))
    assert 20.0 <= _end(silent, 26.0) <= 20.5
    assert 14.5 <= _end(silent, 15.0) <= 15.0
    crowd = _song(tmp_path, 'crowd', _music(20.0), _applause(8.0, 42))
    assert 19.4 <= _end(crowd, 28.0) <= 20.3
    quiet = _song(tmp_path, 'quiet', _music(20.0), _music(5.0, 10 ** (-30 / 20)), _silence(3.0))
    assert 25.0 <= _end(quiet, 28.0) <= 25.5


def test_the_next_song_comes_in_where_its_music_starts(tmp_path):
    silent = _song(tmp_path, 'silent', _silence(4.0), _music(20.0))
    assert 3.6 <= _start(silent, 0.0) <= 4.0
    assert _start(silent, 10.0) == 10.0
    crowd = _song(tmp_path, 'crowd', _silence(2.0), _applause(5.0, 7), _music(20.0))
    assert 6.5 <= _start(crowd, 0.0) <= 7.5


@pytest.mark.parametrize('length, played', [(6.0, 6.0), (30.0, 12.0), (0.2, 1.0)])
def test_the_plan_crosses_where_the_music_meets_for_the_saved_length(tmp_path, monkeypatch, length, played):
    monkeypatch.setattr(config, 'SMART_FADE_CLASSIC_CROSSFADE_SECONDS', length)
    ending = _song(tmp_path, 'ending', _music(30.0), _silence(5.0))
    starting = _song(tmp_path, 'starting', _silence(4.0), _music(30.0))
    plan = classic.plan(ending, 35.0, starting, 0.0)
    assert plan['style'] == 'fade' and plan['stretch'] == 1.0 and plan['beat_seconds'] is None
    assert plan['beat_rejection'] == classic.NAME == 'classic_crossfade'
    assert plan['mix_seconds'] == pytest.approx(played)
    assert 30.0 <= plan['mix_at'] + plan['mix_seconds'] <= 30.5
    assert 3.6 <= plan['in_at'] <= 4.0
    assert plan['resume_at'] == pytest.approx(plan['in_at'] + played)
    early = classic.plan(ending, 20.0, starting, 10.0)
    assert 19.5 <= early['mix_at'] + early['mix_seconds'] <= 20.0 and early['in_at'] == 10.0


def test_rendered_with_every_transition_off_it_is_a_plain_crossfade(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'SMART_FADE_CLASSIC_CROSSFADE_SECONDS', 6.0)
    ending = _song(tmp_path, 'ending', _music(30.0), _silence(5.0))
    starting = _song(tmp_path, 'starting', _silence(4.0), _music(30.0, 0.8))
    plan = classic.plan(ending, 35.0, starting, 0.0)
    with mix.switched_on(()):
        answer = levels.transition(ending, starting, plan)
    assert answer['type'] == 'crossfade' and answer['info']['beat_rejection'] == 'classic_crossfade'
    assert answer['start'] == pytest.approx(plan['mix_at']) and answer['duration'] == pytest.approx(6.0)
    assert answer['to']['start'] == pytest.approx(plan['in_at'])
    for side in ('from', 'to'):
        assert set(answer[side]['speed']) == {1.0}
        assert all(set(answer[side][key]) == {0.0} for key in ('high_db', 'mid_db', 'bass_db'))
    assert answer['to']['highpass_hz'] is None
    assert answer['from']['volume'][0] > answer['from']['volume'][-1]
    assert answer['to']['volume'][0] < answer['to']['volume'][-1]
