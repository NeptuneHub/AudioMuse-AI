# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Cue points and the ending's shape inside the smart fade windows.

Main Features:
* An even click track gives no cue; a change of sound at a bar gives one there,
  snapped to its downbeat; a buildup gives the downbeat where it lands; a
  window that holds the song's start gives its first bar after the silence
* ends keeps the ending song's last strong boundary and the bars of whole
  phrases before it, at half its strength
* ending: linear-amplitude, linear-dB and fast-start fades are 'fade' with the
  second they start; a cold end, silence padding, a quiet steady passage, a
  reverb tail and a steady song are told apart; anti-phase stereo is not
  silent; the same audio 10 dB quieter gives the same answer
* crowd_tail and crowd_head: closing applause gives where the music stops and
  an opening one where it starts; a break, a decaying tail, music alone and a
  one-second burst give none
"""

import numpy as np
import pytest
from scipy.signal import lfilter

from tasks import smart_fade_cues as cues
from tasks import smart_fade_mix as mix

RATE = mix.RATE
BEAT = 0.5


def _clicks(seconds, level=0.5):
    audio = np.zeros(int(seconds * RATE), dtype=np.float32)
    burst = np.sin(2 * np.pi * 1000 * np.arange(int(0.03 * RATE)) / RATE).astype(np.float32)
    for at in np.arange(0.0, seconds - 0.05, BEAT):
        audio[int(at * RATE):int(at * RATE) + burst.size] += level * burst
    return audio


def _chord(seconds, notes, level=0.15):
    t = np.arange(int(seconds * RATE)) / RATE
    return (level * sum(np.sin(2 * np.pi * note * t) for note in notes)).astype(np.float32)


def _grid(seconds):
    beats = np.arange(0.0, seconds - 0.05, BEAT)
    return beats, beats[::4]


def test_an_even_click_track_gives_no_cue_and_a_change_of_sound_gives_one_on_its_downbeat():
    beats, downbeats = _grid(28.0)
    even = _clicks(28.0) + _chord(28.0, (220.0, 277.2))
    assert cues.boundaries(cues.features(even, RATE), beats, downbeats, BEAT, RATE) == []
    change = _clicks(28.0) + np.concatenate([_chord(14.0, (220.0, 277.2)), _chord(14.0, (311.1, 392.0, 466.2), 0.25)])
    found = cues.boundaries(cues.features(change, RATE), beats, downbeats, BEAT, RATE)
    assert found and abs(found[0][0] - 14.0) < 1e-6 and 0.0 < found[0][1] <= 1.0


def test_a_buildup_and_the_first_bar_after_the_silence_are_entries(monkeypatch):
    beats, downbeats = _grid(28.0)
    levels = np.concatenate([np.full(int(12.0 * RATE), 0.05), np.linspace(0.05, 0.2, int(4.0 * RATE)), np.full(int(12.0 * RATE), 0.6)])
    audio = (_clicks(28.0) + _chord(28.0, (220.0, 277.2))) * levels.astype(np.float32)
    found = cues.entries(cues.features(audio, RATE), beats, downbeats, BEAT, RATE, 0.0, 28.0, False)
    assert any(abs(at - 16.0) < 1e-6 for at, _strength in found)
    quiet_start = np.concatenate([np.zeros(int(3.0 * RATE), dtype=np.float32), (_clicks(25.0) + _chord(25.0, (220.0, 277.2)))])
    heard = cues.features(quiet_start, RATE)
    assert any(abs(at - 4.0) < 1e-6 for at, _strength in cues.entries(heard, beats, downbeats, BEAT, RATE, 0.0, 28.0, True))
    monkeypatch.setattr(cues, 'boundaries', lambda *args, **kwargs: [])
    assert cues.entries(heard, beats, downbeats, BEAT, RATE, 0.0, 28.0, True) == [(4.0, cues.FIRST_BAR_STRENGTH)]
    assert cues.entries(heard, beats, downbeats, BEAT, RATE, 0.0, 28.0, False) == []


def test_ends_keep_the_last_strong_boundary_and_whole_phrases_before_it():
    beats, downbeats = _grid(28.0)
    change = _clicks(28.0) + np.concatenate([_chord(24.0, (220.0, 277.2)), _chord(4.0, (311.1, 392.0, 466.2), 0.25)])
    found = cues.ends(cues.features(change, RATE), beats, downbeats, BEAT, RATE, 5.0, 28.0)
    last = max(found, key=lambda cue: cue[1])
    assert abs(last[0] - 24.0) < 1e-6
    phrase = cues.PHRASE_BARS * 4 * BEAT
    before = [strength for at, strength in found if abs(at - (24.0 - phrase)) < 1e-6]
    assert before and before[0] == pytest.approx(0.5 * last[1], abs=1e-3)


def _body():
    rng = np.random.default_rng(3)
    t = np.arange(30 * RATE) / RATE
    return t, (0.2 * rng.standard_normal(t.size) + 0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _loudness(audio):
    (shelf_b, shelf_a), (pass_b, pass_a) = mix.k_filters(RATE)
    weighted = lfilter(pass_b, pass_a, lfilter(shelf_b, shelf_a, np.atleast_2d(audio), axis=1), axis=1)
    return -0.691 + 10 * np.log10(np.square(weighted).mean(axis=1).sum())


def _endings():
    t, body = _body()
    ramp = np.clip((t - 18.0) / 10.0, 0.0, 1.0)
    shapes = {
        'linear amplitude': (1.0 - ramp, 26.0, 'fade'),
        'linear dB': (10 ** (-2.0 * np.clip(t - 18.0, 0.0, None) / 20), 26.0, 'fade'),
        'fast start': ((1.0 - ramp) ** 2, 26.0, 'fade'),
        'cold end': ((t < 25.0).astype(np.float32), 24.9, 'cold_end'),
        'silence padding': ((t < 20.0).astype(np.float32), 26.0, 'silence'),
        'quiet steady': (np.where(t < 15.0, 1.0, 10 ** (-15 / 20)), 26.0, 'quiet'),
        'reverb tail': (np.where(t < 24.0, 1.0, 0.25 * 10 ** (-8.0 * (t - 24.0) / 20)), 24.6, 'reverb_tail'),
        'steady': (np.ones(t.size), 26.0, 'steady'),
    }
    reference = _loudness(np.stack([body, body])[:, :18 * RATE])
    return body, reference, shapes


@pytest.mark.parametrize('name', ['linear amplitude', 'linear dB', 'fast start', 'cold end', 'silence padding', 'quiet steady',
                                  'reverb tail', 'steady'])
def test_each_kind_of_ending_is_told_apart_and_a_fade_gives_where_it_starts(name):
    body, reference, shapes = _endings()
    envelope, cut, kind = shapes[name]
    audio = np.stack([body * envelope, body * envelope])
    shape = cues.ending(audio, RATE, reference, cut)
    assert shape['kind'] == kind
    if kind == 'fade':
        assert 18.0 <= shape['fade_start'] <= 19.5
    else:
        assert shape['fade_start'] is None
    quieter = cues.ending(audio * 10 ** (-10 / 20), RATE, reference - 10.0, cut)
    assert quieter == shape


def test_anti_phase_stereo_is_measured_by_channel_power_not_a_mono_sum():
    body, reference, shapes = _endings()
    envelope, cut, _kind = shapes['linear dB']
    left = body * envelope
    assert cues.ending(np.stack([left, -left]), RATE, reference, cut)['kind'] == 'fade'
    assert cues.ending(np.stack([left, -left]).mean(axis=0, keepdims=True), RATE, reference, cut)['kind'] == 'silence'


def test_sustained_terminal_applause_is_distinct_from_a_break_and_a_quiet_musical_tail():
    rate = 16000
    points = np.arange(20 * rate) / rate
    music = 0.1 * (np.sin(2 * np.pi * 220 * points) + np.sin(2 * np.pi * 440 * points))
    applause = 0.04 * np.random.default_rng(42).standard_normal(points.size)
    ending = np.where(points < 12.0, music, applause)
    assert 11.6 <= cues.crowd_tail(ending, rate) <= 12.3
    assert cues.crowd_tail(np.where((points >= 8.0) & (points < 12.0), applause, music), rate) is None
    assert cues.crowd_tail(music * np.exp(-np.maximum(0.0, points - 12.0)), rate) is None


def test_an_applause_opening_gives_the_second_the_music_starts():
    rate = 16000
    points = np.arange(20 * rate) / rate
    music = 0.1 * (np.sin(2 * np.pi * 220 * points) + np.sin(2 * np.pi * 440 * points))
    applause = 0.04 * np.random.default_rng(7).standard_normal(points.size)
    assert 4.5 <= cues.crowd_head(np.where(points < 5.0, applause, music), rate) <= 5.5
    assert cues.crowd_head(music, rate) is None
    assert cues.crowd_head(np.where(points < 1.0, applause, music), rate) is None
