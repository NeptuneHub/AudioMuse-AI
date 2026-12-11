# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""The yardstick of the live smart fade quality test, pinned on synthetic audio.

test/live/transition_quality plays a transition answer like the page and
measures it; the live test trusts those numbers to call one release better
than another. These cases build answers and songs whose right measure is
known (noise, sines, click tracks, chords) and check each measure moves the
way a listener would.

Main Features:
* an equal-power crossfade has no hole, a linear one the 3 dB hole, a gap
  between the faders dead air and a hole
* two full songs at once surge; a bass swap removes the bass clash
* two click tracks clash off the beat and at another tempo, never in step
* chords a tritone apart clash, the same chord does not
* contract_problems catches a continue_from the speed list does not reach
  and a fader that does not open
* with the Silero model and the sung e2e clips present, two voices clash only
  while both decks are prominent
"""

import glob
import os

import numpy as np
import pytest

from test.live import transition_quality as quality

RATE = quality.RATE
POINTS = 81
SHARE = np.linspace(0.0, 1.0, POINTS)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = os.path.join(ROOT, 'model', 'silero_vad.onnx')
SUNG = sorted(glob.glob(os.path.join(ROOT, 'test', 'e2e', 'library', 'H *', '*.mp3')))


def _noise(seed, seconds=60.0, level=0.1):
    return (np.random.default_rng(seed).standard_normal(int(seconds * RATE)) * level).astype(np.float32)


def _tones(freqs, seconds=60.0, level=0.05):
    t = np.arange(int(seconds * RATE)) / RATE
    return (sum(np.sin(2 * np.pi * f * t) for f in freqs) * level).astype(np.float32)


def _clicks(bpm=120.0, offset=0.0, seconds=60.0, seed=3):
    rng = np.random.default_rng(seed)
    out = rng.standard_normal(int(seconds * RATE)).astype(np.float32) * 0.01
    burst = (np.hanning(int(0.03 * RATE)) * rng.standard_normal(int(0.03 * RATE)) * 0.5).astype(np.float32)
    for at in np.arange(offset, seconds - 0.05, 60.0 / bpm):
        start = int(at * RATE)
        out[start:start + burst.size] += burst[:out.size - start]
    return out


def _answer(fade_from=None, fade_to=None, duration=8.0, to_speed=1.0, to_bass=None):
    flat = [0.0] * POINTS
    step = duration / (POINTS - 1)
    speed = [to_speed] * POINTS
    return {
        'type': 'crossfade', 'start': 30.0, 'duration': duration, 'middle': duration / 2.0, 'step': step,
        'filters': {'high_hz': 4000.0, 'mid_hz': 1000.0, 'mid_q': 0.5, 'bass_hz': 180.0},
        'from': {'gain': 1.0, 'speed': [1.0] * POINTS, 'high_db': flat, 'mid_db': flat, 'bass_db': flat,
                 'volume': [float(v) for v in (np.cos(np.pi / 2 * SHARE) if fade_from is None else fade_from)]},
        'to': {'gain': 1.0, 'start': 10.0, 'speed': speed, 'high_db': flat, 'mid_db': flat,
               'bass_db': flat if to_bass is None else [float(v) for v in to_bass], 'highpass_hz': None,
               'volume': [float(v) for v in (np.sin(np.pi / 2 * SHARE) if fade_to is None else fade_to)],
               'continue_from': 10.0 + quality.travelled(speed, step)},
        'info': {'loudness_from': -14.0, 'loudness_to': -14.0},
    }


def _measure(answer, first, second, vad=None):
    assert quality.contract_problems(answer) == []
    return quality.measure(quality.render(answer, (first, 0.0), (second, 0.0)), vad)


@pytest.fixture(scope='module')
def noises():
    return _noise(1), _noise(2)


def test_an_equal_power_crossfade_of_two_noises_keeps_the_level(noises):
    measures = _measure(_answer(), *noises)
    assert measures['hole_db'] < 0.5 and measures['surge_db'] < 0.5 and measures['abrupt_db'] < 0.5
    assert measures['dead_air_s'] == 0 and measures['idle_fade_s'] == 0


def test_a_linear_crossfade_of_two_noises_digs_the_three_db_hole(noises):
    measures = _measure(_answer(1.0 - SHARE, SHARE), *noises)
    assert 2.4 < measures['hole_db'] < 3.3


def test_a_gap_between_the_faders_is_dead_air_and_a_deep_hole(noises):
    fade_from = np.where(SHARE < 0.25, 1.0, 0.0)
    fade_to = np.where(SHARE > 0.75, 1.0, 0.0)
    measures = _measure(_answer(fade_from, fade_to), *noises)
    assert measures['dead_air_s'] > 3.0 and measures['hole_db'] > 20.0 and measures['abrupt_db'] > 20.0
    assert quality.badness(measures) > 50.0


def test_two_full_songs_at_once_surge_by_three_db(noises):
    measures = _measure(_answer(np.ones(POINTS), np.ones(POINTS)), *noises)
    assert 2.5 < measures['surge_db'] < 3.5


def test_a_bass_swap_removes_the_two_bass_lines():
    first, second = _tones([55.0], level=0.2) + _noise(4, level=0.02), _tones([62.0], level=0.2) + _noise(5, level=0.02)
    both = _measure(_answer(np.ones(POINTS), np.ones(POINTS)), first, second)
    cut = np.full(POINTS, -40.0)
    cut[-1] = 0.0
    swapped = _measure(_answer(np.ones(POINTS), np.ones(POINTS), to_bass=cut), first, second)
    assert both['bass_clash_s'] > 6.0 and swapped['bass_clash_s'] < 1.0


@pytest.mark.parametrize('other, clash', [
    (_clicks(), False),
    (_clicks(offset=0.25), True),
    (_clicks(bpm=133.0), True),
])
def test_two_rhythms_clash_unless_their_beats_land_together(other, clash):
    measures = _measure(_answer(np.ones(POINTS), np.ones(POINTS)), _clicks(), other)
    assert (measures['beat_clash_s'] >= 2.0) is clash


def test_chords_a_tritone_apart_clash_and_the_same_chord_does_not():
    chord = _tones([261.63, 329.63, 392.0, 523.25])
    tritone = _tones([369.99, 466.16, 277.18, 554.37])
    assert _measure(_answer(np.ones(POINTS), np.ones(POINTS)), chord, chord)['key_clash_s'] == 0
    assert _measure(_answer(np.ones(POINTS), np.ones(POINTS)), chord, tritone)['key_clash_s'] >= 2.0


def test_a_faster_deck_counts_its_pitch_shift(noises):
    measures = _measure(_answer(to_speed=1.05), *noises)
    assert 84.0 < measures['pitch_cents'] < 85.0


def test_the_contract_catches_a_wrong_continue_from_and_a_closed_fader():
    answer = _answer()
    answer['to']['continue_from'] += 1.0
    assert any('continue_from' in problem for problem in quality.contract_problems(answer))
    closed = _answer(fade_to=np.sin(np.pi / 2 * SHARE) * 0.5)
    assert any('fader' in problem for problem in quality.contract_problems(closed))


@pytest.mark.skipif(not os.path.isfile(MODEL) or not SUNG, reason='needs model/silero_vad.onnx and the sung e2e clips')
def test_a_voice_counts_as_a_clash_only_while_both_decks_are_prominent():
    import onnxruntime
    import soundfile

    vad = onnxruntime.InferenceSession(MODEL, providers=['CPUExecutionProvider'])
    clips = [quality.to_rate(*soundfile.read(path, dtype='float32', always_2d=True)) for path in SUNG]
    voice = max((clip for clip in clips if clip.size >= 50 * RATE),
                key=lambda clip: float(np.mean(quality.voice_probability(clip, vad) >= quality.VOICE_ON)))
    together = _measure(_answer(np.ones(POINTS), np.ones(POINTS)), voice, voice, vad)
    crossed = _measure(_answer(), voice, voice, vad)
    muted = _measure(_answer(np.ones(POINTS), np.zeros(POINTS) + np.where(SHARE == 1.0, 1.0, 0.0)), voice, voice, vad)
    assert together['vocal_clash_s'] >= 3.0
    assert together['vocal_clash_s'] > crossed['vocal_clash_s']
    assert muted['vocal_clash_s'] <= quality.MOMENTARY
