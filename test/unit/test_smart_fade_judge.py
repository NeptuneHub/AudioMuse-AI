# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""The audible judge of smart fade: it keeps the candidate answer that sounds best.

tasks/smart_fade_judge plays each candidate like the page and weighs its
measures into one badness; these cases check what it keeps and that judging
several answers gives the numbers of judging each alone.

Main Features:
* the lowest badness wins, a tie keeps the planned (first) answer, and the
  fader pair a render did not keep (other_volume) is heard as one more answer
  and never reaches the caller; a render heard while others render is not
  heard again
* another fader pair that breaks the answer contract is not heard; a single
  answer is not judged at all
* when hearing fails the planned answer stays and the failure is logged; a
  candidate that cannot be heard is left out and the others are judged
* without the voice model every candidate is heard without voice measures
* answers of one window share its decks: judged together or in calls that
  share a memo, every answer measures as it does alone and as the live test's
  render and measure; nearby answers share each song's decoded piece
* a request that ends waits for the judge work still running
"""

import logging
import math
import threading
import time

import numpy as np
import pytest
import soundfile

from tasks import smart_fade_judge as judge
from tasks import smart_fade_voice as voice

POINTS = 41


def _answer(start, fall=None, rise=None, entry=2.0):
    share = np.linspace(0.0, 1.0, POINTS)
    fall = np.cos(np.pi / 2 * share) if fall is None else np.asarray(fall)
    rise = np.sin(np.pi / 2 * share) if rise is None else np.asarray(rise)
    flat = [0.0] * POINTS
    return {
        'type': 'crossfade', 'start': start, 'duration': 4.0, 'middle': 2.0, 'step': 4.0 / (POINTS - 1),
        'filters': {'high_hz': 4000.0, 'mid_hz': 1000.0, 'mid_q': 0.7, 'bass_hz': 200.0},
        'from': {'gain': 1.0, 'speed': [1.0] * POINTS, 'volume': [round(float(v), 4) for v in fall],
                 'high_db': flat, 'mid_db': flat, 'bass_db': flat},
        'to': {'gain': 1.0, 'start': entry, 'speed': [1.0] * POINTS, 'volume': [round(float(v), 4) for v in rise],
               'high_db': flat, 'mid_db': flat, 'bass_db': flat, 'highpass_hz': None, 'continue_from': entry + 4.0},
        'info': {'loudness_from': -14.0, 'loudness_to': -14.0},
    }


def _linear():
    share = np.linspace(0.0, 1.0, POINTS)
    return {'from': [round(float(v), 4) for v in 1.0 - share], 'to': [round(float(v), 4) for v in share]}


def _scored(badness, middle):
    def heard(paths, answer, vad_session, memo):
        return badness[(answer['start'], answer['from']['volume'][POINTS // 2] == middle)], {}
    return heard


def test_the_lowest_badness_wins_a_tie_keeps_the_planned_answer_and_other_faders_are_heard(monkeypatch):
    planned, later = _answer(10.0), _answer(12.0)
    planned['info']['other_volume'] = _linear()
    later['info']['other_volume'] = _linear()
    middle = _linear()['from'][POINTS // 2]
    badness = {(10.0, False): 2.0, (10.0, True): 1.5, (12.0, False): 1.0, (12.0, True): 0.5}
    monkeypatch.setattr(judge, '_heard', _scored(badness, middle))
    answer, heard = judge.best(('a', 'b'), [planned, later])
    assert answer['start'] == 12.0 and answer['from']['volume'] == _linear()['from'] and answer['to']['volume'] == _linear()['to']
    assert heard == {'judged': 4, 'pick': 1, 'other_volume': True, 'badness': 0.5, 'planned_badness': 2.0}
    assert all('other_volume' not in result['info'] for result in (planned, later, answer))
    monkeypatch.setattr(judge, '_heard', lambda paths, answer, vad_session, memo: (1.0, {}))
    tied = _answer(10.0)
    answer, heard = judge.best(('a', 'b'), [tied, _answer(12.0), _answer(14.0)])
    assert answer is tied and heard['pick'] == 0 and not heard['other_volume']


def test_renders_heard_while_others_render_are_not_heard_again(monkeypatch):
    calls = []

    def heard(paths, answer, vad_session, memo):
        calls.append((answer['start'], answer['from']['volume'][POINTS // 2]))
        return answer['start'], {}

    monkeypatch.setattr(judge, '_heard', heard)
    planned, later = _answer(10.0), _answer(12.0)
    later['info']['other_volume'] = _linear()
    with judge.Hearing(('a', 'b')) as hearing:
        hearing.hear(later)
        hearing.hear(later)
        answer, found = hearing.best([planned, later])
    assert sorted(calls) == sorted([(10.0, planned['from']['volume'][POINTS // 2]),
                                    (12.0, later['from']['volume'][POINTS // 2]), (12.0, _linear()['from'][POINTS // 2])])
    assert answer is planned and found == {'judged': 3, 'pick': 0, 'other_volume': False, 'badness': 10.0, 'planned_badness': 10.0}
    assert 'other_volume' not in later['info']


def test_other_faders_outside_the_contract_are_not_heard_and_one_answer_is_not_judged(monkeypatch):
    monkeypatch.setattr(judge, 'Hearing', lambda *args, **kwargs: pytest.fail('one answer needs no judge'))
    planned = _answer(10.0)
    half_open = _linear()
    half_open['from'][0] = 0.5
    planned['info']['other_volume'] = half_open
    answer, heard = judge.best(('a', 'b'), [planned])
    assert answer is planned and heard is None and 'other_volume' not in planned['info']


def test_when_hearing_fails_the_planned_answer_stays_and_the_failure_is_logged(monkeypatch, caplog):
    def heard(*args, **kwargs):
        raise RuntimeError('no voice model')

    monkeypatch.setattr(judge, '_heard', heard)
    planned = _answer(10.0)
    with caplog.at_level(logging.WARNING, logger=judge.__name__):
        answer, heard = judge.best(('a', 'b'), [planned, _answer(12.0)])
    assert answer is planned and heard is None
    assert any('could not hear' in record.getMessage() and record.exc_info for record in caplog.records)


def test_a_candidate_that_cannot_be_heard_is_left_out_and_the_others_are_judged(monkeypatch, caplog):
    def heard(paths, answer, vad_session, memo):
        if answer['start'] == 10.0:
            raise RuntimeError('undecodable window')
        return answer['start'], {}

    monkeypatch.setattr(judge, '_heard', heard)
    with caplog.at_level(logging.WARNING, logger=judge.__name__):
        answer, found = judge.best(('a', 'b'), [_answer(10.0), _answer(14.0), _answer(12.0)])
    assert answer['start'] == 12.0
    assert found == {'judged': 2, 'pick': 2, 'other_volume': False, 'badness': 12.0, 'planned_badness': None}
    assert any('candidate transition 0' in record.getMessage() and record.exc_info for record in caplog.records)


def test_the_judge_waits_for_its_running_work_when_the_request_ends(monkeypatch):
    started, finished = threading.Event(), []

    def heard(paths, answer, vad_session, memo):
        started.set()
        time.sleep(0.2)
        finished.append(answer['start'])
        return 0.0, {}

    def mix_and_abandon():
        with judge.Hearing(('a', 'b')) as hearing:
            hearing.hear(_answer(10.0))
            assert started.wait(5)
            raise ValueError('no room for the mix')

    monkeypatch.setattr(judge, '_heard', heard)
    with pytest.raises(ValueError, match='no room for the mix'):
        mix_and_abandon()
    assert finished == [10.0]


def _song(path, seed, hz):
    clock = np.arange(30 * judge.RATE) / judge.RATE
    noise = np.random.default_rng(seed).normal(0.0, 0.05, clock.size)
    beat = (np.sin(2 * np.pi * 2.0 * clock) > 0.95) * 0.3
    soundfile.write(path, (0.2 * np.sin(2 * np.pi * hz * clock) + noise + beat).astype(np.float32), judge.RATE)
    return str(path)


def test_answers_of_one_window_measure_together_as_they_do_alone_and_as_the_live_test(tmp_path, monkeypatch):
    monkeypatch.setattr(voice, '_vad_session', lambda: None)
    paths = (_song(tmp_path / 'a.wav', 1, 220.0), _song(tmp_path / 'b.wav', 2, 330.0))
    linear = _linear()
    answers = [_answer(12.0), _answer(12.0, linear['from'], linear['to']), _answer(14.5, entry=3.0)]
    together = judge.judged(paths, answers)
    alone = [judge.judged(paths, [answer])[0] for answer in answers]
    shared = {}
    assert together == alone == judge.judged(paths, answers[:1], memo=shared) + judge.judged(paths, answers[1:], memo=shared)
    for answer, (badness, measures) in zip(answers, together):
        starts = (answer['start'], answer['to']['start'])
        ends = (starts[0] + judge.travelled(answer['from']['speed'], answer['step']), answer['to']['continue_from'])
        pieces = []
        for path, cue, end in zip(paths, starts, ends):
            at = max(0.0, math.floor(cue - judge.PRE_SECONDS - 1.0))
            audio = judge.mix._load(path, judge.RATE, start=at, seconds=end + judge.POST_SECONDS + 1.0 - at)
            pieces.append((np.asarray(audio, dtype=np.float32), at))
        assert judge.measure(judge.render(answer, *pieces)) == measures
        assert judge.badness(measures) == badness
    assert together[0][0] != together[1][0]


def test_nearby_answers_share_each_songs_decoded_piece(tmp_path, monkeypatch):
    monkeypatch.setattr(voice, '_vad_session', lambda: None)
    paths = (_song(tmp_path / 'a.wav', 1, 220.0), _song(tmp_path / 'b.wav', 2, 330.0))
    loads, load = [], judge.mix._load

    def counted(path, rate, start, seconds):
        loads.append((path, start, seconds))
        return load(path, rate, start=start, seconds=seconds)

    monkeypatch.setattr(judge.mix, '_load', counted)
    judge.judged(paths, [_answer(12.0), _answer(12.5, entry=2.5), _answer(13.0, entry=3.0)])
    assert sorted(loads) == [(paths[0], 0.0, 30.0), (paths[1], 0.0, 20.0)]


def test_without_the_voice_model_the_candidates_are_heard_without_voice(tmp_path, monkeypatch, caplog):
    opened = []

    def missing():
        opened.append(True)
        raise RuntimeError('no Silero model')

    paths = (_song(tmp_path / 'a.wav', 1, 220.0), _song(tmp_path / 'b.wav', 2, 330.0))
    answers = [_answer(12.0), _answer(14.5, entry=3.0)]
    monkeypatch.setattr(voice, '_vad_session', missing)
    with caplog.at_level(logging.WARNING, logger=judge.__name__):
        heard = judge.judged(paths, answers)
    assert opened == [True]
    assert sum('Silero' in record.getMessage() and bool(record.exc_info) for record in caplog.records) == 1
    monkeypatch.setattr(voice, '_vad_session', lambda: None)
    assert heard == judge.judged(paths, answers)
