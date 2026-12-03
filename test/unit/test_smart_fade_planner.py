# SPDX-License-Identifier: AGPL-3.0-only

from concurrent.futures import Future

import numpy as np

from tasks import smart_fade_beats as beats, smart_fade_mix as mix, smart_fade_planner as planner


def test_casm_decodes_existing_beat_this_logits(monkeypatch):
    beat = np.full(601, -6.0)
    beat[::25] = 5.0
    downbeat = np.full_like(beat, -6.0)
    downbeat[::100] = 5.0
    monkeypatch.setattr(beats, 'logits', lambda *args: (beat, downbeat))
    decoded = beats.events(None, beats.RATE)
    assert np.allclose(np.diff(decoded['beats']), 0.5)
    assert np.allclose(np.diff(decoded['downbeats']), 2.0)


def test_casm_reuses_saved_grids_and_decodes_unanalyzed_tracks(monkeypatch):
    beat = np.arange(0.0, 20.0, 0.5)
    profile = {'seconds': 20, 'beats': beat, 'downbeats': beat[::4], 'tones': ['saved key']}
    calls = []

    def decode(*args):
        calls.append(True)
        return {'beats': beat, 'downbeats': beat[::4]}

    monkeypatch.setattr(mix.smart_fade_cache, 'remember', lambda path, profile, measure: measure())
    monkeypatch.setattr(beats, 'events', decode)
    audio = np.zeros(mix.RATE * 20)
    assert mix._rhythm('song', audio, 0, 20, analysis=profile)['source'] == 'stored_casm'
    assert not calls
    assert mix._rhythm('song', audio, 0, 20)['source'] == 'casm'
    assert calls == [True]


def _result(error=1.0, cuts=0, overlap=0.1, peak=0.85):
    return dict(type='beat_mix', start=12, duration=12, to={'start': 0}, info={'mix_quality': {
        'level_error_db': error, 'level_dip_db': 3.0, 'phrase_cuts': cuts,
        'vocal_overlap': overlap, 'peak': peak,
    }})


def test_audio_gate_rejects_vocal_cuts_and_clipping_even_with_better_levels():
    before = _result()
    assert not planner._safe(_result(error=0.2, cuts=1), before)
    assert not planner._safe(_result(error=0.2, peak=1.01), before)
    assert planner._safe(_result(error=0.2), before)


def test_llm_can_choose_only_among_comparable_results(monkeypatch):
    def reply(index):
        value = Future()
        value.set_result(index)
        return value

    options = {0: _result(error=1.0), 1: _result(error=1.2), 2: _result(error=2.0)}
    monkeypatch.setattr(planner, '_start_advice', lambda choices: reply(1))
    assert planner._choose(options, True) == (1, 'selected')
    monkeypatch.setattr(planner, '_start_advice', lambda choices: reply(2))
    assert planner._choose(options, True) == (0, 'unavailable')
    assert planner._choose(options, False) == (0, 'disabled')
