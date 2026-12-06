# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Beats, downbeats and bar positions of one smart fade window.

Main Features:
* CASM turns Beat This! activations into beat and downbeat timestamps
* rhythm numbers beats by whole periods, so a missed or an extra beat keeps the
  tempo exact, and a Huber fit ignores one late beat; a wandering beat is not
  steady
* The bar position comes from the downbeats inside the span only: four beats
  a bar at the voted phase, None for three beats a bar or scattered downbeats
* A missing model raises BeatModelError, a ValueError, every time
* The album worker's GPU session comes from the shared provider chain (CUDA or
  CoreML), a CUDA track's last window shrinks the arena, a GPU that registers
  only the CPU is logged per album, and only a failed run moves a track to CPU
* backfill analyses and saves only songs still without a profile, cut songs
  as incomplete, and logs and skips a song it cannot decode, analyse or save
* The real beat_this_small.onnx finds the tempo and the bar of synthetic drum
  patterns (kick on 1 and 3, snare on 2 and 4, a chord change on 1) at every
  bar shift and at three tempos
"""

import os

import numpy as np
import pytest

import config
from service_roles import ROLE_ENV, WORKER_ENV_VALUE
from tasks import smart_fade_beats as beats


def test_full_track_inference_stitches_overlaps_without_missing_or_repeating_beats(monkeypatch):
    length = int(65.5 * beats.RATE)
    audio = np.arange(length, dtype=np.float32)
    starts = []

    def logits(segment, rate):
        starts.append(segment[0] / rate)
        first = round(segment[0] * beats.FPS / rate)
        count = min(beats.USABLE_FRAMES, 1 + (segment.size - 1) // beats.HOP)
        frames = np.arange(first, first + count)
        return np.where(frames % 25 == 0, 2, -2), np.where(frames % 100 == 0, 2, -2)

    monkeypatch.setattr(beats, 'logits', logits)
    monkeypatch.setattr(beats, '_worker_gpu_model', lambda: None)
    events = beats.track_events(audio, beats.RATE)
    np.testing.assert_array_equal(events['beats'], np.arange(0, 65.5, 0.5))
    np.testing.assert_array_equal(events['downbeats'], np.arange(0, 65.5, 2))
    assert len(starts) == 3


@pytest.fixture
def gpu_providers(monkeypatch):
    from unittest.mock import Mock

    import onnxruntime as ort

    from tasks import onnx_utils

    def install(available, registered=None):
        session = Mock()
        session.get_providers.return_value = registered or available
        load = Mock(return_value=session)
        monkeypatch.setattr(ort, 'get_available_providers', lambda: available)
        monkeypatch.setattr(ort, 'InferenceSession', load)
        monkeypatch.setattr(onnx_utils, '_plugin_onnx_providers', lambda: [])
        return session, load

    monkeypatch.setattr(beats, '_worker_gpu', None)
    monkeypatch.setattr(beats, '_worker_gpu_failed', False)
    monkeypatch.setenv(ROLE_ENV, WORKER_ENV_VALUE)
    return install


def test_beat_cuda_session_is_reused_hands_its_arena_back_and_is_released_by_the_album_worker(
        monkeypatch, gpu_providers):
    session, load = gpu_providers(['CUDAExecutionProvider', 'CPUExecutionProvider'])

    monkeypatch.setenv(ROLE_ENV, 'flask')
    assert beats._worker_gpu_model() is None
    load.assert_not_called()

    monkeypatch.setenv(ROLE_ENV, WORKER_ENV_VALUE)
    gpu = beats._worker_gpu_model()
    assert beats._worker_gpu_model() is gpu
    assert gpu[0] is session
    assert gpu[1].get_run_config_entry('memory.enable_memory_arena_shrinkage') == 'gpu:0'
    load.assert_called_once()
    session.disable_fallback.assert_called_once()
    assert load.call_args.kwargs['providers'] == ['CUDAExecutionProvider', 'CPUExecutionProvider']
    assert load.call_args.kwargs['provider_options'][0]['gpu_mem_limit'] == str(beats.CUDA_ARENA_BYTES)

    beats.release_worker_gpu_model()
    assert beats._worker_gpu is None
    assert beats._worker_gpu_model() is not None
    assert load.call_count == 2


def test_beat_model_runs_on_coreml_through_the_shared_provider_chain(gpu_providers):
    from tasks import onnx_utils

    session, load = gpu_providers(['CoreMLExecutionProvider', 'CPUExecutionProvider'])

    assert beats._worker_gpu_model() == (session, None)
    assert load.call_args.kwargs['providers'] == ['CoreMLExecutionProvider', 'CPUExecutionProvider']
    assert beats.MODEL_LABEL in onnx_utils.MODEL_LABELS


def test_a_cpu_only_worker_builds_no_beat_gpu_session_and_logs_nothing(gpu_providers, caplog):
    _session, load = gpu_providers(['CPUExecutionProvider'])

    with caplog.at_level('WARNING', logger=beats.logger.name):
        assert beats._worker_gpu_model() is None
        assert beats._worker_gpu_model() is None
    load.assert_not_called()
    assert caplog.text == ''


def test_a_gpu_that_registers_only_the_cpu_is_logged_for_every_album(gpu_providers, caplog):
    session, load = gpu_providers(['CUDAExecutionProvider', 'CPUExecutionProvider'], ['CPUExecutionProvider'])

    with caplog.at_level('WARNING', logger=beats.logger.name):
        assert beats._worker_gpu_model() is None
        assert beats._worker_gpu_model() is None
        beats.release_worker_gpu_model()
        assert beats._worker_gpu_model() is None
    assert load.call_count == 2
    session.disable_fallback.assert_not_called()
    assert caplog.text.count('registered only') == 2
    assert "['CPUExecutionProvider']" in caplog.text


@pytest.mark.parametrize('failing_window', [None, 2])
def test_beat_worker_runs_gpu_windows_in_order_and_retries_the_whole_track(monkeypatch, failing_window):
    from threading import Event

    cuda, release = object(), object()
    monkeypatch.setenv(ROLE_ENV, WORKER_ENV_VALUE)
    monkeypatch.setattr(beats, '_worker_gpu', (cuda, release))
    monkeypatch.setattr(beats, '_worker_gpu_failed', False)
    monkeypatch.setattr(beats, '_worker_gpu_model', lambda: (cuda, release))
    gpu_windows, cpu_windows, run_options = [], [], []
    prepared = {number: Event() for number in (1, 2, 3)}

    def window_input(audio, rate):
        number = int(audio[0])
        prepared[number].set()
        return number

    def window_logits(number, session=None, options=None):
        assert session is cuda
        if number == 1:
            assert prepared[2].wait(5)
            assert not prepared[3].is_set()
        gpu_windows.append(number)
        run_options.append(options)
        if number == failing_window:
            raise RuntimeError('CUDA allocation failed')
        return number, 'CUDA'

    def logits(audio, rate, *, session=None):
        assert session is None
        cpu_windows.append(int(audio[0]))
        return int(audio[0]), 'CPU'

    monkeypatch.setattr(beats, '_window_input', window_input)
    monkeypatch.setattr(beats, '_window_logits', window_logits)
    monkeypatch.setattr(beats, 'logits', logits)
    windows = [(np.array([number]), slice(None)) for number in (1, 2, 3)]
    result = beats._track_logits(windows, beats.RATE)
    if failing_window is None:
        assert gpu_windows == [1, 2, 3]
        assert run_options == [None, None, release]
        assert cpu_windows == []
        assert result == [(1, 'CUDA'), (2, 'CUDA'), (3, 'CUDA')]
    else:
        assert gpu_windows == [1, 2]
        assert sorted(cpu_windows) == [1, 2, 3]
        assert result == [(1, 'CPU'), (2, 'CPU'), (3, 'CPU')]
        assert beats._worker_gpu is None
        assert beats._worker_gpu_failed


def test_a_window_input_error_is_not_blamed_on_the_gpu(monkeypatch):
    cuda = object()
    monkeypatch.setenv(ROLE_ENV, WORKER_ENV_VALUE)
    monkeypatch.setattr(beats, '_worker_gpu', (cuda, None))
    monkeypatch.setattr(beats, '_worker_gpu_failed', False)

    def window_input(audio, rate):
        if int(audio[0]) == 2:
            raise ValueError('resampler refused the window')
        return int(audio[0])

    monkeypatch.setattr(beats, '_window_input', window_input)
    monkeypatch.setattr(beats, '_window_logits', lambda number, session=None, options=None: (number, 'CUDA'))
    monkeypatch.setattr(beats, 'logits', lambda audio, rate, *, session=None: pytest.fail('the track went to CPU'))
    windows = [(np.array([number]), slice(None)) for number in (1, 2, 3)]
    with pytest.raises(ValueError, match='resampler refused the window'):
        beats._track_logits(windows, beats.RATE)
    assert beats._worker_gpu == (cuda, None)
    assert not beats._worker_gpu_failed


def test_one_window_logits_are_the_prepared_window_run_through_the_model(monkeypatch):
    class Model:
        def run(self, outputs, feed, run_options=None):
            window = feed['spect']
            assert window.shape == (1, beats.FRAMES, beats.MELS)
            return window.sum(axis=2), -window.sum(axis=2)

    audio = (0.1 * np.random.default_rng(5).standard_normal(beats.RATE * 3)).astype(np.float32)
    window, frames = beats._window_input(audio, beats.RATE)
    expected = window.sum(axis=2)[0, beats.BORDER:beats.BORDER + frames]
    beat, downbeat = beats.logits(audio, beats.RATE, session=Model())
    np.testing.assert_array_equal(beat, expected)
    np.testing.assert_array_equal(downbeat, -expected)
    assert frames == beats.log_mel(audio).shape[0]


@pytest.mark.parametrize(('role', 'usable', 'expected'), [
    ('flask', 12, 4), ('worker', 12, 10), ('worker', None, 14), ('worker', 4, 4),
])
def test_key_medians_use_the_worker_cpus_but_two(monkeypatch, role, usable, expected):
    from tasks import smart_fade_analysis as analysis

    monkeypatch.setenv(analysis.ROLE_ENV, role)
    monkeypatch.setattr(analysis, 'usable_cpu_count', lambda: usable)
    monkeypatch.setattr(analysis.os, 'cpu_count', lambda: 16)
    monkeypatch.setattr(analysis, 'HPSS_THREADS', 4)
    analysis._median_threads.cache_clear()
    try:
        assert analysis._median_threads() == expected
    finally:
        analysis._median_threads.cache_clear()


def test_key_detection_gives_the_same_tones_in_turn_or_with_the_next_batch_prepared(monkeypatch):
    from tasks import smart_fade_analysis as analysis

    rate = analysis.RATE
    time = np.arange(20 * rate) / rate
    audio = sum(np.sin(2 * np.pi * hz * time) for hz in (220.0, 277.18, 329.63)).astype(np.float32) / 3
    found = []
    for role, threads in (('flask', 4), (WORKER_ENV_VALUE, 1), (WORKER_ENV_VALUE, 4), (WORKER_ENV_VALUE, 10)):
        monkeypatch.setenv(ROLE_ENV, role)
        monkeypatch.setattr(analysis, '_median_threads', lambda threads=threads: threads)
        found.append(analysis._track_tones(audio))
    assert all(tones == found[0] for tones in found)
    assert found[0][0]['key'][:2] == ['A', 'major']


def test_tonal_windows_overlap_by_five_seconds_and_the_beat_model_runs_once(monkeypatch):
    from tasks import smart_fade_analysis as analysis

    duration = 14
    steps = 1 + (duration * analysis.RATE - analysis.CHROMA_FFT) // analysis.CHROMA_HOP
    sums, tracked = [], []

    def key(chroma):
        sums.append(int(chroma[0]))
        return ['C', 'major', 0.2]

    def track(signal, rate):
        tracked.append(signal.size)
        return {'beats': np.array([0.0, 0.5]), 'downbeats': np.array([0.0])}

    monkeypatch.setattr(analysis, '_chroma_frames', lambda audio: np.ones((12, steps), dtype=np.float32))
    monkeypatch.setattr(analysis, '_tone', key)
    monkeypatch.setattr(beats, 'track_events', track)
    result = analysis.analyze(np.zeros(duration * analysis.RATE, dtype=np.float32), analysis.RATE)
    assert tracked == [duration * analysis.RATE]
    assert result['version'] == analysis.VERSION
    assert result['summary']['bpm'] is None
    assert result['beats'] == [0.0, 0.5] and result['downbeats'] == [0.0]
    assert len(result['tones']) == 3
    assert sums[0] == steps
    centers = (np.arange(steps) * analysis.CHROMA_HOP + analysis.CHROMA_FFT / 2) / analysis.RATE
    assert sums[-3:] == [int(((centers >= start) & (centers < start + 8)).sum()) for start in (0, 3, 6)]


def test_chroma_batch_boundaries_preserve_the_same_pitch_frames(monkeypatch):
    from tasks import smart_fade_analysis as analysis

    signal = np.random.default_rng(42).standard_normal(analysis.RATE).astype(np.float32)
    expected = analysis._chroma_frames(signal)
    monkeypatch.setattr(analysis, 'CHROMA_BATCH_FRAMES', 8)
    np.testing.assert_allclose(analysis._chroma_frames(signal), expected, rtol=2e-6)


def test_tonal_region_resolves_centers_on_the_correct_timeline():
    from tasks import smart_fade_analysis as analysis

    c_major, g_major = ['C', 'major', 0.2], ['G', 'major', 0.2]
    profile = {'version': analysis.VERSION, 'seconds': 14.0, 'tones': [c_major, g_major, g_major]}
    assert analysis.region_key(profile, 6.5, 8.5) == ['G', 'major']
    assert analysis.region_key(profile, 3, 8) is None
    assert analysis.region_key(profile, 12, 14) == ['G', 'major']
    assert analysis.region_key(profile, 16, 20) is None


def test_an_incomplete_song_stores_no_outro_key_nor_outro_tempo(monkeypatch):
    from tasks import smart_fade_analysis as analysis

    duration = 120
    steps = 1 + (duration * analysis.RATE - analysis.CHROMA_FFT) // analysis.CHROMA_HOP
    monkeypatch.setattr(analysis, '_chroma_frames', lambda audio: np.ones((12, steps), dtype=np.float32))
    monkeypatch.setattr(analysis, '_tone', lambda chroma: ['C', 'major', 0.2])
    monkeypatch.setattr(beats, 'track_events', lambda signal, rate: {'beats': np.arange(0.0, 120.0, 0.5), 'downbeats': np.arange(0.0, 120.0, 2.0)})
    audio = np.zeros(duration * analysis.RATE, dtype=np.float32)
    full, cut = analysis.analyze(audio, analysis.RATE), analysis.analyze(audio, analysis.RATE, complete=False)
    assert full['summary']['outro'] == ['C', 'major', 0.2] and full['summary']['outro_bpm'] == pytest.approx(120.0)
    assert cut['summary']['outro'] is None and cut['summary']['outro_bpm'] is None
    assert cut['summary']['intro'] == full['summary']['intro'] and cut['summary']['intro_bpm'] == full['summary']['intro_bpm']
    assert cut['beats'] == full['beats'] and cut['tones'] == full['tones']


def test_the_first_and_last_30_seconds_keep_their_own_tempo_and_a_short_unsteady_edge_has_none():
    from tasks import smart_fade_analysis as analysis

    beats = np.concatenate([np.arange(0.0, 60.0, 0.5), 60.0 + np.arange(0.0, 60.0, 0.6)])
    tempos = analysis._edge_tempos(beats, 120.0)
    assert tempos['intro_bpm'] == pytest.approx(120.0, abs=0.1)
    assert tempos['outro_bpm'] == pytest.approx(100.0, abs=0.1)
    assert analysis._edge_tempos(np.arange(0.0, 2.0, 0.5), 2.0) == {'intro_bpm': None, 'outro_bpm': None}


def test_only_keys_far_apart_on_the_circle_of_fifths_clash_and_a_minor_counts_as_its_relative_major():
    from tasks import smart_fade_analysis as analysis

    c_major = ['C', 'major']
    assert not analysis.clashes(c_major, ['A', 'minor'])
    assert not analysis.clashes(c_major, ['G', 'major'])
    assert not analysis.clashes(c_major, ['D', 'major'])
    assert not analysis.clashes(c_major, ['C', 'minor'])
    assert analysis.clashes(c_major, ['E', 'major'])
    assert analysis.clashes(c_major, ['F#', 'major'])
    assert analysis.clashes(['A', 'minor'], ['F#', 'major'])
    assert not analysis.clashes(c_major, None) and not analysis.clashes(None, c_major)


def test_with_smart_fade_advanced_off_nothing_is_analysed_nor_read_back(monkeypatch):
    import config
    import database
    from tasks import neural_fingerprint
    from tasks import smart_fade_analysis as analysis

    monkeypatch.setattr(neural_fingerprint, 'is_enabled', lambda: True)
    monkeypatch.setattr(analysis.os.path, 'isfile', lambda path: True)
    monkeypatch.setattr(database, 'get_db', lambda: pytest.fail('switched off must not query the catalogue'))
    monkeypatch.setattr(config, 'SMART_FADE_ADVANCED', False)
    assert not analysis.available()
    assert analysis.stored(['a', 'b']) == {}
    monkeypatch.setattr(config, 'SMART_FADE_ADVANCED', True)
    assert analysis.available()
    monkeypatch.setattr(neural_fingerprint, 'is_enabled', lambda: False)
    assert not analysis.available()


def test_smart_fade_advanced_ships_off():
    import os

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
    with open(os.path.join(root, 'config.py'), encoding='utf-8') as handle:
        assert 'os.environ.get("SMART_FADE_ADVANCED", "false")' in handle.read()


def test_a_missed_and_an_extra_beat_keep_the_tempo_exact():
    period = 60.0 / 117.3
    times = list(0.4 + period * np.arange(48))
    del times[20]
    times.insert(30, times[29] + 0.3 * period)
    found = beats.rhythm(np.array(times), np.zeros(0))
    assert found['tempo'] == pytest.approx(117.3, abs=0.01)
    assert found['steady'] and found['residual'] < 0.005
    assert found['grid'][0] == pytest.approx(0.4, abs=1e-6)


def test_one_late_beat_does_not_bend_the_fitted_grid():
    period = 0.5
    times = 1.0 + period * np.arange(40)
    times[25] += 0.12
    found = beats.rhythm(times, np.zeros(0))
    assert found['period'] == pytest.approx(period, abs=1e-4)
    assert found['grid'][25] == pytest.approx(1.0 + 25 * period, abs=0.002)


def test_a_wandering_beat_is_not_steady():
    times = 0.5 * np.arange(50) + np.random.default_rng(1).uniform(-0.09, 0.09, 50)
    assert not beats.rhythm(times, np.zeros(0))['steady']


def test_too_few_beats_raise_value_error():
    with pytest.raises(ValueError):
        beats.rhythm(np.array([0.5, 1.0, 1.5]), np.zeros(0))


@pytest.mark.parametrize('phase', [0, 1, 2, 3])
def test_the_bar_position_is_the_voted_downbeat_phase(phase):
    times = 0.3 + 0.5 * np.arange(56)
    found = beats.rhythm(times, times[phase::4])
    assert found['phase'] == phase
    assert beats.downbeat_times(found).tolist() == pytest.approx(times[phase::4].tolist(), abs=1e-6)


def test_three_beats_a_bar_or_scattered_downbeats_have_no_bar_position():
    times = 0.3 + 0.5 * np.arange(56)
    assert beats.rhythm(times, times[::3])['phase'] is None
    scattered = times[[0, 3, 5, 10, 13, 18, 19, 26]]
    assert beats.rhythm(times, scattered)['phase'] is None
    assert beats.rhythm(times, times[:8:4])['phase'] is None


def test_only_the_downbeats_inside_the_span_decide_the_bar():
    times = 0.3 + 0.5 * np.arange(56)
    early = times[1:24:3]
    late = times[24::4]
    assert beats.rhythm(times, np.r_[early, late])['phase'] is None
    assert beats.rhythm(times, np.r_[early, late], span=(times[24] - 0.1, times[-1]))['phase'] == 0


def test_a_missing_model_raises_value_error_every_time(monkeypatch):
    monkeypatch.setattr(config, 'BEAT_THIS_MODEL_PATH', os.path.join(os.path.dirname(__file__), 'no_such_model.onnx'))
    monkeypatch.setattr(beats, '_session', None)
    for _ in range(2):
        with pytest.raises(ValueError):
            beats.events(np.zeros(beats.RATE, dtype=np.float32), beats.RATE)
    assert issubclass(beats.BeatModelError, ValueError)


def test_the_front_end_has_fifty_frames_a_second_and_128_bands():
    mel = beats.log_mel(np.random.default_rng(2).standard_normal(beats.RATE * 2).astype(np.float32) * 0.1)
    assert mel.shape == (2 * beats.RATE // beats.HOP + 1, beats.MELS)
    assert np.isfinite(mel).all() and mel.min() >= 0.0


def _drums(bpm, seconds, first, phase, rate=44100):
    rng = np.random.default_rng(3)
    out = np.zeros(int(seconds * rate))
    beat = 60.0 / bpm
    tail = np.arange(int(0.25 * rate)) / rate
    kick = np.sin(2 * np.pi * (50 + 60 * np.exp(-tail * 30)) * tail) * np.exp(-tail * 12)
    snare = rng.normal(0, 1, tail.size) * np.exp(-tail * 25) * 0.5
    hat = rng.normal(0, 1, int(0.05 * rate)) * np.exp(-np.arange(int(0.05 * rate)) / rate * 80) * 0.15
    chords = [(110.0, 138.6, 164.8), (98.0, 123.5, 146.8), (87.3, 110.0, 130.8), (82.4, 103.8, 123.5)]

    def hit(at, wave):
        start = int(at * rate)
        if start < out.size:
            size = min(wave.size, out.size - start)
            out[start:start + size] += wave[:size]

    count, at = 0, first
    while at < seconds:
        place = (count + phase) % 4
        hit(at, kick if place in (0, 2) else snare)
        hit(at, hat)
        hit(at + beat / 2, hat)
        if place == 0:
            notes = chords[((count + phase) // 4) % 4]
            span = np.arange(int(4 * beat * rate)) / rate
            pad = sum(0.08 * np.sin(2 * np.pi * f * span) for f in notes) * np.minimum(1, span * 20) * np.exp(-span * 0.5)
            hit(at, pad + 0.25 * np.sin(np.pi * notes[0] * span) * np.exp(-span * 1.5))
        at += beat
        count += 1
    return (out / np.max(np.abs(out)) * 0.8).astype(np.float32)


@pytest.mark.skipif(not os.path.isfile(config.BEAT_THIS_MODEL_PATH), reason='beat_this_small.onnx is not downloaded (BEAT_THIS_MODEL_PATH)')
@pytest.mark.parametrize('bpm,phase', [(120, 0), (120, 1), (97, 2), (128, 3)])
def test_the_real_model_finds_the_tempo_and_the_bar_of_a_drum_pattern(bpm, phase):
    found = beats.events(_drums(bpm, 25.0, 0.3, phase), 44100)
    result = beats.rhythm(found['beats'], found['downbeats'])
    assert result['tempo'] == pytest.approx(bpm, abs=0.5)
    assert result['steady']
    assert result['phase'] == (-phase) % 4
    assert result['grid'][0] == pytest.approx(0.3, abs=0.05)


def test_backfill_analyses_and_saves_only_the_songs_still_without_a_profile(monkeypatch, caplog):
    import logging

    from tasks import smart_fade_analysis as analysis
    from tasks.analysis import song

    profile = {'version': analysis.VERSION, 'summary': {}}
    decoded, saved, completes = [], [], []

    def decode(path):
        decoded.append(path)
        if path == 'broken':
            return None, None
        return np.zeros(100, dtype=np.float32), 10

    def analyze(audio, rate, complete):
        completes.append(complete)
        return profile

    monkeypatch.setattr(config, 'AUDIO_LOAD_TIMEOUT', 5)
    monkeypatch.setattr(analysis, 'stored', lambda ids: {'done': {'seconds': 1}})
    monkeypatch.setattr(song, 'decode_audio_once', decode)
    monkeypatch.setattr(analysis, 'analyze', analyze)
    monkeypatch.setattr(analysis, 'persist', lambda item_id, found: saved.append(item_id) or item_id != 'orphan')
    with caplog.at_level(logging.INFO):
        found = analysis.backfill({'done': 'a', 'new': 'b', 'broken': 'broken', 'orphan': 'c'})
    assert decoded == ['b', 'broken', 'c']
    assert saved == ['new', 'orphan']
    assert completes == [False, False]
    assert found == {'done': {'seconds': 1}, 'new': profile}
    assert 'could not decode broken' in caplog.text
    assert 'analysed orphan now but did not save it' in caplog.text
    assert 'analysed new now and saved its profile' in caplog.text


def test_backfill_keeps_going_after_a_failed_analysis(monkeypatch, caplog):
    from tasks import smart_fade_analysis as analysis
    from tasks.analysis import song

    monkeypatch.setattr(analysis, 'stored', lambda ids: {})
    monkeypatch.setattr(song, 'decode_audio_once', lambda path: (np.zeros(10, dtype=np.float32), 10))

    def analyze(audio, rate, complete):
        if not hasattr(analyze, 'once'):
            analyze.once = True
            raise RuntimeError('boom')
        raise beats.BeatModelError('model missing')

    monkeypatch.setattr(analysis, 'analyze', analyze)
    monkeypatch.setattr(analysis, 'persist', lambda *args: pytest.fail('nothing to save'))
    assert analysis.backfill({'first': 'a', 'second': 'b'}) == {}
    assert 'could not analyse first now' in caplog.text
