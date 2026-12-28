# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""The lyrics embedding heard in the audio of a song without written lyrics.

The ONNX sessions are replaced by small stand-ins that record what they are
given, so the tests run without the model files.

Main Features:
* A song is cut into at most eight windows of 30 s, and a last window shorter
  than 5 s is left out unless it is the only one
* Additions such as remaster or live leave the title, the real title stays
* The encoder never hears the empty end of a window; the student gets the
  frames, how many of them hold audio, and the title vector, which is zeros for
  an unknown title
* analyze_lyrics stores the heard embedding with its axis scores and no text,
  and the instrumental sentinel when nobody seems to sing or there is no audio;
  a broken answer is an error and is never stored
* A song MusiCNN calls instrumental is not heard at all, and the voice detection
  decides only when the student is not sure: no voice at all is an instrumental
  song, a failed detection leaves the word to the student
* Written lyrics never reach the student, and an ASR backend takes its place
* The models load once with one thread for every three cores and are released;
  when memory is short they are refused and the song is stored as instrumental
* An accelerator of a plugin always gets whole windows of one length
"""

import types

import numpy as np
import pytest

import config
import lyrics
from lyrics import gte_onnx, lyrics_transcriber, silero_onnx, student_onnx

RATE = student_onnx.SAMPLE_RATE
HEARD = np.eye(1, 768, 5, dtype=np.float32)[0]


class _Encoder:
    def __init__(self, length='mel_steps'):
        self.mels, self.length = [], length

    def get_inputs(self):
        return [types.SimpleNamespace(shape=[1, 80, self.length])]

    def run(self, names, feeds):
        self.mels.append(feeds['input_features'])
        steps = feeds['input_features'].shape[2] // 4
        return [np.repeat(np.arange(1, steps + 1, dtype=np.float32)[:, None], 768, axis=1)[None]]


class _Student:
    def __init__(self, singing=0.95):
        self.singing, self.feeds = singing, []

    def run(self, names, feeds):
        assert names == ['embedding', 'singing']
        self.feeds.append(feeds)
        return [HEARD, np.array(self.singing, dtype=np.float32)]


def _voiced(seconds):
    segments = [{'start': 0, 'end': int(seconds * RATE)}] if seconds else []
    highest = 0.9 if seconds else 0.05
    return lambda audio, **settings: {'segments': segments, 'max_prob': highest, 'mean_prob': 0.03, 'n_windows': 9}


@pytest.fixture
def heard(monkeypatch):
    import librosa

    filters = librosa.filters.mel(sr=RATE, n_fft=student_onnx.N_FFT, n_mels=student_onnx.N_MELS)
    models = student_onnx._Models(config.LYRICS_STUDENT_MODEL_DIR, _Encoder(), _Student(), filters)
    monkeypatch.setattr(student_onnx, '_models', models)
    monkeypatch.setattr(gte_onnx, 'embed_text', lambda text, *rest: np.full(768, float(len(text))))
    return models


@pytest.fixture
def without_plugin(monkeypatch):
    monkeypatch.setattr(silero_onnx, 'analyze_audio', _voiced(60))
    monkeypatch.setattr(lyrics_transcriber, 'get_asr_backend', lambda: None)
    monkeypatch.setattr(lyrics_transcriber, '_score_axes', lambda embedding: np.full(27, 0.5, dtype=np.float32))


def _noise(seconds, rate=RATE):
    return np.random.default_rng(7).normal(0, 0.1, int(seconds * rate)).astype(np.float32)


@pytest.mark.parametrize('seconds, lengths', [
    (2, [2]), (30, [30]), (34, [30]), (35, [30, 5]), (65, [30, 30, 5]), (400, [30] * 8),
])
def test_a_song_is_cut_into_the_windows_the_student_learned_on(seconds, lengths):
    assert [len(piece) / RATE for piece in student_onnx.cut_windows(_noise(seconds))] == lengths


@pytest.mark.parametrize('title, bare', [
    ('Morning Light', 'Morning Light'),
    ('Morning Light (Remastered 2011)', 'Morning Light'),
    ('Morning Light - Live at the Harbour', 'Morning Light'),
    ('Morning Light [feat. Somebody] - 2009 Remaster', 'Morning Light'),
    ('Morning (Over the Hill) Light', 'Morning (Over the Hill) Light'),
    ('Morning - Light', 'Morning - Light'),
    ('Live - Remaster', 'Live'),
    ('  Morning   Light ', 'Morning Light'),
    ('', ''),
    (None, ''),
])
def test_additions_leave_the_title_and_the_title_stays(title, bare):
    assert student_onnx.bare_title(title) == bare


def test_the_student_gets_the_frames_their_count_and_the_title(heard):
    embedding, singing = student_onnx.hear_lyrics(_noise(40), RATE, 'Morning Light (Live)')
    feeds = heard.student.feeds[0]
    assert [mel.shape for mel in heard.encoder.mels] == [(1, 80, 3000), (1, 80, 251 * 4)]
    assert feeds['frames'].shape == (2, 750, 768) and feeds['frames'].dtype == np.float32
    assert feeds['frames'][0, [0, 749], 0].tolist() == [1, 750]
    assert feeds['frames'][1, [0, 250, 251, 749], 0].tolist() == [1, 251, 0, 0]
    assert feeds['used'].tolist() == [750, 250] and feeds['used'].dtype == np.int64
    assert feeds['title'].dtype == np.float32 and set(feeds['title']) == {float(len('Morning Light'))}
    assert np.array_equal(embedding, HEARD) and singing == pytest.approx(0.95)


def test_an_encoder_with_one_fixed_length_gets_whole_windows(heard, monkeypatch):
    fixed = _Encoder(length=3000)
    monkeypatch.setattr(student_onnx, '_models', heard._replace(encoder=fixed))
    student_onnx.hear_lyrics(_noise(40), RATE, None)
    assert [mel.shape for mel in fixed.mels] == [(1, 80, 3000), (1, 80, 3000)]
    assert heard.student.feeds[0]['used'].tolist() == [750, 250]


@pytest.mark.parametrize('provider, pinned', [
    ('CPUExecutionProvider', []), ('CUDAExecutionProvider', []), ('PluginExecutionProvider', [('mel_steps', 3000)]),
])
def test_the_length_is_fixed_only_for_the_accelerator_of_a_plugin(monkeypatch, provider, pinned):
    import onnxruntime

    from tasks import onnx_utils

    asked = []
    options = types.SimpleNamespace(add_free_dimension_override_by_name=lambda *pair: asked.append(pair))
    monkeypatch.setattr(onnxruntime, 'SessionOptions', lambda: options)
    monkeypatch.setattr(onnx_utils, 'resolve_providers', lambda **scope: [(provider, {}), ('CPUExecutionProvider', {})])
    monkeypatch.setattr(onnx_utils, 'create_onnx_session', lambda path, **settings: settings['sess_options'])
    assert student_onnx._open('lyrics_encoder_v2.onnx', 'whisper_encoder', cpu_only=False) is options
    assert asked == pinned


@pytest.mark.parametrize('title', [None, '', '   '])
def test_an_unknown_title_is_a_vector_of_zeros(heard, title):
    student_onnx.hear_lyrics(_noise(6), RATE, title)
    assert not heard.student.feeds[0]['title'].any() and heard.student.feeds[0]['title'].shape == (768,)


def test_a_title_that_cannot_be_embedded_is_a_vector_of_zeros(heard, monkeypatch):
    monkeypatch.setattr(gte_onnx, 'embed_text', lambda text: None)
    student_onnx.hear_lyrics(_noise(6), RATE, 'Morning Light')
    assert not heard.student.feeds[0]['title'].any()


def test_audio_at_another_rate_is_brought_to_the_rate_of_the_encoder(heard):
    student_onnx.hear_lyrics(_noise(10, rate=44100), 44100, None)
    assert heard.student.feeds[0]['used'].tolist() == [250]


def test_the_mel_is_the_one_whisper_expects(heard):
    mel = student_onnx._log_mel(_noise(12), heard.mel_filters)
    assert mel.shape == (80, 3000) and mel.dtype == np.float32
    assert mel.max() - mel.min() <= 2.0 + 1e-5
    assert np.allclose(mel[:, 1500:], mel.min())


def test_a_heard_song_is_stored_without_text(heard, without_plugin):
    result = lyrics_transcriber.analyze_lyrics(audio=_noise(40), sr=RATE, track='Morning Light')
    assert np.array_equal(result['embedding'], HEARD)
    assert result['axis_vector'].tolist() == [0.5] * 27
    assert not result['text'] and not result['final_text']


@pytest.mark.parametrize('seconds, singing', [(40, 0.2), (0, 0.95)])
def test_nobody_singing_is_the_instrumental_sentinel(heard, without_plugin, monkeypatch, seconds, singing):
    heard.student.singing = singing
    monkeypatch.setattr(lyrics_transcriber, '_clip_audio', lambda audio, sr: (audio, len(audio) / sr))
    result = lyrics_transcriber.analyze_lyrics(audio=_noise(seconds), sr=RATE, track='Morning Light')
    embedding, axes = lyrics_transcriber._make_instrumental_sentinel()
    assert np.array_equal(result['embedding'], embedding) and np.array_equal(result['axis_vector'], axes)


@pytest.mark.parametrize('singing, voiced, moods, is_sung, asked', [
    (0.95, 5, {'rock': 0.9}, True, 0),
    (0.8, 0, {'rock': 0.9}, False, 1),
    (0.8, 5, {'rock': 0.9}, False, 1),
    (0.8, config.VAD_VOICE_RECOGNITION + 1, {'rock': 0.9}, True, 1),
    (0.8, 0, {'rock': 0.9, 'female vocalists': 0.4}, True, 0),
    (0.6, 60, {'rock': 0.9}, False, 0),
])
def test_the_voice_detection_decides_only_when_the_student_is_not_sure(
    heard, without_plugin, monkeypatch, singing, voiced, moods, is_sung, asked
):
    searched = []
    heard.student.singing = singing
    monkeypatch.setattr(silero_onnx, 'analyze_audio',
                        lambda audio, **settings: searched.append(1) or _voiced(voiced)(audio))
    result = lyrics_transcriber.analyze_lyrics(audio=_noise(40), sr=RATE, track='Morning Light', top_moods=moods)
    quiet = lyrics_transcriber._make_instrumental_sentinel()[0]
    assert np.array_equal(result['embedding'], HEARD if is_sung else quiet)
    assert len(searched) == asked


def test_a_failed_voice_detection_leaves_the_word_to_the_student(heard, without_plugin, monkeypatch):
    def broken(audio, **settings):
        raise RuntimeError('no voice model')

    heard.student.singing = 0.8
    monkeypatch.setattr(silero_onnx, 'analyze_audio', broken)
    result = lyrics_transcriber.analyze_lyrics(audio=_noise(40), sr=RATE, track='Morning Light')
    assert np.array_equal(result['embedding'], HEARD)


@pytest.mark.parametrize('skip, is_heard', [(True, False), (False, True)])
def test_an_instrumental_song_of_musicnn_is_not_even_heard(heard, without_plugin, monkeypatch, skip, is_heard):
    monkeypatch.setattr(config, 'LYRICS_MUSICNN_SKIP', skip)
    result = lyrics_transcriber.analyze_lyrics(
        audio=_noise(40), sr=RATE, track='Morning Light', top_moods={'instrumental': 0.8, 'ambient': 0.5}
    )
    quiet = lyrics_transcriber._make_instrumental_sentinel()[0]
    assert np.array_equal(result['embedding'], HEARD if is_heard else quiet)
    assert bool(heard.student.feeds) == is_heard


def test_a_broken_answer_is_an_error_and_never_stored(heard, without_plugin):
    heard.student.singing = float('nan')
    with pytest.raises(RuntimeError, match='not a number'):
        lyrics_transcriber.analyze_lyrics(audio=_noise(40), sr=RATE, track='Morning Light')


def test_the_singing_limit_comes_from_the_configuration(heard, without_plugin, monkeypatch):
    heard.student.singing = 0.4
    monkeypatch.setattr(config, 'LYRICS_STUDENT_MIN_SINGING', 0.3)
    result = lyrics_transcriber.analyze_lyrics(audio=_noise(40), sr=RATE, track='Morning Light')
    assert np.array_equal(result['embedding'], HEARD)


def test_the_audio_is_never_heard_when_that_is_switched_off(heard, without_plugin, monkeypatch):
    monkeypatch.setattr(config, 'LYRICS_ASR_ENABLE', False)
    lyrics_transcriber.analyze_lyrics(audio=_noise(40), sr=RATE, track='Morning Light')
    assert not heard.student.feeds


def test_an_asr_backend_writes_the_text_in_place_of_the_student(heard, monkeypatch):
    asked = []
    backend = types.SimpleNamespace(
        transcribe=lambda audio, sr, language=None: asked.append(len(audio)) or {'text': '', 'language': 'en'}
    )
    monkeypatch.setattr(lyrics_transcriber, 'get_asr_backend', lambda: backend)
    monkeypatch.setattr(lyrics_transcriber, '_apply_vad', lambda audio, sr, vocal_prior=False: audio[: 20 * RATE])
    lyrics_transcriber.analyze_lyrics(audio=_noise(40), sr=RATE, track='Morning Light')
    assert asked == [20 * RATE] and not heard.student.feeds


def test_the_models_load_once_the_student_on_cpu_and_are_released(monkeypatch):
    opened = []
    session = types.SimpleNamespace(get_providers=lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(student_onnx, '_models', None)
    monkeypatch.setattr(student_onnx, '_check_free_memory', lambda: None)
    monkeypatch.setattr(student_onnx, '_open',
                        lambda path, label, cpu_only: opened.append((label, cpu_only)) or session)
    first = student_onnx.load_student()
    assert student_onnx.load_student() is first
    assert opened == [('whisper_encoder', False), ('lyrics_student', True)]
    monkeypatch.setattr(lyrics._asr_backend, 'get_asr_backend', lambda: None)
    assert lyrics.is_lyrics_loaded()
    assert student_onnx.unload() and not student_onnx.is_loaded() and not student_onnx.unload()


@pytest.mark.parametrize('usable, seen, threads', [(None, 4, 1), (None, 16, 5), (None, 28, 9), (2, 16, 1), (None, None, 1)])
def test_one_thread_for_every_three_usable_cores(monkeypatch, usable, seen, threads):
    monkeypatch.setattr(student_onnx, 'usable_cpu_count', lambda: usable)
    monkeypatch.setattr(student_onnx.os, 'cpu_count', lambda: seen)
    assert student_onnx._threads() == threads


def test_with_short_memory_the_song_is_stored_as_instrumental_and_not_tried_again(without_plugin, monkeypatch, caplog):
    import psutil

    monkeypatch.setattr(student_onnx, '_models', None)
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: types.SimpleNamespace(available=1.2 * 1024 ** 3))
    result = lyrics_transcriber.analyze_lyrics(audio=_noise(40), sr=RATE, track='Morning Light')
    embedding, axes = lyrics_transcriber._make_instrumental_sentinel()
    assert np.array_equal(result['embedding'], embedding) and np.array_equal(result['axis_vector'], axes)
    assert 'LYRICS_STUDENT_MIN_FREE_RAM_GB' in caplog.text and not student_onnx.is_loaded()


def test_the_memory_limit_comes_from_the_configuration(monkeypatch):
    import psutil

    monkeypatch.setattr(psutil, 'virtual_memory', lambda: types.SimpleNamespace(available=1.2 * 1024 ** 3))
    with pytest.raises(student_onnx.LoadRefused, match='1.2 GB of memory free, 1.5 GB needed'):
        student_onnx._check_free_memory()
    monkeypatch.setattr(config, 'LYRICS_STUDENT_MIN_FREE_RAM_GB', 1.0)
    student_onnx._check_free_memory()
