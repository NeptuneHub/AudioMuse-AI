# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Beats, downbeats and bar positions for Smart Fade.

Library analysis runs overlapping windows across the song. The transition API
can also run one window for a track without saved timestamps. Both use the Beat This! small tracker (ISMIR 2024, code
and weights under the MIT licence) from beat_this_small.onnx
(BEAT_THIS_MODEL_PATH, downloaded from the model release), exported by
scripts/onnx_export/export_beat_this_to_onnx.py.

Main Features:
* The log-mel front end matches upstream's torchaudio one: 22.05 kHz, a
  1024-point STFT divided by sqrt(1024), hop 441 (50 frames a second), 128
  slaney mel bands from 30 Hz to 11 kHz, log(1 + 1000 x). The window sits
  BORDER frames into the fixed 1500-frame input, padded with silence, as
  upstream's chunking does.
* smart_fade_beat_decoder (CASM method) turns the activations into beat and
  downbeat timestamps.
* rhythm fits one regular grid through the beats, numbered by whole steps of
  the period so a missed or an extra beat keeps its place, with Huber weights,
  over the span where the mix can happen (the whole window when the span
  holds under MIN_FIT_BEATS). The residual and coverage there say how steady
  the beat is (steady).
* The bar position (phase: the grid beat that starts a bar) comes from the
  downbeats in that span, so a bar of another length elsewhere in the window
  does not matter. It needs BAR_BEATS beats a bar on BAR_AGREEMENT of the
  downbeat gaps and of the phase votes, and a bar length within BAR_TOLERANCE
  of four periods; otherwise it is None.
* The transition planner shares one CPU session capped at THREADS. Album
  workers run whole-track inference one window at a time on the GPU the shared
  provider chain offers (CUDA, CoreML or a plugin accelerator scoped to
  MODEL_LABEL), alongside CPU key detection, building the next window's log-mel
  while the GPU runs the current one. The last window of a track hands the
  CUDA arena back, so the session keeps only its weights between tracks. A GPU
  that falls back to CPU at load is logged; only a failed model run sends the
  track to CPU, where TRACK_WINDOWS windows run concurrently. legacy_events is
  the one-window peak picker used before catalogue beat analysis.
"""

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import config
from tasks import smart_fade_beat_decoder

logger = logging.getLogger(__name__)

RATE = 22050
N_FFT = 1024
HOP = 441
FPS = RATE / HOP
MELS = 128
F_MIN = 30.0
F_MAX = 11000.0
LOG_MULTIPLIER = 1000.0
FRAMES = 1500
BORDER = 6
USABLE_FRAMES = FRAMES - 2 * BORDER
WINDOW_SECONDS = (USABLE_FRAMES - 1) * HOP / RATE
THREADS = 4
TRACK_WINDOWS = 2
CUDA_ARENA_BYTES = 768 * 1024 * 1024
MODEL_LABEL = 'smart_fade_beats'
VERSION = 'beat_this_casm_7f_v1'
MIN_BEATS = 4
MIN_FIT_BEATS = 12
STEADY_SECONDS = 0.04
MIN_COVERAGE = 0.8
BAR_BEATS = 4
HALF_BAR_BEATS = 2
TRIPLE_BEATS = 3
MIN_DOWNBEATS = 3
BAR_AGREEMENT = 0.75
BAR_TOLERANCE = 0.02
HUBER = 1.345
FIT_PASSES = 3
NO_STEADY_BEAT = 'No steady beat to match.'

_session = None
_worker_gpu = None
_worker_gpu_failed = False
_lock = threading.Lock()
_front = None


class BeatModelError(ValueError):
    pass


def _model():
    global _session
    with _lock:
        if _session is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = THREADS
            options.inter_op_num_threads = 1
            options.enable_cpu_mem_arena = False
            options.add_session_config_entry('session.intra_op.allow_spinning', '0')
            try:
                _session = ort.InferenceSession(config.BEAT_THIS_MODEL_PATH, sess_options=options,
                                                providers=['CPUExecutionProvider'])
            except Exception as exc:
                logger.exception('Smart fade beat model %s could not be loaded; transitions play the default crossfade',
                                 config.BEAT_THIS_MODEL_PATH)
                raise BeatModelError('The beat model could not be loaded.') from exc
        return _session


def _worker_gpu_model():
    global _worker_gpu, _worker_gpu_failed
    from service_roles import ROLE_ENV, WORKER_ENV_VALUE

    if os.environ.get(ROLE_ENV) != WORKER_ENV_VALUE:
        return None

    with _lock:
        if _worker_gpu is not None or _worker_gpu_failed:
            return _worker_gpu
        _worker_gpu_failed = True

        import onnxruntime as ort

        from .onnx_utils import resolve_providers

        chain = resolve_providers(allow_coreml=True, label=MODEL_LABEL, cuda_options={
            'device_id': '0',
            'arena_extend_strategy': 'kSameAsRequested',
            'cudnn_conv_algo_search': 'HEURISTIC',
            'cudnn_conv_use_max_workspace': '0',
            'gpu_mem_limit': str(CUDA_ARENA_BYTES),
            'use_tf32': '0',
        })
        wanted = [name for name, _options in chain if name != 'CPUExecutionProvider']
        if not wanted:
            return None

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        try:
            session = ort.InferenceSession(config.BEAT_THIS_MODEL_PATH, sess_options=options,
                                           providers=[name for name, _options in chain],
                                           provider_options=[provider for _name, provider in chain])
        except Exception:
            logger.warning('Smart Fade beat model could not start on %s; using CPU for this album', wanted,
                           exc_info=True)
            return None
        active = session.get_providers()
        if active[0] == 'CPUExecutionProvider':
            logger.warning('Smart Fade beat model asked for %s but ONNX Runtime registered only %s; '
                           'using CPU for this album', wanted, active)
            return None
        session.disable_fallback()

        release = None
        if active[0] == 'CUDAExecutionProvider':
            release = ort.RunOptions()
            release.add_run_config_entry('memory.enable_memory_arena_shrinkage', 'gpu:0')
        _worker_gpu = (session, release)
        _worker_gpu_failed = False
        logger.info('Smart Fade Beat This! is running on %s with one active window', active[0])
        return _worker_gpu


def _disable_worker_gpu():
    global _worker_gpu, _worker_gpu_failed
    with _lock:
        _worker_gpu = None
        _worker_gpu_failed = True


def release_worker_gpu_model():
    global _worker_gpu, _worker_gpu_failed
    with _lock:
        _worker_gpu = None
        _worker_gpu_failed = False


def _filters():
    global _front
    if _front is None:
        import librosa
        from scipy.signal import get_window

        bank = librosa.filters.mel(sr=RATE, n_fft=N_FFT, n_mels=MELS, fmin=F_MIN, fmax=F_MAX, htk=False, norm=None)
        _front = (bank.astype(np.float32), get_window('hann', N_FFT, fftbins=True))
    return _front


def log_mel(audio):
    import librosa

    bank, window = _filters()
    spectrum = np.abs(librosa.stft(np.asarray(audio, dtype=np.float32), n_fft=N_FFT, hop_length=HOP, window=window,
                                   center=True, pad_mode='reflect')) / np.sqrt(N_FFT)
    return np.log1p(LOG_MULTIPLIER * (bank @ spectrum)).T.astype(np.float32)


def _window_input(audio, rate):
    import soxr

    signal = np.asarray(audio, dtype=np.float32)
    if rate != RATE:
        signal = soxr.resample(signal, rate, RATE).astype(np.float32)
    spect = log_mel(signal)[:USABLE_FRAMES]
    window = np.zeros((1, FRAMES, MELS), dtype=np.float32)
    window[0, BORDER:BORDER + spect.shape[0]] = spect
    return window, spect.shape[0]


def logits(audio, rate, *, session=None):
    return _window_logits(_window_input(audio, rate), session)


def _window_logits(prepared, session=None, run_options=None):
    window, frames = prepared
    try:
        model = session if session is not None else _model()
        beat, downbeat = model.run(None, {'spect': window}, run_options)
    except BeatModelError:
        raise
    except Exception as exc:
        if session is not None:
            raise
        logger.exception('Smart fade beat model failed on a window; a transition plays the default crossfade, '
                         'an analysis leaves the song for the next run')
        raise BeatModelError('The beat model failed.') from exc
    return beat[0, BORDER:BORDER + frames], downbeat[0, BORDER:BORDER + frames]


def events(audio, rate):
    return _casm_from_logits(*logits(audio, rate))


def legacy_events(audio, rate):
    beat, downbeat = logits(audio, rate)

    def peaks(values):
        if not values.size:
            return np.empty(0)
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(values, 3, constant_values=-np.inf), 7)
        frames = np.flatnonzero((values > 0.0) & (values == windows.max(axis=1)))
        return np.asarray([group.mean() for group in np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1)
                           if group.size]) / FPS

    timestamps, downbeats = peaks(beat), peaks(downbeat)
    if timestamps.size and downbeats.size:
        downbeats = np.unique(timestamps[np.abs(downbeats[:, None] - timestamps).argmin(axis=1)])
    return {'beats': timestamps, 'downbeats': downbeats}


def _casm_from_logits(beat, downbeat):
    try:
        beats, downbeats = smart_fade_beat_decoder.decode(beat, downbeat, FPS)
    except (ValueError, FloatingPointError) as exc:
        logger.warning('Smart Fade CASM could not decode the beat activations', exc_info=True)
        raise BeatModelError('CASM could not decode the beat activations.') from exc
    return {'beats': beats, 'downbeats': downbeats}


def _gpu_logits(windows, rate, session, release):
    from .onnx_utils import prepared_inputs

    found = []
    with prepared_inputs(windows, lambda window: _window_input(window[0], rate)) as inputs:
        for number, prepared in enumerate(inputs, 1):
            try:
                found.append(_window_logits(prepared, session, release if number == len(windows) else None))
            except Exception:
                logger.warning('Smart Fade beat model failed on the GPU; retrying the track on CPU', exc_info=True)
                _disable_worker_gpu()
                return None
    return found


def _track_logits(windows, rate):
    gpu = _worker_gpu_model()
    if gpu is not None:
        found = _gpu_logits(windows, rate, *gpu)
        if found is not None:
            return found

    with ThreadPoolExecutor(max_workers=TRACK_WINDOWS, thread_name_prefix='smart-fade-windows') as pool:
        return list(pool.map(lambda window: logits(window[0], rate), windows))


def track_events(audio, rate):
    margin = round(2 * FPS)
    step = USABLE_FRAMES - 2 * margin
    count = int((audio.size - 1) * FPS / rate) + 1
    windows = []
    for frame in range(0, count, step):
        left = max(0, frame - margin)
        right = min(count, frame + step + margin)
        start = round(left * rate / FPS)
        end = min(audio.size, round(right * rate / FPS))
        windows.append((audio[start:end], slice(frame - left, min(count, frame + step) - left)))
    if not windows:
        return _casm_from_logits(np.empty(0), np.empty(0))
    found = _track_logits(windows, rate)
    return _casm_from_logits(np.concatenate([beat[keep] for (beat, _), (_, keep) in zip(found, windows)]),
                             np.concatenate([downbeat[keep] for (_, downbeat), (_, keep) in zip(found, windows)]))


def _numbered(beats, period):
    kept, index = [beats[0]], [0]
    for time in beats[1:]:
        steps = int(round((time - kept[-1]) / period))
        if steps >= 1:
            kept.append(time)
            index.append(index[-1] + steps)
    return np.asarray(kept), np.asarray(index, dtype=np.float64)


def _huber_line(index, times):
    period, first = np.polyfit(index, times, 1)
    for _ in range(FIT_PASSES):
        residual = times - (first + period * index)
        scale = 1.4826 * np.median(np.abs(residual - np.median(residual))) + 1e-4
        limit = HUBER * scale
        weights = np.where(np.abs(residual) <= limit, 1.0, limit / np.maximum(np.abs(residual), 1e-12))
        period, first = np.polyfit(index, times, 1, w=np.sqrt(weights))
    return float(period), float(first), times - (first + period * index)


def rhythm(beats, downbeats, span=None):
    beats = np.sort(np.asarray(beats, dtype=np.float64))
    if beats.size < MIN_BEATS:
        raise ValueError(NO_STEADY_BEAT)
    low, high = span if span is not None else (-np.inf, np.inf)
    period = float(np.median(np.diff(beats)))
    for _ in range(2):
        kept, index = _numbered(beats, period)
        inside = (kept >= low) & (kept <= high)
        if inside.sum() < MIN_FIT_BEATS:
            inside = np.ones_like(inside)
        if kept[inside].size < MIN_BEATS:
            raise ValueError(NO_STEADY_BEAT)
        period, first, residual = _huber_line(index[inside], kept[inside])
        if period <= 0:
            raise ValueError(NO_STEADY_BEAT)
    count = int(index[-1]) + 1
    grid = first + period * np.arange(count)
    seen = index[inside]
    spread = float(1.4826 * np.median(np.abs(residual)))
    coverage = float(np.unique(seen).size / (seen[-1] - seen[0] + 1))
    keep = grid >= 0.0
    downbeats = np.asarray(downbeats, dtype=np.float64)
    phase, meter = _bar_phase(downbeats[(downbeats >= low) & (downbeats <= high)], period, first)
    offset = int(np.argmax(keep)) if keep.any() else 0
    return {
        'tempo': 60.0 / period, 'period': period, 'grid': grid[keep],
        'phase': None if phase is None else (phase - offset) % BAR_BEATS, 'meter': meter,
        'residual': spread, 'coverage': coverage,
        'steady': spread <= STEADY_SECONDS and coverage >= MIN_COVERAGE,
    }


def _agree(gaps, step):
    return bool(gaps.size) and float(np.mean((gaps > 0) & (gaps % step == 0))) >= BAR_AGREEMENT


def _bar_phase(downbeats, period, first):
    if downbeats.size < MIN_DOWNBEATS:
        return None, None
    index = np.round((downbeats - first) / period)
    on_grid = np.abs(downbeats - (first + index * period)) <= 0.25 * period
    index = index[on_grid].astype(int)
    if index.size < MIN_DOWNBEATS:
        return None, None
    gaps = np.diff(index)
    if _agree(gaps, BAR_BEATS):
        single = gaps == BAR_BEATS
        if single.any():
            bar = float(np.median(np.diff(downbeats[on_grid])[single]))
            if abs(bar / (BAR_BEATS * period) - 1.0) > BAR_TOLERANCE:
                return None, BAR_BEATS
        votes = np.bincount(index % BAR_BEATS, minlength=BAR_BEATS)
        best = int(np.argmax(votes))
        return (best if votes[best] >= BAR_AGREEMENT * index.size else None), BAR_BEATS
    if _agree(gaps, HALF_BAR_BEATS):
        return None, BAR_BEATS
    if _agree(gaps, TRIPLE_BEATS):
        return None, TRIPLE_BEATS
    return None, None


def downbeat_times(found):
    if found['phase'] is None:
        return np.zeros(0)
    return found['grid'][found['phase']::BAR_BEATS]


def warm():
    logits(np.zeros(RATE, dtype=np.float32), RATE)
