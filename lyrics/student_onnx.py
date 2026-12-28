# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Hears the lyrics embedding of a song straight from its audio.

Used by lyrics_transcriber for a song without lyrics on the music server and on
the lyrics APIs. No text is written: the Whisper-small encoder listens to the
song and the lyrics student turns what it hears into the vector gte_onnx would
give for the real lyrics.

Main Features:
* The song is heard the way the student was trained: the first 240 seconds in
  windows of 30, whole, without cutting the parts where nobody sings. Only the
  empty end of the last window is left out.
* The encoder joins the sound two steps at a time after its fourth layer (40 ms
  instead of 20), which saves a third of its work. The same file runs on CPU and
  GPU. An accelerator of a plugin always gets whole windows, because it may
  prepare the model again for every new length.
* The title helps when there is one; remaster, live and similar additions are
  removed from it first, and an unknown title is a vector of zeros.
* Also answers how sure the student is that somebody sings (0 to 1), so an
  instrumental song can be recognised.
* Lazy thread-safe load with a free memory check (raises LoadRefused), and an
  unload hook. The student runs on CPU, the encoder on the accelerator when
  there is one.
* One thread for every three cores, so the rest of the machine stays free.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from typing import NamedTuple, Optional, Tuple

import numpy as np

from cpu_budget import usable_cpu_count

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 80
WINDOW_SAMPLES = SAMPLE_RATE * 30
WINDOW_MELS = WINDOW_SAMPLES // HOP_LENGTH
WINDOW_FRAMES = 750
MELS_PER_FRAME = WINDOW_MELS // WINDOW_FRAMES
FRAME_SAMPLES = HOP_LENGTH * MELS_PER_FRAME
MAX_WINDOWS = 8
MIN_LAST_WINDOW_SAMPLES = SAMPLE_RATE * 5
ENCODER_FILE = 'lyrics_encoder_v2.onnx'
STUDENT_FILE = 'lyrics_student_v2.onnx'
ENCODER_LENGTH = 'mel_steps'
ANY_LENGTH_PROVIDERS = {'CPUExecutionProvider', 'CUDAExecutionProvider'}
TITLE_EXTRA = re.compile(
    r'remaster|live|version|feat|ft\.|with |mix|edit|mono|stereo|demo|bonus|acoustic|instrumental|karaoke|explicit'
    r'|deluxe|single|album|take \d',
    re.IGNORECASE,
)


class LoadRefused(RuntimeError):
    pass


class _Models(NamedTuple):
    folder: str
    encoder: object
    student: object
    mel_filters: np.ndarray


_models: Optional[_Models] = None
_load_lock = threading.Lock()


def _threads() -> int:
    return max(1, (usable_cpu_count() or os.cpu_count() or 1) // 3)


def _check_free_memory() -> None:
    from config import LYRICS_STUDENT_MIN_FREE_RAM_GB as needed

    try:
        import psutil
    except ImportError:
        return
    free = psutil.virtual_memory().available / 1024 ** 3
    if free < needed:
        raise LoadRefused(f'{free:.1f} GB of memory free, {needed} GB needed (LYRICS_STUDENT_MIN_FREE_RAM_GB)')


def _open(path: str, label: str, cpu_only: bool):
    import onnxruntime as ort

    from tasks.onnx_utils import create_onnx_session, resolve_providers

    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.intra_op_num_threads = _threads()
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    providers = resolve_providers(label=label, cpu_only_default=cpu_only)
    if {name for name, _ in providers} - ANY_LENGTH_PROVIDERS:
        options.add_free_dimension_override_by_name(ENCODER_LENGTH, WINDOW_MELS)
    return create_onnx_session(path, provider_options=providers, sess_options=options, label=label)


def load_student() -> _Models:
    global _models
    from config import LYRICS_STUDENT_MODEL_DIR as folder

    with _load_lock:
        if _models is None or _models.folder != folder:
            import librosa

            _check_free_memory()
            filters = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, fmin=0, fmax=SAMPLE_RATE / 2)
            encoder = _open(os.path.join(folder, ENCODER_FILE), 'whisper_encoder', cpu_only=False)
            student = _open(os.path.join(folder, STUDENT_FILE), 'lyrics_student', cpu_only=True)
            _models = _Models(folder, encoder, student, filters.astype(np.float32))
            logger.info('Lyrics student ready (encoder on %s, student on %s, %d threads)',
                        encoder.get_providers()[0], student.get_providers()[0], _threads())
        return _models


def bare_title(title: Optional[str]) -> str:
    title = re.sub(r'[(\[]([^)\]]*)[)\]]', lambda part: ' ' if TITLE_EXTRA.search(part[1]) else part[0], title or '')
    pieces = re.split(r'\s+-\s+', title)
    while len(pieces) > 1 and TITLE_EXTRA.search(pieces[-1]):
        pieces.pop()
    return ' '.join(' - '.join(pieces).split())


def cut_windows(audio: np.ndarray) -> list:
    pieces = [audio[at:at + WINDOW_SAMPLES] for at in range(0, max(1, len(audio)), WINDOW_SAMPLES)][:MAX_WINDOWS]
    return [piece for number, piece in enumerate(pieces) if number == 0 or len(piece) >= MIN_LAST_WINDOW_SAMPLES]


def _log_mel(window: np.ndarray, mel_filters: np.ndarray) -> np.ndarray:
    import librosa

    padded = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
    padded[:len(window)] = window
    spectrum = librosa.stft(padded, n_fft=N_FFT, hop_length=HOP_LENGTH, window='hann', center=True, pad_mode='reflect')
    log_spec = np.log10(np.maximum(mel_filters @ np.abs(spectrum[:, :WINDOW_MELS]) ** 2, 1e-10))
    return ((np.maximum(log_spec, log_spec.max() - 8.0) + 4.0) / 4.0).astype(np.float32)


def _title_vector(title: Optional[str]) -> np.ndarray:
    from .gte_onnx import embed_text

    title = bare_title(title)
    vector = embed_text(title) if title else None
    if vector is None:
        from config import LYRICS_EMBEDDING_DIMENSION

        return np.zeros(LYRICS_EMBEDDING_DIMENSION, dtype=np.float32)
    return vector.astype(np.float32)


def hear_lyrics(audio: np.ndarray, sr: int, title: Optional[str] = None) -> Tuple[np.ndarray, float]:
    started = time.time()
    if sr != SAMPLE_RATE:
        import librosa

        audio = librosa.resample(np.asarray(audio, dtype=np.float32), orig_sr=sr, target_sr=SAMPLE_RATE)
    models, windows = load_student(), cut_windows(audio)
    whole = models.encoder.get_inputs()[0].shape[-1] == WINDOW_MELS
    used = np.array([int(np.ceil(len(window) / FRAME_SAMPLES)) for window in windows], dtype=np.int64)
    title_vector = _title_vector(title)
    frames = np.zeros((len(windows), WINDOW_FRAMES, len(title_vector)), dtype=np.float32)
    for number, window in enumerate(windows):
        count = WINDOW_FRAMES if whole else min(WINDOW_FRAMES, used[number] + 1)
        mel = _log_mel(window, models.mel_filters)[:, :count * MELS_PER_FRAME]
        frames[number, :count] = models.encoder.run(None, {'input_features': mel[None]})[0][0]
    embedding, singing = models.student.run(
        ['embedding', 'singing'], {'frames': frames, 'used': used, 'title': title_vector}
    )
    if not (np.isfinite(embedding).all() and np.isfinite(singing)):
        raise RuntimeError('Lyrics student gave a broken answer for this song (not a number).')
    logger.info('Lyrics student: %.0f s of audio heard in %.1f s, somebody sings: %.2f',
                len(audio) / SAMPLE_RATE, time.time() - started, float(singing))
    return embedding.astype(np.float32), float(singing)


def is_loaded() -> bool:
    return _models is not None


def unload() -> bool:
    global _models
    with _load_lock:
        released, _models = _models is not None, None
    return released
