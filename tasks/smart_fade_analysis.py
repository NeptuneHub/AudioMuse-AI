# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Whole-track beat events and local tonal estimates for Smart Fade.

Library analysis (tasks/analysis/album.py) runs it once per song when
SMART_FADE_ADVANCED is on and saves the result in score.smart_fade_analysis.
The transition API and the Smart Fade order read it back; a song without it,
or every song while the switch is off, keeps the song-wide tempo and key and
the online beat tracker.

Main Features:
* Beat and downbeat timestamps over the whole song plus a BPM from its steady
  sections; an earlier profile of the same length keeps its beats
* Keys of overlapping eight-second windows, the intro, the outro and the song
* clashes() tells a beat lock whose overlapping keys sit far apart on the
  circle of fifths, a minor key counted as its relative major
"""

import os

import numpy as np

import config
from . import smart_fade_beats

LEGACY_VERSION = f"{smart_fade_beats.VERSION}:1"
VERSION = f"{smart_fade_beats.VERSION}:2"
SUPPORTED_VERSIONS = (VERSION, LEGACY_VERSION)
RATE = smart_fade_beats.RATE
TONAL_SECONDS = 8
TONAL_STEP_SECONDS = 3
CHROMA_FFT = 4096
CHROMA_HOP = 1024
CHROMA_MEDIAN = 13
CHROMA_BATCH_FRAMES = 512
MIN_KEY_MARGIN = 0.06
CLASH_STEPS = 4
NOTES =('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')
_PROFILES = np.stack([
    np.roll(profile, tonic)
    for profile in (
        [5, 2, 3.5, 2, 4.5, 4, 2, 5, 2, 3.5, 1.5, 4],
        [5, 2, 3.5, 4.5, 2, 4, 2, 5, 3.5, 2, 1.5, 4],
    )
    for tonic in range(12)
])
_PROFILES -= _PROFILES.mean(axis=1, keepdims=True)
_PROFILES /= np.linalg.norm(_PROFILES, axis=1, keepdims=True)


def available():
    from .neural_fingerprint import is_enabled

    return bool(config.SMART_FADE_ADVANCED) and is_enabled() and os.path.isfile(config.BEAT_THIS_MODEL_PATH)


def readable_versions():
    return list(SUPPORTED_VERSIONS) if config.SMART_FADE_ADVANCED else []


def _usable(profile):
    return isinstance(profile, dict) and profile.get('version') in SUPPORTED_VERSIONS


def _tone(chroma):
    centered = chroma - chroma.mean()
    magnitude = np.linalg.norm(centered)
    if magnitude <= 1e-10:
        return None
    scores = _PROFILES @ (centered / magnitude)
    first, second = np.argsort(scores)[-1:-3:-1]
    margin = float(scores[first] - scores[second])
    if margin < MIN_KEY_MARGIN:
        return None
    return [NOTES[first % 12], 'major' if first < 12 else 'minor', round(margin, 4)]


def _chroma_frames(audio):
    import librosa
    from scipy.ndimage import median_filter

    count = max(0, 1 + (audio.size - CHROMA_FFT) // CHROMA_HOP)
    chroma = np.empty((12, count), dtype=np.float32)
    margin = CHROMA_MEDIAN // 2
    for start in range(0, count, CHROMA_BATCH_FRAMES):
        stop = min(count, start + CHROMA_BATCH_FRAMES)
        left, right = max(0, start - margin), min(count, stop + margin)
        samples = audio[left * CHROMA_HOP:(right - 1) * CHROMA_HOP + CHROMA_FFT]
        frames = np.abs(librosa.stft(samples, n_fft=CHROMA_FFT, hop_length=CHROMA_HOP, center=False))
        harmonic = median_filter(frames, size=(1, CHROMA_MEDIAN))
        transient = median_filter(frames, size=(CHROMA_MEDIAN, 1))
        harmonic **= 2
        frames *= harmonic / np.maximum(harmonic + transient ** 2, 1e-12)
        frames = frames[:, start - left:stop - left]
        chroma[:, start:stop] = librosa.feature.chroma_stft(
            S=frames ** 2, sr=RATE, n_fft=CHROMA_FFT, tuning=0.0, norm=None,
        )
    return chroma


def _track_tones(signal):
    chroma = _chroma_frames(signal)
    if not chroma.shape[1]:
        return {'key': None, 'intro': None, 'outro': None}, []
    seconds = signal.size / RATE
    centers = (np.arange(chroma.shape[1]) * CHROMA_HOP + CHROMA_FFT / 2) / RATE
    sums = np.pad(np.cumsum(chroma, axis=1, dtype=np.float64), ((0, 0), (1, 0)))

    def tone(start, stop):
        first, last = np.searchsorted(centers, (start, stop))
        return _tone(sums[:, last] - sums[:, first])

    edge = min(3 * TONAL_SECONDS, max(TONAL_SECONDS, seconds / 2))
    summary = {'key': tone(0, seconds), 'intro': tone(0, edge), 'outro': tone(seconds - edge, seconds)}
    windows = 1 + int(np.ceil(max(0, seconds - TONAL_SECONDS) / TONAL_STEP_SECONDS))
    tones = [tone(start, start + TONAL_SECONDS) for start in range(0, windows * TONAL_STEP_SECONDS, TONAL_STEP_SECONDS)]
    return summary, tones


def _track_tempo(beats):
    tempos = []
    sections = np.split(beats, np.flatnonzero(np.diff(beats // 30)) + 1)
    for section in sections:
        if section.size < smart_fade_beats.MIN_BEATS:
            continue
        try:
            fit = smart_fade_beats.rhythm(section - section[0], ())
        except ValueError:
            continue
        if fit['steady']:
            tempos.append(fit['tempo'])
    return round(float(np.quantile(tempos, 0.5, method='nearest')), 2) if tempos else None


def analyze(audio, rate, previous=None):
    import soxr

    signal = np.asarray(audio, dtype=np.float32)
    if rate != RATE:
        signal = soxr.resample(signal, rate, RATE)
    seconds = round(signal.size / RATE, 4)
    if _usable(previous) and abs(previous['seconds'] - seconds) <= 0.02:
        bpm = previous['summary']['bpm']
        beats, downbeats = previous['beats'], previous['downbeats']
    else:
        events = smart_fade_beats.track_events(signal, RATE)
        bpm = _track_tempo(events['beats'])
        beats = np.round(events['beats'], 4).tolist()
        downbeats = np.round(events['downbeats'], 4).tolist()
    summary, tones = _track_tones(signal)
    return {
        'version': VERSION,
        'seconds': seconds,
        'summary': {'bpm': bpm, **summary},
        'beats': beats,
        'downbeats': downbeats,
        'tones': tones,
    }


def region_key(profile, start, end):
    tones = profile['tones']
    if end <= start or not tones:
        return None
    if profile.get('version') == VERSION:
        starts = np.arange(len(tones)) * TONAL_STEP_SECONDS
        centers = (starts + np.minimum(starts + TONAL_SECONDS, profile['seconds'])) / 2
        start, end = max(0.0, start), min(profile['seconds'], end)
        if end <= start:
            return None
        first, last = np.searchsorted(centers, (start, end))
        if first == last:
            first = int(np.argmin(np.abs(centers - ((start + end) / 2))))
            last = first + 1
    else:
        first = max(0, int(start // TONAL_SECONDS))
        last = min(len(tones), int(np.ceil(end / TONAL_SECONDS)))
    found = [tone for tone in tones[first:last] if tone is not None]
    if not found or any(tone[:2] != found[0][:2] for tone in found):
        return None
    return found[0][:2]


def _wheel(tone):
    return 7 * (NOTES.index(tone[0]) + (3 if tone[1] == 'minor' else 0)) % 12


def clashes(first, second):
    if not first or not second or first[0] not in NOTES or second[0] not in NOTES:
        return False
    steps = abs(_wheel(first) - _wheel(second))
    return min(steps, 12 - steps) >= CLASH_STEPS


def persist(item_id, profile):
    from database import get_db
    from psycopg2.extras import Json

    with get_db() as conn, conn.cursor() as cur:
        cur.execute('UPDATE score SET smart_fade_analysis = %s WHERE item_id = %s', (Json(profile), item_id))
        updated = cur.rowcount > 0
        conn.commit()
    return updated


def stored(item_ids):
    from database import get_db

    if not item_ids or not config.SMART_FADE_ADVANCED:
        return {}
    with get_db().cursor() as cur:
        cur.execute('SELECT item_id, smart_fade_analysis FROM score WHERE item_id = ANY(%s)', (list(item_ids),))
        return {item_id: profile for item_id, profile in cur if _usable(profile)}
