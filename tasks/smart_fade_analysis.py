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
The transition API and the Smart Fade order read it back; the transition API
also builds a missing one on the fly (backfill). Every song while the switch
is off, or one that cannot be analysed, keeps the song-wide tempo and key and
the online beat tracker.

Main Features:
* Beat and downbeat timestamps over the whole song plus a BPM from its steady
  sections and one for its first and last EDGE_SECONDS (where the mixes
  happen); the beat model runs beside the key part, same output as in turn
* Keys of overlapping eight-second windows, the intro, the outro and the song;
  a song cut at AUDIO_LOAD_TIMEOUT stores no outro key nor outro BPM. In the
  worker the key's median filters use every usable CPU but RESERVED_THREADS
  (the beat model's feeder and the next song's decode), never under
  HPSS_THREADS; elsewhere HPSS_THREADS. The worker computes the next batch's
  STFT while the filters run. Same numbers either way
* The analysis plans a song by whether it has a profile (IS NOT NULL), so it
  never reads one back; a new VERSION needs the column cleared
* backfill() decodes, analyses and saves the transition's songs that lack a
  current profile, exactly as the analysis does, one song at a time (lock)
* clashes() tells a beat lock whose overlapping keys sit far apart on the
  circle of fifths, a minor key counted as its relative major
"""

import functools
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import config
from cpu_budget import usable_cpu_count
from service_roles import ROLE_ENV, WORKER_ENV_VALUE
from . import smart_fade_beats
from .smart_fade_mix import EDGE_SECONDS, HPSS_THREADS, _medians

logger = logging.getLogger(__name__)
_backfill_lock = threading.Lock()

VERSION = smart_fade_beats.VERSION
RATE = smart_fade_beats.RATE
TONAL_SECONDS = 8
TONAL_STEP_SECONDS = 3
CHROMA_FFT = 4096
CHROMA_HOP = 1024
CHROMA_MEDIAN = 13
CHROMA_BATCH_FRAMES = 512
RESERVED_THREADS = 2
MIN_KEY_MARGIN = 0.06
CLASH_STEPS = 4
NOTES = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')
FLATS = {'DB': 'C#', 'EB': 'D#', 'GB': 'F#', 'AB': 'G#', 'BB': 'A#'}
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


@functools.cache
def _median_threads():
    if os.environ.get(ROLE_ENV) != WORKER_ENV_VALUE:
        return HPSS_THREADS
    return max(HPSS_THREADS, (usable_cpu_count() or os.cpu_count() or 1) - RESERVED_THREADS)


def _chroma_frames(audio):
    import librosa

    from .onnx_utils import prepared_inputs

    threads = _median_threads()
    count = max(0, 1 + (audio.size - CHROMA_FFT) // CHROMA_HOP)
    chroma = np.empty((12, count), dtype=np.float32)
    margin = CHROMA_MEDIAN // 2
    spans = [(start, min(count, start + CHROMA_BATCH_FRAMES)) for start in range(0, count, CHROMA_BATCH_FRAMES)]

    def magnitude(span):
        start, stop = span
        left, right = max(0, start - margin), min(count, stop + margin)
        samples = audio[left * CHROMA_HOP:(right - 1) * CHROMA_HOP + CHROMA_FFT]
        return start - left, np.abs(librosa.stft(samples, n_fft=CHROMA_FFT, hop_length=CHROMA_HOP, center=False))

    with prepared_inputs(spans, magnitude) as batches:
        for (start, stop), (offset, frames) in zip(spans, batches):
            harmonic, transient = _medians(frames, CHROMA_MEDIAN, threads)
            harmonic **= 2
            frames *= harmonic / np.maximum(harmonic + transient ** 2, 1e-12)
            frames = frames[:, offset:offset + stop - start]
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


def _section_tempo(beats, start, end):
    beats = np.asarray(beats, dtype=np.float64)
    section = beats[(beats >= start) & (beats < end)]
    if section.size < smart_fade_beats.MIN_BEATS:
        return None
    try:
        fit = smart_fade_beats.rhythm(section - section[0], ())
    except ValueError:
        return None
    return float(fit['tempo']) if fit['steady'] else None


def _track_tempo(beats):
    beats = np.asarray(beats, dtype=np.float64)
    tempos = [_section_tempo(beats, start, start + 30) for start in np.unique(beats // 30) * 30]
    tempos = [tempo for tempo in tempos if tempo is not None]
    return round(float(np.quantile(tempos, 0.5, method='nearest')), 2) if tempos else None


def _edge_tempos(beats, seconds):
    edge = min(EDGE_SECONDS, seconds / 2)
    intro, outro = _section_tempo(beats, 0.0, edge), _section_tempo(beats, seconds - edge, seconds + 1.0)
    return {'intro_bpm': None if intro is None else round(intro, 2), 'outro_bpm': None if outro is None else round(outro, 2)}


def _signal(audio, rate):
    import soxr

    signal = np.asarray(audio, dtype=np.float32)
    return signal if rate == RATE else soxr.resample(signal, rate, RATE)


def analyze(audio, rate, complete=True):
    signal = _signal(audio, rate)
    seconds = round(signal.size / RATE, 4)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='smart-fade-track-beats') as pool:
        tracked = pool.submit(smart_fade_beats.track_events, signal, RATE)
        keys, tones = _track_tones(signal)
        events = tracked.result()
    beats = np.round(events['beats'], 4).tolist()
    bpm = {'bpm': _track_tempo(events['beats']), **_edge_tempos(beats, seconds)}
    if not complete:
        keys['outro'] = None
        bpm['outro_bpm'] = None
    return {
        'version': VERSION,
        'seconds': seconds,
        'summary': {**bpm, **keys},
        'beats': beats,
        'downbeats': np.round(events['downbeats'], 4).tolist(),
        'tones': tones,
    }


def region_key(profile, start, end):
    tones = profile['tones']
    if end <= start or not tones:
        return None
    starts = np.arange(len(tones)) * TONAL_STEP_SECONDS
    centers = (starts + np.minimum(starts + TONAL_SECONDS, profile['seconds'])) / 2
    start, end = max(0.0, start), min(profile['seconds'], end)
    if end <= start:
        return None
    first, last = np.searchsorted(centers, (start, end))
    if first == last:
        first = int(np.argmin(np.abs(centers - ((start + end) / 2))))
        last = first + 1
    found = [tone for tone in tones[first:last] if tone is not None]
    if not found or any(tone[:2] != found[0][:2] for tone in found):
        return None
    return found[0][:2]


def wheel(note, scale):
    name = str(note or '').upper().replace(' ', '')
    name = FLATS.get(name, name)
    mode = str(scale or '').lower()
    if name not in NOTES or mode not in ('major', 'minor'):
        return None
    return 7 * (NOTES.index(name) + (3 if mode == 'minor' else 0)) % 12


def wheel_steps(first, second):
    if not first or not second:
        return None
    a, b = wheel(*first[:2]), wheel(*second[:2])
    if a is None or b is None:
        return None
    return min(abs(a - b), 12 - abs(a - b))


def clashes(first, second):
    steps = wheel_steps(first, second)
    return steps is not None and steps >= CLASH_STEPS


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
        cur.execute("SELECT item_id, smart_fade_analysis FROM score WHERE item_id = ANY(%s) "
                    "AND smart_fade_analysis->>'version' = %s", (list(item_ids), VERSION))
        return dict(cur)


def backfill(songs):
    from .analysis.song import decode_audio_once

    with _backfill_lock:
        found = stored(list(songs))
        for item_id, path in songs.items():
            if item_id in found:
                continue
            try:
                audio, rate = decode_audio_once(path)
                if audio is None:
                    logger.warning('Smart Fade could not decode %s to analyse it now; it keeps the song-wide values', item_id)
                    continue
                complete = not config.AUDIO_LOAD_TIMEOUT or len(audio) / rate < config.AUDIO_LOAD_TIMEOUT - 1
                profile = analyze(audio, rate, complete=complete)
            except smart_fade_beats.BeatModelError:
                continue
            except Exception:
                logger.exception('Smart Fade could not analyse %s now; it keeps the song-wide values', item_id)
                continue
            if not persist(item_id, profile):
                logger.warning('Smart Fade analysed %s now but did not save it: no score row', item_id)
                continue
            logger.info('Smart Fade analysed %s now and saved its profile', item_id)
            found[item_id] = profile
    return found
