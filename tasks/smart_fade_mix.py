# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Beat-matched transition plan between two songs at the smart fade points.

Main Features:
* Analyze one mono window per song near its cue. Beat grids are cached and
  PyAV decodes each file and rate once when libsndfile fails. A natural fade
  moves the planned end to its start ('ending_at').
* The next song takes the first song's tempo (half or double time too) within
  MAX_LOCK_CENTS; tempos_match is shared with the smart fade order.
* A lock needs four beats a bar ('meter_unknown') and a bar position
  ('bar_phase') on both songs, and starts and enters on the same one: a
  downbeat, or beat 3 or 4 for a pickup cue (PICKUP_POSITIONS, kept as
  downbeat_offset). It tries today's entries, EXTRA_BARS around them and the
  cues (LOCK_ENTRIES), and the planned end and the strongest cue end
  (LOCK_TARGETS), over LOCK_THREADS threads: the fewest BEAT_STEP steps
  reaching LOCK_SECONDS (down to MIN_BEAT_MIX_SECONDS), onsets within
  MATCH_MS at MATCH_SHARE, a steady beat ('beat_tracking'); a start
  FLOOR_GAIN_DB fuller wins; it plays its last whole bars nearest the mix
  length; entry_bar is the voice check's step.
* lengths counts felt beats (MIX_BEATS, FADE_BEATS), fewer for a dense pair
  (SPARSE_SHARE to DENSE_SHARE); _felt doubles a tempo under FOLD_BPM with
  FAST_ONSETS_PER_BEAT; NoRoom carries the crossfade length.
* The next song may enter on the largest Foote novelty within
  PHRASE_REACH_BEATS of its point, snapped to a downbeat for a lock.
* style 'blend', 'rise' (RISE_DB louder), 'percussion_mix' (drum-led parts,
  also a fade's alternative within PERCUSSION_LOCK_CENTS) or 'fade', from the
  beat whose mix dips least (FLOOR_GAIN_DB, EDGE_SECONDS).
* enabled reads SWITCHES or this thread's switched_on set; none on, or
  lock=False (the API's replan), is the fade ('switched_off').
* confidence 'high' locked, 'low' a fade into a DROP_LU quieter start, else
  'medium'; k_filters is the BS.1770 K-weighting shared with the levels.
* Windows, energy curves and the ending are read in parallel. _hpss takes
  sliding medians over symmetric padding (scipy's median filter with the JIT
  off), both directions at once, and its two soft masks share one scale and
  squared denominator. _medians divides the 2-D filter across HPSS_THREADS.
* _mono averages the decoded channels in the installed librosa.to_mono's
  float32 steps without its transposed copy.
"""

import functools
import logging
import math
import os
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

import config
from tasks import smart_fade_beats, smart_fade_cache, smart_fade_cues

logger = logging.getLogger(__name__)

RATE = 44100
LOCK_SECONDS = 15.0
MIN_BEAT_MIX_SECONDS = 10.0
MAX_BEAT_MIX_SECONDS = 21.0
MIN_MIX_SECONDS = 5.0
MAX_FADE_SECONDS = 10.0
PLAIN_FADE_SECONDS = 7.5
MIX_BEATS = (32, 24)
FADE_BEATS = (18, 13)
SPARSE_SHARE = 0.55
DENSE_SHARE = 0.30
DRUMLESS_SHARE = 0.12
FOLD_BPM = 100.0
FAST_ONSETS_PER_BEAT = 3.9
FEEL_HOP = 512
BEAT_STEP = 8
BAR_BEATS = 4
EXTRA_BARS = (1, -1, 2, -2)
PICKUP_POSITIONS = (2, 3)
LOCK_ENTRIES = 8
LOCK_TARGETS = 2
LOCK_THREADS = 4
LOOK_SECONDS = 26.0
MAX_LOCK_CENTS = 60.0
PERCUSSION_LOCK_CENTS = 90.0
PERCUSSION_SECONDS = (8.0, 12.0)
PERCUSSION_RATIO = 1.5
PERCUSSION_BAND_HZ = 150.0
HPSS_KERNEL = 31
HPSS_THREADS = 4
OCTAVES = (1.0, 0.5, 2.0)
RISE_DB = 6.0
PHRASE_LEAD_SECONDS = 4.0
PHRASE_KERNEL_BEATS = 8
PHRASE_REACH_BEATS = 8
SPAN_MARGIN_SECONDS = 2.0
BEAT_TIMES_REACH_SECONDS = 80.0
ALIGN_DRUM_SHARE = 0.2
MATCH_MS = 30.0
MATCH_SHARE = 0.6
ONSET_HOP = 256
EDGE_SECONDS = 30.0
LEVEL_RATE = 11025
BLOCK_SECONDS = 0.4
STEP_SECONDS = 0.1
K_SHELF_HZ = 1500.0
K_SHELF_DB = 4.0
K_PASS_HZ = 38.0
ABSOLUTE_GATE_LUFS = -70.0
RELATIVE_GATE_LU = 10.0
FULL_LU = 0.0
DROP_LU = 2.0
FLOOR_GAIN_DB = 3.0
SWITCHES = {
    'blend': 'SMART_FADE_BEAT_MIX_ENABLED',
    'rise': 'SMART_FADE_BEAT_RISE_ENABLED',
    'percussion_mix': 'SMART_FADE_PERCUSSION_MIX_ENABLED',
    'eq_blend': 'SMART_FADE_EQ_BLEND_ENABLED',
    'filter_rise': 'SMART_FADE_FILTER_RISE_ENABLED',
    'vocal_handoff': 'SMART_FADE_VOCAL_HANDOFF_ENABLED',
}
LOCKED_STYLES = ('percussion_mix', 'rise', 'blend')
DECODED_SONGS = 8
_switched_on = ContextVar('smart_fade_switched_on', default=None)
_decodes = OrderedDict()
_decoded_lock = threading.Lock()


class NoRoom(ValueError):
    def __init__(self, fade_seconds):
        super().__init__('No room for the mix around the fade points.')
        self.fade_seconds = fade_seconds


def enabled(style):
    if style not in SWITCHES:
        return True
    chosen = _switched_on.get()
    return style in chosen if chosen is not None else bool(getattr(config, SWITCHES[style]))


@contextmanager
def switched_on(styles):
    token = _switched_on.set(frozenset(styles))
    try:
        yield
    finally:
        _switched_on.reset(token)


def tempos_match(tempo_out, tempo_in, limit=MAX_LOCK_CENTS, ratios=OCTAVES):
    ratio = np.asarray(tempo_out, dtype=np.float64) / np.asarray(tempo_in, dtype=np.float64)
    return np.any([np.abs(1200.0 * np.log2(ratio * relation)) <= limit for relation in ratios], axis=0)


def _decode(path, rate, err):
    from tasks.analysis.song import robust_load_audio_with_fallback

    audio, _sr = robust_load_audio_with_fallback(path, target_sr=rate)
    if audio is None:
        raise RuntimeError(f'{os.path.basename(path)} could not be decoded.') from err
    audio = np.asarray(audio, dtype=np.float32)
    audio.setflags(write=False)
    return audio


def _decoded(path, rate, err):
    status = os.stat(path)
    key = (os.path.abspath(path), status.st_size, status.st_mtime_ns, rate)
    with _decoded_lock:
        future = _decodes.get(key)
        owner = future is None
        if owner:
            future = _decodes[key] = Future()
        _decodes.move_to_end(key)
        finished = [other for other, held in _decodes.items() if held.done()]
        for other in finished[:max(0, len(_decodes) - DECODED_SONGS)]:
            del _decodes[other]
    if owner:
        try:
            future.set_result(_decode(path, rate, err))
        except BaseException as exc:
            future.set_exception(exc)
            with _decoded_lock:
                if _decodes.get(key) is future:
                    del _decodes[key]
            raise
    return future.result()


def release(paths):
    names = {os.path.abspath(path) for path in paths}
    with _decoded_lock:
        for key in [key for key in _decodes if key[0] in names]:
            del _decodes[key]


def _load(path, rate, start=0.0, seconds=None):
    import librosa
    import soundfile

    begin = max(0.0, start)
    try:
        native, mono = _read_mono(path, begin, seconds)
    except soundfile.SoundFileRuntimeError:
        return _librosa_load(path, rate, begin, seconds)
    return np.asarray(librosa.resample(mono, orig_sr=native, target_sr=rate, res_type='soxr_hq'), dtype=np.float32)


def _read_mono(path, begin, seconds):
    import soundfile

    with soundfile.SoundFile(path) as handle:
        native = handle.samplerate
        if begin:
            handle.seek(int(begin * native))
        frames = -1 if seconds is None else int(seconds * native)
        return native, _mono(handle.read(frames=frames, dtype='float32', always_2d=False))


def _mono(frames):
    import librosa

    if frames.ndim != 2 or frames.shape[1] < 2:
        return librosa.to_mono(np.ascontiguousarray(frames.T))
    librosa.util.valid_audio(frames)
    total = frames[:, 0] + frames[:, 1]
    for channel in range(2, frames.shape[1]):
        total += frames[:, channel]
    np.true_divide(total, np.intp(frames.shape[1]), out=total, casting='unsafe')
    return np.add(total, np.float32(0.0), out=total) if _mono_adds_zero() else total


@functools.cache
def _mono_adds_zero():
    import librosa

    return not np.signbit(librosa.to_mono(np.full((2, 1), -0.0, dtype=np.float32))[0])


def _librosa_load(path, rate, begin, seconds):
    import librosa
    import soundfile

    try:
        audio, _sr = librosa.load(path, sr=rate, mono=True, offset=begin, duration=seconds)
    except soundfile.SoundFileRuntimeError as err:
        audio = _decoded(path, rate, err)
        first = int(round(begin * rate))
        audio = audio[first:] if seconds is None else audio[first:first + int(round(seconds * rate))]
    return np.asarray(audio, dtype=np.float32)


def _region(path, start, seconds):
    return _load(path, RATE, start, seconds)


def k_filters(rate):
    angle = 2.0 * math.pi * K_SHELF_HZ / rate
    gain = 10.0 ** (K_SHELF_DB / 40.0)
    root = math.sqrt(2.0 * gain) * math.sin(angle)
    cos = math.cos(angle)
    shelf_b = [gain * ((gain + 1) + (gain - 1) * cos + root), -2 * gain * ((gain - 1) + (gain + 1) * cos), gain * ((gain + 1) + (gain - 1) * cos - root)]
    shelf_a = [(gain + 1) - (gain - 1) * cos + root, 2 * ((gain - 1) - (gain + 1) * cos), (gain + 1) - (gain - 1) * cos - root]
    angle = 2.0 * math.pi * K_PASS_HZ / rate
    cos, sin = math.cos(angle), math.sin(angle)
    pass_b = [(1 + cos) / 2, -(1 + cos), (1 + cos) / 2]
    pass_a = [1 + sin, -2 * cos, 1 - sin]
    return (np.float32(shelf_b), np.float32(shelf_a)), (np.float32(pass_b), np.float32(pass_a))


def _k_weighted(audio, rate):
    from .smart_fade_dsp import k_weighted

    return k_weighted(audio.astype(np.float32), k_filters(rate))


def _lufs(energy):
    return -0.691 + 10.0 * np.log10(np.maximum(energy, 1e-12))


def _integrated(energy):
    loud = _lufs(energy)
    gated = energy[loud > ABSOLUTE_GATE_LUFS]
    if not gated.size:
        return ABSOLUTE_GATE_LUFS
    kept = energy[(loud > ABSOLUTE_GATE_LUFS) & (loud > float(_lufs(gated.mean())) - RELATIVE_GATE_LU)]
    return float(_lufs(kept.mean()))


def _levels(path):
    profile = ('energy', LEVEL_RATE, BLOCK_SECONDS, STEP_SECONDS, K_SHELF_HZ, K_SHELF_DB, K_PASS_HZ, ABSOLUTE_GATE_LUFS, RELATIVE_GATE_LU)
    return smart_fade_cache.remember(path, profile, lambda: _measure_levels(path))


def _measure_levels(path):
    audio = _load(path, LEVEL_RATE)
    weighted = _k_weighted(audio, LEVEL_RATE)
    power = np.concatenate([[0.0], np.cumsum(np.square(weighted, dtype=np.float64))])
    size = int(round(BLOCK_SECONDS * LEVEL_RATE))
    count = max(1, int((audio.size - size) / (STEP_SECONDS * LEVEL_RATE)) + 1)
    starts = np.minimum(np.round(np.arange(count) * STEP_SECONDS * LEVEL_RATE).astype(np.int64), audio.size)
    ends = np.minimum(starts + size, audio.size)
    energy = (power[ends] - power[starts]) / np.maximum(ends - starts, 1)
    energy.setflags(write=False)
    return {'energy': energy, 'loudness': _integrated(energy), 'seconds': audio.size / LEVEL_RATE}


def _relative_energy(levels, start, count):
    first = int(round((start - BLOCK_SECONDS / 2) / STEP_SECONDS))
    blocks = np.clip(first + np.arange(count), 0, levels['energy'].size - 1)
    return levels['energy'][blocks] / 10.0 ** ((levels['loudness'] + 0.691) / 10.0)


def _levels_pair(path_out, path_in):
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix='smart-fade-energy') as pool:
        return tuple(pool.map(_levels, (path_out, path_in)))


def _mix_floor(ending, a_at, starting, b_at, seconds):
    count = max(1, int(round(seconds / STEP_SECONDS)))
    share = (np.arange(count) + 0.5) / count
    power = np.cos(np.pi / 2 * share) ** 2 * _relative_energy(ending, a_at, count) + np.sin(np.pi / 2 * share) ** 2 * _relative_energy(starting, b_at, count)
    width = min(count, int(round(1.0 / STEP_SECONDS)))
    return float(10.0 * np.log10(np.convolve(power, np.ones(width) / width, mode='valid').min() + 1e-12))


def _fuller_start(ending, a_start, candidates, default, starting, b_at, seconds):
    allowed = [float(c) for c in candidates if a_start + c + seconds >= ending['seconds'] - EDGE_SECONDS] + [default]
    floors = {c: _mix_floor(ending, a_start + c, starting, b_at, seconds) for c in allowed}
    best = max(floors, key=floors.get)
    return best if floors[best] - floors[default] >= FLOOR_GAIN_DB else default


def _part_lufs(levels, start, seconds):
    energy = levels['energy']
    first = min(max(0, int(math.ceil(start / STEP_SECONDS - 1e-9))), energy.size - 1)
    last = max(first, min(int(math.floor((start + seconds - BLOCK_SECONDS) / STEP_SECONDS + 1e-9)), energy.size - 1))
    return float(_lufs(energy[first:last + 1].mean()))


def _confidence(ending, mix_at, starting, in_at, seconds, in_seconds, locked):
    if locked:
        return 'high'
    out_level = _part_lufs(ending, mix_at, seconds) - ending['loudness']
    in_level = _part_lufs(starting, in_at, in_seconds) - starting['loudness']
    return 'low' if out_level >= FULL_LU and in_level - out_level <= -DROP_LU else 'medium'


def _events(audio):
    return smart_fade_beats.legacy_events(audio, RATE)


def _rhythm(path, audio, start, seconds, span=None, analysis=None):
    end = start + audio.size / RATE
    if analysis is not None:
        beats = np.asarray(analysis['beats'])
        downbeats = np.asarray(analysis['downbeats'])
        return dict(smart_fade_beats.rhythm(
            beats[(beats >= start) & (beats < end)] - start,
            downbeats[(downbeats >= start) & (downbeats < end)] - start,
            span,
        ), source='stored_casm')
    profile = ('legacy_rhythm', float(start), float(seconds))
    found = smart_fade_cache.remember(path, profile, lambda: _events(audio))
    return dict(smart_fade_beats.rhythm(found['beats'], found['downbeats'], span), source='legacy_peaks')


def _stretch_rate(tempo_out, tempo_in, limit=MAX_LOCK_CENTS):
    for octave in OCTAVES:
        rate = tempo_out * octave / tempo_in
        if abs(1200.0 * math.log2(rate)) <= limit:
            return rate
    return 1.0


def _level(audio, start, seconds):
    part = audio[int(start * RATE):int((start + seconds) * RATE)].astype(np.float64)
    return 10.0 * np.log10(float(np.mean(part * part)) + 1e-12) if part.size else -120.0


def _medians(magnitude, kernel=HPSS_KERNEL, threads=None):
    from scipy.ndimage import median_filter

    threads = threads or HPSS_THREADS
    harmonic, percussive = np.empty_like(magnitude), np.empty_like(magnitude)

    def filtered(job):
        target, size, part = job
        target[part] = median_filter(magnitude[part], size=size, mode='reflect')

    rows = [np.s_[chunk[0]:chunk[-1] + 1] for chunk in np.array_split(np.arange(magnitude.shape[0]), threads) if chunk.size]
    columns = [np.s_[:, chunk[0]:chunk[-1] + 1] for chunk in np.array_split(np.arange(magnitude.shape[1]), threads) if chunk.size]
    jobs = [(harmonic, (1, kernel), part) for part in rows] + [(percussive, (kernel, 1), part) for part in columns]
    with ThreadPoolExecutor(max_workers=threads, thread_name_prefix='smart-fade-hpss') as pool:
        list(pool.map(filtered, jobs))
    return harmonic, percussive


def _line_medians(lines, kernel=HPSS_KERNEL):
    from numba import config as jit_config

    from .smart_fade_dsp import sliding_medians

    if jit_config.DISABLE_JIT:
        from scipy.ndimage import median_filter

        return np.ascontiguousarray(median_filter(lines, size=(1, kernel), mode='reflect'))
    half = kernel // 2
    padded = np.pad(lines, ((0, 0), (half, kernel - half - 1)), mode='symmetric')
    return sliding_medians(np.ascontiguousarray(padded), kernel)


def _hpss(audio):
    import librosa

    magnitude, phase = librosa.magphase(librosa.stft(audio))
    with ThreadPoolExecutor(max_workers=HPSS_THREADS, thread_name_prefix='smart-fade-median') as pool:
        jobs = [[pool.submit(_line_medians, rows) for rows in np.array_split(lines, max(1, HPSS_THREADS // 2))]
                for lines in (magnitude, np.ascontiguousarray(magnitude.T))]
        harmonic = np.concatenate([job.result() for job in jobs[0]])
        percussive = np.ascontiguousarray(np.concatenate([job.result() for job in jobs[1]]).T)

        scale = np.maximum(harmonic, percussive)
        silent = scale < np.finfo(scale.dtype).tiny
        scale[silent] = 1.0
        np.divide(harmonic, scale, out=harmonic)
        np.divide(percussive, scale, out=percussive)
        np.square(harmonic, out=harmonic)
        np.square(percussive, out=percussive)
        denom = harmonic + percussive
        audible = ~silent
        for mask in (harmonic, percussive):
            np.divide(mask, denom, out=mask, where=audible)
            mask[silent] = 0.5
        return list(pool.map(lambda mask: librosa.istft((magnitude * mask) * phase, dtype=audio.dtype, length=audio.shape[-1]),
                             (harmonic, percussive)))


def drum_share(audio, start, seconds, sample_rate=RATE):
    from scipy.signal import sosfilt

    from .smart_fade_dsp import butter_sections

    part = audio[max(0, round(start * sample_rate)):round((start + seconds) * sample_rate)]
    if part.size < sample_rate // 2:
        return None
    above = butter_sections(4, PERCUSSION_BAND_HZ, 'highpass', sample_rate)
    harmonic, percussive = (sosfilt(above, layer) for layer in _hpss(part))
    return float(np.dot(percussive, percussive) / max(float(np.dot(harmonic, harmonic)), 1e-12))


def _percussive(audio, start, seconds, ratio=PERCUSSION_RATIO, sample_rate=RATE):
    share = drum_share(audio, start, seconds, sample_rate)
    return share is not None and share > 0 and share >= ratio


def _handoff(style, start, entry, seconds, rate=1.0, beat=None, handover=None):
    return {
        'style': style, 'mix_at': round(start, 4), 'in_at': round(entry, 4),
        'mix_seconds': round(seconds, 4), 'resume_at': round(entry + seconds * rate, 4),
        'stretch': round(rate, 4), 'beat_seconds': round(beat, 4) if beat else None,
        'swap_at': round(start + (seconds / 2 if handover is None else handover), 4),
    }


def _phrase_entry(found, grid, target):
    if len(grid) < 2 * PHRASE_KERNEL_BEATS + 2:
        return None
    first = min(int(np.searchsorted(grid, target - 1e-6)), len(grid) - 1)
    novelty = smart_fade_cues.novelty(found, grid, RATE, PHRASE_KERNEL_BEATS)
    low, high = max(0, first - PHRASE_REACH_BEATS), min(len(grid) - 1, first + PHRASE_REACH_BEATS)
    window = novelty[low:high + 1]
    return float(grid[low + int(np.argmax(window))]) if window.max() > 0.0 else None


def _nearest(times, target):
    return float(times[np.argmin(np.abs(times - target))]) if len(times) else None


def _onsets(audio, sample_rate=RATE):
    import librosa

    hop = round(ONSET_HOP * sample_rate / RATE)
    envelope = librosa.onset.onset_strength(y=audio, sr=sample_rate, hop_length=hop)
    return envelope - envelope.mean()


def _in_step(song_out, mix_at, song_in, first_in, overlap, rate, beat, sample_rate=RATE, halves=False):
    hop = round(ONSET_HOP * sample_rate / RATE)
    out_part = _onsets(song_out[int(mix_at * sample_rate):int((mix_at + overlap) * sample_rate)], sample_rate)
    in_part = _onsets(song_in[int(first_in * sample_rate):int((first_in + overlap * rate) * sample_rate)], sample_rate)
    in_part = np.interp(np.arange(out_part.size) * rate, np.arange(in_part.size), in_part)
    reach = max(1, int(beat / 2 * sample_rate / hop))
    near = np.abs(np.arange(-reach, reach + 1)) * hop / sample_rate * 1000.0 <= MATCH_MS

    def aligned(a, b):
        size = a.size
        scores = np.array([float(np.dot(a[max(0, lag):size + min(0, lag)], b[max(0, -lag):size - max(0, lag)]))
                           for lag in range(-reach, reach + 1)])
        best = float(scores.max())
        return best > 0.0 and float(scores[near].max()) >= MATCH_SHARE * best

    if not aligned(out_part, in_part):
        return False
    if overlap < LOCK_SECONDS and not halves:
        return True
    return all(aligned(a - a.mean(), b - b.mean()) for a, b in zip(np.array_split(out_part, 2), np.array_split(in_part, 2)))


def _percussion_mix(song_out, song_in, beats_out, entries, end, beat, rate, a_start, b_start):
    shortest, longest = PERCUSSION_SECONDS
    bar = BAR_BEATS
    for count in range(bar * math.floor((longest + 0.05) / (bar * beat)), 0, -bar):
        seconds = count * beat
        if seconds < shortest:
            break
        positions = beats_out[beats_out + seconds <= min(end, song_out.size / RATE)]
        if not positions.size:
            continue
        at = float(positions[-1])
        if not _percussive(song_out, at, seconds):
            continue
        aligned = _percussion_entry(song_out, at, song_in, entries, seconds, rate, beat)
        if aligned is not None:
            return _handoff('percussion_mix', a_start + at, b_start + aligned, seconds, rate, beat)
    return None


def _percussion_entry(song_out, at, song_in, entries, seconds, rate, beat):
    for entry in entries:
        if entry + seconds * rate <= song_in.size / RATE and _percussive(song_in, entry, seconds * rate):
            aligned = _aligned_entry(song_out, at, song_in, entry, seconds, rate, beat, halves=True)
            if aligned is not None:
                return aligned
    return None


def _aligned_entry(song_out, at, song_in, entry, seconds, rate, beat, halves=False):
    if _in_step(song_out, at, song_in, entry, seconds, rate, beat, halves=halves):
        return entry
    a = _onsets(song_out[round(at * RATE):round((at + seconds) * RATE)])
    b = _onsets(song_in[round(entry * RATE):round((entry + seconds * rate) * RATE)])
    if not b.size:
        return None
    b = np.interp(np.arange(a.size) * rate, np.arange(b.size), b)
    reach = round(0.5 * beat * RATE / ONSET_HOP)
    offsets = []
    for left, right in zip(np.array_split(a, 2), np.array_split(b, 2)):
        if left.size <= 2 * reach + 1:
            return None
        left = left - left.mean()
        right = right - right.mean()
        core = left[reach:-reach]
        corr = np.correlate(right, core, mode='valid')
        best = int(np.argmax(corr))
        norm = np.linalg.norm(core) * np.linalg.norm(right[best:best + core.size])
        if corr[best] < 0.25 * max(float(norm), 1e-9):
            return None
        offsets.append((best - reach) * ONSET_HOP / RATE)
    if max(map(abs, offsets)) > min(0.09, 0.18 * beat) or abs(offsets[0] - offsets[1]) > 0.025:
        return None
    corrected = entry + float(np.mean(offsets)) * rate
    if 0 <= corrected <= song_in.size / RATE - seconds * rate and _in_step(song_out, at, song_in, corrected, seconds, rate, beat, halves=halves):
        return corrected
    return None


def _mix_beats(beat, beats_out, out_length, first_in, in_length, rate):
    beats = BEAT_STEP * math.ceil((LOCK_SECONDS - 0.001) / (BEAT_STEP * beat))
    while beats * beat >= MIN_BEAT_MIX_SECONDS:
        usable = beats_out[beats_out + beats * beat <= out_length]
        if usable.size and first_in + beats * beat * rate <= in_length:
            return beats, usable
        beats -= BEAT_STEP
    return None


def _played_beats(beats, beat, seconds):
    bars = math.floor(seconds / (BAR_BEATS * beat) + 0.5)
    return max(BAR_BEATS, min(beats, BAR_BEATS * bars))


def _felt(audio, tempo):
    import librosa

    onsets = librosa.onset.onset_detect(y=audio, sr=RATE, hop_length=FEEL_HOP, units='time')
    per_beat = onsets.size / max(audio.size / RATE, 1e-9) * 60.0 / tempo
    return 60.0 / tempo / (2.0 if tempo < FOLD_BPM and per_beat >= FAST_ONSETS_PER_BEAT else 1.0)


def _part(audio, start, seconds):
    return audio[max(0, int(round(start * RATE))):max(0, int(round((start + seconds) * RATE)))]


def _feel(audio, tempo, start, seconds, drums=None):
    part = _part(audio, start, seconds)
    if part.size < RATE:
        return 60.0 / tempo, None
    return _felt(part, tempo), drums.result() if drums is not None else drum_share(part, 0.0, part.size / RATE)


def density(shares):
    dense = [0.0 if share is None or share <= DRUMLESS_SHARE
             else float(np.clip((SPARSE_SHARE - share) / (SPARSE_SHARE - DENSE_SHARE), 0.0, 1.0)) for share in shares]
    return min(dense) if dense else 0.0


def lengths(beat, weight):
    def span(counts, low, high):
        return float(np.clip(beat * (counts[0] - weight * (counts[0] - counts[1])), low, high))

    return span(MIX_BEATS, MIN_BEAT_MIX_SECONDS, MAX_BEAT_MIX_SECONDS), span(FADE_BEATS, MIN_MIX_SECONDS, MAX_FADE_SECONDS)


def _locked_style(song_out, mix_at, song_in, first_in, overlap, rate):
    if (enabled('percussion_mix') and _percussive(song_out, mix_at, overlap)
            and _percussive(song_in, first_in, overlap * rate)):
        return 'percussion_mix'
    if enabled('rise') and _level(song_in, first_in, overlap * rate) - _level(song_out, mix_at, overlap) >= RISE_DB:
        return 'rise'
    return 'blend' if enabled('blend') else None


def _track_region(path, start, seconds, target, focus, span, analysis=None):
    audio = _region(path, start, seconds)
    part = _part(audio, *focus)

    def drum_measurement():
        return smart_fade_cache.remember(path, ('drums', start, seconds, focus),
                                         lambda: {'share': drum_share(part, 0.0, part.size / RATE)})['share']

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix='smart-fade-side') as side:
        drums = side.submit(drum_measurement) if part.size >= RATE else None
        features = side.submit(smart_fade_cache.remember, path, ('cues', start, seconds),
                               lambda: {'features': smart_fade_cues.features(audio, RATE)})
        found = _rhythm(path, audio, start, seconds, span, analysis=analysis)
        heard = features.result()['features']
        section = _phrase_entry(heard, found['grid'], target) if target is not None else None
        return audio, found, section, _feel(audio, found['tempo'], *focus, drums=drums), heard


def _stereo(path, start, seconds):
    import librosa
    import soundfile

    try:
        audio, rate = librosa.load(path, sr=None, mono=False, offset=max(0.0, start), duration=seconds)
    except soundfile.SoundFileRuntimeError:
        return _load(path, RATE, start, seconds), RATE
    return np.asarray(audio, dtype=np.float32), rate


def _ending_shape(path, start, seconds, cut):
    from tasks.smart_fade_levels import prepare_song

    try:
        def measure():
            audio, rate = _stereo(path, start, seconds)
            return smart_fade_cues.ending(audio, rate, prepare_song(path)[1]['loudness'], cut)

        return smart_fade_cache.remember(path, ('ending', start, seconds, cut), measure)
    except Exception:
        logger.warning('Smart fade could not read how %s ends; its fade point stays', os.path.basename(path), exc_info=True)
        return {'kind': 'unknown', 'fade_start': None}


def _bar_beats(found, position):
    if found['phase'] is None:
        return np.zeros(0)
    return found['grid'][(found['phase'] + position) % BAR_BEATS::BAR_BEATS]


def _bar_position(found, at):
    grid = found['grid']
    k = int(np.argmin(np.abs(grid - at)))
    return (k - found['phase']) % BAR_BEATS if abs(grid[k] - at) <= 1e-3 else None


def _lock_entries(found, lead, section, cues):
    downbeats = smart_fade_beats.downbeat_times(found)
    chosen = [(entry, 0) for entry in _entries(downbeats, lead, section)]
    after = np.flatnonzero(downbeats >= lead - 1e-6)
    if after.size:
        for shift in EXTRA_BARS:
            k = int(after[0]) + shift
            if 0 <= k < downbeats.size:
                chosen.append((float(downbeats[k]), 0))
    for at, _strength in cues:
        position = _bar_position(found, at)
        if position == 0 or position in PICKUP_POSITIONS:
            chosen.append((float(at), position))
    unique = []
    for entry, position in chosen:
        if all(abs(entry - other) > 1e-3 for other, _ in unique):
            unique.append((entry, position))
    return unique[:LOCK_ENTRIES]


def _lock_combos(rhythm_out, beat, song_out, targets, entries, song_in, rate):
    combos = []
    for target in targets:
        fits = []
        for entry, position in entries:
            fit = _mix_beats(beat, _bar_beats(rhythm_out, position), song_out.size / RATE, entry, song_in.size / RATE, rate)
            if fit is not None:
                count, positions = fit
                duration = count * beat
                fits.append((entry, count, positions, float(positions[np.argmin(np.abs(positions - (target - duration)))]), duration, position))
        combos += sorted(fits, key=lambda fit: fit[1], reverse=True)
    return combos


def _floor_of(levels, combo, aligned, beat, mix_length, a_start, b_start):
    if levels is None:
        return None
    ending, starting = levels
    _entry, count, _positions, at, _duration, _position = combo
    played = _played_beats(count, beat, mix_length)
    start = at + (count - played) * beat
    if a_start + start + played * beat < ending['seconds'] - EDGE_SECONDS:
        return None
    return _mix_floor(ending, a_start + start, starting, b_start + aligned, played * beat)


def _locked_choice(combos, song_out, song_in, rate, beat, levels, mix_length, a_start, b_start, analysis=None):
    if not combos:
        return None
    with ThreadPoolExecutor(max_workers=LOCK_THREADS, thread_name_prefix='smart-fade-lock') as pool:
        checked = list(pool.map(lambda combo: _aligned_entry(song_out, combo[3], song_in, combo[0], combo[4], rate, beat), combos))
    passed = [(combo, aligned) for combo, aligned in zip(combos, checked) if aligned is not None]
    if not passed:
        return None
    if analysis and all(analysis):
        from .smart_fade_analysis import clashes, region_key

        def clash(option):
            combo, entry = option
            move, count = combo[3], combo[1]
            played = _played_beats(count, beat, mix_length)
            overlap = played * beat
            start = a_start + move + (count - played) * beat
            first_in = b_start + entry
            return clashes(region_key(analysis[0], start, start + overlap),
                           region_key(analysis[1], first_in, first_in + overlap * rate))

        passed = [option for option in passed if not clash(option)] or passed
    chosen = passed[0]
    floor = _floor_of(levels, chosen[0], chosen[1], beat, mix_length, a_start, b_start)
    if floor is not None:
        for combo, aligned in passed[1:]:
            other = _floor_of(levels, combo, aligned, beat, mix_length, a_start, b_start)
            if other is not None and other - floor >= FLOOR_GAIN_DB:
                chosen, floor = (combo, aligned), other
    return chosen


def _cue_list(cues, offset):
    return [[round(offset + at, 4), round(strength, 3)] for at, strength in cues]


def _beat_times(profile, low, high):
    beats = np.asarray(profile.get('beats') or (), dtype=np.float64)
    return beats[(beats >= low) & (beats <= high)]


def _entries(times, at, section):
    after = times[times >= at - 1e-6]
    if not after.size:
        return []
    entries = [float(after[0])]
    snapped = _nearest(times, section) if section is not None else None
    if snapped is not None and snapped != entries[0]:
        entries.insert(0, snapped)
    return entries


def _fits(beat, starts, song_out, entries, song_in, rate):
    fits = [(entry, _mix_beats(beat, starts, song_out.size / RATE, entry, song_in.size / RATE, rate)) for entry in entries]
    return sorted(((entry, fit) for entry, fit in fits if fit is not None), key=lambda item: item[1][0], reverse=True)


def plan_transition(path_out, out_seconds, path_in, in_seconds, lock=True, analysis=None):
    a_start = max(0.0, out_seconds - LOOK_SECONDS)
    b_start = max(0.0, in_seconds - PHRASE_LEAD_SECONDS)
    lead = in_seconds - b_start
    cut = out_seconds - a_start
    b_seconds = min(lead + LOOK_SECONDS + 2.0, smart_fade_beats.WINDOW_SECONDS)
    outgoing, incoming = analysis or (None, None)
    with ThreadPoolExecutor(max_workers=5, thread_name_prefix='smart-fade-beats') as pool:
        energy = [pool.submit(_levels, path) for path in (path_out, path_in)]
        shape = pool.submit(_ending_shape, path_out, a_start, cut + 2.0, cut)
        ending = pool.submit(_track_region, path_out, a_start, cut + 2.0, None, (cut - LOCK_SECONDS, LOCK_SECONDS),
                             (cut - MAX_BEAT_MIX_SECONDS - SPAN_MARGIN_SECONDS, cut + SPAN_MARGIN_SECONDS),
                             outgoing)
        starting = pool.submit(_track_region, path_in, b_start, b_seconds, lead, (lead, LOCK_SECONDS),
                               (lead - SPAN_MARGIN_SECONDS, lead + MAX_BEAT_MIX_SECONDS + SPAN_MARGIN_SECONDS),
                               incoming)
        song_out, rhythm_out, _, (felt_out, drums_out), heard_out = ending.result()
        song_in, rhythm_in, section, (felt_in, drums_in), heard_in = starting.result()
        ending_shape = shape.result()
    tempo_out, tempo_in = rhythm_out['tempo'], rhythm_in['tempo']
    beats_out, grid = rhythm_out['grid'], rhythm_in['grid']
    mix_length, fade_seconds = lengths((felt_out + felt_in) / 2.0, density((drums_out, drums_in)))
    rate = _stretch_rate(tempo_out, tempo_in)
    locked = bool(tempos_match(tempo_out, tempo_in))
    beat = 60.0 / tempo_out
    bars = rhythm_out['phase'] is not None and rhythm_in['phase'] is not None
    downbeats_out = smart_fade_beats.downbeat_times(rhythm_out)
    downbeats_in = smart_fade_beats.downbeat_times(rhythm_in)
    fade_start = ending_shape.get('fade_start')
    end = cut
    if ending_shape.get('kind') == 'fade' and fade_start is not None and MIN_MIX_SECONDS <= fade_start < cut:
        end = fade_start
    cues_out = smart_fade_cues.ends(heard_out, beats_out, downbeats_out, rhythm_out['period'], RATE, MIN_MIX_SECONDS, cut + SPAN_MARGIN_SECONDS)
    cues_in = smart_fade_cues.entries(heard_in, grid, downbeats_in, rhythm_in['period'], RATE, 0.0,
                                      lead + PHRASE_REACH_BEATS * rhythm_in['period'], b_start <= 0.0)
    bar_entries = _entries(downbeats_in, lead, section) if bars else []
    entries = _entries(grid, lead, section)
    if not entries:
        raise ValueError('No steady beat to match.')
    fits = _fits(beat, beats_out, song_out, entries, song_in, rate)
    if not fits:
        raise NoRoom(round(fade_seconds, 4))
    first_in, (beats, usable) = fits[0]
    overlap = beats * beat
    mix_at = float(usable[np.argmin(np.abs(usable - (end - overlap)))])
    alternatives = []
    downbeat_offset = 0
    reason = 'tempo_gap' if not locked else None
    if locked and not (lock and any(enabled(kind) for kind in LOCKED_STYLES)):
        locked, reason = False, 'switched_off'
    if locked and not bars:
        metered = rhythm_out.get('meter') == BAR_BEATS and rhythm_in.get('meter') == BAR_BEATS
        locked, reason = False, 'bar_phase' if metered else 'meter_unknown'
    if locked and not (rhythm_out['steady'] and rhythm_in['steady']):
        locked, reason = False, 'beat_tracking'
    if locked:
        targets = [end] + [at for at, strength in cues_out if strength >= smart_fade_cues.STRONG_CUE and abs(at - end) > 1e-3][:LOCK_TARGETS - 1]
        combos = _lock_combos(rhythm_out, beat, song_out, targets, _lock_entries(rhythm_in, lead, section, cues_in), song_in, rate)
        levels = tuple(future.result() for future in energy)
        choice = _locked_choice(combos, song_out, song_in, rate, beat, levels, mix_length, a_start, b_start, analysis=analysis)
        if choice is not None:
            (_entry, count, positions, at, duration, position), aligned = choice
            first_in, beats, usable, mix_at, overlap = aligned, count, positions, at, duration
            downbeat_offset = (BAR_BEATS - position) % BAR_BEATS
        else:
            locked = False
            reason = 'beat_alignment'
    if locked:
        played = _played_beats(beats, beat, mix_length)
        mix_at += (beats - played) * beat
        beats, overlap = played, played * beat
        style = _locked_style(song_out, mix_at, song_in, first_in, overlap, rate)
        if style is None:
            locked, reason = False, 'switched_off'
    if not locked:
        style = 'fade'
        short_rate = _stretch_rate(tempo_out, tempo_in, PERCUSSION_LOCK_CENTS)
        suitable_tempo = tempos_match(tempo_out, tempo_in, PERCUSSION_LOCK_CENTS)
        if suitable_tempo and bar_entries and enabled('percussion_mix'):
            drums = _percussion_mix(song_out, song_in, downbeats_out, bar_entries, end,
                                    beat, short_rate, a_start, b_start)
            if drums is not None:
                alternatives.append(drums)
        rate = 1.0
        beats = max(1, min(math.ceil(fade_seconds / beat - 1e-3), int((song_in.size / RATE - first_in) / beat),
                           int((song_out.size / RATE - beats_out[0]) / beat)))
        overlap = beats * beat
        usable = beats_out[beats_out + overlap <= song_out.size / RATE]
        mix_at = float(usable[np.argmin(np.abs(usable - (end - overlap)))])
        ending, starting = (future.result() for future in energy)
        mix_at = _fuller_start(ending, a_start, usable, mix_at, starting, b_start + first_in, overlap)
    resume_in = first_in + overlap * rate
    plan = {
        'mix_at': round(a_start + mix_at, 4),
        'mix_seconds': round(overlap, 4),
        'in_at': round(b_start + first_in, 4),
        'resume_at': round(b_start + resume_in, 4),
        'stretch': round(rate, 4),
        'tempo_from': round(tempo_out, 1),
        'tempo_to': round(tempo_in, 1),
        'style': style,
        'swap_at': round(a_start + mix_at + beats // 2 * beat, 4),
        'beat_seconds': round(beat, 4),
        'fade_seconds': round(fade_seconds, 4),
        'entry_bar': round(BAR_BEATS * rhythm_in['period'], 4),
        'cues_out': _cue_list(cues_out, a_start),
        'cues_in': _cue_list(cues_in, b_start),
        'ending': ending_shape.get('kind'),
    }
    if end != cut:
        plan['ending_at'] = round(a_start + end, 4)
    if locked and downbeat_offset:
        plan['downbeat_offset'] = downbeat_offset
    plan['confidence'] = 'high' if locked else _confidence(ending, a_start + mix_at, starting, b_start + first_in, overlap, overlap * rate, locked)
    if alternatives:
        plan['alternatives'] = alternatives
    if outgoing is not None and incoming is not None and min(drums_out or 0.0, drums_in or 0.0) >= ALIGN_DRUM_SHARE:
        plan['beat_times'] = (_beat_times(outgoing, out_seconds - BEAT_TIMES_REACH_SECONDS, out_seconds + SPAN_MARGIN_SECONDS),
                              _beat_times(incoming, 0.0, in_seconds + BEAT_TIMES_REACH_SECONDS))
    if reason:
        plan['beat_rejection'] = reason
    plan['beat_source'] = [rhythm_out['source'], rhythm_in['source']]
    return plan
