# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Musical cue points and the ending's shape inside the two smart fade windows.

tasks.smart_fade_mix asks it, for each song's window, where the mix may end
on the ending song and where the next song may come in, each with a strength
from 0 to 1, and how the ending song ends at its fade point;
tasks.smart_fade_voice ranks the cues with its energy and voice terms.

Main Features:
* features: chroma, 13 MFCC and RMS every NOVELTY_HOP samples, computed once
  per window beside the beat model and shared with the planner's novelty;
  chroma and MFCC share one power spectrogram (the same frames librosa takes
  for each from the samples).
* novelty: a Foote checkerboard over beat-synchronous features (BEAT_KERNEL
  beats a side) and bar-synchronous ones (BAR_KERNEL bars a side); a peak's
  strength is its height in standard deviations of the curve, 0 up to MIN_Z
  (what an even passage reaches), 1 from FULL_Z.
* boundaries snap each peak to a downbeat within SNAP_BEATS beats (to its
  beat without bars) and keep the strongest MAX_CUES.
* entries: the next song's section starts, its first bar when the window
  holds the song's start (FIRST_BAR_STRENGTH), and its buildups (BUILD_BARS
  bars of rising level into a downbeat BUILD_DB louder).
* ends: the ending song's last strong boundary (STRONG_CUE) and the points
  PHRASE_BARS bars before it, at half its strength unless their own is higher.
* ending: from a stereo read (channel powers summed, so anti-phase audio is
  not silent), an ungated 100 ms RMS and a K-weighted 0.4 s curve against the
  song's integrated loudness: 'fade' (falling FADE_DEPTH_DB or more from the
  last level within HYSTERESIS_DB of the song's body, at FADE_DB_PER_SECOND
  or faster, over FADE_SECONDS at least), 'cold_end' (COLD_DB within
  COLD_SECONDS), 'reverb_tail' (a drop then a steady decay), 'quiet' (QUIET_LU
  under the song and flat), 'silence' (under SILENT_DBFS) or 'steady'. A
  fade gives the second it starts, where the planner ends the mix.
* crowd_tail and crowd_head: half-second medians of a CROWD_FRAME_SECONDS
  spectrum (bass, treble and tonal shares, flatness). Music is a bass or tonal
  block held two of three; a gap of noise-like blocks with CROWD_CONFIRM_BLOCKS
  applause-like ones gives where music stops before a closing crowd (music back
  within CROWD_MUSIC_AFTER_SECONDS of the end is a break) or starts after an
  opening one. The last CROWD_MEMORY exact sample runs are reused.
"""

import hashlib
import threading
from collections import OrderedDict

import numpy as np

NOVELTY_HOP = 512
BEAT_KERNEL = 4
BAR_KERNEL = 2
MIN_Z = 3.4
FULL_Z = 5.5
SNAP_BEATS = 1.0
MAX_CUES = 5
STRONG_CUE = 0.3
PHRASE_BARS = 4
FIRST_BAR_STRENGTH = 0.6
AUDIBLE_DBFS = -45.0
BUILD_BARS = 2
BUILD_DB = 3.0
STEP_SECONDS = 0.1
RMS_SECONDS = 0.1
BLOCK_SECONDS = 0.4
SMOOTH_SECONDS = 1.0
FADE_DEPTH_DB = 6.0
FADE_DB_PER_SECOND = 1.0
FADE_SECONDS = 2.0
HYSTERESIS_DB = 1.5
BODY_PERCENTILE = 80
COLD_DB = 20.0
COLD_SECONDS = 0.5
TAIL_DB_PER_SECOND = 3.0
TAIL_SECONDS = 1.0
QUIET_LU = -10.0
SILENT_DBFS = -70.0
CROWD_LOOK_SECONDS = 28.0
CROWD_FRAME_SECONDS = 0.048
CROWD_BLOCK_SECONDS = 0.5
CROWD_MIN_BLOCKS = 4
CROWD_CONFIRM_BLOCKS = 2
CROWD_NOISE_FLATNESS = 0.08
CROWD_MUSIC_AFTER_SECONDS = 2.0
CROWD_GUARD_SECONDS = 0.2
MUSIC_BASS_SHARE = 0.25
MUSIC_TONAL_SHARE = 0.6
CROWD_MEMORY = 16

_crowd_memory = OrderedDict()
_crowd_lock = threading.Lock()


def features(audio, rate):
    import librosa

    power = np.abs(librosa.stft(audio, n_fft=2048, hop_length=NOVELTY_HOP)) ** 2
    mel = librosa.power_to_db(librosa.feature.melspectrogram(S=power, sr=rate))
    return (librosa.feature.chroma_stft(S=power, sr=rate, hop_length=NOVELTY_HOP),
            librosa.feature.mfcc(S=mel, sr=rate, n_mfcc=13),
            librosa.feature.rms(y=audio, hop_length=NOVELTY_HOP))


def novelty(found, grid, rate, half):
    import librosa

    grid = np.asarray(grid, dtype=np.float64)
    if len(grid) < 2 * half + 2:
        return np.zeros(len(grid))
    groups = []
    for feature in found:
        frames = np.minimum(librosa.time_to_frames(grid, sr=rate, hop_length=NOVELTY_HOP), feature.shape[1] - 1)
        rows = np.stack([feature[:, a:max(a + 1, b)].mean(axis=1) for a, b in zip(frames[:-1], frames[1:])])
        groups.append((rows - rows.mean(axis=0)) / (rows.std(axis=0) + 1e-9) / np.sqrt(rows.shape[1]))
    stacked = np.concatenate(groups, axis=1)
    stacked /= np.linalg.norm(stacked, axis=1, keepdims=True) + 1e-9
    similarity = stacked @ stacked.T
    offsets = np.arange(-half, half) + 0.5
    side = np.sign(offsets) * np.exp(-0.5 * (offsets / (half / 2.0)) ** 2)
    kernel = np.outer(side, side)
    curve = np.zeros(len(grid))
    for i in range(half, similarity.shape[0] - half + 1):
        curve[i] = float(np.sum(kernel * similarity[i - half:i + half, i - half:i + half]))
    return np.maximum(curve, 0.0)


def _strengths(curve):
    valid = curve[curve > 0.0]
    if valid.size < 3:
        return np.zeros(curve.size)
    z = (curve - valid.mean()) / (valid.std() + 1e-9)
    peak = np.zeros(curve.size, dtype=bool)
    peak[1:-1] = (curve[1:-1] >= curve[:-2]) & (curve[1:-1] > curve[2:]) & (curve[1:-1] > 0.0)
    return np.where(peak, np.clip((z - MIN_Z) / (FULL_Z - MIN_Z), 0.0, 1.0), 0.0)


def _merged(cues, reach):
    kept = []
    for time, strength in sorted(cues, key=lambda cue: -cue[1]):
        if strength > 0.0 and all(abs(time - other) > reach for other, _ in kept):
            kept.append((time, strength))
    return kept[:MAX_CUES]


def _snap_to_downbeat(time, downbeats, reach):
    if not downbeats.size:
        return time
    nearest = float(downbeats[np.argmin(np.abs(downbeats - time))])
    return nearest if abs(nearest - time) <= reach else time


def boundaries(found, grid, downbeats, period, rate, low=-np.inf, high=np.inf):
    grid = np.asarray(grid, dtype=np.float64)
    downbeats = np.asarray(downbeats, dtype=np.float64)
    reach = SNAP_BEATS * period + 1e-6
    cues = []
    for times, half in ((grid, BEAT_KERNEL), (downbeats, BAR_KERNEL)):
        if len(times) < 2 * half + 2:
            continue
        for time, strength in zip(times, _strengths(novelty(found, times, rate, half))):
            if strength <= 0.0:
                continue
            time = _snap_to_downbeat(time, downbeats, reach)
            if low <= time <= high:
                cues.append((float(time), float(strength)))
    return _merged(cues, 0.5 * period * 2)


def _bar_levels(rms, downbeats, rate):
    level = 20.0 * np.log10(np.maximum(rms[0], 1e-9))
    frames = np.minimum((np.asarray(downbeats) * rate / NOVELTY_HOP).astype(int), level.size - 1)
    return np.array([level[a:max(a + 1, b)].mean() for a, b in zip(frames[:-1], frames[1:])])


def entries(found, grid, downbeats, period, rate, low, high, starts_song):
    downbeats = np.asarray(downbeats, dtype=np.float64)
    cues = list(boundaries(found, grid, downbeats, period, rate, low, high))
    rms = found[2]
    if starts_song and downbeats.size:
        audible = np.flatnonzero(20.0 * np.log10(np.maximum(rms[0], 1e-9)) > AUDIBLE_DBFS)
        if audible.size:
            sound = audible[0] * NOVELTY_HOP / rate
            first = downbeats[downbeats >= sound - 0.5 * period]
            if first.size and low <= first[0] <= high:
                cues.append((float(first[0]), FIRST_BAR_STRENGTH))
    if downbeats.size > BUILD_BARS + 1:
        levels = _bar_levels(rms, downbeats, rate)
        for k in range(BUILD_BARS, levels.size):
            rising = levels[k - BUILD_BARS:k]
            jump = levels[k] - levels[k - 1]
            if rising[0] > AUDIBLE_DBFS and np.all(np.diff(rising) > 0.0) and jump >= BUILD_DB and low <= downbeats[k] <= high:
                cues.append((float(downbeats[k]), float(np.clip(jump / (2.0 * BUILD_DB), 0.0, 1.0))))
    return _merged(cues, 0.5 * period * 2)


def ends(found, grid, downbeats, period, rate, low, high):
    downbeats = np.asarray(downbeats, dtype=np.float64)
    found_cues = boundaries(found, grid, downbeats, period, rate, low, high)
    strong = [cue for cue in found_cues if cue[1] >= STRONG_CUE]
    if not strong or not downbeats.size:
        return found_cues
    last, strength = max(strong, key=lambda cue: cue[0])
    cues = list(found_cues)
    phrase = PHRASE_BARS * 4 * period
    step = 1
    while last - step * phrase >= low:
        at = last - step * phrase
        at = float(downbeats[np.argmin(np.abs(downbeats - at))])
        own = max([s for t, s in found_cues if abs(t - at) <= period] or [0.0])
        cues.append((at, max(own, 0.5 * strength)))
        step += 1
    return _merged(cues, 0.5 * period * 2)


def _blocks(power, size, step):
    sums = np.concatenate([[0.0], np.cumsum(power)])
    starts = np.arange(0, max(1, power.size - size + 1), step)
    return (sums[np.minimum(starts + size, power.size)] - sums[starts]) / size


def _crowd_blocks(audio, rate):
    audio = np.ascontiguousarray(audio)
    key = (rate, audio.dtype.str, audio.shape, hashlib.blake2b(audio.data, digest_size=16).digest())
    with _crowd_lock:
        found = _crowd_memory.get(key)
        if found is not None:
            _crowd_memory.move_to_end(key)
            return found
    found = _measured_crowd(audio, rate)
    with _crowd_lock:
        _crowd_memory[key] = found
        while len(_crowd_memory) > CROWD_MEMORY:
            _crowd_memory.popitem(last=False)
    return found


def _measured_crowd(audio, rate):
    from scipy.signal import stft

    size = int(round(CROWD_FRAME_SECONDS * rate))
    freq, times, spectrum = stft(audio, rate, nperseg=size, noverlap=3 * size // 4)
    power = np.square(np.abs(spectrum))
    total = np.maximum(power.sum(axis=0), 1e-14)
    bass = power[(freq >= 40) & (freq < 300)].sum(axis=0) / total
    treble = power[(freq >= 1800) & (freq < 7500)].sum(axis=0) / total
    mid = power[(freq >= 140) & (freq < 2200)]
    tonal = np.partition(mid, -8, axis=0)[-8:].sum(axis=0) / np.maximum(mid.sum(axis=0), 1e-14)
    band = power[(freq >= 140) & (freq < 7500)]
    flat = np.exp(np.log(band + 1e-14).mean(axis=0)) / np.maximum(band.mean(axis=0), 1e-14)
    frames = max(1, int(round(CROWD_BLOCK_SECONDS / times[1])))
    count = times.size // frames
    features = np.stack((bass, treble, tonal, flat, total))[:, :count * frames]
    bass, treble, tonal, flat, total = np.median(features.reshape(5, count, frames), axis=2)
    audible = total > max(1e-9, np.max(total, initial=0.0) * 0.001)
    music = audible & ((bass >= MUSIC_BASS_SHARE) | (tonal >= MUSIC_TONAL_SHARE))
    steady = music & (np.convolve(music, np.ones(3), 'same') >= 2)
    crowd = audible & (bass < 0.20) & (treble > 0.25) & (tonal < 0.46) & (flat > 0.11)
    noise = audible & ~music & (flat > CROWD_NOISE_FLATNESS)
    return frames * float(times[1]), audible, steady, crowd, noise


def _crowd_run(crowd, noise, run):
    return (run.stop - run.start >= CROWD_MIN_BLOCKS and np.count_nonzero(noise[run]) >= CROWD_MIN_BLOCKS
            and np.count_nonzero(crowd[run]) >= CROWD_CONFIRM_BLOCKS)


def crowd_tail(audio, rate):
    start = max(0, audio.size - round(CROWD_LOOK_SECONDS * rate))
    if audio.size - start < 4 * rate:
        return None
    block, audible, steady, crowd, noise = _crowd_blocks(audio[start:], rate)
    if not audible.any() or not steady.any():
        return None
    last = int(np.flatnonzero(audible)[-1]) + 1
    gaps = np.flatnonzero(np.diff(np.concatenate([[0], (~steady[:last]).astype(np.int8), [0]]))).reshape(-1, 2)
    for begin, end in gaps:
        if begin and (last - end) * block <= CROWD_MUSIC_AFTER_SECONDS and _crowd_run(crowd, noise, slice(begin, end)):
            return max(0.0, start / rate + begin * block - CROWD_GUARD_SECONDS)
    return None


def crowd_head(audio, rate):
    data = audio[:round(CROWD_LOOK_SECONDS * rate)]
    if data.size < 4 * rate:
        return None
    block, audible, steady, crowd, noise = _crowd_blocks(data, rate)
    if not audible.any() or not steady.any():
        return None
    first, music = int(np.flatnonzero(audible)[0]), int(np.flatnonzero(steady)[0])
    return music * block if _crowd_run(crowd, noise, slice(first, music)) else None


def ending(audio, rate, loudness, cut):
    from tasks.smart_fade_dsp import k_weighted
    from tasks.smart_fade_mix import k_filters

    audio = np.atleast_2d(np.asarray(audio, dtype=np.float64))
    step = int(round(STEP_SECONDS * rate))
    raw = np.square(audio).mean(axis=0)
    rms = 10.0 * np.log10(_blocks(raw, int(round(RMS_SECONDS * rate)), step) + 1e-14)
    weighted = k_weighted(audio, k_filters(rate))
    level = -0.691 + 10.0 * np.log10(_blocks(np.square(weighted).sum(axis=0), int(round(BLOCK_SECONDS * rate)), step) + 1e-14)
    relative = level - loudness
    times = np.arange(relative.size) * STEP_SECONDS
    at = int(np.clip(round(cut / STEP_SECONDS), 0, relative.size - 1))
    reach = max(1, int(round(SMOOTH_SECONDS / STEP_SECONDS / 2)))
    smooth = np.array([np.median(relative[max(0, k - reach):k + reach + 1]) for k in range(relative.size)])
    if rms[min(at, rms.size - 1)] < SILENT_DBFS:
        shape = {'kind': 'silence', 'fade_start': None}
    else:
        shape = _fade(smooth, times, at) or _drop(rms, at) or _quiet(smooth, at) or {'kind': 'steady', 'fade_start': None}
    return shape


def _fade(smooth, times, at):
    body = float(np.percentile(smooth[:at + 1], BODY_PERCENTILE))
    above = np.flatnonzero(smooth[:at + 1] >= body - HYSTERESIS_DB)
    if not above.size:
        return None
    start = int(above[-1])
    span = times[at] - times[start]
    fall = smooth[start] - smooth[at]
    if span < FADE_SECONDS or fall < FADE_DEPTH_DB or fall / span < FADE_DB_PER_SECOND:
        return None
    lowest = np.minimum.accumulate(smooth[start:at + 1])
    if np.any(smooth[start:at + 1] - lowest > HYSTERESIS_DB):
        return None
    recent = max(start, at - int(round(FADE_SECONDS / STEP_SECONDS)))
    if smooth[recent] - smooth[at] < 0.5 * FADE_DB_PER_SECOND * (times[at] - times[recent]):
        return None
    cliff = max(1, int(round(COLD_SECONDS / STEP_SECONDS)))
    if at - start > cliff and np.max(smooth[start:at + 1 - cliff] - smooth[start + cliff:at + 1]) > 0.5 * fall:
        return None
    return {'kind': 'fade', 'fade_start': float(times[start])}


def _drop(rms, at):
    width = max(1, int(round(COLD_SECONDS / STEP_SECONDS)))
    first = max(0, at - int(round(3.0 / STEP_SECONDS)))
    for k in range(first, min(at + 1, rms.size - width)):
        if rms[k] - rms[k + width] < COLD_DB / 2:
            continue
        tail = rms[k + width:k + width + int(round(TAIL_SECONDS / STEP_SECONDS)) + 1]
        slope = -np.polyfit(np.arange(tail.size) * STEP_SECONDS, tail, 1)[0] if tail.size > 2 else 0.0
        if rms[k] - rms[k + width] >= COLD_DB and (tail.size <= 2 or tail.max() < SILENT_DBFS + 10.0):
            return {'kind': 'cold_end', 'fade_start': None}
        if slope >= TAIL_DB_PER_SECOND:
            return {'kind': 'reverb_tail', 'fade_start': None}
    return None


def _quiet(smooth, at):
    window = smooth[max(0, at - int(round(3.0 / STEP_SECONDS))):at + 1]
    if smooth[at] <= QUIET_LU and window.size > 2 and abs(window[-1] - window[0]) / (window.size * STEP_SECONDS) < 0.5:
        return {'kind': 'quiet', 'fade_start': None}
    return None
