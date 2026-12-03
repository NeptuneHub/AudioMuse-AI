# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Turns Beat This! beat and downbeat activations into timestamps for Smart Fade.

smart_fade_beats runs the network and calls decode on the frame-rate logits.
The method follows the confidence-adaptive semi-Markov (CASM) idea: no learned
weights, only dynamic programs over the activation peaks.

Main Features:
* Beats: one path through the local maxima of the beat probability. Each
  step scores the peak's clipped logit minus a log-normal cost on the gap
  against the local period (normalized 8 s autocorrelation, 30-300 BPM, a
  slight bias to faster tempos). The cost relaxes where the period is
  ambiguous, so tempo changes and rubato are followed without a tempo lattice.
* When the path's beat count is far from the plain peak count (outside
  MIN_COUNT_RATIO..MAX_COUNT_RATIO) the plain peaks are used instead.
* Downbeats: a second path picks one beat every METERS beats, with a penalty
  for changing bar length. If it agrees with the downbeat peaks (snapped to
  the beats) on under DOWNBEAT_AGREEMENT of the events, the snapped peaks win.
* Non-finite or mismatched activations raise ValueError.
"""

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import find_peaks
from scipy.special import expit

MIN_BPM = 30.0
MAX_BPM = 300.0
CANDIDATE_THRESHOLD = 0.03
LOCAL_SECONDS = 8.0
TEMPERATURE = 2.0
LOGIT_CLIP = 6.0
DURATION_WEIGHT = 4.0
DURATION_SIGMA = 0.15
UNCERTAIN_SIGMA = 0.4
TEMPO_BIAS = 0.15
MIN_COUNT_RATIO = 0.85
MAX_COUNT_RATIO = 1.8
METERS = np.arange(2, 8)
METER_CHANGE_PENALTY = 3.0
DOWNBEAT_TEMPERATURE = 4.0
DOWNBEAT_AGREEMENT = 0.6
DOWNBEAT_TOLERANCE = 0.07
PEAK_KERNEL = 7
PERIOD_SMOOTHING = 5


def decode(beat, downbeat, fps):
    beat = np.asarray(beat, dtype=np.float64)
    downbeat = np.asarray(downbeat, dtype=np.float64)
    if beat.ndim != 1 or beat.shape != downbeat.shape or not (np.isfinite(beat).all() and np.isfinite(downbeat).all()):
        raise ValueError('The beat activations must be two finite arrays of the same length.')
    empty = np.empty(0)
    if not beat.size:
        return empty, empty
    probability = expit(beat)
    candidates = _edge_peaks(probability)
    candidates = candidates[probability[candidates] >= CANDIDATE_THRESHOLD]
    if not candidates.size:
        return empty, empty
    periods, confidence = _local_periods(probability, candidates, fps)
    frames = _beat_path(beat, candidates, periods, confidence, fps)
    plain = _merged_peaks(beat)
    if plain.size and not MIN_COUNT_RATIO <= frames.size / plain.size <= MAX_COUNT_RATIO:
        frames = plain
    times = frames / fps
    snapped = _snap(times, _merged_peaks(downbeat) / fps)
    bars = _bar_path(frames, downbeat) / fps
    if _f_measure(snapped, bars) < DOWNBEAT_AGREEMENT:
        bars = snapped
    return times, bars


def _merged_peaks(values):
    pooled = maximum_filter1d(values, size=PEAK_KERNEL, mode='constant', cval=-1000.0)
    merged = []
    for frame in map(int, np.flatnonzero((values == pooled) & (values > 0.0))):
        if merged and frame - merged[-1][0] <= 1:
            peak, count = merged[-1]
            merged[-1] = (peak + (frame - peak) / (count + 1), count + 1)
        else:
            merged.append((float(frame), 1))
    return np.asarray([peak for peak, _ in merged], dtype=np.float64)


def _edge_peaks(values):
    if values.size == 1:
        return np.zeros(1, dtype=np.int64)
    last = values.size - 1
    edges = [index for index, other in ((0, 1), (last, last - 1)) if values[index] >= values[other]]
    return np.unique(np.concatenate((find_peaks(values)[0], np.asarray(edges, dtype=np.int64)))).astype(np.int64)


def _local_periods(probability, candidates, fps):
    shortest = max(2, int(np.ceil(fps * 60.0 / MAX_BPM)))
    longest = min(probability.size - 1, int(np.floor(fps * 60.0 / MIN_BPM)))
    if longest < shortest:
        return np.full(candidates.size, shortest, dtype=np.float64), np.zeros(candidates.size)
    lags = np.arange(shortest, longest + 1, dtype=np.int64)
    window = max(3, int(round(LOCAL_SECONDS * fps)))
    energy = uniform_filter1d(probability * probability, size=window, mode='constant')
    scores = np.empty((lags.size, candidates.size), dtype=np.float32)
    shifted = np.zeros_like(probability)
    for row, lag in enumerate(lags):
        shifted.fill(0.0)
        shifted[lag:] = probability[:-lag]
        cross = uniform_filter1d(probability * shifted, size=window, mode='constant')
        shifted_energy = uniform_filter1d(shifted * shifted, size=window, mode='constant')
        scores[row] = (cross / np.sqrt(energy * shifted_energy + 1e-8))[candidates] * (shortest / lag) ** TEMPO_BIAS
    best = np.argmax(scores, axis=0)
    top = scores[best, np.arange(candidates.size)]
    others = scores.copy()
    others[np.abs(np.arange(lags.size)[:, None] - best[None, :]) <= 2] = -np.inf
    second = others.max(axis=0)
    confidence = np.ones(candidates.size, dtype=np.float64)
    finite = np.isfinite(second)
    confidence[finite] = np.clip((top[finite] - second[finite]) / (np.abs(top[finite]) + 1e-6), 0.0, 1.0)
    periods = lags[best].astype(np.float64)
    if periods.size >= PERIOD_SMOOTHING:
        periods = median_filter(periods, size=PERIOD_SMOOTHING, mode='nearest')
        confidence = median_filter(confidence, size=PERIOD_SMOOTHING, mode='nearest')
    return periods, confidence


def _beat_path(logits, candidates, periods, confidence, fps):
    shortest = int(np.ceil(fps * 60.0 / MAX_BPM))
    longest = int(np.floor(fps * 60.0 / MIN_BPM))
    scores = np.clip(logits[candidates] / TEMPERATURE, -LOGIT_CLIP, LOGIT_CLIP)
    previous = np.full(candidates.size, -1, dtype=np.int64)
    left = 0
    for end in range(candidates.size):
        while left < end and candidates[end] - candidates[left] > longest:
            left += 1
        starts = np.arange(left, end, dtype=np.int64)
        starts = starts[candidates[end] - candidates[starts] >= shortest]
        if not starts.size:
            continue
        gaps = (candidates[end] - candidates[starts]).astype(np.float64)
        trust = np.sqrt(confidence[end] * confidence[starts])
        sigma = DURATION_SIGMA + (1.0 - trust) * UNCERTAIN_SIGMA
        error = np.log(np.maximum(gaps, 1.0) / np.sqrt(periods[end] * periods[starts]))
        steps = scores[starts] - DURATION_WEIGHT * trust * 0.5 * (error / sigma) ** 2
        pick = int(np.argmax(steps))
        if steps[pick] > 0:
            scores[end] += float(steps[pick])
            previous[end] = starts[pick]
    return candidates[_walk_back(int(np.argmax(scores)), previous)].astype(np.float64)


def _walk_back(end, previous):
    path = []
    while end >= 0:
        path.append(end)
        end = int(previous[end])
    return np.asarray(path[::-1], dtype=np.int64)


def _bar_path(frames, downbeat):
    at = np.clip(np.rint(frames).astype(np.int64), 0, downbeat.size - 1)
    gains = np.clip(downbeat[at] / DOWNBEAT_TEMPERATURE, -LOGIT_CLIP, LOGIT_CLIP)
    scores = np.full((frames.size, METERS.size), -np.inf)
    previous = np.full(scores.shape, -1, dtype=np.int64)
    for beat in range(frames.size):
        for column, meter in enumerate(METERS):
            if beat < meter:
                if beat < METERS.max():
                    scores[beat, column] = gains[beat]
                continue
            prior = scores[beat - meter] - METER_CHANGE_PENALTY * (METERS != meter)
            best = int(np.argmax(prior))
            if np.isfinite(prior[best]):
                scores[beat, column] = gains[beat] + prior[best]
                previous[beat, column] = best
    tail = max(0, frames.size - METERS.max())
    beat, column = np.unravel_index(int(np.argmax(scores[tail:])), scores[tail:].shape)
    beat += tail
    path = []
    while beat >= 0:
        path.append(beat)
        before = previous[beat, column]
        beat -= METERS[column]
        if before < 0:
            break
        column = int(before)
    return frames[np.asarray(path[::-1], dtype=np.int64)]


def _snap(beats, downbeats):
    if not beats.size or not downbeats.size:
        return np.empty(0)
    return np.unique(np.asarray([beats[np.argmin(np.abs(beats - time))] for time in downbeats], dtype=np.float64))


def _f_measure(reference, estimate):
    if not reference.size and not estimate.size:
        return 1.0
    if not reference.size or not estimate.size:
        return 0.0
    i = j = matches = 0
    while i < reference.size and j < estimate.size:
        delta = reference[i] - estimate[j]
        if abs(delta) <= DOWNBEAT_TOLERANCE:
            matches += 1
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    if not matches:
        return 0.0
    precision = matches / estimate.size
    recall = matches / reference.size
    return 2.0 * precision * recall / (precision + recall)
