# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only

"""CPU kernels for the Smart Fade filters and percussion measurements.

Main Features:
* sliding_medians keeps each row's median window sorted as one sample enters
  and another leaves (the HPSS median filters of smart_fade_mix)
* biquad_blocks filters with one biquad a block and a delay state carried
  across blocks (the EQ chain of smart_fade_levels)
* biquad_cascade runs several such biquads in series, each with its own
  carried state, in scipy lfilter's order of operations, so the judge's page
  chain (smart_fade_judge) gives the same numbers as one lfilter call a block
* k_weighted runs the two BS.1770 K-weighting biquads in one pass, in the
  dtype and order of operations of two lfilter calls, so the loudness of the
  levels, the voice reads, the cues and the judge gives the same numbers
  (lfilter itself when numba is off or the stages would not share a dtype)
* k_weighted_carried does the same for song_level's streamed blocks in
  float64, its delay state carried from block to block as lfilter's zi
* butter_sections designs each Butterworth filter (order, corner, kind,
  rate) once a process; callers only read the sections
* All are numba kernels without the GIL, compiled once and cached
"""

import functools

import numpy as np
from numba import config as jit_config
from numba import njit
from scipy.signal import butter, lfilter


@njit(cache=True, nogil=True)
def sliding_medians(padded, kernel):
    """Keep the median window sorted as one sample enters and another leaves."""
    rows, width = padded.shape
    center = kernel // 2
    result = np.empty((rows, width - kernel + 1), dtype=padded.dtype)
    for row in range(rows):
        ordered = np.sort(padded[row, :kernel])
        result[row, 0] = ordered[center]
        for column in range(1, result.shape[1]):
            leaving = padded[row, column - 1]
            entering = padded[row, column + kernel - 1]
            if leaving < entering:
                index = np.searchsorted(ordered, leaving)
                while index + 1 < kernel and ordered[index + 1] < entering:
                    ordered[index] = ordered[index + 1]
                    index += 1
                ordered[index] = entering
            elif entering < leaving:
                index = np.searchsorted(ordered, leaving)
                while index > 0 and ordered[index - 1] > entering:
                    ordered[index] = ordered[index - 1]
                    index -= 1
                ordered[index] = entering
            result[row, column] = ordered[center]
    return result


@njit(cache=True, nogil=True)
def biquad_blocks(signal, b, a, block):
    """Filter with a continuously carried delay state and one biquad per block."""
    result = np.empty(signal.shape, dtype=np.float64)
    for channel in range(signal.shape[0]):
        delay_one, delay_two = 0.0, 0.0
        for index in range(len(b)):
            start = index * block
            end = min(start + block, signal.shape[1])
            b0, b1, b2 = b[index]
            a1, a2 = a[index, 1], a[index, 2]
            for sample in range(start, end):
                value = signal[channel, sample]
                filtered = b0 * value + delay_one
                delay_one = delay_two + (b1 * value - a1 * filtered)
                delay_two = b2 * value - a2 * filtered
                result[channel, sample] = filtered
    return result


@njit(cache=True, nogil=True)
def biquad_cascade(signal, b, a, block):
    result = np.empty(signal.shape, dtype=np.float64)
    stages, blocks = b.shape[0], b.shape[1]
    delays = np.zeros((stages, 2))
    for index in range(blocks):
        start = index * block
        end = min(start + block, signal.shape[0])
        for sample in range(start, end):
            value = signal[sample]
            for stage in range(stages):
                filtered = delays[stage, 0] + b[stage, index, 0] * value
                delays[stage, 0] = delays[stage, 1] + value * b[stage, index, 1] - filtered * a[stage, index, 1]
                delays[stage, 1] = value * b[stage, index, 2] - filtered * a[stage, index, 2]
                value = filtered
            result[sample] = value
    return result


@njit(cache=True, nogil=True)
def biquad_pair(signal, b, a):
    result = np.empty_like(signal)
    zero = b[0, 0] * np.float32(0.0)
    for row in range(signal.shape[0]):
        first_one, first_two, second_one, second_two = zero, zero, zero, zero
        for sample in range(signal.shape[1]):
            value = signal[row, sample]
            shelved = first_one + b[0, 0] * value
            first_one = first_two + value * b[0, 1] - shelved * a[0, 1]
            first_two = value * b[0, 2] - shelved * a[0, 2]
            weighted = second_one + b[1, 0] * shelved
            second_one = second_two + shelved * b[1, 1] - weighted * a[1, 1]
            second_two = shelved * b[1, 2] - weighted * a[1, 2]
            result[row, sample] = weighted
    return result


@njit(cache=True, nogil=True)
def biquad_pair_carried(signal, b, a, state):
    result = np.empty(signal.shape, dtype=np.float64)
    for row in range(signal.shape[0]):
        first_one, first_two = state[0, row, 0], state[0, row, 1]
        second_one, second_two = state[1, row, 0], state[1, row, 1]
        for sample in range(signal.shape[1]):
            value = np.float64(signal[row, sample])
            shelved = first_one + b[0, 0] * value
            first_one = first_two + value * b[0, 1] - shelved * a[0, 1]
            first_two = value * b[0, 2] - shelved * a[0, 2]
            weighted = second_one + b[1, 0] * shelved
            second_one = second_two + shelved * b[1, 1] - weighted * a[1, 1]
            second_two = shelved * b[1, 2] - weighted * a[1, 2]
            result[row, sample] = weighted
        state[0, row, 0], state[0, row, 1] = first_one, first_two
        state[1, row, 0], state[1, row, 1] = second_one, second_two
    return result


@functools.cache
def butter_sections(order, corner, kind, rate):
    return butter(order, corner, btype=kind, fs=rate, output='sos')


def k_weighted(signal, filters):
    data = np.asarray(signal)
    (shelf_b, shelf_a), (pass_b, pass_a) = filters
    kind = np.result_type(np.asarray(shelf_b), np.asarray(shelf_a), data)
    if (jit_config.DISABLE_JIT or not data.ndim or not data.size or kind not in (np.float32, np.float64)
            or np.result_type(np.asarray(pass_b), np.asarray(pass_a), kind) != kind):
        return lfilter(pass_b, pass_a, lfilter(shelf_b, shelf_a, data))
    stages = [(np.asarray(b, dtype=kind), np.asarray(a, dtype=kind)) for b, a in ((shelf_b, shelf_a), (pass_b, pass_a))]
    b = np.stack([numerator / denominator[0] for numerator, denominator in stages])
    a = np.stack([denominator / denominator[0] for _, denominator in stages])
    rows = np.ascontiguousarray(data.reshape(-1, data.shape[-1]), dtype=kind)
    return biquad_pair(rows, b, a).reshape(data.shape)


def k_weighted_carried(lanes, filters, state):
    kinds = [np.result_type(np.asarray(b), np.asarray(a), lanes, state) for b, a in filters]
    if (jit_config.DISABLE_JIT or lanes.ndim != 2 or not lanes.size or state.dtype != np.float64
            or state.shape != (2, lanes.shape[0], 2) or any(np.size(b) != 3 or np.size(a) != 3 for b, a in filters)
            or any(kind != np.float64 for kind in kinds) or lanes.dtype not in (np.float32, np.float64)):
        for n, (b, a) in enumerate(filters):
            lanes, state[n] = lfilter(b, a, lanes, axis=1, zi=state[n])
        return lanes
    stages = [(np.asarray(b, dtype=np.float64), np.asarray(a, dtype=np.float64)) for b, a in filters]
    b = np.stack([numerator / denominator[0] for numerator, denominator in stages])
    a = np.stack([denominator / denominator[0] for _, denominator in stages])
    return biquad_pair_carried(np.ascontiguousarray(lanes), b, a, state)
