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
* All are numba kernels without the GIL, compiled once and cached
"""

import numpy as np
from numba import njit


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
