# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only

"""CPU kernels for the Smart Fade filters and percussion measurements."""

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
