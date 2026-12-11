# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""The classic crossfade: whole songs, one fixed crossfade where their music meets.

The setup wizard's Classic crossfade switch (SMART_FADE_CLASSIC_CROSSFADE_ENABLED)
puts this in place of the smart fade planner: the smart fade order keeps every
song whole and the transition API plans here, with no beat, voice or AI step,
then renders the plan through tasks.smart_fade_levels like any crossfade.

Main Features:
* music_end: the end of the outgoing song's last BS.1770 block (the
  tasks.smart_fade_mix level blocks) louder than its own loudness minus
  SILENCE_LU, at or before the requested end, moved back to where the music
  stops before a closing crowd (smart_fade_cues.crowd_tail over the last
  CROWD_LOOK_SECONDS, read at the voice detector's rate).
* music_start: the first such block of the next song from the requested
  start, moved on past an opening crowd (crowd_head).
* plan: crossfade_plan ending at the music end and entering at the music
  start, SMART_FADE_CLASSIC_CROSSFADE_SECONDS long within SECONDS_RANGE;
  beat_rejection NAME (also the transitions name the wizard test sends)
  marks it for the page and keeps the crossfade's continuity floor in the
  render.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

import config
from tasks import smart_fade_cues
from tasks import smart_fade_mix as mix
from tasks.smart_fade_levels import crossfade_plan
from tasks.smart_fade_voice import VAD_RATE

SILENCE_LU = 40.0
SECONDS_RANGE = (1.0, 12.0)
NAME = 'classic_crossfade'


def _sounding(levels):
    loud = mix._lufs(levels['energy'])
    return np.flatnonzero(loud > max(mix.ABSOLUTE_GATE_LUFS, levels['loudness'] - SILENCE_LU)) * mix.STEP_SECONDS


def music_end(path, levels, limit):
    limit = min(limit, levels['seconds'])
    starts = _sounding(levels)
    starts = starts[starts < limit]
    end = min(limit, float(starts[-1]) + mix.BLOCK_SECONDS) if starts.size else limit
    look = max(0.0, end - smart_fade_cues.CROWD_LOOK_SECONDS)
    onset = smart_fade_cues.crowd_tail(mix._load(path, VAD_RATE, look, end - look), VAD_RATE)
    return end if onset is None else look + onset


def music_start(path, levels, begin):
    starts = _sounding(levels)
    starts = starts[starts + mix.BLOCK_SECONDS > begin]
    start = max(begin, float(starts[0])) if starts.size else begin
    music = smart_fade_cues.crowd_head(mix._load(path, VAD_RATE, start, smart_fade_cues.CROWD_LOOK_SECONDS), VAD_RATE)
    return start if music is None else start + music


def plan(path_out, out_seconds, path_in, in_seconds):
    ending, starting = mix._levels_pair(path_out, path_in)
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix='smart-fade-classic') as pool:
        end = pool.submit(music_end, path_out, ending, out_seconds)
        start = pool.submit(music_start, path_in, starting, in_seconds)
        end, start = end.result(), start.result()
    low, high = SECONDS_RANGE
    seconds = min(max(float(config.SMART_FADE_CLASSIC_CROSSFADE_SECONDS), low), high)
    return dict(crossfade_plan(path_out, end, path_in, start, seconds), beat_rejection=NAME)
