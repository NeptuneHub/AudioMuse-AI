# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Offline playback and measures of a smart fade transition answer.

The transition API answers numbers that a player executes. The measures play
those numbers the way static/song_player.js does and measure what a listener
hears. They live in tasks/smart_fade_judge, because the planner also uses
them as its audible judge (it keeps the candidate they rate best), so this
module only re-exports them for the live test and test/unit/
test_transition_quality, which pins them on synthetic audio. The test grades
the API's final answers on its own Silero session and its own pairs.

Main Features:
* render, measure, badness and contract_problems: see tasks/smart_fade_judge
* RATE, PRE_SECONDS, POST_SECONDS, HOP, MOMENTARY, VOICE_ON, WEIGHTS and
  MEASURES, as the live test and its offline runners read them
"""

from tasks.smart_fade_judge import (HOP, MEASURES, MOMENTARY, POST_SECONDS, PRE_SECONDS, RATE, VOICE_ON, WEIGHTS,
                                    badness, contract_problems, measure, render, to_rate, travelled,
                                    voice_probability)

__all__ = ['HOP', 'MEASURES', 'MOMENTARY', 'POST_SECONDS', 'PRE_SECONDS', 'RATE', 'VOICE_ON', 'WEIGHTS', 'badness',
           'contract_problems', 'measure', 'render', 'to_rate', 'travelled', 'voice_probability']
