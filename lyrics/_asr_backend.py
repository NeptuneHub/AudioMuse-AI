# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Decides who listens to a song that has no written lyrics.

The built-in way writes no text: student_onnx hears the lyrics embedding in the
audio, and get_asr_backend answers None. A plugin can have the song transcribed
instead by registering an ASR backend with
``ctx.register_analysis_provider('asr', ...)``, for example an AMD/ROCm plugin
that brings faster-whisper. A backend exposes ``load_whisper_model()``,
``transcribe(wav, sr, language=None)``, ``is_loaded()`` and ``unload()``.

``transcribe`` must return a dict with ``text`` (the transcript), ``language``
(the detected language code) and ``avg_logprob`` (the mean per-token log
probability, used to gate transcript quality). A backend that cannot report a
confidence should leave ``avg_logprob`` out entirely: the quality gate is then
skipped instead of reading a value that would drop every transcript.

Main Features:
* Consults the loaded plugins for an 'asr' analysis provider before the built-in
* Falls back to the built-in way when no plugin registered one, or when the
  replacement is missing part of the required surface
* Rejection of an incomplete replacement is warned on every resolution, naming
  the owning plugin so the user knows which one to fix or remove
* Swallows any plugin-resolution error so a broken plugin never breaks lyrics
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

REQUIRED_METHODS = ('load_whisper_model', 'transcribe', 'is_loaded', 'unload')


def get_asr_backend():
    override = _plugin_asr_backend()
    if override is not None and _has_required_surface(override):
        return override
    return None


def _plugin_asr_backend():
    try:
        from plugin.manager import plugin_manager

        return plugin_manager.get_analysis_provider('asr')
    except Exception:
        return None


def _provider_owner():
    try:
        from plugin.manager import plugin_manager

        return plugin_manager.analysis_provider_owner('asr')
    except Exception:
        return None


def _has_required_surface(backend):
    missing = [
        name for name in REQUIRED_METHODS if not callable(getattr(backend, name, None))
    ]
    if not missing:
        return True
    logger.warning(
        'Plugin %s: its ASR backend %r is missing %s; using the built-in lyrics student instead',
        _provider_owner() or 'unknown', backend, ', '.join(missing),
    )
    return False
