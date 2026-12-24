# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""One soundfile open at a time in this process.

libsndfile's MP3 decoder (mpg123) probes the CPU in every open with a
process-wide signal handler and jump buffer. On arm64 (Apple Silicon, Linux
aarch64) two threads opening MP3 files at once crash the whole process with
SIGBUS; x86-64 probes without signals and is unaffected.

Main Features:
* serialize_opens wraps soundfile.SoundFile._open with one lock, so every
  path that decodes through soundfile (SoundFile, soundfile.info,
  librosa.load) opens one file at a time; reads and seeks stay parallel
* Wrapping again is a no-op, and a soundfile without _open is left as is
* Threads wrapping at once (the first transitions of a new helper) wrap once,
  so every open shares the same lock
"""

import functools
import threading

_patching = threading.Lock()


def serialize_opens():
    import soundfile

    with _patching:
        original = getattr(soundfile.SoundFile, '_open', None)
        if original is None or getattr(original, 'serialized', False):
            return
        opening = threading.Lock()

        @functools.wraps(original)
        def _open(self, *args, **kwargs):
            with opening:
                return original(self, *args, **kwargs)

        _open.serialized = True
        soundfile.SoundFile._open = _open
