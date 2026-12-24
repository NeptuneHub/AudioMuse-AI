# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Bounded reuse of small smart-fade measurements, identified by audio content.

Main Features:
* Reuse measurements across temporary downloads, invalidating changed content.
  A file's digest is read once per file identity, size and modification time
  (DIGEST_MEMORY of them), so the several measurements of one transition
  hash each download once; threads asking at the same time share that read.
* Separate measurement profiles and keep at most SMART_FADE_LEVEL_CACHE_SIZE
  completed entries per in-memory cache; zero disables reuse. During a
  transition request, reuse matching measurements from PostgreSQL too.
* Keep an equally bounded, separate cache for exact vocal detector inputs, so
  cue analysis and loudness reads cannot evict the recently measured voices.
* Share an in-flight calculation between threads, release waiters on failures,
  and let later calls retry. No lock is held during measurement or waiting.
"""

import hashlib
import logging
import os
import threading
from collections import OrderedDict
from concurrent.futures import Future

import config
from . import smart_fade_store

logger = logging.getLogger(__name__)
_cache = OrderedDict()
_voice_cache = OrderedDict()
_digests = OrderedDict()
_hashing = {}
_lock = threading.Lock()
DIGEST_MEMORY = 32


def clear():
    with _lock:
        _cache.clear()
        _voice_cache.clear()
        _digests.clear()


def _hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.digest()


def _known(identity):
    with _lock:
        known = _digests.get(identity)
        if known is not None:
            _digests.move_to_end(identity)
        return known


def _digest(path):
    status = os.stat(path)
    identity = (status.st_dev, status.st_ino or os.path.abspath(path), status.st_size, status.st_mtime_ns)
    known = _known(identity)
    if known is not None:
        return known
    with _lock:
        gate = _hashing.setdefault(identity, threading.Lock())
    with gate:
        known = _known(identity)
        if known is not None:
            return known
        try:
            value = _hash(path)
        except BaseException:
            _drop_gate(identity, gate)
            raise
        with _lock:
            _digests[identity] = value
            while len(_digests) > DIGEST_MEMORY:
                _digests.popitem(last=False)
        _drop_gate(identity, gate)
    return value


def _drop_gate(identity, gate):
    with _lock:
        if _hashing.get(identity) is gate:
            del _hashing[identity]


def _key(path, profile):
    return _digest(path), profile


def transition_measurements(items):
    signatures = {}
    if config.SMART_FADE_LEVEL_CACHE_SIZE > 0:
        for item_id, path in items:
            if path in signatures:
                continue
            try:
                signatures[path] = (item_id, _digest(path))
            except OSError:
                logger.warning('Could not identify Smart Fade audio for %s', item_id, exc_info=True)
    return smart_fade_store.collect(signatures)


def remember(path, profile, measure):
    limit = max(0, config.SMART_FADE_LEVEL_CACHE_SIZE)
    if not limit:
        return measure()
    song = smart_fade_store.for_path(path)
    if song is None:
        return _remember(_cache, _key(path, profile), measure, limit)
    return _persisted(_cache, (song.digest, profile), song, profile, measure, limit)


def audio_key(audio):
    """Identify the exact decoded samples, including the edges seen by the detector."""
    return (audio.dtype.str, audio.shape, hashlib.blake2b(audio.data, digest_size=16).digest())


def remember_voice(window, detector, measure, *, path=None, revision=None):
    limit = max(0, config.SMART_FADE_LEVEL_CACHE_SIZE)
    if not limit:
        return measure()
    key = (window, detector, revision)
    song = smart_fade_store.for_path(path) if path is not None and revision is not None else None
    if song is None:
        return _remember(_voice_cache, key, measure, limit)
    dtype, shape, digest = window
    profile = (f'voice_{detector.__name__}', dtype, shape, digest.hex(), revision)
    return _persisted(_voice_cache, key, song, profile, measure, limit)


def _persisted(cache, key, song, profile, measure, limit):
    profile = smart_fade_store.profile_key(profile)

    def read_or_measure():
        found = song.read(profile)
        return measure() if found is None else found

    value = _remember(cache, key, read_or_measure, limit)
    song.record(profile, value)
    return value


def _remember(cache, key, measure, limit):
    with _lock:
        future = cache.get(key)
        owner = future is None
        if owner:
            future = Future()
            cache[key] = future
        else:
            cache.move_to_end(key)
    if owner:
        try:
            future.set_result(measure())
        except BaseException as exc:
            future.set_exception(exc)
            with _lock:
                if cache.get(key) is future:
                    del cache[key]
            raise
        with _lock:
            while len(cache) > limit:
                stale = next((key for key, pending in cache.items() if pending.done()), None)
                if stale is None:
                    break
                del cache[stale]
    return dict(future.result())
