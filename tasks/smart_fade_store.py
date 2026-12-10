# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Persist exact per-song measurements made by the Transition API.

The request thread reads and writes PostgreSQL in batches. Analysis threads
share the resulting snapshot and collect new measurements for the final write.
Audio samples and pair-specific plans stay outside this store.
"""

import base64
import contextlib
import json
import logging
import threading
import zlib

import numpy as np

logger = logging.getLogger(__name__)

# Bump when the transition analyzers change the meaning of a measurement.
VERSION = 1
MEASUREMENTS_PER_SONG = 48
_active = {}
_lock = threading.Lock()


def _encode(value):
    if isinstance(value, np.ndarray):
        # Preserve frame layout: NumPy reductions can round differently along
        # contiguous and strided axes even when the element values agree.
        order = 'F' if value.flags.f_contiguous and not value.flags.c_contiguous else 'C'
        raw = zlib.compress(value.tobytes(order=order), level=1)
        return {'dtype': value.dtype.str, 'shape': value.shape, 'order': order,
                'data': base64.b64encode(raw).decode('ascii')}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Unsupported Smart Fade measurement value: {type(value)}')


def _decode(value):
    if set(value) == {'dtype', 'shape', 'order', 'data'}:
        raw = zlib.decompress(base64.b64decode(value['data'], validate=True))
        return np.frombuffer(raw, dtype=value['dtype']).reshape(value['shape'], order=value['order'])
    return value


class _Song:
    def __init__(self, item_id, digest, saved):
        self.item_id = item_id
        self.digest = digest
        self.saved = saved
        self.pending = {}

    def read(self, profile):
        entry = self.saved.get(profile)
        if entry is not None:
            try:
                return json.loads(entry['value'], object_hook=_decode)
            except (TypeError, ValueError, KeyError, zlib.error):
                logger.warning('Unreadable Smart Fade measurement for %s', self.item_id, exc_info=True)
                with _lock:
                    self.saved.pop(profile, None)
        return None

    def record(self, profile, value):
        with _lock:
            if profile not in self.saved:
                self.pending.setdefault(profile, value)


def for_path(path):
    with _lock:
        return _active.get(path)


def profile_key(profile):
    return profile[0] + ':' + json.dumps(profile[1:], separators=(',', ':'), default=_encode)


def _read(songs):
    from database import get_db
    from psycopg2.extras import execute_values

    with get_db() as conn, conn.cursor() as cur:
        rows = execute_values(cur, """
            SELECT s.item_id, s.audio_digest, s.measurements
            FROM (VALUES %%s) AS v(item_id, audio_digest)
            JOIN smart_fade_runtime AS s USING (item_id, audio_digest)
            WHERE s.version = %d
        """ % VERSION, sorted(set(songs)), fetch=True,
        )
        return {(item_id, bytes(digest)): values for item_id, digest, values in rows}


def _write(songs):
    from database import get_db
    from psycopg2.extras import Json, execute_values

    rows = []
    for (item_id, digest), song in sorted(songs.items()):
        if song.pending:
            values = {key: json.dumps(value, default=_encode, separators=(',', ':'))
                      for key, value in song.pending.items()}
            rows.append((item_id, digest, VERSION, Json(values)))
    if not rows:
        return
    # Merge inside the upsert so two workers adding different windows retain both.
    # Keep whole-song measurements while rotating out the oldest exact windows.
    with get_db() as conn, conn.cursor() as cur:
        execute_values(cur, """
            INSERT INTO smart_fade_runtime AS cache (item_id, audio_digest, version, measurements)
            SELECT s.item_id, v.audio_digest, v.version, (
                SELECT jsonb_object_agg(key, jsonb_build_object('value', value, 'saved', statement_timestamp()))
                FROM (
                    SELECT key, value FROM jsonb_each(v.measurements::jsonb)
                    ORDER BY split_part(key, ':', 1) IN ('energy', 'loudness') DESC, key
                    LIMIT %d
                ) AS recent
            )
            FROM (VALUES %%s) AS v(item_id, audio_digest, version, measurements)
            JOIN score AS s ON s.item_id = v.item_id
            ORDER BY s.item_id, v.audio_digest
            ON CONFLICT (item_id, audio_digest) DO UPDATE SET
                version = EXCLUDED.version,
                measurements = CASE
                    WHEN cache.version = EXCLUDED.version THEN (
                        SELECT jsonb_object_agg(key, value)
                        FROM (
                            SELECT key, value FROM jsonb_each(cache.measurements || EXCLUDED.measurements)
                            ORDER BY split_part(key, ':', 1) IN ('energy', 'loudness') DESC,
                                     value->>'saved' DESC, key
                            LIMIT %d
                        ) AS recent
                    )
                    ELSE EXCLUDED.measurements
                END
            """ % (MEASUREMENTS_PER_SONG, MEASUREMENTS_PER_SONG), rows)


@contextlib.contextmanager
def collect(signatures):
    """Track temporary files only for the lifetime of their transition request."""
    if not signatures:
        yield
        return
    try:
        saved = _read(signatures.values())
    except Exception:
        logger.warning('Could not read the Smart Fade measurement cache', exc_info=True)
        yield
        return
    songs = {key: _Song(*key, saved.get(key, {})) for key in set(signatures.values())}
    with _lock:
        _active.update({path: songs[key] for path, key in signatures.items()})
    try:
        yield
    finally:
        with _lock:
            for path in signatures:
                del _active[path]
        try:
            _write(songs)
        except Exception:
            logger.warning('Could not save Smart Fade measurements', exc_info=True)
