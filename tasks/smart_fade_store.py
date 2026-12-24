# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Persist exact per-song measurements made by the Transition API.

They live on the song's score row (column smart_fade_runtime), filled as
transitions are asked for: nothing is analysed ahead of time. The request
thread reads and writes PostgreSQL in batches. Analysis threads share the
resulting snapshot and collect new measurements for the final write. Audio
samples and pair-specific plans stay outside this store.

Main Features:
* collect() tracks a request's temporary files while it runs, reads its songs
  in one query and writes the new measurements in one update when it ends
* A song keeps one entry per audio digest (a retagged or other file of the
  same song never gets another file's numbers), each with VERSION, bumped
  when an analyzer changes what a measurement means; at most FILES_PER_SONG
  digests of the current version, the most recently saved
* Arrays keep their frame layout (C or Fortran order): NumPy reductions can
  round differently along contiguous and strided axes with equal values
* The write locks the songs' rows (in item order, FOR NO KEY UPDATE, so
  foreign-key checks of inserts do not wait; it gives up after
  LOCK_TIMEOUT_MS, below the deadlock check, so a batch transaction never
  loses to it) and merges with what is saved, so two workers adding
  different windows keep both; at most
  MEASUREMENTS_PER_SONG a file, the whole-song energy and loudness kept
  first, the oldest exact windows dropped
"""

import base64
import contextlib
import json
import logging
import threading
import zlib

import numpy as np

logger = logging.getLogger(__name__)

VERSION = 1
MEASUREMENTS_PER_SONG = 48
FILES_PER_SONG = 4
LOCK_TIMEOUT_MS = 500
WHOLE_SONG = ('energy', 'loudness')
_active = {}
_lock = threading.Lock()


def _encode(value):
    if isinstance(value, np.ndarray):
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


def _current(entry):
    return isinstance(entry, dict) and entry.get('version') == VERSION and isinstance(entry.get('measurements'), dict)


def _read(songs):
    from database import get_db

    wanted = sorted(set(songs))
    with get_db() as conn, conn.cursor() as cur:
        cur.execute("SELECT item_id, smart_fade_runtime FROM score "
                    "WHERE item_id = ANY(%s) AND smart_fade_runtime IS NOT NULL",
                    (sorted({item_id for item_id, _ in wanted}),))
        rows = dict(cur.fetchall())
    found = {}
    for item_id, digest in wanted:
        entry = (rows.get(item_id) or {}).get(digest.hex())
        if _current(entry):
            found[(item_id, digest)] = entry['measurements']
    return found


def _newest(measurements):
    return max((entry.get('saved', '') for entry in measurements.values()), default='')


def _kept(measurements):
    ordered = sorted(measurements.items(), key=lambda item: item[0])
    ordered.sort(key=lambda item: item[1].get('saved', ''), reverse=True)
    ordered.sort(key=lambda item: item[0].split(':', 1)[0] not in WHOLE_SONG)
    return dict(ordered[:MEASUREMENTS_PER_SONG])


def _merged(saved, pending, now):
    files = {digest: entry for digest, entry in (saved or {}).items() if _current(entry)}
    for digest, values in pending.items():
        measurements = dict(files[digest]['measurements']) if digest in files else {}
        measurements.update({key: {'value': value, 'saved': now} for key, value in values.items()})
        files[digest] = {'version': VERSION, 'measurements': _kept(measurements)}
    newest = sorted(files, key=lambda digest: (_newest(files[digest]['measurements']), digest), reverse=True)
    return {digest: files[digest] for digest in newest[:FILES_PER_SONG]}


def _write(songs):
    from database import get_db
    from psycopg2.extras import Json, execute_values

    pending = {}
    for (item_id, digest), song in sorted(songs.items()):
        if song.pending:
            pending.setdefault(item_id, {})[digest.hex()] = {
                key: json.dumps(value, default=_encode, separators=(',', ':')) for key, value in song.pending.items()}
    if not pending:
        return
    with get_db() as conn, conn.cursor() as cur:
        cur.execute("SET LOCAL lock_timeout = %s", (LOCK_TIMEOUT_MS,))
        cur.execute("SELECT item_id, smart_fade_runtime, statement_timestamp() AT TIME ZONE 'UTC' FROM score "
                    "WHERE item_id = ANY(%s) ORDER BY item_id FOR NO KEY UPDATE", (sorted(pending),))
        rows = [(item_id, Json(_merged(saved, pending[item_id], now.isoformat(timespec='microseconds'))))
                for item_id, saved, now in cur.fetchall()]
        if rows:
            execute_values(cur, "UPDATE score AS s SET smart_fade_runtime = v.runtime::jsonb "
                                "FROM (VALUES %s) AS v(item_id, runtime) WHERE s.item_id = v.item_id", rows)


@contextlib.contextmanager
def collect(signatures):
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
