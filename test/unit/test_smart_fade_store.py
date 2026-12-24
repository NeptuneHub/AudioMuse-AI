# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Unit tests for the Smart Fade measurement store on the score row.

Covers tasks.smart_fade_store without a database: the cursor is a stub that
records the statements and answers the saved column.

Main Features:
* A read takes only the requested file's entry of the current version
* A merge keeps the saved windows and adds the new ones, whole-song energy
  and loudness first, then the newest; at most MEASUREMENTS_PER_SONG
* Entries of an old version are dropped; at most FILES_PER_SONG files a song
* A write locks the rows in item order (no key lock, a short lock timeout),
  then updates the score column once
"""

import json
from contextlib import contextmanager

import pytest

from tasks import smart_fade_store as store


class _Cursor:
    def __init__(self, rows):
        self.rows, self.statements = rows, []

    def execute(self, statement, parameters=None):
        self.statements.append((statement, parameters))

    def fetchall(self):
        return self.rows

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _Connection:
    def __init__(self, cursor):
        self._cursor = cursor

    def cursor(self):
        return self._cursor

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@contextmanager
def _database(monkeypatch, rows):
    import database

    cursor = _Cursor(rows)
    monkeypatch.setattr(database, 'get_db', lambda: _Connection(cursor))
    yield cursor


def _entry(saved, version=store.VERSION):
    return {'version': version, 'measurements': {key: {'value': json.dumps(value), 'saved': at}
                                                 for key, (value, at) in saved.items()}}


def test_a_read_takes_only_the_requested_file_entry_of_the_current_version(monkeypatch):
    digest, other, stale = b'\x01' * 16, b'\x02' * 16, b'\x03' * 16
    column = {digest.hex(): _entry({'energy:[]': ([1.0], 't1')}), other.hex(): _entry({'cues:[0]': (0, 't1')}),
              stale.hex(): _entry({'energy:[]': ([9.0], 't1')}, version=store.VERSION - 1)}
    with _database(monkeypatch, [('a', column)]) as cursor:
        found = store._read([('a', digest), ('a', stale), ('b', digest)])
    assert list(found) == [('a', digest)]
    assert json.loads(found[('a', digest)]['energy:[]']['value']) == [1.0]
    assert cursor.statements[0][1] == (['a', 'b'],)


def test_a_merge_keeps_saved_windows_whole_song_first_then_the_newest(monkeypatch):
    monkeypatch.setattr(store, 'MEASUREMENTS_PER_SONG', 4)
    saved = {'aa': _entry({'energy:[]': ('e', 't1'), 'cues:[0]': ('c0', 't1'), 'cues:[1]': ('c1', 't2'),
                           'drums:[0]': ('d0', 't3')})}
    merged = store._merged(saved, {'aa': {'cues:[2]': '"c2"', 'loudness:[]': '"l"'}}, 't4')
    kept = merged['aa']['measurements']
    assert list(kept) == ['loudness:[]', 'energy:[]', 'cues:[2]', 'drums:[0]']
    assert kept['cues:[2]'] == {'value': '"c2"', 'saved': 't4'}
    assert merged['aa']['version'] == store.VERSION


def test_old_versions_are_dropped_and_a_song_keeps_its_newest_files(monkeypatch):
    monkeypatch.setattr(store, 'FILES_PER_SONG', 2)
    saved = {'old': _entry({'energy:[]': ('e', 't9')}, version=store.VERSION - 1),
             'f1': _entry({'energy:[]': ('e', 't1')}), 'f2': _entry({'energy:[]': ('e', 't3')})}
    merged = store._merged(saved, {'f3': {'cues:[0]': '"c"'}}, 't5')
    assert list(merged) == ['f3', 'f2']
    assert store._merged(None, {'f1': {'energy:[]': '[1]'}}, 't1') == {
        'f1': {'version': store.VERSION, 'measurements': {'energy:[]': {'value': '[1]', 'saved': 't1'}}}}


def test_a_write_locks_the_rows_in_item_order_and_updates_the_score_column(monkeypatch):
    import datetime

    from psycopg2 import extras

    updates = []
    monkeypatch.setattr(extras, 'execute_values', lambda cur, statement, rows: updates.append((statement, rows)))
    digest = b'\x01' * 16
    songs = {('b', digest): store._Song('b', digest, {}), ('a', digest): store._Song('a', digest, {}),
             ('c', digest): store._Song('c', digest, {})}
    songs[('b', digest)].record('energy:[]', [1.0])
    songs[('a', digest)].record('cues:[0]', {'at': 0.5})
    now = datetime.datetime(2026, 12, 11, 8, 0, 0)
    with _database(monkeypatch, [('a', None, now), ('b', {}, now)]) as cursor:
        store._write(songs)
    (timeout, limit), (statement, parameters) = cursor.statements
    assert 'SET LOCAL lock_timeout' in timeout and limit == (store.LOCK_TIMEOUT_MS,)
    assert 'FOR NO KEY UPDATE' in statement and 'ORDER BY item_id' in statement and parameters == (['a', 'b'],)
    (update, rows), = updates
    assert 'UPDATE score' in update and 'smart_fade_runtime' in update
    assert [item_id for item_id, _ in rows] == ['a', 'b']
    written = rows[0][1].adapted[digest.hex()]['measurements']['cues:[0]']
    assert json.loads(written['value']) == {'at': 0.5} and written['saved'] == '2026-12-11T08:00:00.000000'


def test_nothing_new_writes_nothing(monkeypatch):
    with _database(monkeypatch, []) as cursor:
        store._write({('a', b'\x01'): store._Song('a', b'\x01', {'energy:[]': {}})})
    assert cursor.statements == []
    with pytest.raises(TypeError):
        store._encode(object())
