# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Recomputing only the MusiCNN mood tags of catalogued songs, on a real PostgreSQL.

An owner can clear score.mood_vector by hand and analyze again. Those songs must
be found as missing their tags, get them back on their own row, and then count as
complete, while every other value of the row and its embedding stay as they are.

Main Features:
* A cleared row is picked by get_missing_mood_ids and by both work-map queries.
* refresh_moods writes the tags and keeps the six DCLAP moods; a row whose
  other_features were cleared too gets the zero text, so it is complete as well.
"""

import numpy as np
import psycopg2
import pytest

pytestmark = pytest.mark.integration

_DDL = (
    "DROP TABLE IF EXISTS track_server_map, embedding, score CASCADE",
    "CREATE TABLE score (item_id TEXT PRIMARY KEY, title TEXT, tempo REAL, key TEXT, scale TEXT, "
    "mood_vector TEXT, energy REAL, other_features TEXT)",
    "CREATE TABLE embedding (item_id TEXT PRIMARY KEY REFERENCES score (item_id), embedding BYTEA)",
    "CREATE TABLE track_server_map (item_id TEXT, server_id TEXT, provider_track_id TEXT)",
)
_MOODS = 'danceable:0.41,aggressive:0.10,happy:0.62,party:0.33,relaxed:0.70,sad:0.20'


@pytest.fixture
def library(shared_pg_dsn, monkeypatch):
    from tasks.analysis import helper, song

    conn = psycopg2.connect(shared_pg_dsn)
    blob = np.ones(200, dtype=np.float32).tobytes()
    with conn, conn.cursor() as cur:
        for statement in _DDL:
            cur.execute(statement)
        for item_id, tags, other in (
            ('fp_done', 'rock:0.512,pop:0.101', _MOODS),
            ('fp_cleared', None, _MOODS),
            ('fp_both', None, None),
            ('fp_bare', None, _MOODS),
        ):
            cur.execute(
                "INSERT INTO score VALUES (%s, 'Song', 120, 'C', 'major', %s, 0.5, %s)",
                (item_id, tags, other),
            )
            if item_id != 'fp_bare':
                cur.execute("INSERT INTO embedding VALUES (%s, %s)", (item_id, blob))
            cur.execute("INSERT INTO track_server_map VALUES (%s, 'srv', %s)", (item_id, 'p-' + item_id))
    monkeypatch.setattr(helper, 'get_db', lambda: conn)
    monkeypatch.setattr(song, 'get_db', lambda: conn)
    monkeypatch.setattr(helper, '_is_default_server', lambda server_id: False)
    yield conn
    conn.rollback()
    with conn, conn.cursor() as cur:
        cur.execute(_DDL[0])
    conn.close()


def _rows(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT item_id, mood_vector, other_features, tempo, energy, key FROM score")
        return {row[0]: row[1:] for row in cur.fetchall()}


def test_cleared_mood_tags_are_found_written_and_then_complete(library):
    from tasks.analysis import helper, song

    ids = ['fp_done', 'fp_cleared', 'fp_both', 'fp_bare']
    assert helper.get_missing_mood_ids(ids) == {'fp_cleared', 'fp_both'}
    assert helper.get_existing_track_ids(ids) == {'fp_done'}
    before = helper.load_server_work_map('srv', False, False, chunk_size=2)
    assert {key for key, mask in before.items() if mask & helper.WORK_MUSICNN} == {'p-fp_done'}

    tags = {'rock': 0.61234, 'pop': 0.0081}
    assert song.refresh_moods('fp_cleared', tags) and song.refresh_moods('fp_both', tags)
    assert not song.refresh_moods('fp_gone', tags)
    assert not song.refresh_moods('fp_done', {})

    rows = _rows(library)
    assert rows['fp_cleared'] == ('rock:0.612,pop:0.008', _MOODS, 120.0, 0.5, 'C')
    assert rows['fp_both'][:2] == ('rock:0.612,pop:0.008', song.ZERO_OTHER_FEATURES)
    assert rows['fp_done'][0] == 'rock:0.512,pop:0.101'
    assert helper.get_missing_mood_ids(ids) == set()
    after = helper.album_work_masks(['p-' + item for item in ids], 'srv', False, False)
    assert {key for key, mask in after.items() if mask & helper.WORK_MUSICNN} == {
        'p-fp_done', 'p-fp_cleared', 'p-fp_both'
    }
