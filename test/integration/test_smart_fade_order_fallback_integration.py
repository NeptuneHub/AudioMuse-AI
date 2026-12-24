# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""The Smart Fade order reads its tempo and key inputs from a real PostgreSQL.

A song without a current Smart Fade profile must keep the song-wide values the
order used before profiles existed; with them missing the order loses tempo and
sorts by key alone. Only get_db is replaced.

Main Features:
* With SMART_FADE_ADVANCED on, a current profile gives its BPM; a song never
  analysed or analysed with an older VERSION gives score.tempo
* With the switch off every song gives score.tempo, the profile is ignored
* The traits keep score.key and score.scale for every song and carry the
  profile summary only for a current one while the switch is on
"""

import json

import pytest

try:
    import psycopg2
except Exception:  # pragma: no cover
    psycopg2 = None

import config
from tasks import recording_search_manager as rsm
from tasks.smart_fade_analysis import VERSION

pytestmark = pytest.mark.integration

_SCHEMA = [
    "CREATE TABLE score (item_id TEXT PRIMARY KEY, title TEXT, author TEXT, tempo REAL, key TEXT, scale TEXT, "
    "energy REAL, other_features TEXT, smart_fade_analysis JSONB)",
    "CREATE TABLE embedding (item_id TEXT PRIMARY KEY REFERENCES score (item_id) ON DELETE CASCADE, embedding BYTEA)",
]
_SONGS = [
    ('current', 120.0, 'C', 'major', {'version': VERSION, 'summary': {'bpm': 128.0, 'intro_bpm': 127.0}}),
    ('older', 100.0, 'G', 'major', {'version': VERSION + '_old', 'summary': {'bpm': 90.0}}),
    ('never', 140.0, 'A', 'minor', None),
]


@pytest.fixture(scope='module')
def library(shared_pg_dsn):
    conn = psycopg2.connect(shared_pg_dsn)
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS embedding, score CASCADE")
        for ddl in _SCHEMA:
            cur.execute(ddl)
        for item_id, tempo, key, scale, profile in _SONGS:
            cur.execute(
                "INSERT INTO score (item_id, title, author, tempo, key, scale, energy, other_features, smart_fade_analysis) "
                "VALUES (%s, %s, 'artist', %s, %s, %s, 0.1, '', %s)",
                (item_id, item_id, tempo, key, scale, None if profile is None else json.dumps(profile)),
            )
    patcher = pytest.MonkeyPatch()
    patcher.setattr('database.get_db', lambda: conn)
    try:
        yield conn
    finally:
        patcher.undo()
        conn.close()


@pytest.mark.parametrize('advanced, expected', [
    (True, {'current': 128.0, 'older': 100.0, 'never': 140.0}),
    (False, {'current': 120.0, 'older': 100.0, 'never': 140.0}),
])
def test_a_song_without_a_current_profile_keeps_its_song_wide_tempo(library, monkeypatch, advanced, expected):
    monkeypatch.setattr(config, 'SMART_FADE_ADVANCED', advanced)
    assert rsm._stored_tempos(['current', 'older', 'never']) == pytest.approx(expected)


@pytest.mark.parametrize('advanced', [True, False])
def test_the_traits_keep_the_song_wide_key_and_read_only_a_current_profile(library, monkeypatch, advanced):
    monkeypatch.setattr(config, 'SMART_FADE_ADVANCED', advanced)
    traits = rsm._stored_traits(['current', 'older', 'never'])
    assert {item: (trait['key'], trait['scale']) for item, trait in traits.items()} == {
        'current': ('C', 'major'), 'older': ('G', 'major'), 'never': ('A', 'minor')}
    assert traits['older']['tonal'] is None and traits['never']['tonal'] is None
    assert (traits['current']['tonal'] == {'bpm': 128.0, 'intro_bpm': 127.0}) is advanced
