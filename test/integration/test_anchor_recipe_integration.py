# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Real-Postgres coverage of the anchor recipe and its refresh by a radio run.

Drives the anchor and radio functions of database.py against a disposable
Postgres, so the JSONB round trip and the guarded update are the real ones.

Main Features:
* a recipe saved inside the include points reads back unchanged, for the anchor
  and in the radio list; an anchor without one lists no recipe
* a refresh changes the points and nothing else: name, id and save time stay
* a refresh loses against a save or a delete made after the anchor was read
"""

import pytest

import database

try:
    import psycopg2
except Exception:
    psycopg2 = None

pytestmark = pytest.mark.integration

DDL = (
    'CREATE TABLE alchemy_anchors (id SERIAL PRIMARY KEY, name TEXT UNIQUE NOT NULL, centroid JSONB NOT NULL, '
    'created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, exclusions JSONB, inclusions JSONB)',
    'CREATE TABLE alchemy_radios (id SERIAL PRIMARY KEY, anchor_id INTEGER UNIQUE NOT NULL '
    'REFERENCES alchemy_anchors(id) ON DELETE CASCADE, temperature DOUBLE PRECISION NOT NULL, '
    "n_results INTEGER NOT NULL, enabled BOOLEAN NOT NULL DEFAULT TRUE, "
    "vocal_mode TEXT NOT NULL DEFAULT 'mixed', created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)",
)
RECIPE = {
    'items': [{'op': 'ADD', 'type': 'playlist', 'id': 'pl-1', 'label': 'More'}],
    'subtract_distance': 0.2, 'server_id': 'srv-a',
}
POINTS = [{'vector': [0.1, 1 / 3], 'weight': 0.7, 'seed': False, 'group': 0, 'signature': None, 'playlist': 'pl-1'}]
INCLUSIONS = {'dimension': 2, 'points': POINTS, 'recipe': RECIPE}


@pytest.fixture
def conn(shared_pg_dsn, monkeypatch):
    connection = psycopg2.connect(shared_pg_dsn)
    with connection.cursor() as cur:
        cur.execute('DROP TABLE IF EXISTS alchemy_radios, alchemy_anchors CASCADE')
        for statement in DDL:
            cur.execute(statement)
    connection.commit()
    monkeypatch.setattr(database, 'get_db', lambda: connection)
    yield connection
    connection.close()


def test_the_recipe_reads_back_unchanged(conn):
    live = database.save_alchemy_anchor('Live', [0.1, 0.2], None, inclusions=INCLUSIONS)['id']
    plain = database.save_alchemy_anchor('Plain', [0.1, 0.2], None, inclusions={'dimension': 2, 'points': POINTS})['id']
    old = database.save_alchemy_anchor('Old', [0.1, 0.2])['id']
    for anchor_id in (live, plain, old):
        assert database.create_alchemy_radio(anchor_id, 1.0, 5)
    assert database.get_alchemy_anchor_by_id(live)['inclusions'] == INCLUSIONS
    assert {r['name']: r['recipe'] for r in database.get_alchemy_radios()} == {
        'Live': RECIPE, 'Old': None, 'Plain': None,
    }


def test_a_refresh_changes_only_the_points(conn):
    anchor_id = database.save_alchemy_anchor('Live', [0.1, 0.2], None, inclusions=INCLUSIONS)['id']
    before = database.get_alchemy_anchor_by_id(anchor_id)
    fresh = {**INCLUSIONS, 'points': [{**POINTS[0], 'vector': [0.5, 0.6]}]}
    out = [{'vector': [0.3, 0.4], 'distance': None, 'playlist': 'pl-2'}]
    assert database.update_alchemy_anchor_points(before, [0.5, 0.6], out, fresh) is True
    assert database.get_alchemy_anchor_by_id(anchor_id) == {
        **before, 'centroid': [0.5, 0.6], 'exclusions': out, 'inclusions': fresh,
    }


def test_a_save_made_after_the_read_wins(conn):
    anchor_id = database.save_alchemy_anchor('Live', [0.1, 0.2], None, inclusions=INCLUSIONS)['id']
    stale = database.get_alchemy_anchor_by_id(anchor_id)
    assert database.save_alchemy_anchor('Live', [0.8, 0.9])['id'] == anchor_id
    assert database.update_alchemy_anchor_points(stale, [0.5, 0.6], None, INCLUSIONS) is False
    kept = database.get_alchemy_anchor_by_id(anchor_id)
    assert kept['centroid'] == [0.8, 0.9]
    assert kept['inclusions'] is None
    assert database.delete_alchemy_anchor(anchor_id)
    assert database.update_alchemy_anchor_points(kept, [0.5, 0.6], None, INCLUSIONS) is False


def test_a_rename_does_not_stop_a_refresh(conn):
    anchor_id = database.save_alchemy_anchor('Live', [0.1, 0.2], None, inclusions=INCLUSIONS)['id']
    read = database.get_alchemy_anchor_by_id(anchor_id)
    assert database.update_alchemy_anchor_name(anchor_id, 'Renamed')
    assert database.update_alchemy_anchor_points(read, [0.5, 0.6], None, INCLUSIONS) is True
    assert database.get_alchemy_anchor_by_id(anchor_id)['name'] == 'Renamed'
