# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://www.gnu.org/licenses/agpl-3.0.html>.

"""PostgreSQL regression test for the stale server mapping limit.

Main Features:
* Counts an album once when it has stale links on multiple servers.
* Verifies that later runs remove deferred links while preserving live links
  and links on unread servers.
"""

from contextlib import closing
from unittest.mock import Mock

import psycopg2
import pytest

from tasks import cleaning, index_availability


@pytest.mark.integration
def test_stale_mapping_limit_counts_albums_once_across_servers(shared_pg_dsn, monkeypatch):
    invalidate = Mock()
    monkeypatch.setattr(index_availability, 'invalidate_availability_caches', invalidate)
    with closing(psycopg2.connect(shared_pg_dsn)) as db:
        with db, db.cursor() as cur:
            cur.execute("""
                CREATE TEMP TABLE score (
                    item_id TEXT PRIMARY KEY, author TEXT, album_artist TEXT, album TEXT
                );
                CREATE TEMP TABLE music_servers (server_id TEXT PRIMARY KEY, updated_at TIMESTAMP);
                CREATE TEMP TABLE track_server_map (
                    server_id TEXT, provider_track_id TEXT, item_id TEXT REFERENCES score,
                    PRIMARY KEY (server_id, provider_track_id)
                );
                INSERT INTO score VALUES
                    ('a1', 'Artist', 'Band', 'A'), ('a2', 'Guest', 'Band', 'A'),
                    ('b1', 'Band', NULL, 'B'), ('c1', 'Band', '', 'C'),
                    ('present', 'Band', 'Band', 'A');
                INSERT INTO music_servers (server_id) VALUES ('s1'), ('s2'), ('unread');
                INSERT INTO track_server_map VALUES
                    ('s1', 'a', 'a1'), ('s1', 'a2', 'a2'), ('s2', 'a', 'a1'),
                    ('s1', 'b', 'b1'), ('s2', 'c', 'c1'), ('unread', 'a', 'a1'),
                    ('s1', 'live', 'present'), ('s2', 'live', 'present');
            """)

        snapshots = {'s1': {'live\0'}, 's2': {'live'}}
        assert cleaning._prune_stale_mappings(db, snapshots, 0, Mock()) == ({'s1': 0, 's2': 0}, 5)
        invalidate.assert_not_called()

        assert cleaning._prune_stale_mappings(db, snapshots, 1, Mock()) == ({'s1': 2, 's2': 1}, 2)
        assert {call.args[0] for call in invalidate.call_args_list} == {'s1', 's2'}

        snapshots['unread'] = set()
        assert cleaning._prune_stale_mappings(db, snapshots, 1, Mock()) == (
            {'s1': 1, 's2': 0, 'unread': 0}, 1
        )
        with db, db.cursor() as cur:
            cur.execute("SELECT server_id, provider_track_id FROM track_server_map ORDER BY 1, 2")
            assert cur.fetchall() == [('s1', 'live'), ('s2', 'c'), ('s2', 'live'), ('unread', 'a')]
            cur.execute("SELECT COUNT(*) FROM score")
            assert cur.fetchone() == (5,)
