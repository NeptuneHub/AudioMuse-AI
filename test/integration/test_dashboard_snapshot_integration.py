# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Dashboard refreshes skip unchanged catalogues and never rewrite unchanged snapshots.

Runs app_dashboard's refresh driver against a real PostgreSQL schema, with a
second connection writing the catalogue the way analysis and server sweeps do
(issue #1060: idle disk reads and writes).

Main Features:
* An unchanged snapshot is never rewritten or locked, on both the current and
  the legacy (no primary key) dashboard_stats schema.
* Idle refreshes skip both scans; a change to any input table rescans only the
  block that reads it, and TRUNCATE, a failed scan, a missing snapshot or
  disabled change counters all force a rescan.
* The rewritten per-server and distinct counts match the plain COUNT(DISTINCT)
  queries, NULL ids, duplicate files and servers without rows included.
"""

import time
from contextlib import closing
from uuid import uuid4

import psycopg2
import pytest
from flask import Flask
from psycopg2 import sql

import app_dashboard
from app_dashboard import _merge_dashboard_content


pytestmark = pytest.mark.integration


@pytest.fixture(params=['PRIMARY KEY', ''], ids=['current-schema', 'legacy-schema'])
def snapshot_db(shared_pg_dsn, request):
    with closing(psycopg2.connect(shared_pg_dsn)) as db:
        with db.cursor() as cur:
            cur.execute(
                f"""
                CREATE TEMP TABLE dashboard_stats (
                    id INTEGER {request.param},
                    updated_at TIMESTAMP,
                    content JSONB NOT NULL
                )
                """
            )
        db.commit()
        yield db


def _snapshot(db):
    with db.cursor() as cur:
        cur.execute("SELECT xmin, xmax, updated_at, content FROM dashboard_stats WHERE id = 1")
        return cur.fetchone()


def test_unchanged_refreshes_do_not_update_or_lock_the_snapshot(snapshot_db):
    counts = {'total_songs': 4}
    charts = {'top_genre': [{'label': 'rock', 'count': 4}], 'charts_updated_at': 'first sample'}
    _merge_dashboard_content(snapshot_db, counts)
    _merge_dashboard_content(snapshot_db, charts)
    original = _snapshot(snapshot_db)
    assert original[-1] == counts | charts

    _merge_dashboard_content(snapshot_db, counts)
    _merge_dashboard_content(snapshot_db, charts | {'charts_updated_at': 'later sample'})

    assert _snapshot(snapshot_db) == original


def test_changed_metrics_are_saved_without_replacing_the_other_block(snapshot_db):
    old_servers = [{'name': 'Jellyfin'}, {'name': 'Plex'}]
    new_servers = [{'name': 'Jellyfin'}]
    counts = {'total_songs': 4, 'music_servers': old_servers}
    charts = {'top_genre': [{'label': 'rock', 'count': 4}], 'charts_updated_at': 'first sample'}
    _merge_dashboard_content(snapshot_db, counts | charts)

    new_counts = counts | {'music_servers': new_servers}
    _merge_dashboard_content(snapshot_db, new_counts)
    assert _snapshot(snapshot_db)[-1] == new_counts | charts

    new_charts = {'top_genre': [], 'charts_updated_at': 'later sample'}
    _merge_dashboard_content(snapshot_db, new_charts)
    assert _snapshot(snapshot_db)[-1] == new_counts | new_charts


def test_older_snapshot_gets_a_missing_chart_timestamp(snapshot_db):
    charts = {'top_genre': []}
    _merge_dashboard_content(snapshot_db, charts)

    charts_with_timestamp = charts | {'charts_updated_at': 'first sample'}
    _merge_dashboard_content(snapshot_db, charts_with_timestamp)

    assert _snapshot(snapshot_db)[-1] == charts_with_timestamp


@pytest.fixture
def catalogue(shared_pg_dsn, monkeypatch):
    schema = sql.Identifier(f'dashboard_test_{uuid4().hex}')
    with closing(psycopg2.connect(shared_pg_dsn)) as db, closing(psycopg2.connect(shared_pg_dsn)) as writer:
        try:
            with db, db.cursor() as cur:
                cur.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
                cur.execute(sql.SQL("SET search_path TO {}").format(schema))
                cur.execute("""
                    CREATE TABLE score (
                        item_id TEXT, author TEXT, album TEXT, album_artist TEXT,
                        mood_vector TEXT, other_features TEXT, tempo REAL, smart_fade_analysis JSONB
                    );
                    CREATE TABLE track_server_map (server_id TEXT, item_id TEXT);
                    CREATE TABLE music_servers (
                        server_id TEXT, name TEXT, server_type TEXT, is_default BOOLEAN
                    );
                    CREATE TABLE clap_embedding (item_id TEXT);
                    CREATE TABLE analysis_exclusions (item_id TEXT);
                    CREATE TABLE dashboard_stats (id INTEGER PRIMARY KEY, updated_at TIMESTAMP, content JSONB);
                """)
            with writer, writer.cursor() as cur:
                cur.execute(sql.SQL("SET search_path TO {}").format(schema))
            monkeypatch.setattr(app_dashboard, 'get_db', lambda: db)
            monkeypatch.setattr(app_dashboard, '_last_published_inputs', {})
            yield Flask(__name__), db, writer
        finally:
            writer.rollback()
            db.rollback()
            with db, db.cursor() as cur:
                cur.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(schema))


def _changes(db, table):
    db.rollback()
    with db.cursor() as cur:
        cur.execute("SELECT pg_stat_clear_snapshot()")
        cur.execute(
            "SELECT n_tup_ins + n_tup_upd + n_tup_del FROM pg_stat_user_tables "
            "WHERE relid = to_regclass(%s)",
            (table,),
        )
        row = cur.fetchone()
    db.rollback()
    return row[0] if row else None


def _write(catalogue, table, statement):
    _, db, writer = catalogue
    before = _changes(db, table)
    with writer, writer.cursor() as cur:
        cur.execute(statement)
    if writer.server_version >= 150000:
        with writer, writer.cursor() as cur:
            cur.execute("SELECT pg_stat_force_next_flush()")
    deadline = time.monotonic() + 30
    while _changes(db, table) == before:
        assert time.monotonic() < deadline, f"{table} change counters never moved"
        time.sleep(0.1)


def _count_scans(monkeypatch):
    calls = []
    for name in ('_collect_fast_metrics', '_collect_charts_metrics'):
        collect = getattr(app_dashboard, name)
        monkeypatch.setattr(
            app_dashboard, name,
            lambda cur, name=name, collect=collect: calls.append(name) or collect(cur),
        )
    return calls


def _refresh_both(app):
    app_dashboard.refresh_dashboard_stats(app)
    app_dashboard.refresh_dashboard_charts_stats(app)


def test_idle_refreshes_skip_the_scans_and_changes_rescan_only_their_block(catalogue, monkeypatch):
    app, db, _ = catalogue
    scans = _count_scans(monkeypatch)
    _refresh_both(app)
    assert scans == ['_collect_fast_metrics', '_collect_charts_metrics']
    saved = _snapshot(db)

    scans.clear()
    _refresh_both(app)
    _refresh_both(app)
    assert scans == []
    assert _snapshot(db) == saved

    _write(catalogue, 'track_server_map', "INSERT INTO track_server_map VALUES ('s1', 'x')")
    _refresh_both(app)
    assert scans == ['_collect_fast_metrics']

    scans.clear()
    _write(catalogue, 'score', "INSERT INTO score (item_id, author, mood_vector, tempo) VALUES ('a', 'artist', 'rock:0.9', 120)")
    _refresh_both(app)
    assert scans == ['_collect_fast_metrics', '_collect_charts_metrics']
    assert _snapshot(db)[-1]['total_songs'] == 1
    assert _snapshot(db)[-1]['top_genre'] == [{'label': 'rock', 'count': 1}]

    scans.clear()
    _write(catalogue, 'score', "UPDATE score SET smart_fade_analysis = '{}'")
    before = _snapshot(db)
    _refresh_both(app)
    assert scans == ['_collect_fast_metrics', '_collect_charts_metrics']
    assert _snapshot(db)[:2] == before[:2]


def test_every_fast_input_table_and_truncate_trigger_a_rescan(catalogue, monkeypatch):
    app, db, _ = catalogue
    scans = _count_scans(monkeypatch)
    _write(catalogue, 'score', "INSERT INTO score (item_id) VALUES ('a')")
    app_dashboard.refresh_dashboard_stats(app)
    for table, statement in (
        ('music_servers', "INSERT INTO music_servers VALUES ('s1', 'Main', 'jellyfin', TRUE)"),
        ('music_servers', "UPDATE music_servers SET name = 'Renamed'"),
        ('clap_embedding', "INSERT INTO clap_embedding VALUES ('a')"),
        ('analysis_exclusions', "INSERT INTO analysis_exclusions VALUES ('gone')"),
        ('analysis_exclusions', "DELETE FROM analysis_exclusions"),
    ):
        scans.clear()
        _write(catalogue, table, statement)
        app_dashboard.refresh_dashboard_stats(app)
        assert scans == ['_collect_fast_metrics'], statement
    assert _snapshot(db)[-1]['music_servers'][0]['name'] == 'Renamed'
    assert _snapshot(db)[-1]['clap_indexed'] == 1

    scans.clear()
    _, _, writer = catalogue
    with writer, writer.cursor() as cur:
        cur.execute("TRUNCATE score")
    if writer.server_version >= 150000:
        with writer, writer.cursor() as cur:
            cur.execute("SELECT pg_stat_force_next_flush()")
    deadline = time.monotonic() + 30
    while not scans:
        assert time.monotonic() < deadline, "TRUNCATE never triggered a rescan"
        time.sleep(0.1)
        app_dashboard.refresh_dashboard_stats(app)
    assert _snapshot(db)[-1]['total_songs'] == 0


def test_failed_scan_missing_snapshot_and_untracked_counters_rescan(catalogue, monkeypatch):
    app, db, _ = catalogue
    collect = app_dashboard._collect_fast_metrics
    monkeypatch.setattr(app_dashboard, '_collect_fast_metrics', lambda cur: {'_complete': False})
    app_dashboard.refresh_dashboard_stats(app)
    assert _snapshot(db) is None

    scans = []
    monkeypatch.setattr(
        app_dashboard, '_collect_fast_metrics', lambda cur: scans.append(True) or collect(cur)
    )
    app_dashboard.refresh_dashboard_stats(app)
    app_dashboard.refresh_dashboard_stats(app)
    assert scans == [True]

    with db, db.cursor() as cur:
        cur.execute("DELETE FROM dashboard_stats")
    app_dashboard.refresh_dashboard_stats(app)
    assert scans == [True, True]
    assert _snapshot(db)[-1]['total_songs'] == 0

    with db, db.cursor() as cur:
        try:
            cur.execute("SET track_counts = off")
        except psycopg2.errors.InsufficientPrivilege:
            pytest.skip("track_counts can only be changed by a superuser")
    app_dashboard.refresh_dashboard_stats(app)
    app_dashboard.refresh_dashboard_stats(app)
    assert scans == [True, True, True, True]


def test_rewritten_counts_match_the_plain_distinct_queries(catalogue):
    app, db, _ = catalogue
    _write(catalogue, 'score', """
        INSERT INTO score (item_id, author, album, album_artist) VALUES
            ('a', 'artist', 'album', NULL), ('b', 'artist', 'album', ''),
            ('c', 'other', 'x', 'other'), ('d', '', NULL, NULL),
            ('e', NULL, NULL, NULL), ('orphan', 'z', NULL, NULL)
    """)
    _write(catalogue, 'music_servers', """
        INSERT INTO music_servers VALUES
            ('s1', 'Main', 'jellyfin', TRUE), ('s2', 'Other', 'plex', FALSE),
            ('s3', 'Empty', 'navidrome', FALSE)
    """)
    _write(catalogue, 'track_server_map', """
        INSERT INTO track_server_map VALUES
            ('s1', 'a'), ('s1', 'a'), ('s1', 'b'), ('s1', 'c'), ('s1', NULL),
            ('s2', 'a'), ('s2', 'c'), ('s2', NULL), ('s2', NULL), ('gone', 'd')
    """)
    app_dashboard.refresh_dashboard_stats(app)
    snapshot = _snapshot(db)[-1]

    with db, db.cursor() as cur:
        cur.execute("SELECT COUNT(DISTINCT author) FROM score WHERE author IS NOT NULL AND author <> ''")
        assert snapshot['distinct_artists'] == cur.fetchone()[0] == 3
        cur.execute("SELECT COUNT(DISTINCT item_id) FROM track_server_map")
        distinct_mapped = cur.fetchone()[0]
        cur.execute(
            "SELECT ms.name, COALESCE(m.rows_total, 0), COALESCE(m.unique_songs, 0) "
            "FROM music_servers ms LEFT JOIN (SELECT server_id, COUNT(*) AS rows_total, "
            "COUNT(DISTINCT item_id) AS unique_songs FROM track_server_map GROUP BY server_id) m "
            "ON m.server_id = ms.server_id ORDER BY ms.is_default DESC, ms.name ASC"
        )
        plain = cur.fetchall()
    servers = [s for s in snapshot['music_servers'] if not (s.get('is_overlap') or s.get('is_orphan'))]
    assert [(s['name'], s['resolved'], s['unique_songs']) for s in servers] == [
        (name, rows, unique) for name, rows, unique in plain
    ] == [('Main', 5, 3), ('Empty', 0, 0), ('Other', 4, 2)]
    overlap = next(s for s in snapshot['music_servers'] if s.get('is_overlap'))
    assert overlap['unique_songs'] == -(sum(s['unique_songs'] for s in servers) - distinct_mapped) == -1
    assert snapshot['orphan_songs'] == 6 - distinct_mapped == 2
