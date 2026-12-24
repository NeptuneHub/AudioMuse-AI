# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Flask blueprint for the dashboard landing page.

Serves the `/` home page and its summary API, showing recent activity, content
metrics, index counts, active workers, and scheduled tasks.

Every number the dashboard publishes is classified on two axes:

* SCOPE - CATALOG (the deduplicated union of every server, i.e. the ``score``
  table) or SERVER (one music server, i.e. ``music_servers`` + the
  ``track_server_map`` rows pointing at it). Nothing is both.
* CADENCE - SNAPSHOT (precomputed into the ``dashboard_stats`` singleton) or
  LIVE (cheap enough to recompute on every poll). Nothing is in between. The
  SNAPSHOT itself refreshes on two timers that merge into the one blob: the
  cheap FAST metrics every 60s, and the heavier distribution charts hourly.

Main Features:
* Routes: `/` dashboard page, `/api/dashboard/summary` and
  `/api/dashboard/task_history` (one task type's recent runs).
* SNAPSHOT tier: the FAST block (CATALOG counts, per-SERVER counts) via
  ``refresh_dashboard_stats()`` every 60s; the CHARTS block (Genres, Moods
  Coverage, Tempo) via ``refresh_dashboard_charts_stats()`` at most hourly,
  carrying its own ``charts_updated_at`` stamp so the UI can label it honestly.
  The NO VOICE block (songs whose lyrics row is the no-lyrics sentinel) rides
  the FAST tick but reads only lyrics_embedding. Every block is checked every
  minute and skips its scan while PostgreSQL's change counters say its tables
  are unchanged, with a one-hour safety rescan; an unchanged result is never
  rewritten (idle disk I/O, #1060).
* LIVE tier: workers (pg_stat_activity), recent tasks (one line per task type)
  and cron (tiny tables) only.
* Both distribution pies count each song ONCE under its winning label. Summing
  the raw per-song scores instead makes every slice converge on the same value
  as the library grows, because the CLAP-derived mood scores share a large
  constant offset (issue #826).
"""

import json
import logging
import time
import psycopg2
from flask import Blueprint, render_template, jsonify, request
from psycopg2.extras import DictCursor

import config
from app_helper import CLEAR_EXCLUSIONS_PHRASE, CLEAR_NO_VOICE_PHRASE, search_query_arg
from database import get_db, like_contains_pattern
from tasks.instrumental_manager import no_lyrics_axes
from tasks.mediaserver import registry
from tz_helper import LOCAL_TZ_FMT, UTC_NOW_SQL, to_local_str
from error.error_dictionary import (
    ERR_INVALID_REQUEST,
    ERR_SEARCH_FAILED,
)
from error.responses import json_error, json_exception

logger = logging.getLogger(__name__)
dashboard_bp = Blueprint('dashboard_bp', __name__)


@dashboard_bp.route('/')
def dashboard_page():
    """
    Dashboard home page.
    ---
    tags:
      - Dashboard
    summary: HTML landing page rendering the AudioMuse-AI dashboard.
    responses:
      200:
        description: HTML page rendered.
    """
    return render_template('dashboard.html', title='AudioMuse-AI - Dashboard', active='dashboard')


# --- Browse view: paginated Song / Artist / Album listing --------------------
# A generic listing the dashboard numbers link into. Every query is LIMIT-bounded
# (page_size + 1, to derive has_more) so NO request can ever return the whole
# catalogue, and the response carries METADATA ONLY (title/author/album, plus the
# per-copy file PATHS for the duplicates view) - never the internal fp_ item_id -
# so there is nothing to leak. Deep pages are clamped by DASHBOARD_BROWSE_MAX_OFFSET
# so a 1M-row table can never be walked end to end.

_BROWSE_KINDS = ('songs', 'artists', 'albums', 'unanalyzable', 'novoice')
_BROWSE_FILTERS = ('all', 'unique', 'duplicates', 'orphan')


@dashboard_bp.route('/browse', methods=['GET'])
def browse_page():
    try:
        servers = [
            {'name': s['name'], 'is_default': bool(s['is_default'])}
            for s in registry.list_servers()
        ]
    except Exception:
        logger.debug("browse: could not list servers", exc_info=True)
        servers = []
    return render_template(
        'browse.html', title='AudioMuse-AI - Browse', active='browse',
        browse_servers=servers, page_size=config.DASHBOARD_BROWSE_PAGE_SIZE,
        max_offset=config.DASHBOARD_BROWSE_MAX_OFFSET, clean_phrase=CLEAR_EXCLUSIONS_PHRASE,
        no_voice_phrase=CLEAR_NO_VOICE_PHRASE,
    )


# ILIKE contains-pattern with the user's own % / _ / \ escaped, so a search for
# "50%" matches a literal percent instead of acting as a wildcard. One shared
# escaper (database.like_contains_pattern) serves browse and the ivf fuzzy match.
_browse_like = like_contains_pattern


def _browse_songs_sql(server_id, filt, q):
    params = []
    select = ("SELECT s.title, s.author, s.album, s.album_artist, s.year, "
              "NULL::bigint AS copies")
    frm = " FROM score s"
    where = []
    if filt == 'orphan':
        where.append("NOT EXISTS (SELECT 1 FROM track_server_map t "
                     "WHERE t.item_id = s.item_id)")
    elif filt == 'duplicates':
        # Songs with more than one provider FILE on this server (same
        # duplicate_copies definition the dashboard uses). The per-copy FILE PATHS
        # are returned so the user can see WHAT each copy is and judge whether the
        # merge is a real duplicate or a wrong one - never a provider/fp id, only
        # the on-disk path. Most-duplicated on top. Server is required.
        select = ("SELECT s.title, s.author, s.album, s.album_artist, s.year, "
                  "d.copies, d.files")
        frm = (" FROM (SELECT item_id, COUNT(*) AS copies, "
               "array_agg(COALESCE(NULLIF(file_path, ''), '(no file path)') "
               "ORDER BY file_path NULLS LAST) AS files "
               "FROM track_server_map WHERE server_id = %s "
               "GROUP BY item_id HAVING COUNT(*) > 1) d "
               "JOIN score s ON s.item_id = d.item_id")
        params.append(server_id)
    elif server_id:
        where.append("EXISTS (SELECT 1 FROM track_server_map t "
                     "WHERE t.item_id = s.item_id AND t.server_id = %s)")
        params.append(server_id)
    if q:
        where.append("s.search_u ILIKE %s")
        params.append(_browse_like(q))
    sql = select + frm
    if where:
        sql += " WHERE " + " AND ".join(where)
    # item_id is only a stable tiebreaker for deterministic paging; it is never
    # selected, so it cannot appear in the response.
    if filt == 'duplicates':
        sql += " ORDER BY d.copies DESC, s.author ASC, s.title ASC, s.item_id ASC"
    else:
        sql += " ORDER BY s.author ASC, s.title ASC, s.item_id ASC"
    return sql, params


def _browse_artists_sql(server_id, q):
    params = []
    if server_id:
        author_col = "s.author"
        sql = ("SELECT s.author FROM track_server_map m "
               "JOIN score s ON s.item_id = m.item_id "
               "WHERE m.server_id = %s AND s.author IS NOT NULL AND s.author <> ''")
        params.append(server_id)
    else:
        author_col = "author"
        sql = "SELECT author FROM score WHERE author IS NOT NULL AND author <> ''"
    if q:
        sql += " AND " + author_col + " ILIKE %s"
        params.append(_browse_like(q))
    sql += " GROUP BY 1 ORDER BY 1 ASC"
    return sql, params


def _browse_albums_sql(server_id, q):
    params = []
    aa = "COALESCE(NULLIF(s.album_artist, ''), s.author)"
    if server_id:
        frm = ("FROM track_server_map m JOIN score s ON s.item_id = m.item_id "
               "WHERE m.server_id = %s AND s.album IS NOT NULL AND s.album <> ''")
        params.append(server_id)
    else:
        frm = "FROM score s WHERE s.album IS NOT NULL AND s.album <> ''"
    sql = "SELECT " + aa + " AS aa, s.album " + frm
    if q:
        sql += " AND (s.album ILIKE %s OR " + aa + " ILIKE %s)"
        params.append(_browse_like(q))
        params.append(_browse_like(q))
    sql += " GROUP BY 1, 2 ORDER BY 1 ASC, 2 ASC"
    return sql, params


def _browse_unanalyzable_sql(server_id, q):
    params = []
    sql = (
        "SELECT e.title, e.artist, e.duration_seconds, e.reason_code, "
        "e.created_at, e.updated_at, ms.name "
        "FROM analysis_exclusions e JOIN music_servers ms ON ms.server_id = e.server_id"
    )
    where = []
    if server_id:
        where.append("e.server_id = %s")
        params.append(server_id)
    if q:
        where.append("(COALESCE(e.title, '') ILIKE %s OR COALESCE(e.artist, '') ILIKE %s)")
        params.extend((_browse_like(q), _browse_like(q)))
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY e.updated_at DESC NULLS LAST, e.title ASC, e.artist ASC"
    return sql, params


def _browse_novoice_sql(server_id, q):
    params = [no_lyrics_axes()]
    sql = ("SELECT s.title, s.author, s.album, s.album_artist, s.year, NULL::bigint AS copies "
           "FROM lyrics_embedding l JOIN score s ON s.item_id = l.item_id "
           "WHERE l.axis_vector = %s")
    if server_id:
        sql += (" AND EXISTS (SELECT 1 FROM track_server_map t "
                "WHERE t.item_id = s.item_id AND t.server_id = %s)")
        params.append(server_id)
    if q:
        sql += " AND s.search_u ILIKE %s"
        params.append(_browse_like(q))
    sql += " ORDER BY s.author ASC, s.title ASC, s.item_id ASC"
    return sql, params


def _browse_serialize(kind, rows):
    out = []
    if kind == 'artists':
        for r in rows:
            out.append({'artist': r[0]})
    elif kind == 'albums':
        for r in rows:
            out.append({'album_artist': r[0], 'album': r[1]})
    elif kind == 'unanalyzable':
        for r in rows:
            out.append({
                'title': r[0],
                'artist': r[1],
                'duration_seconds': float(r[2]) if r[2] is not None else None,
                'reason_code': int(r[3]) if r[3] is not None else None,
                'created_at': to_local_str(r[4]),
                'updated_at': to_local_str(r[5]),
                'server': r[6],
            })
    else:
        for r in rows:
            item = {
                'title': r[0], 'author': r[1], 'album': r[2],
                'album_artist': r[3], 'year': r[4],
                'copies': int(r[5]) if r[5] is not None else None,
            }
            # The duplicates query adds a 7th column: the per-copy file paths.
            if len(r) > 6:
                item['files'] = list(r[6]) if r[6] is not None else []
            out.append(item)
    return out


def _browse_total(content, kind, server_id, server_name, filt, has_q):
    # Cheap pager total from the 60s snapshot (the exact number the user clicked);
    # None means "unknown, use has_more" - the case for search and for the few
    # filters whose live count would need its own scan.
    if has_q:
        return None
    servers = content.get('music_servers') or []

    def _server_row():
        for s in servers:
            if s.get('name') == server_name and not s.get('is_orphan') \
                    and not s.get('is_overlap'):
                return s
        return None

    if kind == 'songs':
        if filt == 'orphan':
            for s in servers:
                if s.get('is_orphan'):
                    return s.get('unique_songs')
            return None
        if filt == 'duplicates':
            return None
        if server_id is None:
            return content.get('total_songs')
        row = _server_row()
        return row.get('unique_songs') if row else None
    if kind == 'artists' and server_id is None:
        return content.get('distinct_artists')
    if kind == 'albums' and server_id is None:
        return content.get('distinct_albums')
    if kind == 'unanalyzable' and server_id is None:
        return content.get('unanalyzable_tracks')
    if kind == 'novoice' and server_id is None:
        return content.get('no_voice_tracks')
    return None


@dashboard_bp.route('/api/dashboard/browse', methods=['GET'])
def browse_api():
    kind = (request.args.get('kind') or 'songs').strip().lower()
    if kind not in _BROWSE_KINDS:
        kind = 'songs'
    filt = (request.args.get('filter') or 'all').strip().lower()
    if filt not in _BROWSE_FILTERS:
        filt = 'all'
    q = search_query_arg(request.args, 'q')
    page = request.args.get('page', 1, type=int) or 1
    if page < 1:
        page = 1

    # Resolve an explicit server (id OR display name); empty / 'all' = catalogue.
    # This endpoint reads the server from its OWN control, not the global selector
    # (server_selector.js deliberately does not scope /api/dashboard/).
    raw_server = (request.args.get('server') or '').strip()
    server_id = None
    server_name = None
    if raw_server and raw_server.lower() != 'all':
        server = registry.get_server(raw_server) or registry.get_server_by_name(raw_server)
        if not server:
            return json_error(ERR_INVALID_REQUEST, 'Invalid server selection.')
        server_id = server['server_id']
        server_name = server['name']

    if kind == 'songs' and filt == 'duplicates' and not server_id:
        return json_error(ERR_INVALID_REQUEST, 'The duplicates filter needs a server.')
    if kind != 'songs' and filt in ('duplicates', 'orphan'):
        filt = 'all'
    if filt == 'orphan':
        server_id = None
        server_name = None

    page_size = config.DASHBOARD_BROWSE_PAGE_SIZE
    offset = (page - 1) * page_size
    if offset > config.DASHBOARD_BROWSE_MAX_OFFSET:
        return jsonify({
            'kind': kind, 'filter': filt, 'server': server_name, 'page': page,
            'page_size': page_size, 'results': [], 'has_more': False,
            'total': None, 'capped': True,
        })

    if kind == 'artists':
        sql, params = _browse_artists_sql(server_id, q)
    elif kind == 'albums':
        sql, params = _browse_albums_sql(server_id, q)
    elif kind == 'unanalyzable':
        sql, params = _browse_unanalyzable_sql(server_id, q)
    elif kind == 'novoice':
        sql, params = _browse_novoice_sql(server_id, q)
    else:
        sql, params = _browse_songs_sql(server_id, filt, q)

    try:
        with get_db() as conn, conn.cursor(cursor_factory=DictCursor) as cur:
            content = _load_dashboard_stats(cur)[0]
            # Listing orphans is a score anti-join; when the snapshot already knows
            # the count is 0, skip it rather than scan the whole table to confirm
            # an empty set.
            if (kind == 'songs' and filt == 'orphan'
                    and content.get('orphan_songs') == 0):
                rows, has_more = [], False
            else:
                cur.execute(sql + " LIMIT %s OFFSET %s",
                            params + [page_size + 1, offset])
                rows = cur.fetchall()
                has_more = len(rows) > page_size
                rows = rows[:page_size]
            # The NEXT page would exceed the offset cap, so there is nothing more to
            # page to even if this page filled: never advertise an unreachable page.
            if offset + page_size > config.DASHBOARD_BROWSE_MAX_OFFSET:
                has_more = False
    except Exception as exc:
        logger.exception("dashboard browse query failed")
        return json_exception(
            exc, ERR_SEARCH_FAILED, 'Browse query failed; check the container logs.'
        )

    return jsonify({
        'kind': kind, 'filter': filt, 'server': server_name, 'page': page,
        'page_size': page_size, 'results': _browse_serialize(kind, rows),
        'has_more': has_more,
        'total': _browse_total(content or {}, kind, server_id, server_name, filt, bool(q)),
        'capped': False,
    })
# --- end Browse view ---------------------------------------------------------


def _safe_rollback(cur):
    try:
        cur.connection.rollback()
    except Exception:
        pass


def _counted_or_none(cur, sql, params=None):
    # Run a COUNT and return it, or None if the query failed. Never 0-on-error: a
    # transient failure that returned 0 would be published into the snapshot as a
    # real "nothing analyzed" and stay on screen until the next refresh.
    try:
        cur.execute(sql, params or ())
        row = cur.fetchone()
        return int(row[0]) if row and row[0] is not None else 0
    except Exception as e:
        logger.warning("dashboard count failed for [%s]: %s", sql, e)
        _safe_rollback(cur)
        return None


def _table_exists(cur, name):
    try:
        cur.execute(
            "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = %s)",
            (name,),
        )
        row = cur.fetchone()
        return bool(row and row[0])
    except Exception:
        _safe_rollback(cur)
        return False


def _collect_workers():
    import taskqueue

    try:
        return taskqueue.worker_snapshot()
    except Exception:
        logger.warning("dashboard: could not enumerate workers", exc_info=True)
        return []


def _collect_queue_backlog():
    import taskqueue

    try:
        return taskqueue.queue_backlog()
    except Exception:
        logger.warning("dashboard: could not compute the queue backlog", exc_info=True)
        return []


def _history_run(r):
    return {
        'task_id': r['task_id'],
        'status': r['status'],
        'duration_seconds': float(r['duration_seconds'])
        if r['duration_seconds'] is not None
        else None,
        'note': r['note'] or '',
        'timestamp': to_local_str(r['recorded_at']),
    }


def _collect_task_metrics(cur):
    # One line per task type: its newest run, its newest failure still in the
    # history, and how many runs the history holds. A task scheduled every minute
    # takes one line instead of the whole list, so it cannot hide a daily
    # analysis. A cancelled run (REVOKED) is not a failure.
    recent = []
    if _table_exists(cur, 'task_history'):
        try:
            cur.execute("""
                WITH shown AS (
                    SELECT id, task_id, task_type, status, duration_seconds, note, recorded_at
                    FROM task_history
                    WHERE task_type IS NOT NULL
                      AND task_type <> ''
                      AND task_type <> 'unknown'
                ), last_run AS (
                    SELECT DISTINCT ON (task_type) *
                    FROM shown
                    ORDER BY task_type, recorded_at DESC, id DESC
                ), last_failure AS (
                    SELECT DISTINCT ON (task_type) task_type, task_id, note, recorded_at
                    FROM shown
                    WHERE status = %s
                    ORDER BY task_type, recorded_at DESC, id DESC
                ), runs AS (
                    SELECT task_type, COUNT(*) AS runs FROM shown GROUP BY task_type
                )
                SELECT l.task_id, l.task_type, l.status, l.duration_seconds, l.note,
                       l.recorded_at, r.runs,
                       f.task_id AS failure_task_id, f.note AS failure_note,
                       f.recorded_at AS failure_recorded_at
                FROM last_run l
                JOIN runs r ON r.task_type = l.task_type
                LEFT JOIN last_failure f ON f.task_type = l.task_type
                ORDER BY l.recorded_at DESC, l.id DESC
            """, (config.TASK_STATUS_FAILURE,))
            for r in cur.fetchall():
                line = _history_run(r)
                line['task_type'] = r['task_type']
                line['runs'] = int(r['runs'])
                line['last_failure'] = (
                    {
                        'task_id': r['failure_task_id'],
                        'note': r['failure_note'] or '',
                        'timestamp': to_local_str(r['failure_recorded_at']),
                    }
                    if r['failure_task_id'] is not None
                    else None
                )
                recent.append(line)
        except Exception as e:
            logger.debug(f"dashboard: task_history query failed: {e}")
            _safe_rollback(cur)
    return recent


def _task_type_runs(cur, task_type):
    cur.execute(
        """
        SELECT task_id, status, duration_seconds, note, recorded_at
        FROM task_history
        WHERE task_type = %s
        ORDER BY recorded_at DESC, id DESC
        LIMIT %s
        """,
        (task_type, max(1, config.TASK_HISTORY_MAX_ROWS_PER_TYPE)),
    )
    return [_history_run(r) for r in cur.fetchall()]


def _collect_music_server_metrics(cur, total_songs=None):
    # Per-configured-server view of the ANALYZED catalogue: how many analyzed
    # songs are mapped to each server, split into distinct songs and the extra
    # duplicate files that collapse onto a song already counted. Reads only
    # track_server_map (the per-server GROUP BY plus one overall COUNT(DISTINCT)
    # for the overlap adjustment) and derives the orphan count by arithmetic from
    # the caller's already-counted total_songs, so it never scans score itself.
    # Empty list when the registry table does not exist; None when a query
    # failed, so the caller refuses to publish (and retries on the next tick).
    servers = []
    try:
        cur.execute("SELECT to_regclass('music_servers') IS NOT NULL")
        if not cur.fetchone()[0]:
            return servers
        cur.execute(
            "SELECT ms.server_id, ms.name, ms.server_type, ms.is_default, "
            "COALESCE(m.rows_total, 0), COALESCE(m.unique_songs, 0) "
            "FROM music_servers ms LEFT JOIN "
            "(SELECT server_id, SUM(copies)::bigint AS rows_total, "
            "COUNT(item_id) AS unique_songs FROM "
            "(SELECT server_id, item_id, COUNT(*) AS copies FROM track_server_map "
            "GROUP BY server_id, item_id ORDER BY server_id, item_id) AS pairs "
            "GROUP BY server_id) m "
            "ON m.server_id = ms.server_id "
            "ORDER BY ms.is_default DESC, ms.name ASC, ms.server_id ASC"
        )
        for r in cur.fetchall():
            rows_total = int(r[4] or 0)
            unique_songs = int(r[5] or 0)
            duplicate_copies = max(rows_total - unique_songs, 0)
            servers.append(
                {
                    'name': r[1],
                    'server_type': r[2],
                    'is_default': bool(r[3]),
                    'unique_songs': unique_songs,
                    'duplicate_copies': duplicate_copies,
                    'resolved': rows_total,
                }
            )
        # On multiple servers: a song present on N servers is counted once in each
        # server row above, so summing those rows over-counts it by N-1. This is a
        # NEGATIVE adjustment removing that excess, measured against the distinct
        # mapped ids so it is exact for any N (a song on 3 servers needs -2).
        # Sorted distinct can stream the existing item_id index.
        cur.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT item_id FROM track_server_map "
            "WHERE item_id IS NOT NULL ORDER BY item_id) AS mapped"
        )
        mapped_row = cur.fetchone()
        distinct_mapped = int(mapped_row[0] or 0) if mapped_row else 0
        overlap_excess = sum(s['unique_songs'] for s in servers) - distinct_mapped
        if overlap_excess > 0:
            servers.append(
                {
                    'name': 'On multiple servers',
                    'server_type': None,
                    'is_default': False,
                    'unique_songs': -overlap_excess,
                    'duplicate_copies': 0,
                    'resolved': 0,
                    'is_overlap': True,
                }
            )
        # Orphans: analyzed songs bound to NO server (score is append-only, so a
        # removed server / cleaned file / gone track leaves its score row behind).
        # Every mapped id references a score row, so orphans = total songs minus the
        # distinct mapped ones - pure arithmetic from the caller's count, no anti-join
        # scan of score on this 60s path. With the overlap adjustment above, each song
        # is counted once, so the "Unique in catalogue" column sums to the total.
        orphan_count = (
            max(0, int(total_songs) - distinct_mapped)
            if total_songs is not None else 0
        )
        if orphan_count > 0:
            servers.append(
                {
                    'name': 'Orphan',
                    'server_type': None,
                    'is_default': False,
                    'unique_songs': orphan_count,
                    'duplicate_copies': 0,
                    'resolved': orphan_count,
                    'is_orphan': True,
                }
            )
    except Exception as e:
        logger.warning("dashboard: music server metrics failed: %s", e, exc_info=True)
        _safe_rollback(cur)
        return None
    return servers


def _collect_fast_metrics(cur):
    # The FAST tier (every 60s): each aggregate here is a single indexed
    # count/GROUP BY that stays under a few seconds even on a 1M-song library.
    # The whole-library DISTRIBUTION charts (Genres, Moods, Tempo) do not move
    # minute to minute and one of them needs a full-table scan, so they all live
    # in _collect_charts_metrics on the hourly cadence instead.
    #
    # Every count uses _counted_or_none so a transient DB failure is a None (not
    # a 0): the caller then skips the whole upsert rather than persisting zeros
    # over the last good snapshot.
    #
    # There is deliberately no "musicnn analyzed %" here: a song only enters
    # `score` at analysis time and save_track_analysis_and_embedding writes its
    # `embedding` row in the same transaction, so that ratio is ~100% by
    # construction. The catalogue IS the set of analyzed songs. The per-SERVER
    # breakdown of those analyzed songs lives in _collect_music_server_metrics.
    metrics = {
        'total_songs': _counted_or_none(cur, "SELECT COUNT(*) FROM score"),
        'distinct_artists': _counted_or_none(
            cur,
            "SELECT COUNT(*) FROM (SELECT DISTINCT author FROM score "
            "WHERE author IS NOT NULL AND author <> '' ORDER BY author) AS artists",
        ),
        # Album identity is (album_artist, album), matching the migration wizard
        # and idx_score_album_artist_album; a bare title collapses "Album X"
        # across artists into one. Fall back to author when album_artist is unset
        # (rows written before the column existed).
        'distinct_albums': _counted_or_none(
            cur,
            "SELECT COUNT(*) FROM (SELECT DISTINCT "
            "COALESCE(NULLIF(album_artist, ''), author) AS aa, album FROM score "
            "WHERE album IS NOT NULL AND album <> '') t",
        ),
        # A genuine subset of the catalogue: CLAP is a separate pass that runs
        # after analysis, so its percentage can really be < 100.
        'clap_indexed': _counted_or_none(cur, "SELECT COUNT(*) FROM clap_embedding"),
        'unanalyzable_tracks': _counted_or_none(
            cur, "SELECT COUNT(*) FROM analysis_exclusions"
        ),
    }
    music_servers = _collect_music_server_metrics(
        cur, total_songs=metrics['total_songs']
    )
    metrics['music_servers'] = music_servers or []
    # The exact orphan tally (songs bound to no server), published so the Browse
    # view can skip its score anti-join entirely when there are none. A synthetic
    # orphan row exists only when the count is > 0, so its absence in a populated
    # server list means zero; an empty list (no snapshot / no servers) is unknown.
    _orphan_row = next(
        (s for s in metrics['music_servers'] if s.get('is_orphan')), None
    )
    if _orphan_row:
        metrics['orphan_songs'] = _orphan_row['unique_songs']
    elif metrics['music_servers']:
        metrics['orphan_songs'] = 0
    else:
        metrics['orphan_songs'] = None
    # Cleared on any query failure so the caller can refuse to publish a partial
    # snapshot. Popped before serialization.
    metrics['_complete'] = music_servers is not None and not any(
        metrics[k] is None
        for k in (
            'total_songs', 'distinct_artists', 'distinct_albums',
            'clap_indexed', 'unanalyzable_tracks',
        )
    )
    return metrics


def _collect_no_voice_metrics(cur):
    count = _counted_or_none(
        cur, "SELECT COUNT(*) FROM lyrics_embedding WHERE axis_vector = %s", (no_lyrics_axes(),)
    )
    return {'no_voice_tracks': count, '_complete': count is not None}


def _collect_charts_metrics(cur):
    # The SLOW tier (hourly): the whole-library DISTRIBUTION charts. None of them
    # move minute to minute, and Genres/Moods need the ONE heavy full-table scan
    # (streaming every score row and parsing the mood_vector / other_features text
    # in Python is ~tens of seconds on a 1M-song library), so all three share the
    # hourly cadence and one `charts_updated_at` stamp, kept off the 60s path.
    #
    #  - mood_dominant_counts: per-song dominant-label counts -> Genres chart.
    #  - other_feature_dominant_counts: per-song dominant EMOTIONAL label counts
    #    (other_features column) -> Moods Coverage pie.
    # BOTH are per-song argmax counts, never sums of the raw scores. The
    # other_features values are CLAP audio-vs-text cosine similarities pushed
    # through (sim+1)/2, and CLAP's modality gap pins every one of them into a
    # narrow band well above 0, so summing them converged on N*mean(label) and
    # drew all six slices at 1/6 +- <1% - the bigger the library, the MORE
    # uniform the pie looked (issue #826). Taking the argmax cancels that shared
    # offset, and counting each song exactly once makes the pie a real partition
    # instead of six independent scores posing as parts of a whole.
    # Both columns are the plain `key:value,key:value` text produced by
    # save_track_analysis_and_embedding(), parsed directly (never JSON). A NAMED
    # server-side cursor streams the whole table in chunks so the web process
    # never buffers all rows at once (an unnamed cursor would).
    mood_dominant_counts = {}
    other_feature_dominant_counts = {}
    tied_songs = 0
    complete = True
    try:
        with cur.connection.cursor(name='dash_mood_scan') as scan:
            scan.itersize = 20000
            scan.execute(
                "SELECT mood_vector, other_features FROM score "
                "WHERE mood_vector IS NOT NULL AND mood_vector <> ''"
            )
            for mv, of in scan:
                if not mv:
                    continue
                parsed = _parse_keyval(mv)
                if not parsed:
                    continue
                dom = _dominant_label(parsed)
                if dom:
                    mood_dominant_counts[dom[0]] = mood_dominant_counts.get(dom[0], 0) + 1
                else:
                    tied_songs += 1

                if of:
                    emotional_scores = {
                        k: s for k, s in _parse_keyval(of).items()
                        if k not in ('tempo_normalized', 'energy_normalized')
                    }
                    top = _dominant_label(emotional_scores)
                    # analyze_track writes ZERO_OTHER_FEATURES up front and only
                    # refresh_other_features fills it in once CLAP lands, so an
                    # all-zero row means "not scored yet", not "the least
                    # danceable song in the library". Counting its argmax would
                    # hand every un-CLAPped song to whichever label parses first.
                    if top is None:
                        tied_songs += 1
                    elif top[1] > 0:
                        other_feature_dominant_counts[top[0]] = (
                            other_feature_dominant_counts.get(top[0], 0) + 1
                        )
        if tied_songs:
            logger.info(
                "dashboard: %d song(s) had no single strongest label and were left "
                "out of the dominance counts rather than handed to whichever label "
                "parses first", tied_songs,
            )
    except Exception as e:
        logger.warning("dashboard: mood aggregation failed: %s", e, exc_info=True)
        _safe_rollback(cur)
        complete = False

    # Genre breakdown: dominant-mood counts from mood_vector (genre-like labels).
    top_genre = sorted(mood_dominant_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    # Moods Coverage: how many songs each emotional label (danceable /
    # aggressive / happy / party / relaxed / sad) actually WINS. `count`, not the
    # old `score`: the key rename is deliberate, so a stale snapshot holding the
    # summed scores renders the placeholder instead of the flat six-way pie.
    emotional = sorted(other_feature_dominant_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    metrics = {
        'top_genre': [{'label': k, 'count': int(v)} for k, v in top_genre],
        'moods_coverage': [{'label': k, 'count': int(v)} for k, v in emotional],
    }

    # Tempo profile: bucket songs into slow/medium/fast/very-fast. Always populate
    # the key so the UI renders a real (possibly-zero) chart rather than the "still
    # collecting" placeholder when no songs have a tempo yet.
    metrics['tempo_profile'] = {
        'slow': 0, 'medium': 0, 'fast': 0, 'very_fast': 0, 'avg_tempo': None,
    }
    try:
        cur.execute(
            "SELECT "
            "  COUNT(*) FILTER (WHERE tempo > 0 AND tempo < 85) AS slow, "
            "  COUNT(*) FILTER (WHERE tempo >= 85 AND tempo < 110) AS medium, "
            "  COUNT(*) FILTER (WHERE tempo >= 110 AND tempo < 140) AS fast, "
            "  COUNT(*) FILTER (WHERE tempo >= 140) AS very_fast, "
            "  AVG(tempo) FILTER (WHERE tempo > 0) AS avg_tempo "
            "FROM score WHERE tempo IS NOT NULL"
        )
        r = cur.fetchone()
        if r:
            metrics['tempo_profile'] = {
                'slow': int(r[0] or 0),
                'medium': int(r[1] or 0),
                'fast': int(r[2] or 0),
                'very_fast': int(r[3] or 0),
                'avg_tempo': round(float(r[4]), 1) if r[4] is not None else None,
            }
    except Exception as e:
        logger.warning(f"dashboard: tempo profile query failed: {e}", exc_info=True)
        _safe_rollback(cur)
        complete = False

    # The charts' OWN timestamp, so the UI can honestly say these refresh hourly
    # rather than borrowing the fast tier's every-minute stamp.
    metrics['charts_updated_at'] = time.strftime(LOCAL_TZ_FMT)
    metrics['_complete'] = complete
    return metrics


def _dominant_label(scores):
    if not scores:
        return None
    best = max(scores.values())
    winners = [label for label, score in scores.items() if score == best]
    if len(winners) != 1:
        return None
    return winners[0], best


def _parse_keyval(s):
    out = {}
    if not s:
        return out
    for part in s.split(','):
        # Use partition (fast, no regex) and tolerate leading/trailing
        # whitespace on the key only.
        k, sep, v = part.partition(':')
        if not sep:
            continue
        k = k.strip()
        if not k:
            continue
        try:
            out[k] = float(v)
        except (ValueError, TypeError):
            # Malformed numeric field - skip silently.
            continue
    return out


def _collect_cron(cur):
    rows = []
    try:
        cur.execute("""
            SELECT id, name, task_type, cron_expr, enabled, last_run
            FROM cron
            ORDER BY enabled DESC, id ASC
        """)
        for r in cur.fetchall():
            last_run_iso = None
            try:
                if r['last_run']:
                    last_run_iso = time.strftime(LOCAL_TZ_FMT, time.localtime(float(r['last_run'])))
            except Exception:
                pass
            rows.append(
                {
                    'id': r['id'],
                    'name': r['name'],
                    'task_type': r['task_type'],
                    'cron_expr': r['cron_expr'],
                    'enabled': bool(r['enabled']),
                    'last_run': last_run_iso,
                }
            )
    except Exception as e:
        logger.debug(f"dashboard: cron query failed: {e}")
        _safe_rollback(cur)
    return rows


@dashboard_bp.route('/api/dashboard/summary', methods=['GET'])
def dashboard_summary():
    """
    Dashboard summary payload.
    ---
    tags:
      - Dashboard
    summary: Aggregated dashboard data - library stats, worker status, recent tasks, cron entries.
    description: |
      Two tiers, and only two. SNAPSHOT: the whole `content` block (every
      CATALOG aggregate plus the per-SERVER alignment counts) is read from the
      precomputed `dashboard_stats` singleton and is NEVER recomputed on a
      request; `stats_updated_at` says when it was last saved. LIVE: workers, the
      per-queue backlog, recent tasks and cron are cheap enough to recompute per
      request; `generated_at` says when. A client must not present a LIVE
      timestamp over SNAPSHOT data.
    responses:
      200:
        description: Dashboard payload.
        content:
          application/json:
            schema:
              type: object
              properties:
                generated_at:
                  type: string
                stats_updated_at:
                  type: string
                workers:
                  type: array
                  items:
                    type: object
                queue_backlog:
                  type: array
                  items:
                    type: object
                content:
                  type: object
                recent_tasks:
                  type: array
                  description: |
                    One line per task type, the type that ran last first: the
                    last run (task_id, status, duration_seconds, note,
                    timestamp), runs (how many the history holds) and
                    last_failure (task_id, note, timestamp, or null).
                  items:
                    type: object
                cron:
                  type: array
                  items:
                    type: object
    """
    db = get_db()
    cur = db.cursor(cursor_factory=DictCursor)
    try:
        # LIVE tier only: three cheap reads on this cursor, plus workers and the
        # queue backlog below on their own connection. Everything heavy (every
        # CATALOG aggregate and the per-SERVER alignment counts) comes precomputed
        # out of the dashboard_stats singleton, so no scan of `score` can ever
        # land on the request path.
        recent = _collect_task_metrics(cur)
        cron_rows = _collect_cron(cur)
        content, stats_updated_at = _load_dashboard_stats(cur)
    finally:
        cur.close()

    workers = _collect_workers()
    queue_backlog = _collect_queue_backlog()

    return jsonify(
        {
            'generated_at': time.strftime(LOCAL_TZ_FMT),
            'stats_updated_at': stats_updated_at,
            'workers': workers,
            'queue_backlog': queue_backlog,
            'recent_tasks': recent,
            'content': content,
            'cron': cron_rows,
        }
    )


@dashboard_bp.route('/api/dashboard/task_history', methods=['GET'])
def task_history_api():
    """
    One task type's recent runs.
    ---
    tags:
      - Dashboard
    summary: The runs of one task type that the task history still holds, newest first.
    description: |
      Opened from a line of the dashboard's Recent tasks. The history keeps at
      most TASK_HISTORY_MAX_ROWS_PER_TYPE runs of each type, so that is also
      the most this returns.
    parameters:
      - name: task_type
        in: query
        required: true
        schema:
          type: string
    responses:
      200:
        description: The task type and its runs.
        content:
          application/json:
            schema:
              type: object
              properties:
                task_type:
                  type: string
                runs:
                  type: array
                  items:
                    type: object
      400:
        description: No task_type was given.
    """
    task_type = (request.args.get('task_type') or '').strip()
    if not task_type:
        return json_error(ERR_INVALID_REQUEST, 'A task_type is required.')
    db = get_db()
    cur = db.cursor(cursor_factory=DictCursor)
    try:
        runs = _task_type_runs(cur, task_type) if _table_exists(cur, 'task_history') else []
    except Exception as exc:
        _safe_rollback(cur)
        logger.exception("dashboard: task_history query failed")
        return json_exception(
            exc, ERR_SEARCH_FAILED, 'Task history query failed; check the container logs.'
        )
    finally:
        cur.close()
    return jsonify({'task_type': task_type, 'runs': runs})


def _load_dashboard_stats(cur):
    try:
        cur.execute("SELECT updated_at, content FROM dashboard_stats WHERE id = 1")
        row = cur.fetchone()
        if not row:
            return {}, None
        content = row['content'] or {}
        return content, to_local_str(row['updated_at'])
    except Exception as e:
        logger.debug(f"dashboard: load_dashboard_stats failed: {e}")
        _safe_rollback(cur)
        return {}, None


# The dashboard snapshot refreshes on two cadences that merge into the same
# dashboard_stats blob:
#  - FAST (every 60s): the cheap counts and per-server rows. All stay under a few
#    seconds even on a 1M-song library.
#  - CHARTS (hourly): the whole-library distribution charts (Genres, Moods,
#    Tempo). One of them needs a full-table scan (~tens of seconds on 1M rows) and
#    none move minute to minute, so they carry their own hourly timestamp.
DASHBOARD_REFRESH_INTERVAL_SECONDS = 60
DASHBOARD_CHARTS_REFRESH_INTERVAL_SECONDS = 3600


def dashboard_refresh_interval():
    return DASHBOARD_REFRESH_INTERVAL_SECONDS


def _merge_dashboard_content(db, content):
    payload = json.dumps(content)
    cur = db.cursor()
    try:
        # Check before the upsert so an unchanged refresh never locks the row.
        # Preserve the last saved chart timestamp unless the chart data changes
        # or an older snapshot needs its first chart timestamp.
        cur.execute(
            """
            SELECT COUNT(*) = 1 AND bool_and(
                saved.content = saved.content || CASE
                    WHEN saved.content->>'charts_updated_at' IS NOT NULL
                    THEN incoming.content - 'charts_updated_at'
                    ELSE incoming.content
                END
            )
            FROM dashboard_stats AS saved
            CROSS JOIN (SELECT %s::jsonb AS content) AS incoming
            WHERE saved.id = 1
            """,
            (payload,),
        )
        if cur.fetchone()[0]:
            db.commit()
            return

        # Merge against the latest committed row so concurrent fast and chart
        # refreshes preserve each other's keys.
        try:
            cur.execute(
                f"INSERT INTO dashboard_stats (id, updated_at, content) "
                f"VALUES (1, {UTC_NOW_SQL}, %s::jsonb) "
                f"ON CONFLICT (id) DO UPDATE SET "
                f"updated_at = EXCLUDED.updated_at, "
                f"content = COALESCE(dashboard_stats.content, '{{}}'::jsonb) "
                f"|| EXCLUDED.content",
                (payload,),
            )
        except psycopg2.Error as e:
            if getattr(e, 'pgcode', None) == '42P10' or 'ON CONFLICT' in str(e):
                logger.warning(
                    "dashboard_stats upsert fallback due missing unique constraint: %s", e
                )
                _safe_rollback(cur)
                cur.execute("SELECT content FROM dashboard_stats WHERE id = 1")
                row = cur.fetchone()
                merged = dict(row[0]) if row and row[0] else {}
                merged.update(content)
                cur.execute("DELETE FROM dashboard_stats WHERE id = 1")
                cur.execute(
                    f"INSERT INTO dashboard_stats (id, updated_at, content) "
                    f"VALUES (1, {UTC_NOW_SQL}, %s::jsonb)",
                    (json.dumps(merged),),
                )
            else:
                raise
        db.commit()
    finally:
        cur.close()


# The tables each block reads. A refresh is skipped while PostgreSQL's own
# change bookkeeping says none of them changed since this process last
# published the block: the per-table counters (pg_stat_user_tables, kept in
# shared memory, so reading them touches no disk), each table's storage file
# (a new one after TRUNCATE, VACUUM FULL or a restore) and the database's
# statistics reset time. No table, trigger or column is added for it.
_DASHBOARD_BLOCK_INPUTS = {
    'fast': ('score', 'track_server_map', 'music_servers', 'clap_embedding', 'analysis_exclusions'),
    'charts': ('score',),
    'novoice': ('lyrics_embedding',),
}
# Safety rescan for anything the counters can miss (a crash, a reset by hand):
# a block is rescanned at least once an hour even when its tables look unchanged.
_DASHBOARD_BLOCK_MAX_SKIP_SECONDS = {'fast': 3600, 'charts': 3600, 'novoice': 3600}
# The heavy charts keep at most one scan an hour. Known limit: the counters
# cannot tell columns apart, so a score write the dashboard never reads (Smart
# Fade caches) still costs one rescan; an identical result is not rewritten.
_DASHBOARD_BLOCK_MIN_SCAN_SECONDS = {'fast': 0, 'charts': DASHBOARD_CHARTS_REFRESH_INTERVAL_SECONDS, 'novoice': 0}
# A failed or partial scan waits this long (or the block's own spacing when
# shorter) before the next try, also when no snapshot was ever published.
_DASHBOARD_FAILED_SCAN_RETRY_SECONDS = 300
_DASHBOARD_REFRESH_LOCKS = {'fast': 726354827, 'charts': 726354828, 'novoice': 726354829}
_last_published_inputs = {}
_next_retry_at = {}


def _catalogue_inputs(cur, block, required_key):
    # Returns (inputs, saved): `inputs` is the change signature of the block's
    # tables, None when it cannot be trusted (track_counts off or the read
    # failed) so the caller scans as before; `saved` says the snapshot already
    # holds this block. Read BEFORE the scan: a change committing during the scan
    # moves the signature again, so the next tick rescans. n_live_tup = 0 and the
    # storage file both catch a TRUNCATE, which moves no tuple counter.
    try:
        cur.execute(
            """
            SELECT current_setting('track_counts')::boolean,
                   (SELECT content ? %s FROM dashboard_stats WHERE id = 1),
                   (SELECT json_build_array(
                                (SELECT stats_reset FROM pg_stat_database
                                 WHERE datname = current_database()),
                                json_agg(json_build_array(
                                    s.relid, pg_relation_filenode(s.relid),
                                    s.n_tup_ins, s.n_tup_upd, s.n_tup_del,
                                    s.n_live_tup = 0) ORDER BY t.ord))::text
                    FROM unnest(%s::text[]) WITH ORDINALITY AS t(name, ord)
                    LEFT JOIN pg_stat_user_tables s ON s.relid = to_regclass(t.name))
            """,
            (required_key, list(_DASHBOARD_BLOCK_INPUTS[block])),
        )
        counted, saved, inputs = cur.fetchone()
        return (inputs if counted else None), bool(saved)
    except Exception as e:
        logger.warning("dashboard: change counters unavailable, scanning anyway: %s", e)
        _safe_rollback(cur)
        return None, False


def _scan_not_due(block, inputs, saved, now):
    if not saved:
        return False
    last = _last_published_inputs.get(block)
    if last is None:
        return False
    age = now - last[1]
    if age < _DASHBOARD_BLOCK_MIN_SCAN_SECONDS[block]:
        return True
    return inputs is not None and inputs == last[0] and age < _DASHBOARD_BLOCK_MAX_SKIP_SECONDS[block]


def _release_refresh_lock(db, block):
    try:
        db.rollback()
        with db.cursor() as cur:
            cur.execute(
                "SELECT pg_advisory_unlock(%s)", (_DASHBOARD_REFRESH_LOCKS[block],),
            )
        db.commit()
    except Exception:
        logger.debug("dashboard: refresh lock release failed; the connection close frees it", exc_info=True)


def _refresh_dashboard_block(app, collect, label, block, required_key):
    # Shared driver for both cadences: under the block's lock, skip the scan
    # while the block's tables are unchanged, otherwise collect a block of
    # metrics, refuse to publish a partial one, and merge it into the snapshot.
    if time.monotonic() < _next_retry_at.get(block, 0):
        return
    started = time.time()
    spacing = _DASHBOARD_BLOCK_MIN_SCAN_SECONDS[block]
    attempted = published = False
    try:
        with app.app_context():
            db = get_db()
            cur = db.cursor(cursor_factory=DictCursor)
            locked = False
            try:
                cur.execute("SELECT pg_try_advisory_lock(%s)", (_DASHBOARD_REFRESH_LOCKS[block],))
                locked = bool(cur.fetchone()[0])
                if not locked:
                    db.rollback()
                    logger.debug("%s refresh skipped: another process is refreshing it", label)
                    return
                checked_at = time.monotonic()
                inputs, saved = _catalogue_inputs(cur, block, required_key)
                if _scan_not_due(block, inputs, saved, checked_at):
                    return
                attempted = True
                content = collect(cur)

                if not content.pop('_complete', True):
                    logger.warning(
                        "%s refresh skipped: a query failed; keeping the previous snapshot",
                        label,
                    )
                    return

                _merge_dashboard_content(db, content)
                _last_published_inputs[block] = (inputs, checked_at)
                published = True
            finally:
                cur.close()
                if locked:
                    _release_refresh_lock(db, block)
        logger.debug("%s refreshed in %.1fs", label, time.time() - started)
    except Exception:
        logger.exception("%s refresh failed", label)
    finally:
        if attempted:
            if published:
                _next_retry_at.pop(block, None)
            else:
                _next_retry_at[block] = time.monotonic() + min(spacing, _DASHBOARD_FAILED_SCAN_RETRY_SECONDS)


def refresh_dashboard_stats(app):
    # FAST cadence (every 60s): cheap counts and per-server rows, scanned only
    # when one of their tables changed.
    _refresh_dashboard_block(app, _collect_fast_metrics, "dashboard_stats", 'fast', 'total_songs')


def refresh_dashboard_no_voice_stats(app):
    _refresh_dashboard_block(
        app, _collect_no_voice_metrics, "dashboard no voice count", 'novoice', 'no_voice_tracks'
    )


def refresh_dashboard_charts_stats(app):
    # CHARTS: the whole-library distribution charts (Genres, Moods Coverage,
    # Tempo), one of which needs a full-table mood scan. Checked every minute,
    # scanned only when score changed and at most once an hour.
    _refresh_dashboard_block(
        app, _collect_charts_metrics, "dashboard charts stats", 'charts', 'charts_updated_at'
    )
