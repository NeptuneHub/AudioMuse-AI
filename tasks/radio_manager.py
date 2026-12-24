# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Build and refresh the user's "radio" playlists on the media server.

Regenerates every enabled alchemy radio by running song_alchemy against each
radio's anchor and pushing the result to the media server.

Main Features:
* Runs ONLINE, inside the Flask process: every radio queries the in-memory
  similarity index, which only Flask loads, so both callers (the Alchemy page
  button and the alchemy_radio cron tick) call this directly instead of queueing
  it to a worker that has no index.
* Generates tracks per radio from its stored anchor, result count, and
  temperature, skipping radios that yield no results.
* Runs against every enabled media server in the requested scope, isolating
  failures so one server cannot abort the others: the cron row passes "all"
  (scheduled work always covers every server) while the Alchemy page passes the
  server picked in the sidebar, since that page is per server.
* Upserts each playlist, falling back to create_playlist when the provider does
  not support create_or_replace_playlist, and returns a created/failed summary.
* Reports progress through an optional ``report`` callback: the cron tick passes
  one that heartbeats its task_status row, so a run that outlives the queue
  maintenance grace period is not mistaken for a row with nothing behind it.
* Before the server loop, an anchor whose recipe holds playlists has them read
  again on the server it was saved on: one playlist listing per server and one
  read per playlist in a run. Only the points tagged with that playlist change.
  A playlist that is missing, empty, unreadable or named like the radio itself
  keeps its stored points and is named in the summary.
* A radio's Only or Exclude filter runs as Mixed while CLAP or lyrics analysis
  is off, with a warning; the stored mode applies again once both are on.
  Without the instrumental map a filtered radio is skipped and keeps its
  playlist; the summary names both cases and the reason.
"""

import logging

from app_logging import sanitize_log_value
from error import error_manager
from error.error_dictionary import ERR_INDEX_EMPTY

from . import instrumental_manager as instrumental
from .song_alchemy import (
    _compute_centroid_from_points,
    _playlist_anchor_points,
    anchor_embedding_problem,
    anchor_recipe,
    find_playlist_id,
    song_alchemy,
)
from .mediaserver import create_or_replace_playlist, create_playlist, get_all_playlists

logger = logging.getLogger(__name__)


def _playlist_items(recipe):
    items = recipe.get('items') if isinstance(recipe, dict) else None
    return [item for item in items or [] if item.get('type') == 'playlist']


def _read_playlist(item, server_id, listings):
    from .mediaserver import registry

    with registry.bind({'server_id': server_id} if server_id else None):
        if server_id not in listings:
            listings[server_id] = []
            listings[server_id].extend(get_all_playlists() or [])
        playlist_id = find_playlist_id(listings[server_id], item)
        return playlist_id, _playlist_anchor_points(playlist_id) if playlist_id else []


def _swap_playlist_points(entries, playlist_id, fresh):
    position = next(
        (i for i, entry in enumerate(entries) if entry.get('playlist') == playlist_id), len(entries)
    )
    kept = [entry for entry in entries if entry.get('playlist') != playlist_id]
    return kept[:position] + fresh + kept[position:]


def _point_group(points, playlist_id):
    groups = [point.get('group') for point in points if point.get('playlist') == playlist_id]
    if groups:
        return groups[0]
    return max((point.get('group') or 0 for point in points), default=-1) + 1


def _fresh_playlist(item, radio, server_id, listings, reads):
    name = item.get('label') or item['id']
    if name == radio['name']:
        logger.warning(
            "Playlist '%s' has the name of the radio that writes it, so it is not read again.",
            sanitize_log_value(name),
        )
        return None, []
    key = (server_id, item['id'], item.get('label'))
    if key not in reads:
        reads[key] = (None, [])
        try:
            reads[key] = _read_playlist(item, server_id, listings)
        except Exception:
            logger.exception("Playlist '%s' could not be read again", sanitize_log_value(name))
    if not reads[key][1]:
        logger.warning(
            "Playlist '%s' of radio '%s' is missing, empty or unreadable; its last known songs stay.",
            sanitize_log_value(name), sanitize_log_value(str(radio['name'])),
        )
    return reads[key]


def _refresh_anchor(radio, listings, reads):
    from database import get_alchemy_anchor_by_id, update_alchemy_anchor_points

    anchor = get_alchemy_anchor_by_id(radio['anchor_id'])
    recipe = anchor_recipe(anchor) if anchor else None
    if recipe is None or anchor_embedding_problem(anchor):
        return []
    inclusions = anchor['inclusions']
    points, exclusions = inclusions.get('points') or [], anchor.get('exclusions') or []
    stored = (points, exclusions)
    kept = []
    for item in _playlist_items(recipe):
        playlist_id, fresh = _fresh_playlist(item, radio, recipe.get('server_id'), listings, reads)
        if not fresh:
            kept.append(item.get('label') or item['id'])
        elif item['op'] == 'ADD':
            shared = {
                'seed': False, 'group': _point_group(points, item['id']),
                'signature': None, 'playlist': playlist_id,
            }
            points = _swap_playlist_points(points, item['id'], [
                {'vector': point['vector'].tolist(), 'weight': point['weight'], **shared} for point in fresh
            ])
        else:
            shared = {'distance': recipe.get('subtract_distance'), 'playlist': playlist_id}
            exclusions = _swap_playlist_points(exclusions, item['id'], [
                {'vector': point['vector'].tolist(), **shared} for point in fresh
            ])
        item['id'] = playlist_id if fresh else item['id']
    if (points, exclusions) != stored:
        centroid = _compute_centroid_from_points(points).tolist()
        if not update_alchemy_anchor_points(anchor, centroid, exclusions, {**inclusions, 'points': points}):
            logger.info(
                "Anchor '%s' was saved or deleted during the radio run; that change is kept.",
                sanitize_log_value(str(radio['name'])),
            )
    return kept


def _refresh_live_playlists(radios, beat, cancel):
    listings, reads, kept = {}, {}, []
    for radio in radios:
        items = _playlist_items(radio.get('recipe'))
        if not items:
            continue
        if cancel is not None:
            cancel(force=True)
        beat(f"Reading the playlists of radio '{radio['name']}' again...", 1)
        try:
            names = _refresh_anchor(radio, listings, reads)
        except Exception:
            logger.exception("Radio '%s' keeps its last known songs", sanitize_log_value(str(radio['name'])))
            names = [item.get('label') or item['id'] for item in items]
        kept.extend(f"{name} ({radio['name']})" for name in names)
    return kept


def run_radio_playlists(server_scope="all", report=None, cancel=None):
    from database import get_alchemy_radios
    from taskqueue import TaskCancelled
    from .ivf_manager import ensure_ivf_index_loaded
    from .mediaserver import registry

    def beat(message, progress):
        if report is None:
            return
        try:
            report(message, progress)
        except Exception:
            logger.debug("Radio progress report failed (ignored)", exc_info=True)

    beat("Loading the audio similarity index...", 1)
    if not ensure_ivf_index_loaded():
        raise error_manager.AudioMuseError(
            ERR_INDEX_EMPTY,
            "The audio similarity index is not available, so no radio can pick tracks. "
            "Run an analysis to build it.",
        )

    radios = [r for r in get_alchemy_radios() if r.get('enabled')]
    missing = instrumental.missing_inputs()
    ran_mixed = []
    for radio in radios:
        if missing and radio.get('vocal_mode', instrumental.MIXED) != instrumental.MIXED:
            logger.warning(
                "Radio '%s' stores the %s filter, which needs %s analysis; it runs as Mixed.",
                sanitize_log_value(str(radio.get('name'))), radio['vocal_mode'], ' and '.join(missing),
            )
            radio['vocal_mode'] = instrumental.MIXED
            ran_mixed.append(str(radio.get('name')))
    blocked = None
    if any(radio.get('vocal_mode', instrumental.MIXED) != instrumental.MIXED for radio in radios):
        blocked = instrumental.unavailable_reason()
    servers = registry.servers_for_scope(server_scope)
    logger.info(
        "Radio playlist run started for %d radio(s) across %d server(s).",
        len(radios), len(servers),
    )

    playlists_kept = _refresh_live_playlists(radios, beat, cancel)

    failed = []
    shortfalls = []
    created = 0
    total = max(1, len(servers) * len(radios))
    done = 0
    for server in servers:
        server_name = server['name'] if server else 'default server'
        try:
            with registry.bind(server):
                for radio in radios:
                    if cancel is not None:
                        cancel(force=True)
                    playlist_name = radio['name']
                    done += 1
                    beat(
                        f"Radio '{playlist_name}' on {server_name} ({done}/{total})",
                        done * 100.0 / total,
                    )
                    try:
                        mode = radio.get('vocal_mode', instrumental.MIXED)
                        if blocked and mode != instrumental.MIXED:
                            raise ValueError(f"its {mode} filter is not available: {blocked}")
                        with instrumental.use_mode(mode):
                            outcome = song_alchemy(
                                add_items=[{'type': 'anchor', 'id': radio['anchor_id']}],
                                n_results=int(radio['n_results']),
                                temperature=float(radio['temperature']),
                            )
                        if cancel is not None:
                            cancel(force=True)
                        item_ids = [
                            row['item_id']
                            for row in (outcome.get('results') or [])
                            if row.get('item_id')
                        ]
                        if mode != instrumental.MIXED:
                            item_ids = instrumental.playlist_ids(item_ids, mode)
                            mapped = registry.translate_ids(item_ids, server.get('server_id') if server else None)
                            item_ids = [i for i in item_ids if i in mapped]
                        if not item_ids:
                            ignored = outcome.get('ignored_anchors') or []
                            if ignored:
                                raise ValueError(
                                    f"anchor '{sanitize_log_value(str(ignored[0].get('name')))}' "
                                    f"was ignored: {sanitize_log_value(str(ignored[0].get('problem')))}. "
                                    "Run the alchemy again and re-save the anchor."
                                )
                            raise ValueError("no tracks available on this server")
                        try:
                            if create_or_replace_playlist(playlist_name, item_ids) is None:
                                raise RuntimeError(
                                    f"Media server reported failure upserting "
                                    f"radio playlist '{playlist_name}'"
                                )
                        except NotImplementedError:
                            if mode != instrumental.MIXED:
                                raise RuntimeError("Filtered radio requires playlist replacement") from None
                            if create_playlist(playlist_name, item_ids) is None:
                                raise RuntimeError(
                                    f"Media server reported failure creating "
                                    f"radio playlist '{playlist_name}'"
                                ) from None
                        if mode != instrumental.MIXED and len(item_ids) < int(radio['n_results']):
                            shortfalls.append(f"{playlist_name} ({len(item_ids)}/{radio['n_results']})")
                        created += 1
                        logger.info(
                            "Radio playlist '%s' upserted on %s with %d tracks.",
                            playlist_name, server_name, len(item_ids),
                        )
                    except TaskCancelled:
                        raise
                    except Exception:
                        failed.append(
                            f"{playlist_name}@{server_name}" if len(servers) > 1 else playlist_name
                        )
                        logger.exception(
                            "Radio '%s' failed on %s; skipping.", playlist_name, server_name
                        )
        except TaskCancelled:
            raise
        except Exception:
            logger.exception(
                "Radio playlist run failed on %s; continuing with remaining servers.",
                server_name,
            )

    summary = {
        "message": f"Created {created} server radio playlist(s).",
        "radios_enabled": len(radios),
        "servers_enabled": len(servers),
        "playlists_created": created,
        "failed": failed,
    }
    if ran_mixed:
        summary['ran_as_mixed'] = ran_mixed
        summary['message'] += (
            f" Ran as Mixed while {' and '.join(missing)} analysis is off: " + ", ".join(ran_mixed) + "."
        )
    if playlists_kept:
        summary['playlists_kept'] = playlists_kept
        summary['message'] += (
            " These playlists were not read again, so their last known songs were used: "
            + ", ".join(playlists_kept) + "."
        )
    if shortfalls:
        summary['message'] += " Fewer tracks qualified for " + ", ".join(shortfalls) + "."
    if blocked:
        summary['message'] += f" Filtered radios keep their playlists until the filter is back: {blocked}"
    logger.info(f"Radio playlist run finished: {summary}")
    return summary
