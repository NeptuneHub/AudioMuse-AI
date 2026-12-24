# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Flask blueprint for CLAP natural-language music search.

Serves the `/clap_search` UI and its API, delegating to
`tasks.clap_text_search` which matches a text query against tracks via CLAP
audio<->text embeddings and caches results. The page has two tabs: By Text and
By Song, the latter seeding the same DCLAP index with a library song.

Main Features:
* Routes: `/clap_search` page, `/api/clap/search`, `/api/clap/search_by_song`,
  warmup (`/api/clap/warmup` and its `/status`), `/api/clap/cache/refresh`,
  `/api/clap/stats`, `/api/clap/top_queries`.
* Task imports are deferred into the handlers so the blueprint loads even when
  CLAP is disabled.
"""

from flask import Blueprint, render_template, request, jsonify
import logging

import app_server_context
from error.error_dictionary import (
    ERR_CACHE_REFRESH_FAILED,
    ERR_INDEX_EMPTY,
    ERR_INVALID_REQUEST,
    ERR_NOT_FOUND,
    ERR_SEARCH_FAILED,
)
from error.responses import json_error, json_exception

logger = logging.getLogger(__name__)

clap_search_bp = Blueprint('clap_search_bp', __name__, template_folder='../templates')


@clap_search_bp.route('/clap_search', methods=['GET'])
def clap_search_page():
    """
    CLAP text search UI page.
    ---
    tags:
      - CLAP Search
    summary: HTML page for natural-language music search powered by CLAP audio<->text embeddings.
    responses:
      200:
        description: HTML page rendered.
    """
    from config import (
        APP_VERSION,
        CLAP_ENABLED,
        CLAP_SEARCH_DEFAULT_LIMIT,
        SIMILARITY_ELIMINATE_DUPLICATES_DEFAULT,
    )
    from tasks.clap_text_search import get_cache_stats

    cache_stats = get_cache_stats()

    return render_template(
        'clap_search.html',
        title='Text Search - AudioMuse-AI',
        active='clap_search',
        app_version=APP_VERSION,
        clap_enabled=CLAP_ENABLED,
        cache_stats=cache_stats,
        clap_search_limit_default=CLAP_SEARCH_DEFAULT_LIMIT,
        eliminate_duplicates_default=SIMILARITY_ELIMINATE_DUPLICATES_DEFAULT,
    )


@clap_search_bp.route('/api/clap/search', methods=['POST'])
def clap_search_api():
    """
    Run a CLAP text-to-audio similarity search.
    ---
    tags:
      - CLAP Search
    summary: Return the top-N tracks whose CLAP audio embedding best matches a free-text query.
    requestBody:
      required: true
      content:
        application/json:
          schema:
            type: object
            required: [query]
            properties:
              query:
                type: string
                minLength: 1
                example: "upbeat summer songs"
              limit:
                type: integer
                minimum: 1
                default: 50
                description: >-
                  Number of tracks to return. Not capped - ask for as many
                  as the index holds.
              explain:
                type: boolean
                default: false
                description: >
                  Optional. When true and steering is present, the response also
                  carries steering_explain: the query's strongest latents and the
                  edit each concept applies, for showing where concepts overlap.
              steering:
                type: array
                description: >
                  Optional SAE concept steering. Omit it for the plain search.
                  Only terms returned by /api/clap/concepts are accepted.
                maxItems: 10
                items:
                  type: object
                  required: [term]
                  properties:
                    term:
                      type: string
                      example: piano
                    weight:
                      type: number
                      default: 3.0
                      description: >
                        Any number. It is SNAPPED to the nearest of the steps
                        /api/clap/concepts publishes as alpha_steps
                        (CLAP_SAE_ALPHA_STEPS, currently 1, 2, 3, 5, 10),
                        never rejected, so this is not an enum. A concept
                        re-ranks the neighbourhood the words already chose: the
                        higher steps sharpen a description that points the right
                        way, and 10 is the strongest offered because further up
                        the concept starts overruling the words instead of
                        refining them.
                    direction:
                      type: string
                      enum: [more, less]
                      default: more
    responses:
      200:
        description: Search results sorted by descending similarity.
        content:
          application/json:
            schema:
              type: object
              properties:
                query:
                  type: string
                count:
                  type: integer
                results:
                  type: array
                  items:
                    type: object
                    properties:
                      item_id:
                        type: string
                      title:
                        type: string
                      author:
                        type: string
                      similarity:
                        type: number
                        format: float
      400:
        description: CLAP disabled, missing query, or query too short.
      500:
        description: Internal error during search.
      503:
        description: CLAP cache not loaded yet (run analysis first).
    """
    from config import CLAP_ENABLED, CLAP_SEARCH_DEFAULT_LIMIT
    from tasks.clap_steering import explain_steering, normalize_terms
    from tasks.clap_text_search import search_by_text, is_clap_cache_loaded
    from app_helper import attach_song_features

    if not CLAP_ENABLED:
        return json_error(
            ERR_INVALID_REQUEST,
            'CLAP text search is disabled. Set CLAP_ENABLED=true in config.',
            results=[],
        )

    # Validate the optional 'server' selection up front so an unknown or
    # disabled server answers 400 with a clear message.
    try:
        app_server_context.resolve_request_server_id()
    except ValueError:
        logger.warning("Invalid server selection.", exc_info=True)
        return json_error(ERR_INVALID_REQUEST, 'Invalid server selection.')

    try:
        data = request.get_json()

        if not data or 'query' not in data:
            return json_error(ERR_INVALID_REQUEST, 'Missing "query" in request body')
        if not isinstance(data['query'], str):
            return json_error(ERR_INVALID_REQUEST, '"query" must be a string')

        query = data['query'].strip()
        limit = data.get('limit')
        if limit is None:
            limit = CLAP_SEARCH_DEFAULT_LIMIT

        if not query:
            return json_error(ERR_INVALID_REQUEST, 'Query cannot be empty')

        if len(query) < 1:
            return json_error(ERR_INVALID_REQUEST, 'Query must be at least 1 character')

        # Validate limit
        try:
            limit = max(1, int(limit))
        except (TypeError, ValueError, OverflowError):
            return json_error(ERR_INVALID_REQUEST, '"limit" must be a whole number')

        # Check if cache is loaded
        if not is_clap_cache_loaded():
            return json_error(
                ERR_INDEX_EMPTY,
                'CLAP cache not loaded. Please run song analysis first.',
                results=[],
            )

        # Optional concept steering. Absent or empty means the legacy search path.
        steering, steering_warnings = normalize_terms(data.get('steering'))
        if data.get('steering') and not steering and steering_warnings:
            return json_error(ERR_INVALID_REQUEST, steering_warnings[0], results=[])

        # Perform search
        results = search_by_text(query, limit=limit, steering=steering)
        attach_song_features(results)

        results = app_server_context.scope_results(results, limit, id_key='item_id')

        payload = {'query': query, 'results': results, 'count': len(results)}
        if steering:
            payload['steering'] = steering
            if data.get('explain'):
                from tasks.clap_analyzer import get_text_embedding

                explain = explain_steering(get_text_embedding(query), steering)
                if explain:
                    payload['steering_explain'] = explain
        if steering_warnings:
            payload['steering_warnings'] = steering_warnings
        return jsonify(payload)

    except ValueError as e:
        logger.warning(f"ValueError in DCLAP search API: {e}")
        return json_error(ERR_INVALID_REQUEST, 'Invalid or missing request parameter.')
    except Exception as exc:
        logger.exception("DCLAP search API error")
        return json_exception(
            exc, ERR_SEARCH_FAILED, 'An internal server error occurred during DCLAP search.'
        )


_SONG_SEARCH_NOT_LOADED = 'CLAP cache not loaded. Please run song analysis first.'


def _optional_flag(value):
    if isinstance(value, str) and value.strip().lower() in ('true', 'false'):
        return value.strip().lower() == 'true'
    return value


def _parse_song_search(data, default_limit):
    item_id = data.get('item_id')
    item_id = item_id.strip() if isinstance(item_id, str) else ''
    if not item_id:
        return None, 'Missing "item_id" in request body'

    limit = data.get('limit')
    if limit is None:
        limit = default_limit
    try:
        limit = max(1, int(limit))
    except (TypeError, ValueError, OverflowError):
        return None, '"limit" must be a whole number'

    parsed = {'item_id': item_id, 'limit': limit}
    for key in ('eliminate_duplicates', 'radius_similarity'):
        parsed[key] = _optional_flag(data.get(key))
        if parsed[key] is not None and not isinstance(parsed[key], bool):
            return None, f'"{key}" must be true or false'
    return parsed, None


@clap_search_bp.route('/api/clap/search_by_song', methods=['POST'])
def clap_search_by_song_api():
    """
    Run a DCLAP song-to-song similarity search.
    ---
    tags:
      - CLAP Search
    summary: Return the top-N tracks whose DCLAP audio embedding is closest to a seed song.
    description: >
      Uses the same DCLAP index as /api/clap/search, seeded with the stored
      audio embedding of a library song instead of a text query, so the text
      model is never loaded. Duplicates are removed like the MusiCNN similar
      song search: the seed, and any copy of it with the same title and artist
      or a near-identical sound, are not part of the results, and the seed does
      not count against its artist's limit.
    requestBody:
      required: true
      content:
        application/json:
          schema:
            type: object
            required: [item_id]
            properties:
              item_id:
                type: string
                description: Media server item id of the seed song.
              limit:
                type: integer
                minimum: 1
                default: 50
                description: >-
                  Number of tracks to return. Not capped - ask for as many
                  as the index holds.
              eliminate_duplicates:
                type: boolean
                description: >-
                  If true, at most MAX_SONGS_PER_ARTIST songs per artist are
                  returned. If omitted, SIMILARITY_ELIMINATE_DUPLICATES_DEFAULT
                  decides, exactly like /api/similar_tracks.
              radius_similarity:
                type: boolean
                description: >-
                  If true, the songs are picked and ordered by the radius walk
                  (distance buckets, smoother listening flow), as on
                  /api/similar_tracks. If omitted, SIMILARITY_RADIUS_DEFAULT
                  decides.
    responses:
      200:
        description: Similar tracks sorted by descending similarity.
        content:
          application/json:
            schema:
              type: object
              properties:
                count:
                  type: integer
                results:
                  type: array
                  items:
                    type: object
                    properties:
                      item_id:
                        type: string
                      title:
                        type: string
                      author:
                        type: string
                      album:
                        type: string
                      similarity:
                        type: number
                        format: float
      400:
        description: CLAP disabled, a body that is not a JSON object, missing item_id, or invalid limit, eliminate_duplicates or radius_similarity.
      404:
        description: The seed song has no DCLAP embedding, or no similar song is left on the selected server.
      500:
        description: Internal error during search.
      503:
        description: CLAP cache not loaded yet (run analysis first).
    """
    from config import CLAP_ENABLED, CLAP_SEARCH_DEFAULT_LIMIT
    from tasks import instrumental_manager as instrumental
    from tasks.clap_text_search import (
        ClapIndexUnavailable,
        SongSeedNotFound,
        is_clap_cache_loaded,
        search_by_song,
    )
    from app_helper import attach_song_features

    if not CLAP_ENABLED:
        return json_error(
            ERR_INVALID_REQUEST,
            'CLAP search is disabled. Set CLAP_ENABLED=true in config.',
            results=[],
        )

    try:
        app_server_context.resolve_request_server_id()
    except ValueError:
        logger.warning("Invalid server selection.", exc_info=True)
        return json_error(ERR_INVALID_REQUEST, 'Invalid server selection.')

    data = request.get_json(silent=True)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        return json_error(ERR_INVALID_REQUEST, 'Invalid JSON payload')

    parsed, problem = _parse_song_search(data, CLAP_SEARCH_DEFAULT_LIMIT)
    if problem:
        return json_error(ERR_INVALID_REQUEST, problem)

    if not is_clap_cache_loaded():
        return json_error(ERR_INDEX_EMPTY, _SONG_SEARCH_NOT_LOADED, results=[])

    try:
        seed_id = app_server_context.resolve_input_item_id(parsed['item_id'], data)
        results = search_by_song(
            seed_id,
            limit=parsed['limit'],
            eliminate_duplicates=parsed['eliminate_duplicates'],
            radius_similarity=parsed['radius_similarity'],
        )
        attach_song_features(results)
        results = app_server_context.scope_results(results, parsed['limit'], id_key='item_id')
        if not results:
            # The seed exists (no SongSeedNotFound); Only/Exclude left no match.
            if instrumental.current().mode != instrumental.MIXED:
                return jsonify({'results': [], 'count': 0})
            return json_error(ERR_NOT_FOUND, 'No similar songs found for this song.', results=[])
        return jsonify({'results': results, 'count': len(results)})

    except SongSeedNotFound as exc:
        logger.warning("DCLAP song search: %s", exc)
        return json_error(
            ERR_NOT_FOUND,
            'This song has no DCLAP embedding yet. Run analysis with CLAP enabled.',
            results=[],
        )
    except ClapIndexUnavailable as exc:
        logger.warning("DCLAP song search: %s", exc)
        return json_error(ERR_INDEX_EMPTY, _SONG_SEARCH_NOT_LOADED, results=[])
    except Exception as exc:
        logger.exception("DCLAP song search API error")
        return json_exception(
            exc, ERR_SEARCH_FAILED, 'An internal server error occurred during DCLAP song search.'
        )


@clap_search_bp.route('/api/clap/warmup', methods=['POST'])
def warmup_model_api():
    """
    Warm up the CLAP text-search model.
    ---
    tags:
      - CLAP Search
    summary: Preload the DCLAP model and reset the 10-minute idle-eviction timer.
    description: Call this when the search page loads to ensure subsequent queries are fast.
    responses:
      200:
        description: Model loaded; cache timer reset.
        content:
          application/json:
            schema:
              type: object
              properties:
                loaded:
                  type: boolean
                expiry_seconds:
                  type: integer
                  example: 600
      400:
        description: CLAP search is disabled.
      500:
        description: Warmup failed.
    """
    from config import CLAP_ENABLED
    from tasks.clap_text_search import warmup_text_search_model

    if not CLAP_ENABLED:
        return json_error(ERR_INVALID_REQUEST, 'CLAP text search is disabled', loaded=False)

    try:
        status = warmup_text_search_model()
        return jsonify(status)
    except Exception as exc:
        logger.exception("Model warmup failed")
        return json_exception(exc, ERR_CACHE_REFRESH_FAILED, 'Warmup failed.', loaded=False)


@clap_search_bp.route('/api/clap/warmup/status', methods=['GET'])
def warmup_status_api():
    """
    CLAP warmup status.
    ---
    tags:
      - CLAP Search
    summary: Return whether the warm cache is still active and how long until it expires.
    responses:
      200:
        description: Warm cache state.
        content:
          application/json:
            schema:
              type: object
              properties:
                active:
                  type: boolean
                seconds_remaining:
                  type: integer
    """
    from config import CLAP_ENABLED
    from tasks.clap_text_search import get_warm_cache_status

    if not CLAP_ENABLED:
        return jsonify({'active': False, 'seconds_remaining': 0})

    try:
        status = get_warm_cache_status()
        return jsonify(status)
    except Exception:
        logger.exception("Failed to get warmup status")
        return jsonify({'active': False, 'seconds_remaining': 0})


@clap_search_bp.route('/api/clap/cache/refresh', methods=['POST'])
def refresh_cache_api():
    """
    Refresh the CLAP audio-embedding cache.
    ---
    tags:
      - CLAP Search
    summary: Reload the CLAP cache from the database (call after analysis completes).
    responses:
      200:
        description: Cache refreshed; updated stats returned.
        content:
          application/json:
            schema:
              type: object
              properties:
                success:
                  type: boolean
                message:
                  type: string
                stats:
                  type: object
      400:
        description: CLAP disabled.
      500:
        description: Refresh failed.
    """
    from config import CLAP_ENABLED
    from tasks.clap_text_search import refresh_clap_cache, get_cache_stats

    if not CLAP_ENABLED:
        return json_error(ERR_INVALID_REQUEST, 'CLAP is disabled')

    try:
        success = refresh_clap_cache()
        stats = get_cache_stats()

        if success:
            return jsonify(
                {'success': True, 'message': 'CLAP cache refreshed successfully', 'stats': stats}
            )
        else:
            refresh_failed = 'Failed to refresh CLAP cache'
            return json_error(
                ERR_CACHE_REFRESH_FAILED, refresh_failed,
                success=False, message=refresh_failed, stats=stats,
            )

    except Exception as exc:
        logger.exception("Cache refresh failed")
        return json_exception(
            exc, ERR_CACHE_REFRESH_FAILED, 'An internal error occurred. Please try again later.',
            success=False,
        )


@clap_search_bp.route('/api/clap/concepts', methods=['GET'])
def clap_concepts_api():
    """
    List the concept terms available for steering a DCLAP search.
    ---
    tags:
      - CLAP Search
    summary: Return the validated steering vocabulary, grouped by category.
    description: >
      Only terms whose SAE latents agree with CLAP's own ranking on this library
      are listed, so a term returned here is known to work. Feed any of them back
      to /api/clap/search in the optional "steering" array.
    responses:
      200:
        description: The steering vocabulary, or availability:false with a reason.
        content:
          application/json:
            schema:
              type: object
              properties:
                available:
                  type: boolean
                reason:
                  type: string
                  nullable: true
                max_terms:
                  type: integer
                default_alpha:
                  type: number
                alpha_steps:
                  type: array
                  items:
                    type: number
                categories:
                  type: array
                  items:
                    type: object
                    properties:
                      category:
                        type: string
                      label:
                        type: string
                      terms:
                        type: array
                        items:
                          type: object
                          properties:
                            term:
                              type: string
                            grounding:
                              type: number
      500:
        description: Internal error while reading the concept catalogue.
    """
    from tasks.clap_steering import get_catalogue

    try:
        return jsonify(get_catalogue())
    except Exception as exc:
        logger.exception("DCLAP concepts API error")
        return json_exception(
            exc, ERR_SEARCH_FAILED, 'An internal server error occurred reading the concepts.'
        )


@clap_search_bp.route('/api/clap/stats', methods=['GET'])
def cache_stats_api():
    """
    CLAP cache stats.
    ---
    tags:
      - CLAP Search
    summary: Return cache size, freshness, and the CLAP_ENABLED flag.
    responses:
      200:
        description: Cache statistics.
        content:
          application/json:
            schema:
              type: object
              properties:
                clap_enabled:
                  type: boolean
                num_embeddings:
                  type: integer
                last_refresh:
                  type: string
    """
    from config import CLAP_ENABLED
    from tasks.clap_text_search import get_cache_stats

    stats = get_cache_stats()
    stats['clap_enabled'] = CLAP_ENABLED

    return jsonify(stats)


@clap_search_bp.route('/api/clap/top_queries', methods=['GET'])
def top_queries_api():
    """
    Top diverse CLAP queries.
    ---
    tags:
      - CLAP Search
    summary: Return the precomputed top-50 diverse search queries shown as suggestions.
    description: |
      Returns an empty list with `ready: false` if the background diversity
      computation hasn't finished yet.
    responses:
      200:
        description: Suggested queries.
        content:
          application/json:
            schema:
              type: object
              properties:
                queries:
                  type: array
                  items:
                    type: string
                ready:
                  type: boolean
    """
    from config import CLAP_ENABLED
    from tasks.clap_text_search import get_cached_top_queries

    if not CLAP_ENABLED:
        return jsonify({'queries': [], 'ready': False, 'message': 'CLAP disabled'}), 200

    try:
        from database import DEFAULT_TEXT_SEARCH_STEERING

        queries = get_cached_top_queries()
        steering = {
            query: DEFAULT_TEXT_SEARCH_STEERING[query]
            for query in queries if query in DEFAULT_TEXT_SEARCH_STEERING
        }
        return jsonify({
            'queries': queries, 'ready': len(queries) > 0, 'steering': steering,
        }), 200
    except Exception as exc:
        logger.exception("Failed to get top queries")
        return json_exception(
            exc, ERR_SEARCH_FAILED, 'An internal error occurred. Please try again later.',
            queries=[], ready=False,
        )
