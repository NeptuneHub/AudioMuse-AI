# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Flask blueprint for Artist Similarity: find and play similar artists.

Serves the `/artist_similarity` UI and its API, delegating lookups to
`tasks.artist_gmm_manager` which backs similarity with a GMM-based index.

Main Features:
* Routes: `/artist_similarity` page, `/api/search_artists` (autocomplete, the
  one artist search route, also used by Song Alchemy's artist mode),
  `/api/similar_artists`, and `/api/artist_tracks` (all tracks for an artist).
* `/api/dissimilar_artist` returns the one most dissimilar artist. It shares the
  optional `min_tracks` (default 1, no filter) with `/api/similar_artists`.
* Pure route layer with no local state; playlist creation is driven from the
  returned track lists.
"""

from flask import Blueprint, jsonify, request, render_template
import logging
import config

import app_server_context
from app_helper import search_page_response, search_page_window, search_query_arg
from error.error_dictionary import (
    ERR_INDEX_EMPTY,
    ERR_INVALID_REQUEST,
    ERR_NOT_FOUND,
    ERR_SEARCH_FAILED,
)
from tasks.artist_gmm_manager import (
    find_dissimilar_artist,
    find_similar_artists,
    get_artist_tracks,
    search_artists_by_name,
)
from error.responses import json_error, json_exception

logger = logging.getLogger(__name__)

MISSING_ARTIST_MESSAGE = "Missing 'artist' or 'artist_id' parameter"

# Create Blueprint
artist_similarity_bp = Blueprint('artist_similarity_bp', __name__, template_folder='templates')


@artist_similarity_bp.route('/artist_similarity', methods=['GET'])
def artist_similarity_page():
    """
    Serves the frontend page for finding similar artists.
    ---
    tags:
      - UI
    responses:
      200:
        description: HTML content of the artist similarity page.
    """
    return render_template(
        'artist_similarity.html',
        title='AudioMuse-AI - Artist Similarity',
        active='artist_similarity',
        artist_similarity_n_default=config.ARTIST_SIMILARITY_DEFAULT_N_RESULTS,
    )


@artist_similarity_bp.route('/api/search_artists', methods=['GET'])
def search_artists_endpoint():
    """
    Provides autocomplete suggestions for artists based on name.
    ---
    tags:
      - Artist Similarity
    parameters:
      - name: query
        in: query
        description: Partial or full name of the artist (one character is enough).
        schema:
          type: string
      - name: start
        in: query
        description: 0-based pagination start.
        schema:
          type: integer
          default: 0
      - name: end
        in: query
        description: Exclusive pagination end (at most 100 rows per page). Default returns 20 items.
        schema:
          type: integer
    responses:
      200:
        description: A list of matching artists.
        content:
          application/json:
            schema:
              type: array
              items:
                type: object
                properties:
                  artist:
                    type: string
                  artist_id:
                    type: string
                  track_count:
                    type: integer
    """
    query = search_query_arg(request.args, 'query')
    window = search_page_window(request.args, 100)
    if not query or window is None:
        return jsonify([])
    offset, limit = window
    try:
        try:
            server_id, include_legacy = app_server_context.selected_server_scope()
        except ValueError:
            logger.warning("Invalid server selection.", exc_info=True)
            return json_error(ERR_INVALID_REQUEST, 'Invalid server selection.')
        results = search_artists_by_name(
            query,
            limit=limit,
            offset=offset,
            server_id=server_id,
            include_legacy_default=include_legacy,
        )
        return search_page_response(app_server_context.scope_artist_results(results), len(results) >= limit)
    except Exception as exc:
        logger.exception("Error during artist search")
        return json_exception(exc, ERR_SEARCH_FAILED, "An error occurred during search.")


@artist_similarity_bp.route('/api/similar_artists', methods=['GET'])
def get_similar_artists_endpoint():
    """
    Find similar artists for a given artist using GMM-based similarity.
    Accepts either artist name or artist_id.
    ---
    tags:
      - Artist Similarity
    parameters:
      - name: artist
        in: query
        description: The name of the artist.
        schema:
          type: string
      - name: artist_id
        in: query
        description: The ID of the artist from the media server.
        schema:
          type: string
      - name: n
        in: query
        description: The number of similar artists to return.
        schema:
          type: integer
          default: 50
      - name: ef_search
        in: query
        description: HNSW search parameter (higher = more accurate but slower).
        schema:
          type: integer
      - name: include_component_matches
        in: query
        description: Include component-level similarity explanation.
        schema:
          type: boolean
          default: false
      - name: min_tracks
        in: query
        description: Only return artists with at least this many songs on the selected server.
        schema:
          type: integer
          default: 1
    responses:
      200:
        description: A list of similar artists with divergence scores, artist names and IDs.
        content:
          application/json:
            schema:
              type: array
              items:
                type: object
                properties:
                  artist:
                    type: string
                  artist_id:
                    type: string
                    nullable: true
                  divergence:
                    type: number
                  component_matches:
                    type: array
                    description: Component-level matches (only if include_component_matches=true)
      400:
        description: Bad request, missing artist parameter.
      404:
        description: Artist not found.
      503:
        description: Artist similarity service unavailable.
    """
    artist = request.args.get('artist')
    artist_id = request.args.get('artist_id')
    n = request.args.get('n', config.ARTIST_SIMILARITY_DEFAULT_N_RESULTS, type=int)
    n = max(1, n)
    ef_search = request.args.get('ef_search', type=int)
    include_component_matches = (
        request.args.get('include_component_matches', 'false').lower() == 'true'
    )
    min_tracks = max(1, request.args.get('min_tracks', 1, type=int))

    # Accept either artist name or artist_id
    try:
        server_id = app_server_context.resolve_request_server_id()
        query_artist = artist or app_server_context.resolve_artist_identifier(artist_id)
    except ValueError as exc:
        return json_exception(exc, ERR_INVALID_REQUEST)

    if not query_artist:
        return json_error(ERR_INVALID_REQUEST, MISSING_ARTIST_MESSAGE)

    # Overfetch only when the per-server availability filter can drop rows;
    # single-server installs keep the exact requested n.
    from tasks.mediaserver import registry

    if min_tracks > 1 or (server_id is None and not registry.has_secondary_servers()):
        fetch_n = n
    else:
        fetch_n = max(n * 10, 100)

    try:
        similar_artists = find_similar_artists(
            query_artist,
            n=fetch_n,
            ef_search=ef_search,
            include_component_matches=include_component_matches,
            min_tracks=min_tracks,
            server_id=server_id,
        )

        similar_artists = app_server_context.scope_artist_results(similar_artists, n)
        if not similar_artists and min_tracks > 1:
            return json_error(
                ERR_NOT_FOUND,
                f"Artist '{query_artist}' not found in index, or no other artist has at least "
                f"{min_tracks} songs. Try a lower minimum.",
            )
        if not similar_artists:
            return json_error(
                ERR_NOT_FOUND,
                f"Artist '{query_artist}' not found in index or no similar artists found.",
            )

        # scope_artist_results only rewrites the top-level artist_id; the nested
        # representative-song lists carry canonical item_ids, so translate those to
        # the selected server's provider ids (dropping songs not present there).
        if include_component_matches:
            song_lists = [
                (match, key)
                for artist in similar_artists
                for match in (artist.get('component_matches') or [])
                for key in ('artist1_representative_songs', 'artist2_representative_songs')
                if match.get(key)
            ]
            nested_ids = [
                song['item_id']
                for match, key in song_lists
                for song in match[key]
                if song.get('item_id')
            ]
            mapping = app_server_context.translate_ids_for_request(nested_ids)
            for match, key in song_lists:
                kept_songs = []
                for song in match[key]:
                    provider_id = mapping.get(str(song.get('item_id')))
                    if provider_id is None:
                        continue
                    song['item_id'] = provider_id
                    kept_songs.append(song)
                match[key] = kept_songs

        return jsonify(similar_artists)

    except RuntimeError:
        logger.exception(
            f"Runtime error finding similar artists for '{query_artist}'"
        )
        return json_error(
            ERR_INDEX_EMPTY, "The artist similarity search service is currently unavailable."
        )
    except Exception as exc:
        logger.exception(
            f"Unexpected error finding similar artists for '{query_artist}'"
        )
        return json_exception(exc, ERR_SEARCH_FAILED, "An unexpected error occurred.")


@artist_similarity_bp.route('/api/dissimilar_artist', methods=['GET'])
def get_dissimilar_artist_endpoint():
    """
    Find the one most dissimilar artist for a given artist (by name or ID).
    ---
    tags:
      - Artist Similarity
    parameters:
      - name: artist
        in: query
        description: The name of the artist.
        schema:
          type: string
      - name: artist_id
        in: query
        description: The ID of the artist from the media server.
        schema:
          type: string
      - name: min_tracks
        in: query
        description: Only consider artists with at least this many songs on the selected server.
        schema:
          type: integer
          default: 1
    responses:
      200:
        description: The artist with the highest divergence.
        content:
          application/json:
            schema:
              type: object
              properties:
                artist:
                  type: string
                artist_id:
                  type: string
                  nullable: true
                divergence:
                  type: number
                track_count:
                  type: integer
      400:
        description: Bad request, missing artist parameter.
      404:
        description: Artist not found, or no other artist has enough songs.
      503:
        description: Artist similarity service unavailable.
    """
    artist = request.args.get('artist')
    artist_id = request.args.get('artist_id')
    min_tracks = max(1, request.args.get('min_tracks', 1, type=int))

    try:
        server_id = app_server_context.resolve_request_server_id()
        query_artist = artist or app_server_context.resolve_artist_identifier(artist_id)
    except ValueError as exc:
        return json_exception(exc, ERR_INVALID_REQUEST)

    if not query_artist:
        return json_error(ERR_INVALID_REQUEST, MISSING_ARTIST_MESSAGE)

    try:
        found = find_dissimilar_artist(query_artist, min_tracks=min_tracks, server_id=server_id)
        rows = app_server_context.scope_artist_results([found] if found else [])
        if not rows:
            return json_error(
                ERR_NOT_FOUND,
                f"Artist '{query_artist}' not found in index, or no other artist has at least "
                f"{min_tracks} songs.",
            )
        return jsonify(rows[0])
    except RuntimeError:
        logger.exception(f"Runtime error finding the dissimilar artist for '{query_artist}'")
        return json_error(
            ERR_INDEX_EMPTY, "The artist similarity search service is currently unavailable."
        )
    except Exception as exc:
        logger.exception(f"Unexpected error finding the dissimilar artist for '{query_artist}'")
        return json_exception(exc, ERR_SEARCH_FAILED, "An unexpected error occurred.")


@artist_similarity_bp.route('/api/artist_tracks', methods=['GET'])
def get_artist_tracks_endpoint():
    """
    Get all tracks for a given artist (by name or ID).
    ---
    tags:
      - Artist Similarity
    parameters:
      - name: artist
        in: query
        description: The name of the artist.
        schema:
          type: string
      - name: artist_id
        in: query
        description: The ID of the artist from the media server.
        schema:
          type: string
    responses:
      200:
        description: A list of tracks by the artist.
        content:
          application/json:
            schema:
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
      400:
        description: Bad request, missing artist parameter.
    """
    artist = request.args.get('artist')
    artist_id = request.args.get('artist_id')

    # Accept either artist name or artist_id
    try:
        query_artist = artist or app_server_context.resolve_artist_identifier(artist_id)
    except ValueError as exc:
        return json_exception(exc, ERR_INVALID_REQUEST)

    if not query_artist:
        return json_error(ERR_INVALID_REQUEST, MISSING_ARTIST_MESSAGE)

    try:
        tracks = get_artist_tracks(query_artist)
        tracks = app_server_context.scope_results(tracks, None, id_key='item_id')
        return jsonify(tracks)
    except ValueError as exc:
        return json_exception(exc, ERR_INVALID_REQUEST)
    except Exception as exc:
        logger.exception(f"Error getting tracks for artist '{query_artist}'")
        return json_exception(exc, ERR_SEARCH_FAILED, "An error occurred while fetching tracks.")
