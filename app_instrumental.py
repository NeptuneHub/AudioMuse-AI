# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Shared vocal-mode selection and automatic eligibility for song discovery.

Main Features:
* Binds the ``vocal_mode`` of every discovery request (query or JSON) and
  rejects unknown or conflicting values; seed lookups, the Hierarchy
  Directory tree, Artist Similarity and Album Creation ignore it (Mixed).
* Only and Exclude answer 503 with the reason while the instrumental map is
  missing (CLAP or lyrics analysis off, or no index build since); Mixed never
  needs it. Saving a radio's mode waits only for CLAP and lyrics to be on.
* ``/api/instrumental`` reports the modes and how many instrumentals the
  selected music server can play, or whether given tracks (a search seed)
  pass the bound vocal mode.
"""

from flask import Blueprint, jsonify, request

import app_server_context
from error.error_dictionary import ERR_INSTRUMENTAL_FILTER_UNAVAILABLE, ERR_INVALID_REQUEST
from error.responses import json_error
from tasks import instrumental_manager as instrumental

instrumental_bp = Blueprint('instrumental_bp', __name__)

# A seed is a query input. Keep autocomplete and track lookups unrestricted.
# Artist Similarity and Album Creation always run as Mixed: a filter there leaves
# too few songs for a good result, so their blueprints never bind a mode.
_DISCOVERY = {
    'ivf_bp', 'alchemy_bp', 'clap_search_bp',
    'path_bp', 'hyperbolic_bp', 'map_bp',
    'recording_search_bp', 'sonic_fingerprint_bp', 'chat_bp',
    'instrumental_bp',
}
# Saving a radio stores its mode for later runs; it filters nothing now.
_STORES_A_MODE = {'alchemy_bp.create_radio', 'alchemy_bp.update_radio'}
# Seed lookups, and the Hierarchy Directory browse, which always lists every song.
_ALWAYS_MIXED = {'/api/search_tracks', '/api/track', '/api/hyperbolic/tree'}


@instrumental_bp.before_app_request
def bind_vocal_mode():
    if request.blueprint not in _DISCOVERY:
        return
    if request.path in _ALWAYS_MIXED:
        return
    data = request.get_json(silent=True) if request.is_json else None
    data = data if isinstance(data, dict) else {}
    mode = request.args.get('vocal_mode', data.get('vocal_mode', instrumental.MIXED))
    if mode != data.get('vocal_mode', mode) or len(request.args.getlist('vocal_mode')) > 1:
        return json_error(ERR_INVALID_REQUEST, 'Conflicting vocal modes')
    try:
        instrumental.bind_request(mode)
    except ValueError:
        return json_error(ERR_INVALID_REQUEST, 'vocal_mode must be mixed, instrumental_only or vocals_only')
    # Without CLAP or lyrics analysis only Mixed is accepted, saves included.
    if mode != instrumental.MIXED and (instrumental.missing_inputs() or request.endpoint not in _STORES_A_MODE):
        reason = instrumental.unavailable_reason()
        if reason:
            return json_error(ERR_INSTRUMENTAL_FILTER_UNAVAILABLE, reason)


@instrumental_bp.route('/api/instrumental', methods=['GET'])
def instrumental_status():
    """Report eligible instrumental tracks, or whether given tracks pass a vocal mode.
    ---
    tags:
      - Instrumental
    parameters:
      - name: item_id
        in: query
        type: array
        items:
          type: string
        collectionFormat: multi
        required: false
        description: Tracks to check against vocal_mode, at most 50.
      - name: vocal_mode
        in: query
        type: string
        enum: [mixed, instrumental_only, vocals_only]
        required: false
    responses:
      200:
        description: >
          Supported vocal modes and instrumental count; with item_id, the mode
          and one eligible flag per requested track on the selected server, in request order.
      503:
        description: >
          The instrumental map is missing: CLAP or lyrics analysis is off, or no
          index build has run since. Mixed checks still answer.
    """
    from tasks.mediaserver import registry

    try:
        server_id = app_server_context.resolve_request_server_id()
    except ValueError:
        return json_error(ERR_INVALID_REQUEST, 'Invalid server selection.')
    requested = [i for i in request.args.getlist('item_id') if i]
    if requested:
        if len(requested) > 50:
            return json_error(ERR_INVALID_REQUEST, 'At most 50 item_id values.')
        canonical = app_server_context.resolve_input_item_ids(requested)
        ids = [canonical.get(i, i) for i in requested]
        # A canonical ID can pass through input resolution even if only a
        # different server has it. Use the same availability rule as the count.
        allowed = registry.translate_ids(instrumental.playlist_ids(ids), server_id)
        return jsonify(mode=instrumental.current().mode, eligible=[i in allowed for i in ids])

    reason = instrumental.unavailable_reason()
    if reason:
        return json_error(ERR_INSTRUMENTAL_FILTER_UNAVAILABLE, reason)
    ids = instrumental.VocalFilter(instrumental.INSTRUMENTAL).instrumentals
    return jsonify(modes=instrumental.MODES, count=len(registry.translate_ids(ids, server_id)))
