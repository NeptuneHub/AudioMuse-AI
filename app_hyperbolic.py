# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Hyperbolic Explorer Flask blueprint (hyperbolic_bp).

Serves the ``/hyperbolic`` UI and its APIs, delegating the projection engine
to ``tasks.hyperbolic_manager``. PER SERVER scope: caller-supplied ids are
resolved to canonical ids on input and every response is translated to the
selected server's provider ids on output, so no internal canonical id leaks.

Main Features:
* POST /api/hyperbolic/similar: seed-song hyperbolic similarity re-ranked by
  exact Poincare distance, with similar / roots / niche radial modes; roots
  and niche keep only songs at least radial_spread inward / outward of the
  seed instead of hugging its radius band.
* GET /api/hyperbolic/tree: served from the in-memory tree cache, lazily
  loaded on demand (see warmup below) and rebuilt on every index-reload
  NOTIFY while warm (like the music map), so a request is a dict lookup,
  never a catalogue scan or a k-means refit. There is no manual rebuild
  endpoint by design - the cache is always kept in sync automatically.
* POST /api/hyperbolic/warmup + GET /api/hyperbolic/warmup/status: the tree
  cache is a fully materialized Python object tree (not disk-paged like the
  other indexes), so it is not loaded at Flask startup. The page calls
  warmup on load so the tree is ready for the first browse, and it
  auto-unloads after HYPERBOLIC_TREE_WARMUP_DURATION idle seconds.
* POST /api/hyperbolic/journey: the Geodesic Journey. Walks the exact Poincare
  geodesic between two songs, snapping every waypoint to a real song, and
  returns the ordered walk plus the apex (the continuous lowest common
  ancestor of the two endpoints) and an exact 2-plane drawing of the path.
  Delegates to ``tasks.hyperbolic_journey_manager``; the engine reads the
  projected catalogue directly and ranks it by exact Poincare distance, with
  no IVF index and no cosine shortcut.
* GET /api/hyperbolic/cache_status: read-only diagnostic for that cache.
* GET /hyperbolic: the three-tab explorer page.
"""

import logging

import config
from flask import Blueprint, jsonify, render_template, request
from error.error_dictionary import (
    ERR_CACHE_REFRESH_FAILED,
    ERR_HYPERBOLIC_REJECTED,
    ERR_INVALID_REQUEST,
    ERR_SEARCH_FAILED,
    UNKNOWN_ERROR_CODE,
)
from error.responses import json_error, json_exception

logger = logging.getLogger(__name__)

_INTERNAL_ERROR_MSG = "An internal error occurred."

hyperbolic_bp = Blueprint("hyperbolic_bp", __name__, template_folder="../templates")


@hyperbolic_bp.route("/hyperbolic", methods=["GET"])
def hyperbolic_page():
    """
    Serves the Hyperbolic Explorer frontend page.
    ---
    tags:
      - UI
    responses:
      200:
        description: HTML content of the Hyperbolic Explorer page.
        content:
          text/html:
            schema:
              type: string
    """
    from config import APP_VERSION

    try:
        return render_template(
            "hyperbolic.html",
            title="AudioMuse-AI - Hyperbolic Explorer",
            active="hyperbolic",
            app_version=APP_VERSION,
            hyperbolic_limit_default=config.HYPERBOLIC_DEFAULT_LIMIT,
            hyperbolic_radial_spread_default=min(max(config.HYPERBOLIC_RADIAL_SPREAD, 0.0), 0.99),
            hyperbolic_journey_length_default=config.HYPERBOLIC_JOURNEY_DEFAULT_LENGTH,
            hyperbolic_journey_dive_default=min(
                max(config.HYPERBOLIC_JOURNEY_ANCESTRY_DIVE, 0.0), 0.95
            ),
        )
    except Exception:
        logger.exception("Error rendering hyperbolic.html")
        return "Hyperbolic Explorer page not implemented yet. Use the API at /api/hyperbolic/similar"


@hyperbolic_bp.route("/api/hyperbolic/similar", methods=["POST"])
def hyperbolic_similar_api():
    """
    Hyperbolic similarity by seed song.
    ---
    tags:
      - Hyperbolic Explorer
    summary: Rank the projected catalogue by exact Poincare distance through
      the disk-paged Poincare index. roots / niche only keep songs at least
      radial_spread (default HYPERBOLIC_RADIAL_SPREAD, caller-overridable)
      of the radial range inward / outward of the seed, probing the index
      from the seed moved along its own direction to that radius bound and
      re-ranking the survivors by their distance to the seed.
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
              mode:
                type: string
                enum: [similar, roots, niche]
                default: similar
              limit:
                type: integer
                minimum: 1
                default: 50
                description: >-
                  Number of tracks to return. Not capped - ask for as many as
                  the projected catalogue holds.
              radial_spread:
                type: number
                format: float
                minimum: 0
                maximum: 0.99
                description: >-
                  Only used by "roots" / "niche" modes. Fraction of the
                  seed's remaining radial range (toward the origin for
                  roots, toward the ball edge for niche) the candidate pool
                  must clear before it is considered - i.e. how far inward
                  or outward the search goes. Defaults to
                  HYPERBOLIC_RADIAL_SPREAD.
    responses:
      200:
        description: Tracks sorted by hyperbolic distance.
        content:
          application/json:
            schema:
              type: object
              properties:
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
                      distance:
                        type: number
                        format: float
                      hyperbolic_radius:
                        type: number
                        format: float
                      top_genre:
                        type: string
                count:
                  type: integer
                mode:
                  type: string
                seed_radius:
                  type: number
                  format: float
                  nullable: true
                  description: Radius of the seed in the Poincare ball (mode boundary).
                seed_item_id:
                  type: string
                  description: Provider id of the seed song on the selected server.
                radial_spread:
                  type: number
                  format: float
                  description: The radial_spread value actually used for this search.
      400:
        description: Missing item_id, invalid mode, seed without a projection, or Poincare index not built yet.
      500:
        description: Internal error.
    """
    import app_server_context
    from app_helper import attach_song_features
    from tasks.hyperbolic_manager import get_poincare_radius, hyperbolic_similar

    try:
        data = request.get_json() or {}
        item_id = data.get("item_id") or ""
        item_id = item_id.strip() if isinstance(item_id, str) else ""
        if not item_id:
            return json_error(ERR_INVALID_REQUEST, 'Missing "item_id".')
        mode = (data.get("mode") or "similar").strip().lower()
        if mode not in ("similar", "roots", "niche"):
            return json_error(
                ERR_INVALID_REQUEST, 'Invalid "mode"; use "similar", "roots" or "niche".'
            )
        try:
            limit = int(data.get("limit", config.HYPERBOLIC_DEFAULT_LIMIT))
        except (TypeError, ValueError):
            return json_error(ERR_INVALID_REQUEST, 'Invalid "limit" value.')
        limit = max(1, limit)

        radial_spread = data.get("radial_spread")
        if radial_spread is None:
            radial_spread = config.HYPERBOLIC_RADIAL_SPREAD
        else:
            try:
                radial_spread = float(radial_spread)
            except (TypeError, ValueError):
                return json_error(ERR_INVALID_REQUEST, 'Invalid "radial_spread" value.')
            if not (0.0 <= radial_spread <= 0.99):
                return json_error(
                    ERR_INVALID_REQUEST, '"radial_spread" must be between 0 and 0.99.'
                )

        canonical_id = app_server_context.resolve_input_item_id(item_id, data)
        server_id = app_server_context.resolve_request_server_id(data)
        results = hyperbolic_similar(
            canonical_id, mode=mode, limit=limit, radial_spread=radial_spread,
            server_id=server_id,
        )
        _attach_title_author(results)
        attach_song_features(results)
        results = app_server_context.scope_results(results, id_key="item_id")
        # Expose the seed's radius so the frontend can draw the mode boundary
        # (roots = inside the seed radius, niche = outside it) on its ball view.
        seed_id_map = app_server_context.translate_ids_for_request([canonical_id])
        return jsonify({
            "results": results,
            "count": len(results),
            "mode": mode,
            "seed_radius": get_poincare_radius(canonical_id),
            "seed_item_id": seed_id_map.get(canonical_id) or canonical_id,
            "radial_spread": radial_spread,
        })

    except ValueError as exc:
        return json_exception(exc, ERR_HYPERBOLIC_REJECTED)
    except Exception as exc:
        logger.exception("Hyperbolic similar search failed")
        return json_exception(exc, ERR_SEARCH_FAILED, _INTERNAL_ERROR_MSG)


def _attach_title_author(results):
    if not results:
        return
    from database import get_score_data_by_ids

    ids = [r.get("item_id") for r in results if r.get("item_id")]
    details = {d["item_id"]: d for d in get_score_data_by_ids(ids)}
    for r in results:
        info = details.get(r.get("item_id"))
        r["title"] = info.get("title") if info else None
        r["author"] = info.get("author") if info else None


@hyperbolic_bp.route("/api/hyperbolic/journey", methods=["POST"])
def hyperbolic_journey_api():
    """
    Geodesic Journey between two songs.
    ---
    tags:
      - Hyperbolic Explorer
    summary: Walk the exact Poincare geodesic from one song to another and snap
      every waypoint to a real song.
    description: >-
      A geodesic in negatively curved space bows toward the origin, so the walk
      descends through the region general enough to contain both endpoints - the
      continuous analogue of their lowest common ancestor - and climbs back out
      toward the destination, instead of blending them the way a straight line
      through raw space does. Steps are evenly spaced in hyperbolic arc length,
      so each one covers the same musical distance. Candidate generation reads
      the projected catalogue directly and ranks it by exact Poincare distance,
      with no IVF index and no cosine shortcut.
    requestBody:
      required: true
      content:
        application/json:
          schema:
            type: object
            required: [start_item_id, end_item_id]
            properties:
              start_item_id:
                type: string
                description: Media server item id the journey starts from.
              end_item_id:
                type: string
                description: Media server item id the journey ends at.
              length:
                type: integer
                minimum: 3
                description: >-
                  Songs in the walk INCLUDING both endpoints. Defaults to
                  HYPERBOLIC_JOURNEY_DEFAULT_LENGTH.
              ancestry_dive:
                type: number
                format: float
                minimum: 0
                maximum: 0.95
                description: >-
                  How much deeper than the true geodesic the walk dips toward
                  the origin, through a bump that is zero at both endpoints. 0
                  is the exact shortest geodesic; higher values take a longer
                  detour through more general territory. Defaults to
                  HYPERBOLIC_JOURNEY_ANCESTRY_DIVE.
    responses:
      200:
        description: The ordered walk, its shared root, and the drawable path.
        content:
          application/json:
            schema:
              type: object
              properties:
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
                      step:
                        type: integer
                      t:
                        type: number
                        format: float
                      distance:
                        type: number
                        format: float
                        description: Poincare distance from the ideal waypoint of that step.
                      hyperbolic_radius:
                        type: number
                        format: float
                      waypoint_radius:
                        type: number
                        format: float
                      plane_angle:
                        type: number
                        format: float
                        description: Angle in the 2-plane the geodesic lives in, for the disk drawing.
                      is_endpoint:
                        type: boolean
                      region:
                        type: object
                        nullable: true
                        description: Nearest genre/subgenre centroid to the song.
                count:
                  type: integer
                requested_length:
                  type: integer
                ancestry_dive:
                  type: number
                  format: float
                geodesic_length:
                  type: number
                  format: float
                  description: Exact Poincare distance between the two endpoints.
                start_radius:
                  type: number
                  format: float
                end_radius:
                  type: number
                  format: float
                apex:
                  type: object
                  description: >-
                    The point of the geodesic closest to the origin - the
                    continuous lowest common ancestor of the two songs - with
                    its radius, its angle in the drawing plane, and the
                    genre/subgenre region it falls in.
                path:
                  type: array
                  description: Samples of the ideal geodesic as {t, radius, angle}.
                  items:
                    type: object
                start_item_id:
                  type: string
                end_item_id:
                  type: string
      400:
        description: Missing or identical endpoints, a song without a projection, or a bad parameter.
      500:
        description: Internal error.
    """
    import app_server_context
    from app_helper import attach_song_features
    from tasks.hyperbolic_journey_manager import build_hyperbolic_journey

    try:
        data = request.get_json() or {}
        start_item_id = data.get("start_item_id") or ""
        end_item_id = data.get("end_item_id") or ""
        start_item_id = start_item_id.strip() if isinstance(start_item_id, str) else ""
        end_item_id = end_item_id.strip() if isinstance(end_item_id, str) else ""
        if not start_item_id or not end_item_id:
            return json_error(
                ERR_INVALID_REQUEST, 'Both "start_item_id" and "end_item_id" are required.'
            )

        canonical_start = app_server_context.resolve_input_item_id(start_item_id, data)
        canonical_end = app_server_context.resolve_input_item_id(end_item_id, data)
        server_id = app_server_context.resolve_request_server_id(data)
        journey = build_hyperbolic_journey(
            canonical_start,
            canonical_end,
            length=data.get("length"),
            ancestry_dive=data.get("ancestry_dive"),
            server_id=server_id,
        )
        _attach_title_author(journey["results"])
        attach_song_features(journey["results"])
        # Scoping can drop an interior step whose track is not on the selected
        # server; the walk simply gets shorter, it never leaks a canonical id.
        journey["results"] = app_server_context.scope_results(
            journey["results"], id_key="item_id"
        )
        journey["count"] = len(journey["results"])
        endpoints = app_server_context.translate_ids_for_request(
            [canonical_start, canonical_end]
        )
        journey["start_item_id"] = endpoints.get(canonical_start) or canonical_start
        journey["end_item_id"] = endpoints.get(canonical_end) or canonical_end
        return jsonify(journey)

    except ValueError as exc:
        return json_exception(exc, ERR_HYPERBOLIC_REJECTED)
    except Exception as exc:
        logger.exception("Hyperbolic geodesic journey failed")
        return json_exception(exc, ERR_SEARCH_FAILED, _INTERNAL_ERROR_MSG)


@hyperbolic_bp.route("/api/hyperbolic/tree", methods=["GET"])
def hyperbolic_tree_api():
    """
    Browse the Hyperbolic Explorer directory tree.
    ---
    tags:
      - Hyperbolic Explorer
    summary: Return a node of the mood/genre taxonomy tree; root, mood, genre,
      or k-means fallback nodes render folders, leaf folders render tracks.
    parameters:
      - name: node_id
        in: query
        required: false
        description: >-
          Node id (root, m{mood}, m{mood}.g{genre}, nested genre ids, and
          .c{cluster} ids for the k-means fallback); defaults to root. The
          mood partition and genre depth are derived automatically from the
          mood centroids and each track's mood_vector when the cache is built
          - there is no caller-facing depth parameter.
        schema:
          type: string
    responses:
      200:
        description: A directory node with folder and track children.
        content:
          application/json:
            schema:
              type: object
              properties:
                node:
                  type: object
                  properties:
                    id:
                      type: string
                    name:
                      type: string
                    type:
                      type: string
                      enum: [folder, track]
                    children_count:
                      type: integer
                    items:
                      type: array
      400:
        description: Invalid or unknown node_id.
      500:
        description: Internal error.
    """
    import app_server_context
    from tasks.hyperbolic_manager import (
        build_hyperbolic_tree,
        full_tree_for_server,
        tree_for_server,
        warmup_hyperbolic_tree_cache,
    )

    try:
        node_id = (request.args.get("node_id") or "").strip() or None

        # Lazy-load (or reset the idle-unload timer on) the tree cache so a
        # browse after an idle unload self-heals instead of returning empty.
        warmup_hyperbolic_tree_cache()

        # The tree is built PER SERVER at analysis time, so a request scoped to
        # a server already sees only that server's genres/subgenres/clusters.
        server_id = app_server_context.resolve_request_server_id()
        node, _flat = build_hyperbolic_tree(node_id, server_id=server_id)
        tree = tree_for_server(server_id)
        tree_nodes = tree.get("nodes") or {}
        tree_flat_ids = tree.get("flat_ids") or {}
        is_leaf = bool(node.get("leaf"))
        if is_leaf:
            wanted_ids = _tree_subtree_ids(node["id"], tree_nodes, tree_flat_ids)
        else:
            wanted_ids = _payload_track_ids(node)
        from tasks import instrumental_manager as instrumental

        selection = instrumental.current()
        present_ids = None
        if not is_leaf and selection.mode != instrumental.MIXED:
            # Only/Exclude: a folder survives only if one song beneath it passes.
            # The warm-up skeleton has no track ids, so read the full tree first.
            tree = full_tree_for_server(server_id)
            tree_nodes = tree.get("nodes") or {}
            tree_flat_ids = tree.get("flat_ids") or {}
            present_ids = _eligible_folder_ids(_lazy_folders(node), selection, tree_nodes, tree_flat_ids)
        if wanted_ids or is_leaf or present_ids is not None:
            allowed = selection.eligible(wanted_ids)
            mapping = app_server_context.translate_ids_for_request([i for i in wanted_ids if i in allowed])
            node = _translate_tree_ids(
                node, mapping,
                tree_nodes=tree_nodes, tree_flat_ids=tree_flat_ids,
                present_ids=set(mapping) if is_leaf else present_ids,
            )
        if node is None:
            node = {
                "id": node_id or "root",
                "name": "Hyperbolic Explorer",
                "type": "folder",
                "children_count": 0,
                "items": [],
            }
        return jsonify({"node": node})

    except ValueError as exc:
        return json_exception(exc, ERR_HYPERBOLIC_REJECTED)
    except Exception as exc:
        logger.exception("Hyperbolic tree browse failed")
        return json_exception(exc, ERR_SEARCH_FAILED, _INTERNAL_ERROR_MSG)


@hyperbolic_bp.route("/api/hyperbolic/warmup", methods=["POST"])
def hyperbolic_warmup_api():
    """
    Warm up the Hyperbolic Explorer tree cache.
    ---
    tags:
      - Hyperbolic Explorer
    summary: Preload the tree cache and (re)set its idle-eviction timer.
    description: >-
      Call this when the /hyperbolic page loads so the Hierarchy Directory
      tab is ready without a cold-load delay on first browse. The tree is a
      fully materialized Python object tree (not disk-paged like the other
      indexes), so it is not loaded at Flask startup and auto-unloads after
      HYPERBOLIC_TREE_WARMUP_DURATION idle seconds.
    responses:
      200:
        description: Tree cache loaded (or already warm); idle timer reset.
      500:
        description: Warmup failed.
    """
    from tasks.hyperbolic_manager import warmup_hyperbolic_tree_cache

    try:
        return jsonify(warmup_hyperbolic_tree_cache())
    except Exception as exc:
        logger.exception("Hyperbolic tree cache warmup failed")
        return json_exception(exc, ERR_CACHE_REFRESH_FAILED, _INTERNAL_ERROR_MSG, loaded=False)


@hyperbolic_bp.route("/api/hyperbolic/warmup/status", methods=["GET"])
def hyperbolic_warmup_status_api():
    """
    Hyperbolic Explorer tree cache warm status.
    ---
    tags:
      - Hyperbolic Explorer
    summary: Return whether the tree cache is warm and seconds until idle-unload.
    responses:
      200:
        description: Warm cache state.
    """
    from tasks.hyperbolic_manager import get_hyperbolic_tree_warm_status

    try:
        return jsonify(get_hyperbolic_tree_warm_status())
    except Exception:
        logger.exception("Failed to get Hyperbolic tree cache warmup status")
        return jsonify({"active": False, "seconds_remaining": 0})


@hyperbolic_bp.route("/api/hyperbolic/cache_status", methods=["GET"])
def hyperbolic_cache_status():
    """
    Diagnostic info for the Hyperbolic Explorer tree cache.
    ---
    tags:
      - Hyperbolic Explorer
    summary: Return the cached tree's root folder count, node count and track count.
    responses:
      200:
        description: Cache summary.
        content:
          application/json:
            schema:
              type: object
              properties:
                ok:
                  type: boolean
                n_bands:
                  type: integer
                  nullable: true
                node_count:
                  type: integer
                track_count:
                  type: integer
                reason:
                  type: string
      500:
        description: Internal error.
    """
    from tasks.hyperbolic_manager import _TREE_CACHE

    try:
        nodes = _TREE_CACHE.get("nodes")
        if not nodes:
            return jsonify({"ok": False, "reason": "empty_cache", "n_bands": None,
                             "node_count": 0, "track_count": 0})
        # n_bands is the number of root folders in the cached tree.
        return jsonify({
            "ok": True,
            "n_bands": _TREE_CACHE.get("n_bands"),
            "node_count": len(nodes),
            "track_count": _TREE_CACHE.get("track_count") or 0,
        }), 200
    except Exception as exc:
        logger.exception("hyperbolic_cache_status failed")
        return json_exception(
            exc, UNKNOWN_ERROR_CODE, "Internal server error", ok=False, reason="exception"
        )


def _tree_subtree_ids(node_id, nodes, flat_ids):
    """All canonical track ids beneath a cached tree node."""
    ids = set()
    seen = set()
    stack = [node_id]
    while stack:
        nid = stack.pop()
        if not nid or nid in seen:
            continue
        seen.add(nid)
        ids.update(flat_ids.get(nid) or [])
        node = nodes.get(nid) or {}
        for child in node.get("items") or []:
            cid = child.get("id")
            if cid:
                stack.append(cid)
    return ids


def _payload_track_ids(node):
    ids = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if not isinstance(current, dict):
            continue
        if current.get("type") == "track" and current.get("id"):
            ids.add(current["id"])
        stack.extend(current.get("items") or [])
    return ids


def _lazy_folders(node):
    found = []
    stack = [node]
    while stack:
        current = stack.pop()
        if not isinstance(current, dict) or current.get("type") == "track":
            continue
        items = current.get("items") or []
        if items:
            stack.extend(items)
        elif current.get("id"):
            found.append(current["id"])
    return found


def _eligible_folder_ids(folder_ids, selection, tree_nodes, tree_flat_ids):
    subtrees = [list(_tree_subtree_ids(f, tree_nodes, tree_flat_ids)) for f in folder_ids]
    selection.eligible([i for ids in subtrees for i in ids[:32]])
    present = set()
    for ids in subtrees:
        present.update(ids[i] for i in selection.ranked(ids, range(len(ids)), 1))
    return present


def _subtree_has_present_track(n, present_ids, tree_nodes, tree_flat_ids):
    stack = [n.get("id")]
    seen = set()
    while stack:
        nid = stack.pop()
        if not nid or nid in seen:
            continue
        seen.add(nid)
        if any(i in present_ids for i in (tree_flat_ids.get(nid) or [])):
            return True
        node = tree_nodes.get(nid) or {}
        for child in node.get("items") or []:
            cid = child.get("id")
            if cid:
                stack.append(cid)
    return False


def _translate_track_node(n, mapping):
    translated = mapping.get(n["id"])
    if translated is None:
        return None
    node = {**n, "id": translated}
    if str(node.get("name") or "").startswith("fp_"):
        node["name"] = translated
    return node


def _translate_folder_node(n, mapping, tree_nodes, tree_flat_ids, present_ids):
    items = n.get("items") or []
    if not items:
        if present_ids is not None and not _subtree_has_present_track(
            n, present_ids, tree_nodes, tree_flat_ids
        ):
            return None
        return {**n}
    kept = []
    for child in items:
        rebuilt = _translate_node(child, mapping, tree_nodes, tree_flat_ids, present_ids)
        if rebuilt is not None:
            kept.append(rebuilt)
    if not kept:
        return None
    return {**n, "items": kept, "children_count": len(kept)}


def _translate_node(n, mapping, tree_nodes, tree_flat_ids, present_ids):
    if n.get("type") == "track":
        return _translate_track_node(n, mapping)
    return _translate_folder_node(n, mapping, tree_nodes, tree_flat_ids, present_ids)


def _translate_tree_ids(node, mapping, tree_nodes=None, tree_flat_ids=None, present_ids=None):
    """Rewrite canonical ids to the selected server's provider ids.

    Walks the tree and rebuilds each node as a copy (never mutating the shared
    cache). Tracks not present on the request's selected server are dropped.
    Lazy folders - a non-leaf mood or genre folder whose children are cluster
    summaries, or a summary with an empty ``items`` list by design - are kept
    unless per-server info is supplied, in which case a folder with no track on
    the selected server is pruned so switching servers never shows genres or
    subgenres that only exist on another server.
    """
    return _translate_node(node, mapping, tree_nodes, tree_flat_ids, present_ids)
