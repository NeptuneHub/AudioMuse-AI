# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Disk-paged Poincare IVF index for the Hyperbolic Explorer.

Only the cell directory and the coarse centroids stay in memory; the projected
vectors live in ivf_dir blobs and are decoded cell by cell under a process-wide
byte cap. hyperbolic_nearest / hyperbolic_nearest_multi return item ids by
exact Poincare distance, or None when nothing is built yet.

Main Features:
* The catalogue is partitioned by HYPERBOLIC k-means (poincare_kmeans, random
  init + Einstein midpoint update), 8*sqrt(n) cells capped at IVF_NLIST_MAX.
  This REPLACED a radial-band split that scanned 63-95% of a 200k library:
  radius alone cannot separate points in 200 dimensions
* A query takes the exact distance to every centroid, probes IVF_NPROBE cells
  and heaps the top-k. _prefetch_cells pulls every uncached probed cell in ONE
  ANY() read and returns the arrays rather than trusting the cache, which a
  probe set larger than HYPERBOLIC_INDEX_CACHE_MB would evict mid-read
* Cells are quantized through ivf_quant on config.IVF_STORAGE_DTYPE taken
  LITERALLY; centroids stay float32. Decoded points are clipped back inside the
  ball, since the i8 grid moves a boundary radius past the metric's pole
* The scan overfetches _RERANK_OVERFETCH-fold (capped at _RERANK_SCAN_CAP)
  before re-ranking on the exact float32 rows: 4x recovered 100% of the top-20
  on a 60k catalogue. An optional radius_window (bound, below) serves the
  roots/niche modes: wrong-side points score inf in the scan (per-dtype slack)
  and are dropped again in the re-rank
* hyperbolic_nearest_multi skips that re-rank (the geodesic journey re-ranks
  itself) and sizes its scan on BREADTH, since waypoints of one geodesic are
  near-duplicates. It decodes the union of probed cells ONCE, scores every
  waypoint in one hyperbolic_distance_matrix call, and masks each cell BEFORE
  its top-k, since filtering after can drop every visible id
* Cell blobs are named per build, so a process holding an older directory
  never pairs it with a new build's cells; a missing or mismatched cell is
  logged and marks the index for reload on the next query
* ONE union of every server's tracks is stored; a scoped request filters
  through tasks.index_availability, whose cache multiserver_sync drops when a
  sweep removes mappings. A rebuild also sweeps the retired radial layout's
  blobs and any legacy per-server index
* Instrumental-only reads held cells nearest first, stops at k; vocals-only
  checks up to 4096 neighbours
"""

import gzip
import heapq
import json
import logging
import re
import threading
import uuid
from collections import OrderedDict

import numpy as np

import config
from tasks import ivf_quant as quant
from tasks import instrumental_manager as instrumental
from tasks.index_availability import AvailabilityCache, single_server_mask_unneeded

logger = logging.getLogger(__name__)

_TABLE = "ivf_dir"
_DIR_PREFIX = "hyperbolic_index_dir"
_CELL_PREFIX = "hyperbolic_index_cell"
_CENTROID_PREFIX = "hyperbolic_index_centroids"
_LEGACY_BAND_PREFIX = "hyperbolic_index_band"
_VERSION = 3
_DEFAULT_SERVER_KEY = "default"
_METRIC = "poincare"
_RERANK_OVERFETCH = 8
_MULTI_OVERFETCH = 64
_RERANK_SCAN_CAP = 4096
_SCAN_CHUNK = 4096
_TRAIN_ITERATIONS = 10
_WINDOW_SLACK = {quant.DTYPE_F32: 1e-6, quant.DTYPE_F16: 1e-3, quant.DTYPE_I8: 0.025}

_INDEX_CACHE = {"loaded": False, "servers": {}}
_INDEX_CACHE_LOCK = threading.RLock()

_CELL_CACHE = OrderedDict()
_CELL_CACHE_BYTES = 0
_CELL_CACHE_LOCK = threading.Lock()


def _storage_code():
    return quant.dtype_code(config.IVF_STORAGE_DTYPE)


def _scoped_name(prefix, server_key):
    key = server_key or _DEFAULT_SERVER_KEY
    return f"{prefix}__{key}"


def _dir_name(server_key):
    return _scoped_name(_DIR_PREFIX, server_key)


def _cell_name(server_key, cell, build=""):
    return _scoped_name(_CELL_PREFIX, server_key) + (f"__b{build}" if build else "") + f"__{cell}"


def _centroids_name(server_key):
    return _scoped_name(_CENTROID_PREFIX, server_key)


def _cell_count(n_items):
    base = int(round(8.0 * np.sqrt(max(1, int(n_items)))))
    return max(1, min(int(config.IVF_NLIST_MAX), base, int(n_items)))


def _partition_into_cells(vectors):
    from tasks.hyperbolic_geometry import nearest_centroid, poincare_kmeans

    n = vectors.shape[0]
    n_cells = _cell_count(n)
    sample_n = min(n, int(config.IVF_TRAIN_POINTS_PER_CELL) * n_cells)
    if sample_n >= n:
        centroids, _labels = poincare_kmeans(
            vectors, n_cells, iterations=_TRAIN_ITERATIONS, init="random", update="einstein"
        )
        return centroids, nearest_centroid(vectors, centroids)
    picks = np.random.default_rng(0).choice(n, sample_n, replace=False)
    centroids, _labels = poincare_kmeans(
        vectors[picks], n_cells, iterations=_TRAIN_ITERATIONS, init="random", update="einstein"
    )
    return centroids, nearest_centroid(vectors, centroids)


def _delete_index(db_conn, server_key):
    from tasks.index_build_helpers import like_escape, segment_like_pattern

    key = server_key or _DEFAULT_SERVER_KEY
    dir_name = _scoped_name(_DIR_PREFIX, key)
    exact = [dir_name, _centroids_name(key)]
    patterns = [segment_like_pattern(dir_name)]
    for prefix in (_CELL_PREFIX, _CENTROID_PREFIX, _LEGACY_BAND_PREFIX):
        patterns.append(like_escape(_scoped_name(prefix, key)) + "%")
    clause = " OR ".join(["name = %s"] * len(exact) + ["name LIKE %s ESCAPE E'\\\\'"] * len(patterns))
    with db_conn.cursor() as cur:
        cur.execute(f"DELETE FROM ivf_dir WHERE {clause}", tuple(exact + patterns))  # nosec B608 - %s-placeholder template only; values are bound params


def build_and_store_hyperbolic_index(db_conn=None):
    from database import get_db
    from tasks.hyperbolic_manager import fetch_all_poincare_rows
    from tasks.index_build_helpers import store_segmented_blob

    if db_conn is None:
        db_conn = get_db()
    code = _storage_code()
    try:
        server_key = _DEFAULT_SERVER_KEY
        for name in _scan_index_names():
            _delete_index(db_conn, name)
        rows = fetch_all_poincare_rows(server_id=None, include_legacy_default=True)
        if not rows:
            db_conn.commit()
            return
        item_ids = list(rows.keys())
        vectors = np.stack([rows[i][0] for i in item_ids]).astype(np.float32, copy=False)
        centroids, assigned = _partition_into_cells(vectors)
        n_cells = centroids.shape[0]

        cell_item_ids = [[] for _ in range(n_cells)]
        cell_rows = [[] for _ in range(n_cells)]
        for position, (item_id, cell) in enumerate(zip(item_ids, assigned)):
            cell_item_ids[int(cell)].append(item_id)
            cell_rows[int(cell)].append(position)

        build = uuid.uuid4().hex[:12]
        cells = []
        for cell in range(n_cells):
            members = cell_item_ids[cell]
            blob = _cell_name(server_key, cell, build)
            if members:
                matrix = vectors[cell_rows[cell]].astype(np.float32, copy=False)
                store_segmented_blob(
                    db_conn, _TABLE, blob, quant.encode_vectors(matrix, code).tobytes()
                )
            cells.append(
                {"blob": blob, "count": len(members), "item_ids": members}
            )

        store_segmented_blob(
            db_conn, _TABLE, _centroids_name(server_key),
            centroids.astype(np.float32).tobytes(),
        )
        logger.info(
            "Hyperbolic Poincare index: %d tracks into %d hyperbolic k-means cells "
            "(%d tracks/cell), stored as %s.",
            len(item_ids), n_cells,
            len(item_ids) // max(n_cells, 1), quant.dtype_name(code),
        )

        directory = {
            "version": _VERSION,
            "dim": int(vectors.shape[1]),
            "dtype": quant.dtype_name(code),
            "centroids_blob": _centroids_name(server_key),
            "cells": cells,
        }
        raw = gzip.compress(
            json.dumps(directory, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        store_segmented_blob(db_conn, _TABLE, _dir_name(server_key), raw)
        db_conn.commit()
    except Exception:
        logger.exception("Hyperbolic Poincare index build failed")
        try:
            db_conn.rollback()
        except Exception:
            pass


def _load_directory(db_conn, name):
    from tasks.index_build_helpers import load_segmented_blob

    try:
        raw = load_segmented_blob(db_conn, _TABLE, name)
    except Exception:
        logger.exception("Hyperbolic Poincare index directory load failed")
        return None
    if raw is None:
        return None
    try:
        directory = json.loads(gzip.decompress(raw).decode("utf-8"))
    except Exception:
        logger.exception("Hyperbolic Poincare index directory is malformed")
        return None
    if directory.get("version") != _VERSION:
        return None
    return directory


def _scan_index_names():
    from database import get_db
    from tasks.index_build_helpers import like_escape

    prefix = _DIR_PREFIX + "__"
    like = like_escape(prefix) + "%"
    out = set()
    try:
        db_conn = get_db()
        with db_conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT name FROM ivf_dir WHERE name LIKE %s ESCAPE E'\\\\'",
                (like,),
            )
            for (raw,) in cur.fetchall():
                base = re.sub(r"_\d+_\d+$", "", raw)
                if base.startswith(prefix):
                    out.add(base[len(prefix):])
    except Exception:
        logger.exception("Hyperbolic Poincare index name scan failed")
    return sorted(out)


def _clear_cell_cache():
    global _CELL_CACHE_BYTES
    with _CELL_CACHE_LOCK:
        _CELL_CACHE.clear()
        _CELL_CACHE_BYTES = 0


def _load_centroids(db_conn, blob_name, dim):
    from tasks.hyperbolic_geometry import clip_into_ball
    from tasks.index_build_helpers import load_segmented_blob

    if not blob_name:
        return None
    try:
        raw = load_segmented_blob(db_conn, _TABLE, blob_name)
    except Exception:
        logger.exception("Hyperbolic Poincare index centroid load failed")
        return None
    if raw is None:
        return None
    matrix = np.frombuffer(raw, dtype=np.float32).reshape(-1, dim)
    if matrix.shape[0] == 0:
        return None
    return clip_into_ball(matrix.astype(np.float32))


def load_hyperbolic_index(force_reload=False):
    from database import get_db

    if not force_reload and _INDEX_CACHE["loaded"]:
        return len(_INDEX_CACHE["servers"])
    with _INDEX_CACHE_LOCK:
        _clear_cell_cache()
        _invalidate_availability()
        db_conn = get_db()
        servers = {}
        for name in _scan_index_names():
            directory = _load_directory(db_conn, _DIR_PREFIX + "__" + name)
            if directory is None:
                continue
            dim = int(directory["dim"])
            centroids = _load_centroids(db_conn, directory.get("centroids_blob"), dim)
            if centroids is None:
                logger.warning(
                    "Hyperbolic Poincare index '%s' has no centroid blob; skipping it.", name
                )
                continue
            item_ids = [iid for cell in directory["cells"] for iid in cell["item_ids"]]
            servers[name] = {
                "server_key": name,
                "dim": dim,
                "code": quant.dtype_code(directory.get("dtype")),
                "centroids": centroids,
                "centroid_norms2": np.sum(centroids * centroids, axis=1),
                "cells": directory["cells"],
                "item_ids": item_ids,
                "has_canonical": _any_fingerprint_id(item_ids),
            }
        _INDEX_CACHE["servers"] = servers
        _INDEX_CACHE["loaded"] = True
        return len(servers)


def get_hyperbolic_index_stats():
    servers = _INDEX_CACHE.get("servers", {})
    unique = {entry["server_key"]: entry for entry in servers.values()}
    song_count = sum(
        sum(int(cell["count"]) for cell in entry["cells"]) for entry in unique.values()
    )
    cell_count = sum(len(entry["cells"]) for entry in unique.values())
    return {
        "server_count": len(unique),
        "song_count": song_count,
        "cell_count": cell_count,
    }


def reset_hyperbolic_index():
    with _INDEX_CACHE_LOCK:
        _INDEX_CACHE["loaded"] = False
        _INDEX_CACHE["servers"] = {}
    _clear_cell_cache()
    _invalidate_availability()


def ensure_hyperbolic_index_loaded():
    if _INDEX_CACHE["loaded"]:
        return True
    try:
        load_hyperbolic_index()
    except Exception:
        logger.exception("On-demand hyperbolic Poincare index load failed")
    return _INDEX_CACHE["loaded"]


def _index_for(server_id):
    servers = _INDEX_CACHE.get("servers", {})
    return servers.get(server_id) or servers.get(_DEFAULT_SERVER_KEY)


_AVAILABILITY = AvailabilityCache()


def _invalidate_availability():
    _AVAILABILITY.invalidate()


def invalidate_availability_cache(server_id=None):
    """Invalidate cached per-server availability masks after mapping changes."""
    _AVAILABILITY.invalidate(server_id)


def _any_fingerprint_id(item_ids):
    from tasks.simhash import is_fingerprint_id

    return any(is_fingerprint_id(i) for i in item_ids)


def _mask_unneeded(index, server):
    return single_server_mask_unneeded(server, index.get("has_canonical", False))


def _server_available(index, server_id):
    available = _server_ids(index, server_id)
    selection = instrumental.current()
    if selection.mode == instrumental.INSTRUMENTAL:
        return selection.instrumentals if available is None else selection.instrumentals & available
    return available


def _instrumental_cells(index, available):
    return [cell for cell, meta in enumerate(index["cells"]) if not available.isdisjoint(meta["item_ids"])]


def _server_ids(index, server_id):
    from tasks.index_availability import active_availability_scope, available_item_ids

    server = server_id or active_availability_scope()
    if not server:
        return None
    if _mask_unneeded(index, server):
        return None
    from database import get_db

    return _AVAILABILITY.get(server, id(index), lambda: available_item_ids(server, index["item_ids"], get_db))


def _cache_cell(key, vectors, item_ids):
    global _CELL_CACHE_BYTES
    nbytes = int(vectors.nbytes) + sum(len(i) for i in item_ids)
    cap = int(config.HYPERBOLIC_INDEX_CACHE_MB) * 1024 * 1024
    if nbytes > cap:
        return
    with _CELL_CACHE_LOCK:
        while _CELL_CACHE and _CELL_CACHE_BYTES + nbytes > cap:
            _, (old_vecs, old_ids) = _CELL_CACHE.popitem(last=False)
            _CELL_CACHE_BYTES -= int(old_vecs.nbytes) + sum(len(i) for i in old_ids)
        _CELL_CACHE[key] = (vectors, item_ids)
        _CELL_CACHE_BYTES += nbytes


def _prefetch_cells(cells, index):
    from database import get_db
    from tasks.index_build_helpers import load_segmented_blob

    server_key = index["server_key"]
    wanted = []
    seen = set()
    with _CELL_CACHE_LOCK:
        for cell in cells:
            cell = int(cell)
            if cell in seen:
                continue
            seen.add(cell)
            if (server_key, cell) not in _CELL_CACHE:
                wanted.append(cell)
    if not wanted:
        return {}
    names = {index["cells"][c]["blob"]: c for c in wanted}
    db_conn = get_db()
    found = {}
    with db_conn.cursor() as cur:
        cur.execute(
            f"SELECT name, blob_data FROM {_TABLE} WHERE name = ANY(%s)",  # nosec B608 - table name is a module constant; values are bound params
            (list(names),),
        )
        for name, data in cur.fetchall():
            if data is not None:
                found[name] = bytes(data)
    stored_dtype = quant.np_dtype(index["code"])
    loaded = {}
    for name, cell in names.items():
        data = found.get(name)
        if data is None:
            data = load_segmented_blob(db_conn, _TABLE, name)
        meta = index["cells"][cell]
        if data is None:
            vectors = np.empty((0, index["dim"]), dtype=stored_dtype)
        else:
            vectors = np.frombuffer(data, dtype=stored_dtype).reshape(-1, index["dim"])
        if vectors.shape[0] != len(meta["item_ids"]):
            _stale_cell(index, cell)
            loaded[cell] = (vectors[:0], [])
            continue
        _cache_cell((server_key, cell), vectors, meta["item_ids"])
        loaded[cell] = (vectors, meta["item_ids"])
    return loaded


def _load_cell(cell, index):
    key = (index["server_key"], cell)
    with _CELL_CACHE_LOCK:
        entry = _CELL_CACHE.get(key)
        if entry is not None:
            _CELL_CACHE.move_to_end(key)
            return entry

    from database import get_db
    from tasks.index_build_helpers import load_segmented_blob

    meta = index["cells"][cell]
    data = load_segmented_blob(get_db(), _TABLE, meta["blob"])
    stored_dtype = quant.np_dtype(index["code"])
    if data is None:
        vectors = np.empty((0, index["dim"]), dtype=stored_dtype)
    else:
        vectors = np.frombuffer(data, dtype=stored_dtype).reshape(-1, index["dim"])
    item_ids = meta["item_ids"]
    if vectors.shape[0] != len(item_ids):
        _stale_cell(index, cell)
        return vectors[:0], []
    _cache_cell(key, vectors, item_ids)
    return vectors, item_ids


def _stale_cell(index, cell):
    logger.warning(
        "Hyperbolic Poincare index cell %s of '%s' is gone or no longer matches the loaded "
        "directory (the index was rebuilt); the index is reloaded on the next query",
        cell, index["server_key"],
    )
    _INDEX_CACHE["loaded"] = False


def _decode_cell(vectors, code):
    from tasks.hyperbolic_geometry import clip_into_ball

    if code == quant.DTYPE_F32:
        return np.asarray(vectors, dtype=np.float32)
    return clip_into_ball(quant.decode_row(vectors, code).astype(np.float32))


def _in_window(radius, radius_window):
    if radius_window is None:
        return True
    bound, below = radius_window
    return radius < bound if below else radius > bound


def _outside_window(decoded, radius_window, code):
    bound, below = radius_window
    slack = _WINDOW_SLACK.get(int(code), _WINDOW_SLACK[quant.DTYPE_I8])
    norms = np.linalg.norm(decoded, axis=1)
    if below:
        return norms >= bound + slack
    return norms <= bound - slack


def _cell_distances(vec, vectors, code, radius_window=None):
    from tasks.hyperbolic_geometry import hyperbolic_distances_to

    n = vectors.shape[0]
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, _SCAN_CHUNK):
        stop = start + _SCAN_CHUNK
        decoded = _decode_cell(vectors[start:stop], code)
        chunk = hyperbolic_distances_to(vec, decoded)
        if radius_window is not None:
            chunk[_outside_window(decoded, radius_window, code)] = np.inf
        out[start:stop] = chunk
    return out


def _probe_count(index):
    return max(1, min(int(config.IVF_NPROBE), index["centroids"].shape[0]))


def _probe_order(vec, index):
    from tasks.hyperbolic_geometry import hyperbolic_distances_to

    centroids = index["centroids"]
    distances = hyperbolic_distances_to(vec, centroids)
    nprobe = _probe_count(index)
    if nprobe >= centroids.shape[0]:
        return np.argsort(distances)
    picked = np.argpartition(distances, nprobe - 1)[:nprobe]
    return picked[np.argsort(distances[picked])]


def _probe_matrix(points, index, held=None):
    from tasks.hyperbolic_geometry import hyperbolic_distance_matrix

    n_cells = index["centroids"].shape[0]
    nprobe = _probe_count(index)
    probed = np.zeros((points.shape[0], n_cells), dtype=bool)
    if held is not None and int(held.sum()) <= nprobe:
        probed[:, held] = True
        return probed
    if held is None and nprobe >= n_cells:
        probed[:] = True
        return probed
    distances = hyperbolic_distance_matrix(points, index["centroids"])
    if held is not None:
        distances[:, ~held] = np.inf
    picked = np.argpartition(distances, nprobe - 1, axis=1)[:, :nprobe]
    np.put_along_axis(probed, picked, True, axis=1)
    return probed


def _held_cells(index, available):
    held = np.zeros(index["centroids"].shape[0], dtype=bool)
    held[_instrumental_cells(index, available)] = True
    return held


def _held_probe_order(vec, index, available):
    from tasks.hyperbolic_geometry import hyperbolic_distances_to

    order = np.argsort(hyperbolic_distances_to(vec, index["centroids"]))
    return order[_held_cells(index, available)[order]]


def _nearest(vector, k, index, exclude, available=None, radius_window=None):
    k = max(1, int(k))
    vec = np.asarray(vector, dtype=np.float32).reshape(-1)
    if instrumental.current().mode == instrumental.INSTRUMENTAL:
        probe = _held_probe_order(vec, index, available)
        step = _probe_count(index)
    else:
        probe = _probe_order(vec, index)
        step = len(probe)
    heap = []
    for start in range(0, len(probe), max(1, step)):
        chunk = probe[start:start + step]
        try:
            prefetched = _prefetch_cells(chunk, index)
        except Exception:
            logger.exception("Hyperbolic Poincare cell prefetch failed; falling back to per-cell reads")
            prefetched = {}
        for cell in chunk:
            cell = int(cell)
            vectors, item_ids = prefetched.get(cell) or _load_cell(cell, index)
            if vectors.shape[0] == 0:
                continue
            distances = _cell_distances(vec, vectors, index["code"], radius_window)
            for item_id, distance in zip(item_ids, distances):
                if item_id in exclude:
                    continue
                if available is not None and item_id not in available:
                    continue
                dist = float(distance)
                if dist == np.inf:
                    continue
                if len(heap) < k:
                    heapq.heappush(heap, (-dist, item_id))
                elif dist < -heap[0][0]:
                    heapq.heapreplace(heap, (-dist, item_id))
        if len(heap) >= k:
            break
    ranked = sorted(((-neg, item_id) for neg, item_id in heap), key=lambda pair: pair[0])
    return [(item_id, dist) for dist, item_id in ranked]


def _scan_width(k, code):
    if code == quant.DTYPE_F32:
        return k
    return min(max(k * _RERANK_OVERFETCH, k), max(k, _RERANK_SCAN_CAP))


def _multi_scan_width(k):
    return min(max(k * _MULTI_OVERFETCH, k), max(k, _RERANK_SCAN_CAP))


def _rerank_exact(vector, candidates, k, code, radius_window=None):
    if code == quant.DTYPE_F32 or not candidates:
        return candidates[:k]
    from tasks.hyperbolic_geometry import hyperbolic_distances_to
    from tasks.hyperbolic_manager import fetch_poincare_rows

    ids = [item_id for item_id, _distance in candidates]
    rows = fetch_poincare_rows(ids)
    if not any(item_id in rows for item_id in ids):
        return candidates[:k]
    exact_ids = [
        item_id for item_id in ids
        if item_id in rows and _in_window(rows[item_id][1], radius_window)
    ]
    if not exact_ids:
        return []
    vectors = np.stack([rows[item_id][0] for item_id in exact_ids]).astype(np.float32)
    distances = hyperbolic_distances_to(np.asarray(vector, dtype=np.float32), vectors)
    order = np.argsort(distances)
    return [(exact_ids[i], float(distances[i])) for i in order[:k]]


def hyperbolic_nearest(vector, k, server_id=None, exclude=frozenset(), radius_window=None):
    if not ensure_hyperbolic_index_loaded():
        return None
    index = _index_for(server_id)
    if index is None:
        return None
    k = max(1, int(k))
    code = index["code"]
    available = _server_available(index, server_id)
    selection = instrumental.current()
    width = _scan_width(k, code)
    if selection.mode == instrumental.VOCALS:
        scanned = _nearest(vector, max(width, _RERANK_SCAN_CAP), index, exclude, available, radius_window)
        ids = [item_id for item_id, _ in scanned]
        scanned = [scanned[i] for i in selection.ranked(ids, range(len(ids)), width)]
    else:
        scanned = _nearest(vector, width, index, exclude, available, radius_window)
    return _rerank_exact(vector, scanned, k, code, radius_window)


def hyperbolic_nearest_multi(vectors, k, server_id=None, exclude=frozenset()):
    from tasks.hyperbolic_geometry import hyperbolic_distance_matrix

    if not ensure_hyperbolic_index_loaded():
        return None
    index = _index_for(server_id)
    if index is None:
        return None
    points = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
    if points.shape[0] == 0:
        return []
    available = _server_available(index, server_id)
    keep = _multi_scan_width(max(1, int(k)))

    held = None
    if instrumental.current().mode == instrumental.INSTRUMENTAL:
        held = _held_cells(index, available)
    probed = _probe_matrix(points, index, held)
    cells = np.nonzero(probed.any(axis=0))[0]
    if cells.size == 0:
        return []
    try:
        prefetched = _prefetch_cells(cells, index)
    except Exception:
        logger.exception("Hyperbolic Poincare cell prefetch failed; falling back to per-cell reads")
        prefetched = {}

    blocks = [[] for _ in range(points.shape[0])]
    for cell in cells:
        cell = int(cell)
        stored, item_ids = prefetched.get(cell) or _load_cell(cell, index)
        if stored.shape[0] == 0:
            continue
        if exclude or available is not None:
            keep_mask = np.fromiter(
                (i not in exclude and (available is None or i in available) for i in item_ids),
                dtype=bool, count=len(item_ids),
            )
            if not keep_mask.any():
                continue
            stored = stored[keep_mask]
            item_ids = [iid for iid, ok in zip(item_ids, keep_mask) if ok]
        rows = np.nonzero(probed[:, cell])[0]
        decoded = _decode_cell(stored, index["code"])
        distances = hyperbolic_distance_matrix(points[rows], decoded)
        ids = np.asarray(item_ids, dtype=object)
        for position, row in enumerate(rows):
            blocks[int(row)].append((distances[position].copy(), ids))

    seen = {}
    for parts in blocks:
        if not parts:
            continue
        pooled = np.concatenate([d for d, _ in parts])
        pooled_ids = np.concatenate([i for _, i in parts])
        take = min(keep, pooled.shape[0])
        best = np.argpartition(pooled, take - 1)[:take]
        for item_id in pooled_ids[best[np.argsort(pooled[best])]]:
            seen.setdefault(item_id, None)
    selection = instrumental.current()
    if selection.mode == instrumental.VOCALS:
        allowed = selection.eligible(seen)
        return [i for i in seen if i in allowed]
    return list(seen)
