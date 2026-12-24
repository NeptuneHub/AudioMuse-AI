# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Unit tests for the disk-paged Poincare IVF index.

Covers the cell-count rule, the cell scan against a brute-force baseline, the
not-built signal, and a build/store/load round trip with mocked storage
helpers.

Main Features:
* Cell count follows 8*sqrt(n) capped at IVF_NLIST_MAX and never exceeds the
  track count, the same rule the other IVF indexes use
* Probing every cell reproduces a brute-force exact Poincare ranking, and the
  exclude set is honoured
* An unbuilt index reports None so the caller can raise instead of scanning
* build/store/load round trips through mocked segmented-blob helpers, and the
  directory carries the centroid blob the query path needs
* Cell matrices are written in the configured IVF_STORAGE_DTYPE through the
  shared ivf_quant codec, and the blob byte length matches that element size
  whatever dtype the projected rows arrive in
* IVF_STORAGE_DTYPE=i8 is taken literally here and is NOT downgraded to f16
  the way ivf_quant.effective_code would for a non-angular metric
* An i8 scan is overfetched and re-ranked against the exact float32 rows, so
  hyperbolic_nearest still returns the exact ordering and exact distances
* Every probed cell is read exactly once per query, from the one bulk read,
  even when the cell cache is too small to retain anything between the
  prefetch and the scan
* hyperbolic_nearest_multi batches its waypoints: the candidate pool is a
  superset of what a per-waypoint loop returns, the exclude set is honoured,
  and each probed cell is read once for ALL waypoints rather than once each
* The multi scan width is wider than the single-query one and does not shrink
  for unquantized storage, because the journey needs candidate BREADTH along a
  geodesic rather than precision at rank k
* roots / niche apply the radius window before the top k and return the exact
  nearest songs inside it; the build takes the random-init Einstein fast path
* Each build names its own cells, and a cell that does not match the loaded
  directory is refused and triggers a reload
"""

import gzip
import json

import numpy as np
import pytest

import config
import tasks.hyperbolic_index as hji
from tasks import ivf_quant as quant
from tasks.hyperbolic_geometry import clip_into_ball, hyperbolic_distance, hyperbolic_distances_to


def _ball(*values):
    vec = np.array(values, dtype=np.float64)
    norm = np.linalg.norm(vec)
    if norm >= 1.0:
        vec = vec / (norm * 1.05)
    return vec.astype(np.float32), float(np.linalg.norm(vec))


def _index_from_rows(rows, n_cells=3):
    from tasks.hyperbolic_geometry import nearest_centroid, poincare_kmeans

    ids = list(rows.keys())
    vectors = np.stack([rows[i][0] for i in ids]).astype(np.float64)
    centroids, _labels = poincare_kmeans(vectors, n_cells, iterations=5)
    assigned = nearest_centroid(vectors, centroids)
    cells = []
    for c in range(centroids.shape[0]):
        members = [i for i, a in zip(ids, assigned) if int(a) == c]
        cells.append({"blob": f"cell_{c}", "count": len(members), "item_ids": members})
    return {
        "server_key": "s",
        "dim": vectors.shape[1],
        "code": quant.DTYPE_F32,
        "centroids": centroids,
        "centroid_norms2": np.sum(centroids * centroids, axis=1),
        "cells": cells,
    }


def test_cell_count_follows_eight_root_n_like_the_other_indexes():
    assert hji._cell_count(0) == 1
    assert hji._cell_count(1) == 1
    assert hji._cell_count(10_000) == 800
    assert hji._cell_count(200_000) == round(8.0 * 200_000 ** 0.5)
    assert hji._cell_count(10_000_000) == config.IVF_NLIST_MAX


def test_cell_count_never_exceeds_the_track_count():
    for n in (2, 5, 50, 500):
        assert hji._cell_count(n) <= n


def test_nearest_matches_a_bruteforce_scan(monkeypatch):
    rows = {
        "a": _ball(0.90, 0.00),
        "b": _ball(0.80, 0.10),
        "c": _ball(0.40, 0.40),
        "d": _ball(0.05, 0.02),
        "e": _ball(-0.30, 0.20),
        "f": _ball(-0.70, 0.05),
    }
    index = _index_from_rows(rows, n_cells=3)

    def fake_load(cell, idx):
        members = idx["cells"][cell]["item_ids"]
        if not members:
            return np.empty((0, idx["dim"]), dtype=np.float32), members
        vecs = np.stack([rows[i][0] for i in members]).astype(np.float64)
        return vecs, members

    monkeypatch.setattr(hji, "_load_cell", fake_load)
    target = np.array([0.6, 0.0], dtype=np.float64)
    expected = sorted(
        rows,
        key=lambda i: hyperbolic_distance(target, rows[i][0].astype(np.float64)),
    )[:3]

    got = hji._nearest(target, 3, index, frozenset())
    assert [item_id for item_id, _distance in got] == expected
    for item_id, distance in got:
        exact = hyperbolic_distance(target, rows[item_id][0].astype(np.float64))
        assert abs(distance - exact) < 1e-5


def test_nearest_respects_the_exclude_set(monkeypatch):
    rows = {
        "a": _ball(0.90, 0.00),
        "b": _ball(0.80, 0.10),
        "c": _ball(0.40, 0.40),
    }
    index = _index_from_rows(rows, n_cells=2)

    def fake_load(cell, idx):
        members = idx["cells"][cell]["item_ids"]
        if not members:
            return np.empty((0, idx["dim"]), dtype=np.float32), members
        vecs = np.stack([rows[i][0] for i in members]).astype(np.float64)
        return vecs, members

    monkeypatch.setattr(hji, "_load_cell", fake_load)
    target = np.array([0.6, 0.0], dtype=np.float64)
    got = hji._nearest(target, 3, index, frozenset({"a"}))
    assert "a" not in [item_id for item_id, _distance in got]


def test_hyperbolic_nearest_returns_none_when_not_built():
    hji.reset_hyperbolic_index()
    assert hji.hyperbolic_nearest(np.array([0.5, 0.0]), 3) is None


class _FakeConn:
    def __init__(self, blobs=None, reads=None):
        self._blobs = blobs if blobs is not None else {}
        self._reads = reads if reads is not None else []

    def commit(self):
        pass

    def rollback(self):
        pass

    def cursor(self):
        return _FakeCursor(self._blobs, self._reads)


class _FakeCursor:
    def __init__(self, blobs=None, reads=None):
        self._blobs = blobs if blobs is not None else {}
        self._reads = reads if reads is not None else []
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=None):
        self._rows = []
        if "blob_data" in sql and "ANY" in sql and params:
            for name in params[0]:
                self._reads.append(name)
                if name in self._blobs:
                    self._rows.append((name, self._blobs[name]))

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


def test_build_and_load_roundtrip(monkeypatch):
    rows = {
        "a": _ball(0.90, 0.00),
        "b": _ball(0.80, 0.10),
        "c": _ball(0.40, 0.40),
        "d": _ball(0.05, 0.02),
        "e": _ball(-0.30, 0.20),
    }
    stored = {}

    def fake_fetch_all(server_id=None, include_legacy_default=True):
        return dict(rows)

    def fake_store(conn, table, name, blob, max_part_size_mb=None):
        stored[name] = blob

    def fake_load(conn, table, name):
        return stored.get(name)

    monkeypatch.setattr("tasks.hyperbolic_manager.fetch_all_poincare_rows", fake_fetch_all)
    monkeypatch.setattr("tasks.index_build_helpers.store_segmented_blob", fake_store)
    monkeypatch.setattr("tasks.index_build_helpers.load_segmented_blob", fake_load)
    monkeypatch.setattr(hji, "_scan_index_names", lambda: [hji._DEFAULT_SERVER_KEY])

    conn = _FakeConn()
    hji.build_and_store_hyperbolic_index(conn)

    dir_name = hji._dir_name(hji._DEFAULT_SERVER_KEY)
    assert dir_name in stored
    directory = json.loads(gzip.decompress(stored[dir_name]).decode("utf-8"))
    assert directory["version"] == hji._VERSION
    assert sum(cell["count"] for cell in directory["cells"]) == len(rows)
    assert directory["centroids_blob"] in stored

    monkeypatch.setattr("database.get_db", lambda: conn)
    hji.reset_hyperbolic_index()
    assert hji.load_hyperbolic_index() == 1
    index = hji._index_for(None)
    assert index is not None
    assert len(index["cells"]) == len(directory["cells"])
    assert index["centroids"].shape[0] == len(directory["cells"])


def _build_into(monkeypatch, rows, dtype_name):
    stored = {}
    monkeypatch.setattr(config, "IVF_STORAGE_DTYPE", dtype_name)
    monkeypatch.setattr(
        "tasks.hyperbolic_manager.fetch_all_poincare_rows",
        lambda server_id=None, include_legacy_default=True: dict(rows),
    )
    monkeypatch.setattr(
        "tasks.index_build_helpers.store_segmented_blob",
        lambda conn, table, name, blob, max_part_size_mb=None: stored.__setitem__(name, blob),
    )
    monkeypatch.setattr(hji, "_scan_index_names", lambda: [hji._DEFAULT_SERVER_KEY])
    hji.build_and_store_hyperbolic_index(_FakeConn())
    directory = json.loads(
        gzip.decompress(stored[hji._dir_name(hji._DEFAULT_SERVER_KEY)]).decode("utf-8")
    )
    return stored, directory


_FLOAT64_ROWS = {
    "a": (np.array([0.90, 0.00, 0.00], dtype=np.float64), 0.90),
    "b": (np.array([0.40, 0.40, 0.00], dtype=np.float64), 0.5657),
    "c": (np.array([0.05, 0.02, 0.01], dtype=np.float64), 0.0548),
}


@pytest.mark.parametrize(
    "configured, expected_name, expected_elem",
    [("f32", "f32", 4), ("f16", "f16", 2), ("i8", "i8", 1)],
)
def test_bands_are_written_in_the_configured_storage_dtype(
    monkeypatch, configured, expected_name, expected_elem
):
    dim = 3
    stored, directory = _build_into(monkeypatch, _FLOAT64_ROWS, configured)

    assert directory["dtype"] == expected_name
    written = 0
    for cell in directory["cells"]:
        blob = stored.get(cell["blob"])
        if cell["count"] == 0:
            assert blob is None
            continue
        assert len(blob) == cell["count"] * dim * expected_elem
        written += cell["count"]
    assert written == len(_FLOAT64_ROWS)


def test_int8_is_taken_literally_and_not_downgraded_to_f16(monkeypatch):
    monkeypatch.setattr(config, "IVF_STORAGE_DTYPE", "i8")
    assert hji._storage_code() == quant.DTYPE_I8


def test_a_quantized_scan_is_reranked_to_the_exact_ordering(monkeypatch):
    rng = np.random.default_rng(0)
    dim = 24
    directions = rng.standard_normal((300, dim))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    vectors = (directions * (0.95 * rng.random((300, 1)) ** (1.0 / dim))).astype(np.float32)
    rows = {
        f"t{i}": (vectors[i], float(np.linalg.norm(vectors[i].astype(np.float64))))
        for i in range(len(vectors))
    }

    monkeypatch.setattr(config, "EMBEDDING_DIMENSION", dim)
    stored, _directory = _build_into(monkeypatch, rows, "i8")

    monkeypatch.setattr(
        "tasks.index_build_helpers.load_segmented_blob",
        lambda conn, table, name: stored.get(name),
    )
    monkeypatch.setattr(
        "tasks.hyperbolic_manager.fetch_poincare_rows",
        lambda ids: {i: rows[i] for i in ids if i in rows},
    )
    monkeypatch.setattr("database.get_db", lambda: _FakeConn(stored))
    hji.reset_hyperbolic_index()
    assert hji.load_hyperbolic_index() == 1

    query = "t7"
    target = rows[query][0].astype(np.float64)
    ids = [i for i in rows if i != query]
    exact = hyperbolic_distances_to(
        target, np.stack([rows[i][0] for i in ids]).astype(np.float64)
    )
    truth = [ids[i] for i in np.argsort(exact)[:10]]

    got = hji.hyperbolic_nearest(target, 10, exclude={query})
    assert [item_id for item_id, _d in got] == truth
    for (item_id, distance), expected in zip(got, np.sort(exact)[:10]):
        assert distance == pytest.approx(float(expected), rel=1e-5, abs=1e-6)


def test_a_probed_cell_is_read_once_per_query_even_when_the_cache_evicts(monkeypatch):
    rng = np.random.default_rng(3)
    dim = 16
    directions = rng.standard_normal((240, dim))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    vectors = (directions * (0.9 * rng.random((240, 1)) ** (1.0 / dim))).astype(np.float32)
    rows = {
        f"t{i}": (vectors[i], float(np.linalg.norm(vectors[i].astype(np.float64))))
        for i in range(len(vectors))
    }

    monkeypatch.setattr(config, "EMBEDDING_DIMENSION", dim)
    stored, directory = _build_into(monkeypatch, rows, "i8")

    single_reads = []
    monkeypatch.setattr(
        "tasks.index_build_helpers.load_segmented_blob",
        lambda conn, table, name: (single_reads.append(name), stored.get(name))[1],
    )
    monkeypatch.setattr(
        "tasks.hyperbolic_manager.fetch_poincare_rows",
        lambda ids: {i: rows[i] for i in ids if i in rows},
    )
    bulk_reads = []
    monkeypatch.setattr("database.get_db", lambda: _FakeConn(stored, bulk_reads))
    hji.reset_hyperbolic_index()
    assert hji.load_hyperbolic_index() == 1

    monkeypatch.setattr(config, "HYPERBOLIC_INDEX_CACHE_MB", 0)
    hji.reset_hyperbolic_index()
    assert hji.load_hyperbolic_index() == 1

    single_reads.clear()
    bulk_reads.clear()
    got = hji.hyperbolic_nearest(rows["t3"][0].astype(np.float64), 10, exclude={"t3"})

    assert got
    cell_blobs = [cell["blob"] for cell in directory["cells"] if cell["count"]]
    probed = [name for name in bulk_reads if name in cell_blobs]
    assert len(probed) == len(set(probed))
    assert not [name for name in single_reads if name in cell_blobs]


def test_nearest_multi_batches_waypoints_without_losing_candidates(monkeypatch):
    rng = np.random.default_rng(5)
    dim = 16
    directions = rng.standard_normal((400, dim))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    vectors = (directions * (0.9 * rng.random((400, 1)) ** (1.0 / dim))).astype(np.float32)
    rows = {
        f"t{i}": (vectors[i], float(np.linalg.norm(vectors[i].astype(np.float64))))
        for i in range(len(vectors))
    }

    monkeypatch.setattr(config, "EMBEDDING_DIMENSION", dim)
    monkeypatch.setattr(config, "IVF_NPROBE", 6)
    stored, _directory = _build_into(monkeypatch, rows, "i8")
    monkeypatch.setattr(
        "tasks.index_build_helpers.load_segmented_blob",
        lambda conn, table, name: stored.get(name),
    )
    monkeypatch.setattr("database.get_db", lambda: _FakeConn(stored))
    hji.reset_hyperbolic_index()
    assert hji.load_hyperbolic_index() == 1

    index = hji._index_for(None)
    waypoints = np.stack([rows[f"t{i}"][0] for i in (3, 40, 111, 250, 399)]).astype(np.float64)
    exclude = frozenset({"t3", "t399"})

    keep = hji._scan_width(7, index["code"])
    reference = {}
    for point in waypoints:
        for item_id, _d in hji._nearest(point, keep, index, exclude):
            reference.setdefault(item_id, None)

    batched = hji.hyperbolic_nearest_multi(waypoints, 7, exclude=exclude)

    assert set(reference) <= set(batched)
    assert not set(batched) & exclude
    assert len(batched) == len(set(batched))


def test_nearest_multi_reads_each_probed_cell_once_for_all_waypoints(monkeypatch):
    rng = np.random.default_rng(8)
    dim = 12
    directions = rng.standard_normal((300, dim))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    vectors = (directions * (0.85 * rng.random((300, 1)) ** (1.0 / dim))).astype(np.float32)
    rows = {
        f"t{i}": (vectors[i], float(np.linalg.norm(vectors[i].astype(np.float64))))
        for i in range(len(vectors))
    }

    monkeypatch.setattr(config, "EMBEDDING_DIMENSION", dim)
    monkeypatch.setattr(config, "IVF_NPROBE", 4)
    stored, directory = _build_into(monkeypatch, rows, "i8")

    single_reads = []
    monkeypatch.setattr(
        "tasks.index_build_helpers.load_segmented_blob",
        lambda conn, table, name: (single_reads.append(name), stored.get(name))[1],
    )
    bulk_reads = []
    monkeypatch.setattr("database.get_db", lambda: _FakeConn(stored, bulk_reads))
    monkeypatch.setattr(config, "HYPERBOLIC_INDEX_CACHE_MB", 0)
    hji.reset_hyperbolic_index()
    assert hji.load_hyperbolic_index() == 1

    single_reads.clear()
    bulk_reads.clear()
    waypoints = np.stack([rows[f"t{i}"][0] for i in range(0, 300, 10)]).astype(np.float64)
    assert hji.hyperbolic_nearest_multi(waypoints, 5)

    cell_blobs = {cell["blob"] for cell in directory["cells"] if cell["count"]}
    probed = [name for name in bulk_reads if name in cell_blobs]
    assert len(probed) == len(set(probed))
    assert not [name for name in single_reads if name in cell_blobs]


def test_multi_scan_width_is_wider_than_the_single_query_one():
    for k in (20, 60, 200):
        assert hji._multi_scan_width(k) > hji._scan_width(k, quant.DTYPE_I8)
        assert hji._multi_scan_width(k) >= k


def test_multi_scan_width_does_not_shrink_for_unquantized_storage():
    for k in (20, 60, 200):
        assert hji._multi_scan_width(k) > hji._scan_width(k, quant.DTYPE_F32)
        assert hji._multi_scan_width(k) > k
    assert hji._scan_width(60, quant.DTYPE_F32) == 60


def test_nearest_multi_pool_is_wider_than_a_single_query_top_k(monkeypatch):
    rng = np.random.default_rng(12)
    dim = 16
    directions = rng.standard_normal((600, dim))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    vectors = (directions * (0.9 * rng.random((600, 1)) ** (1.0 / dim))).astype(np.float32)
    rows = {
        f"t{i}": (vectors[i], float(np.linalg.norm(vectors[i].astype(np.float64))))
        for i in range(len(vectors))
    }

    monkeypatch.setattr(config, "EMBEDDING_DIMENSION", dim)
    monkeypatch.setattr(config, "IVF_NPROBE", 8)
    stored, _directory = _build_into(monkeypatch, rows, "i8")
    monkeypatch.setattr(
        "tasks.index_build_helpers.load_segmented_blob",
        lambda conn, table, name: stored.get(name),
    )
    monkeypatch.setattr("database.get_db", lambda: _FakeConn(stored))
    hji.reset_hyperbolic_index()
    assert hji.load_hyperbolic_index() == 1

    index = hji._index_for(None)
    waypoints = np.stack([rows[f"t{i}"][0] for i in (5, 6, 7, 8, 9)]).astype(np.float64)

    narrow = {}
    for point in waypoints:
        for item_id, _d in hji._nearest(point, hji._scan_width(10, index["code"]), index, frozenset()):
            narrow.setdefault(item_id, None)

    wide = hji.hyperbolic_nearest_multi(waypoints, 10)
    assert set(narrow) <= set(wide)
    assert len(wide) > len(narrow)


def _install_minimal_index(monkeypatch, cells, dim=8):
    """Wires _INDEX_CACHE directly with hand-built cells, bypassing storage.

    Used for tests that need precise control over which item lands in which
    cell (availability starvation, index_for fallback) rather than letting
    poincare_kmeans decide the partition.
    """
    from tasks.hyperbolic_geometry import clip_into_ball

    all_ids = [iid for _vecs, ids in cells for iid in ids]
    centroids = clip_into_ball(np.zeros((len(cells), dim), dtype=np.float32))
    cell_meta = []
    cache = {}
    for i, (vecs, ids) in enumerate(cells):
        stored = quant.encode_vectors(np.asarray(vecs, dtype=np.float32), quant.DTYPE_I8)
        cell_meta.append({"blob": f"cell_{i}", "count": len(ids), "item_ids": list(ids)})
        cache[i] = (stored, list(ids))
    index = {
        "server_key": hji._DEFAULT_SERVER_KEY,
        "dim": dim,
        "code": quant.DTYPE_I8,
        "centroids": centroids.astype(np.float32),
        "centroid_norms2": np.sum(centroids * centroids, axis=1),
        "cells": cell_meta,
        "item_ids": all_ids,
        "has_canonical": False,
    }
    monkeypatch.setattr(hji, "_load_cell", lambda cell, idx: cache[int(cell)])
    monkeypatch.setattr(hji, "_prefetch_cells", lambda probe, idx: {})
    hji._INDEX_CACHE["servers"] = {hji._DEFAULT_SERVER_KEY: index}
    hji._INDEX_CACHE["loaded"] = True
    return index


def test_nearest_multi_does_not_starve_when_the_nearest_candidates_are_unavailable(monkeypatch):
    rng = np.random.default_rng(30)
    dim = 8
    near = clip_into_ball(rng.standard_normal((400, dim)) * 0.02)
    far_but_available = clip_into_ball(
        np.tile(np.full(dim, 0.3), (5, 1)) + rng.standard_normal((5, dim)) * 0.01
    )
    other_ids = [f"other_{i}" for i in range(400)]
    avail_ids = [f"avail_{i}" for i in range(5)]
    _install_minimal_index(
        monkeypatch, [(np.concatenate([near, far_but_available]), other_ids + avail_ids)], dim=dim
    )
    monkeypatch.setattr(config, "IVF_NPROBE", 10)
    monkeypatch.setattr(hji, "_server_available", lambda idx, server_id: frozenset(avail_ids))

    query = clip_into_ball(np.zeros((1, dim), dtype=np.float32))
    got = hji.hyperbolic_nearest_multi(query, 5, server_id="scoped")

    assert set(got) == set(avail_ids)


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("mode, verdict", [("vocals_only", 2), ("instrumental_only", 1)])
def test_vocal_filter_applies_before_cell_probing_and_ranking(monkeypatch, multi, mode, verdict):
    from tasks import instrumental_manager as vocals

    ids = ["elsewhere", "seed", *map(str, range(100)), "match"]
    vectors = np.zeros((len(ids), 8), dtype=np.float32)
    vectors[2:, 0] = 0.1
    vectors[-1, 0] = 0.3
    index = _install_minimal_index(monkeypatch, [(vectors[:2], ids[:2]), (vectors[2:], ids[2:])])
    index["centroids"][1, 0] = 0.1
    monkeypatch.setattr(config, "IVF_NPROBE", 1)
    monkeypatch.setattr(config, "CLAP_ENABLED", True)
    monkeypatch.setattr(config, "LYRICS_ENABLED", True)
    monkeypatch.setattr(hji, "_server_ids", lambda *_: frozenset(ids[1:]))
    kinds = np.zeros(len(ids), dtype=np.int8)
    kinds[[0, 1, -1]] = verdict
    monkeypatch.setattr(vocals, "_map", vocals._VocalMap(ids, {i: p for p, i in enumerate(ids)}, kinds))
    monkeypatch.setattr("tasks.hyperbolic_manager.fetch_poincare_rows", lambda _: {"match": (vectors[-1], 0.3)})
    with vocals.use_mode(mode):
        if multi:
            assert hji.hyperbolic_nearest_multi(vectors[:1], 1, exclude={"seed"}) == ["match"]
        else:
            assert [i for i, _ in hji.hyperbolic_nearest(vectors[0], 1, exclude={"seed"})] == ["match"]


def test_nearest_multi_still_honours_exclude_after_the_availability_filter(monkeypatch):
    rng = np.random.default_rng(31)
    dim = 8
    vecs = clip_into_ball(rng.standard_normal((20, dim)) * 0.05)
    ids = [f"t{i}" for i in range(20)]
    _install_minimal_index(monkeypatch, [(vecs, ids)], dim=dim)
    monkeypatch.setattr(config, "IVF_NPROBE", 10)
    monkeypatch.setattr(hji, "_server_available", lambda idx, server_id: None)

    query = vecs[0:1]
    got = hji.hyperbolic_nearest_multi(query, 5, exclude={"t0"})

    assert "t0" not in got


def test_index_for_falls_back_to_the_union_index_for_an_unknown_server():
    hji._INDEX_CACHE["servers"] = {hji._DEFAULT_SERVER_KEY: {"marker": "union"}}
    assert hji._index_for("some-secondary-server-id") == {"marker": "union"}
    assert hji._index_for(None) == {"marker": "union"}


def test_mask_unneeded_skips_the_query_for_a_single_default_server_with_no_canonical_ids(monkeypatch):
    from tasks.mediaserver import registry

    monkeypatch.setattr(registry, "get_default_server_id", lambda: "srv1")
    monkeypatch.setattr(registry, "has_secondary_servers", lambda: False)
    index = {"has_canonical": False}
    assert hji._mask_unneeded(index, "srv1") is True


def test_mask_needed_once_the_catalogue_has_canonical_ids_or_a_second_server(monkeypatch):
    from tasks.mediaserver import registry

    monkeypatch.setattr(registry, "get_default_server_id", lambda: "srv1")
    monkeypatch.setattr(registry, "has_secondary_servers", lambda: False)
    assert hji._mask_unneeded({"has_canonical": True}, "srv1") is False

    monkeypatch.setattr(registry, "has_secondary_servers", lambda: True)
    assert hji._mask_unneeded({"has_canonical": False}, "srv1") is False


def test_build_and_store_writes_one_union_index_and_sweeps_legacy_names(monkeypatch):
    rows = {
        "a": _ball(0.90, 0.00),
        "b": _ball(0.40, 0.40),
        "c": _ball(0.05, 0.02),
    }
    deleted = []
    monkeypatch.setattr(
        "tasks.hyperbolic_manager.fetch_all_poincare_rows",
        lambda server_id=None, include_legacy_default=True: dict(rows),
    )
    monkeypatch.setattr(
        "tasks.index_build_helpers.store_segmented_blob",
        lambda conn, table, name, blob, max_part_size_mb=None: None,
    )
    monkeypatch.setattr(hji, "_scan_index_names", lambda: [hji._DEFAULT_SERVER_KEY, "srv1", "srv2"])
    monkeypatch.setattr(hji, "_delete_index", lambda conn, key: deleted.append(key))

    hji.build_and_store_hyperbolic_index(_FakeConn())

    assert set(deleted) == {hji._DEFAULT_SERVER_KEY, "srv1", "srv2"}


def _window_cell(rng, dim, count, radius, direction, jitter):
    points = direction[None, :] + rng.standard_normal((count, dim)) * jitter
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    return (points * radius).astype(np.float32)


def test_the_radius_window_is_applied_before_the_top_k(monkeypatch):
    rng = np.random.default_rng(40)
    dim = 8
    axis = np.zeros(dim)
    axis[0] = 1.0
    outer = _window_cell(rng, dim, 60, 0.45, axis, 0.05)
    inner = _window_cell(rng, dim, 5, 0.2, -axis, 0.5)
    outer_ids = [f"outer_{i}" for i in range(60)]
    inner_ids = [f"inner_{i}" for i in range(5)]
    index = _install_minimal_index(
        monkeypatch, [(np.concatenate([outer, inner]), outer_ids + inner_ids)], dim=dim
    )
    query = (axis * 0.4).astype(np.float32)

    unwindowed = hji._nearest(query, 5, index, frozenset())
    windowed = hji._nearest(query, 5, index, frozenset(), None, (0.4, True))

    assert {item_id for item_id, _d in unwindowed} <= set(outer_ids)
    assert {item_id for item_id, _d in windowed} == set(inner_ids)


def test_the_window_rerank_drops_the_quantization_slack_band_on_the_exact_radius(monkeypatch):
    rng = np.random.default_rng(41)
    dim = 8
    axis = np.zeros(dim)
    axis[0] = 1.0
    band = _window_cell(rng, dim, 3, 0.41, axis, 0.01)
    inner = _window_cell(rng, dim, 4, 0.2, axis, 0.3)
    ids = [f"band_{i}" for i in range(3)] + [f"inner_{i}" for i in range(4)]
    vectors = np.concatenate([band, inner])
    rows = {
        iid: (vec, float(np.linalg.norm(vec.astype(np.float64)))) for iid, vec in zip(ids, vectors)
    }
    index = _install_minimal_index(monkeypatch, [(vectors, ids)], dim=dim)
    monkeypatch.setattr(hji, "_server_available", lambda idx, server_id: None)
    monkeypatch.setattr(
        "tasks.hyperbolic_manager.fetch_poincare_rows",
        lambda wanted: {i: rows[i] for i in wanted if i in rows},
    )
    query = (axis * 0.4).astype(np.float32)

    scanned = hji._nearest(query, 7, index, frozenset(), None, (0.4, True))
    got = hji.hyperbolic_nearest(query, 7, radius_window=(0.4, True))

    assert {item_id for item_id, _d in scanned} >= {"band_0", "band_1", "band_2"}
    assert [item_id for item_id, _d in got] and all(i.startswith("inner_") for i, _d in got)
    assert len(got) == 4


def test_roots_and_niche_return_the_exact_nearest_songs_inside_the_window(monkeypatch):
    import tasks.hyperbolic_manager as hm

    rng = np.random.default_rng(42)
    dim = 16
    count = 3000
    directions = rng.standard_normal((count, dim))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    radii = rng.uniform(0.05, 0.95, (count, 1))
    vectors = (directions * radii).astype(np.float32)
    rows = {
        f"t{i}": (vectors[i], float(np.linalg.norm(vectors[i].astype(np.float64))))
        for i in range(count)
    }

    monkeypatch.setattr(config, "EMBEDDING_DIMENSION", dim)
    monkeypatch.setattr(config, "HYPERBOLIC_RADIAL_SPREAD", 0.15)
    stored, _directory = _build_into(monkeypatch, rows, "i8")
    monkeypatch.setattr(
        "tasks.index_build_helpers.load_segmented_blob",
        lambda conn, table, name: stored.get(name),
    )
    monkeypatch.setattr("database.get_db", lambda: _FakeConn(stored))
    monkeypatch.setattr(hm, "_fetch_poincare_rows", lambda ids: {i: rows[i] for i in ids if i in rows})
    monkeypatch.setattr(hm, "_deduplicate_and_cap_results", lambda results, vector_map=None: results)
    hji.reset_hyperbolic_index()
    assert hji.load_hyperbolic_index() == 1

    ids = list(rows)
    all_vecs = np.stack([rows[i][0] for i in ids]).astype(np.float64)
    all_radii = np.array([rows[i][1] for i in ids])
    for seed in ("t3", "t77", "t512", "t1400", "t2999"):
        seed_vec, seed_radius = rows[seed]
        distances = hyperbolic_distances_to(seed_vec.astype(np.float64), all_vecs)
        for mode in ("roots", "niche"):
            if mode == "roots":
                bound = seed_radius * 0.85
                eligible = all_radii < bound
            else:
                bound = seed_radius + (1.0 - seed_radius) * 0.15
                eligible = all_radii > bound
            eligible &= np.array([i != seed for i in ids])
            if eligible.sum() < 10:
                continue
            candidates = np.nonzero(eligible)[0]
            truth = [ids[c] for c in candidates[np.argsort(distances[candidates])[:10]]]
            got = hm.hyperbolic_similar(seed, mode=mode, limit=10)
            assert [r["item_id"] for r in got] == truth, (seed, mode)


def test_the_index_partition_takes_the_random_init_einstein_fast_path(monkeypatch):
    import tasks.hyperbolic_geometry as geometry

    def _forbidden(*args, **kwargs):
        raise AssertionError("the index build must not run k-means++ or the Karcher mean")

    monkeypatch.setattr(geometry, "_kmeans_plus_plus", _forbidden)
    monkeypatch.setattr(geometry, "karcher_mean", _forbidden)
    rng = np.random.default_rng(43)
    dim = 12
    directions = rng.standard_normal((900, dim))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    vectors = (directions * (0.9 * rng.random((900, 1)) ** (1.0 / dim))).astype(np.float32)

    centroids, assigned = hji._partition_into_cells(vectors)

    assert centroids.shape == (hji._cell_count(900), dim)
    assert assigned.shape == (900,)
    assert int(assigned.min()) >= 0 and int(assigned.max()) < centroids.shape[0]
    assert float(np.linalg.norm(centroids, axis=1).max()) < 1.0


def test_each_build_names_its_cells_so_an_old_directory_never_reads_a_new_build():
    first = hji._cell_name("default", 7, "aaa111")
    second = hji._cell_name("default", 7, "bbb222")
    assert first != second
    prefix = hji._scoped_name(hji._CELL_PREFIX, "default")
    assert first.startswith(prefix) and second.startswith(prefix)


def test_a_cell_that_no_longer_matches_the_loaded_directory_is_refused_and_reloads(monkeypatch):
    import database
    import tasks.index_build_helpers as helpers

    dim = 4
    stored = np.zeros((3, dim), dtype=np.float32).tobytes()
    monkeypatch.setattr(database, "get_db", lambda: None)
    monkeypatch.setattr(helpers, "load_segmented_blob", lambda conn, table, name: stored)
    index = {
        "server_key": "default",
        "dim": dim,
        "code": quant.DTYPE_F32,
        "cells": [{"blob": "old-cell", "count": 2, "item_ids": ["a", "b"]}],
    }
    hji._clear_cell_cache()
    monkeypatch.setitem(hji._INDEX_CACHE, "loaded", True)

    vectors, item_ids = hji._load_cell(0, index)

    assert vectors.shape[0] == 0 and item_ids == []
    assert ("default", 0) not in hji._CELL_CACHE
    assert hji._INDEX_CACHE["loaded"] is False
