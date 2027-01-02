# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Track eligibility for interactive searches and saved radios.

Main Features:
* Instrumental: no lyrics found and the DCLAP2 "singing" cosine at most 0.24
  for MusiCNN-tagged or instrumental-titled tracks, at most 0.23 otherwise.
  The instrumental tag counts from TAG_PRESENT_SCORE.
* Vocals: lyrics found, no instrumental tag or title, "singing" above 0.24.
  A verdict needs the MusiCNN tags, the lyrics rows and the DCLAP vector.
* The fixed DCLAP text vector ships with the app, so a filter never loads an
  encoder or reads audio.
* The instrumental map holds one verdict byte per song of the audio index, in
  the index's own order. The audio index build writes it in the same
  transaction, only when CLAP and lyrics analysis are enabled, and stores it
  next to the index in Postgres; every load of the audio index loads it too,
  so the two never drift apart: a digest of the song order must match the
  loaded index. A failed map build keeps the new index and drops the old map;
  a map that cannot be read or built never takes the audio index down with it.
* Only and Exclude read the loaded map and are refused, with the reason, while
  there is none; Mixed never reads it.
* default_mode is INSTRUMENTAL_FILTER_DEFAULT, or Mixed while CLAP or lyrics
  analysis is off: the switch's start on every page and the scheduled mode.
"""

import hashlib
import logging
import re
from contextlib import contextmanager
from itertools import islice
from contextvars import ContextVar
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from flask import has_request_context, request

import config

logger = logging.getLogger(__name__)

MIXED = 'mixed'
INSTRUMENTAL = 'instrumental_only'
VOCALS = 'vocals_only'
MODES = (MIXED, INSTRUMENTAL, VOCALS)
PROMPTS = ('singing',)
SILENT_SINGING = 0.24
UNLABELLED_SILENT_SINGING = 0.23
LYRICS_AXES = 27
_EDITION = re.compile(r'(\(instrumental\)|\[instrumental\]| - instrumental)$', re.I)
_CONFLICT = re.compile(r'\b(instrumentals?|karaoke)\b', re.I)
_BATCH = 512
_NEITHER, _SILENT, _SUNG = 0, 1, 2
_MAP_HEADER = b'AMV1'
_DIGEST_SIZE = 32
_KIND = {INSTRUMENTAL: _SILENT, VOCALS: _SUNG}
_job_filter = ContextVar('vocal_filter', default=None)
_map = None


def validate_mode(mode):
    if mode not in MODES:
        raise ValueError('vocal_mode must be mixed, instrumental_only or vocals_only')
    return mode


@lru_cache(maxsize=1)
def _text_vectors():
    with np.load(Path(__file__).with_name('vocal_prompts.npz'), allow_pickle=False) as data:
        vectors = data['vectors']
        if tuple(data['prompts']) != PROMPTS or vectors.shape != (len(PROMPTS), config.CLAP_EMBEDDING_DIMENSION):
            raise ValueError('Incompatible DCLAP vocal prompts')
        return vectors


def _vector(blob, dim):
    if blob is None or len(blob) != dim * 4:
        return None
    vector = np.frombuffer(blob, dtype=np.float32)
    if not np.isfinite(vector).all():
        return None
    norm = np.linalg.norm(vector)
    return vector if np.isfinite(norm) and norm > 1e-9 else None


@lru_cache(maxsize=1)
def _no_lyrics_embedding():
    return np.asarray(config.LYRICS_INSTRUMENTAL_EMBEDDING, dtype=np.float32).tobytes()


@lru_cache(maxsize=1)
def no_lyrics_axes():
    return np.full(LYRICS_AXES, config.LYRICS_INSTRUMENTAL_AXIS_FILL, dtype=np.float32).tobytes()


def _lyrics_state(sentinel, size, axis):
    axes = _vector(axis, LYRICS_AXES)
    if size != config.LYRICS_EMBEDDING_DIMENSION * 4 or axes is None:
        return None
    if sentinel and np.all(axes == np.float32(config.LYRICS_INSTRUMENTAL_AXIS_FILL)):
        return False
    if not sentinel and np.ptp(axes) > 1e-6:
        return True
    return None


def _tags(moods):
    tags = {}
    for entry in (moods or '').split(','):
        name, _, raw = entry.partition(':')
        try:
            score = float(raw)
        except ValueError:
            continue
        if 0 < score <= 1:
            tags[name.strip().lower()] = score
    return tags


def _singing_limit(tagged, title):
    if tagged or _EDITION.search(title):
        return SILENT_SINGING
    return UNLABELLED_SILENT_SINGING


def _judge(rows):
    from .commons import TAG_PRESENT_SCORE

    candidates = []
    vectors = []
    for item_id, title, moods, sentinel, size, axis, audio in rows:
        lyrics = _lyrics_state(sentinel, size, axis)
        title = (title or '').strip()
        tags = _tags(moods)
        if lyrics is None or not title or not tags:
            continue
        tagged = tags.get('instrumental', 0.0) >= TAG_PRESENT_SCORE
        if not lyrics:
            kind, limit = _SILENT, _singing_limit(tagged, title)
        elif not tagged and not _CONFLICT.search(title):
            kind, limit = _SUNG, SILENT_SINGING
        else:
            continue
        vector = _vector(audio, config.CLAP_EMBEDDING_DIMENSION)
        if vector is not None:
            candidates.append((item_id, kind, limit))
            vectors.append(vector)
    if not vectors:
        return {}
    matrix = np.stack(vectors)
    singing = (matrix / np.linalg.norm(matrix, axis=1, keepdims=True)) @ _text_vectors()[0]
    return {
        item_id: kind
        for (item_id, kind, limit), value in zip(candidates, singing)
        if (value <= limit if kind == _SILENT else value > limit)
    }


_EVIDENCE = """
    SELECT s.item_id, s.title, s.mood_vector, l.embedding = %s,
           octet_length(l.embedding), l.axis_vector, c.embedding
    FROM score s JOIN lyrics_embedding l USING (item_id)
    JOIN clap_embedding c USING (item_id)
"""
_DELETE_MAP = "DELETE FROM ivf_dir WHERE name = %s OR name LIKE %s ESCAPE E'\\\\'"


def _map_name():
    return f'{config.INDEX_NAME}__vocal_map'


def missing_inputs():
    switches = (('CLAP', config.CLAP_ENABLED), ('lyrics', config.LYRICS_ENABLED))
    return [name for name, enabled in switches if not enabled]


def default_mode():
    if missing_inputs():
        return MIXED
    mode = str(config.INSTRUMENTAL_FILTER_DEFAULT or '').strip().lower()
    if mode not in MODES:
        logger.error(
            "INSTRUMENTAL_FILTER_DEFAULT %r is not mixed, instrumental_only or vocals_only; Mixed is used.", mode,
        )
        return MIXED
    return mode


def _judge_library(db_conn, item_ids):
    positions = {item_id: position for position, item_id in enumerate(item_ids)}
    kinds = np.zeros(len(item_ids), dtype=np.int8)
    _text_vectors()
    with db_conn.cursor(name='instrumental_map_evidence') as cur:
        cur.itersize = _BATCH
        cur.execute(_EVIDENCE, (_no_lyrics_embedding(),))
        while True:
            rows = cur.fetchmany(_BATCH)
            if not rows:
                break
            for item_id, kind in _judge(rows).items():
                position = positions.get(item_id)
                if position is not None:
                    kinds[position] = kind
    return kinds


def _order_digest(item_ids):
    digest = hashlib.sha256()
    ids = iter(item_ids)
    separator = ''
    while chunk := list(islice(ids, 8192)):
        digest.update((separator + '\n'.join(map(str, chunk))).encode('utf-8'))
        separator = '\n'
    return digest.digest()


def _delete_map(cur):
    from .index_build_helpers import segment_like_pattern

    name = _map_name()
    cur.execute(_DELETE_MAP, (name, segment_like_pattern(name)))


def store_map(db_conn, item_ids):
    from error import error_manager
    from error.error_dictionary import ERR_INSTRUMENTAL_FILTER_UNAVAILABLE

    from .index_build_helpers import store_segmented_blob
    from .paged_ivf import IVF_DIR_TABLE

    with db_conn.cursor() as cur:
        cur.execute("SAVEPOINT instrumental_map")
        try:
            missing = missing_inputs()
            kinds = None if missing else _judge_library(db_conn, item_ids)
            if kinds is None or not kinds.any():
                _delete_map(cur)
                logger.warning(
                    "Instrumental map not built, so the instrumental filter stays off: %s.",
                    f"{' and '.join(missing)} analysis is disabled" if missing
                    else "no song has MusiCNN tags, lyrics and a DCLAP vector yet",
                )
            else:
                store_segmented_blob(
                    db_conn, IVF_DIR_TABLE, _map_name(), _MAP_HEADER + _order_digest(item_ids) + kinds.tobytes(),
                )
                logger.info(
                    "Instrumental map stored with the audio index: %d instrumental and %d vocal songs of %d.",
                    int(np.count_nonzero(kinds == _SILENT)), int(np.count_nonzero(kinds == _SUNG)), kinds.size,
                )
            cur.execute("RELEASE SAVEPOINT instrumental_map")
        except Exception as exc:
            cur.execute("ROLLBACK TO SAVEPOINT instrumental_map")
            try:
                _delete_map(cur)
            except Exception:
                cur.execute("ROLLBACK TO SAVEPOINT instrumental_map")
                logger.exception("Could not delete the old instrumental map; its song order digest keeps it off.")
            error_manager.record(
                error_manager.classify(exc, ERR_INSTRUMENTAL_FILTER_UNAVAILABLE),
                f"Instrumental map build failed, the filter stays off until the next index build: {exc}",
                exc=exc, logger=logger,
            )


class _VocalMap:
    def __init__(self, id_map, reverse_id_map, kinds, generation=None):
        self.generation = generation
        self._ids = id_map
        self._positions = reverse_id_map
        self._kinds = kinds
        self.instrumentals = frozenset(id_map[int(p)] for p in np.flatnonzero(kinds == _SILENT))

    @cached_property
    def vocals(self):
        return frozenset(self._ids[int(p)] for p in np.flatnonzero(self._kinds == _SUNG))

    def kind(self, item_id):
        position = self._positions.get(item_id)
        return _NEITHER if position is None else int(self._kinds[position])

    def audio_mask(self, mode):
        return self._kinds == _KIND[mode]


def _read_blob(db_conn):
    from .index_build_helpers import load_segmented_blob
    from .paged_ivf import IVF_DIR_TABLE

    guarded = getattr(db_conn, 'autocommit', False) is False
    if not guarded:
        return load_segmented_blob(db_conn, IVF_DIR_TABLE, _map_name())
    with db_conn.cursor() as cur:
        cur.execute("SAVEPOINT instrumental_map_read")
        try:
            blob = load_segmented_blob(db_conn, IVF_DIR_TABLE, _map_name())
        except Exception:
            cur.execute("ROLLBACK TO SAVEPOINT instrumental_map_read")
            raise
        cur.execute("RELEASE SAVEPOINT instrumental_map_read")
    return blob


def _read_map(db_conn, id_map, reverse_id_map, generation):
    blob = _read_blob(db_conn)
    if not blob:
        logger.warning("No instrumental map next to the audio index; the next analysis builds it.")
        return None
    kinds, digest = blob, None
    if bytes(blob[:len(_MAP_HEADER)]) == _MAP_HEADER:
        start = len(_MAP_HEADER) + _DIGEST_SIZE
        digest, kinds = bytes(blob[len(_MAP_HEADER):start]), blob[start:]
    if len(kinds) != len(id_map):
        logger.error(
            "The instrumental map covers %d songs but the audio index %d; it stays off until the next index build.",
            len(kinds), len(id_map),
        )
        return None
    if digest is not None and digest != _order_digest(id_map[i] for i in range(len(id_map))):
        logger.error(
            "The instrumental map belongs to another build of the audio index; "
            "it stays off until the index and its map are loaded together again."
        )
        return None
    loaded = _VocalMap(id_map, reverse_id_map, np.frombuffer(kinds, dtype=np.int8), generation)
    logger.info("Instrumental map loaded: %d instrumental songs of %d.", len(loaded.instrumentals), len(kinds))
    return loaded


def load_map(db_conn, id_map, reverse_id_map, *, generation=None):
    global _map
    missing = missing_inputs()
    if missing:
        logger.info("Instrumental filter off: %s analysis is disabled.", ' and '.join(missing))
        _map = None
        return
    try:
        _map = _read_map(db_conn, id_map, reverse_id_map, generation)
    except Exception:
        _map = None
        logger.exception("Could not load the instrumental map; the instrumental filter stays off and Mixed search is unaffected.")


def drop_map():
    global _map
    _map = None


def _loaded_map():
    if _map is None:
        from .ivf_manager import ensure_ivf_index_loaded

        ensure_ivf_index_loaded()
    return _map


def _reason(loaded):
    missing = missing_inputs()
    if missing:
        return f"Enable {' and '.join(missing)} analysis, then run an analysis to build the instrumental map."
    if loaded is None:
        return "Run an analysis to build the instrumental map."
    return None


def unavailable_reason():
    return _reason(_loaded_map())


def _vocal_map():
    loaded = _loaded_map()
    reason = _reason(loaded)
    if reason:
        raise RuntimeError(reason)
    return loaded


def _classify(ids, mode):
    loaded = _vocal_map()
    wanted = _KIND[mode]
    return {item_id for item_id in ids if loaded.kind(item_id) == wanted}


class VocalFilter:
    def __init__(self, mode):
        self.mode = validate_mode(mode)
        self._masks = {}

    @cached_property
    def instrumentals(self):
        return _vocal_map().instrumentals

    @property
    def matching_ids(self):
        if self.mode == MIXED:
            return None
        return self.instrumentals if self.mode == INSTRUMENTAL else _vocal_map().vocals

    def eligible(self, ids):
        if self.mode == INSTRUMENTAL:
            return self.instrumentals.intersection(ids)
        if self.mode == MIXED:
            return set(ids)
        return _classify(ids, VOCALS)

    def _mask_values(self, ids):
        if self.mode == INSTRUMENTAL:
            allowed = self.instrumentals
            yield from (i in allowed for i in ids)
            return
        for start in range(0, len(ids), _BATCH):
            block = ids[start:start + _BATCH]
            allowed = self.eligible(block)
            yield from (i in allowed for i in block)

    def mask(self, ids, server_mask, generation):
        if self.mode == MIXED:
            return server_mask
        if generation not in self._masks:
            loaded = _vocal_map()
            if generation is not None and generation == loaded.generation:
                self._masks[generation] = loaded.audio_mask(self.mode)
            else:
                self._masks[generation] = np.fromiter(self._mask_values(ids), dtype=bool, count=len(ids))
        mask = self._masks[generation]
        return mask if server_mask is None else mask & server_mask


_MIXED_FILTER = VocalFilter(MIXED)


def bind_request(mode):
    request.environ['audiomuse.vocal_filter'] = VocalFilter(mode)


def current():
    job = _job_filter.get()
    if job is not None:
        return job
    if has_request_context():
        return request.environ.get('audiomuse.vocal_filter', _MIXED_FILTER)
    return _MIXED_FILTER


@contextmanager
def use_mode(mode):
    token = _job_filter.set(VocalFilter(mode))
    try:
        yield
    finally:
        _job_filter.reset(token)


def filter_rows(rows, id_key='item_id'):
    selection = current()
    if not rows or selection.mode == MIXED:
        return rows
    allowed = selection.eligible([row[id_key] for row in rows if row.get(id_key)])
    return [row for row in rows if row.get(id_key) in allowed]


def playlist_ids(ids, mode=None):
    mode = current().mode if mode is None else validate_mode(mode)
    if mode == MIXED:
        return ids
    allowed = _classify(list(dict.fromkeys(ids)), mode)
    return [i for i in ids if i in allowed]
