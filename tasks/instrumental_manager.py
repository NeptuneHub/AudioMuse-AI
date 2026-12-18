# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Track eligibility for interactive searches and saved radios.

Main Features:
* Instrumental: no lyrics found and the DCLAP "singing" cosine at most 0.05
  for MusiCNN-tagged or instrumental-titled tracks, at most 0.0 otherwise.
* Vocals: lyrics found, no instrumental tag or title, "singing" above 0.05.
* The fixed DCLAP text vector ships with the app, so a filter never loads an
  encoder, reads audio or changes an index. Verdicts are reused per row revision.
"""

import re
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from flask import has_request_context, request

import config

MIXED = 'mixed'
INSTRUMENTAL = 'instrumental_only'
VOCALS = 'vocals_only'
MODES = (MIXED, INSTRUMENTAL, VOCALS)
PROMPTS = ('singing',)
SILENT_SINGING = 0.05
UNLABELLED_SILENT_SINGING = 0.0
_EDITION = re.compile(r'(\(instrumental\)|\[instrumental\]| - instrumental)$', re.I)
_CONFLICT = re.compile(r'\b(instrumentals?|karaoke)\b', re.I)
_BATCH = 512
_job_filter = ContextVar('vocal_filter', default=None)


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
def _axis_dimension():
    from lyrics.lyrics_transcriber import axis_columns

    return len(axis_columns())


@lru_cache(maxsize=1)
def _no_lyrics_axes():
    return np.full(_axis_dimension(), config.LYRICS_INSTRUMENTAL_AXIS_FILL, dtype=np.float32).tobytes()


def _lyrics_state(embedding, axis):
    vector = _vector(embedding, config.LYRICS_EMBEDDING_DIMENSION)
    axes = _vector(axis, _axis_dimension())
    if vector is None or axes is None:
        return None
    sentinel = np.array_equal(vector, config.LYRICS_INSTRUMENTAL_EMBEDDING)
    if sentinel and np.all(axes == np.float32(config.LYRICS_INSTRUMENTAL_AXIS_FILL)):
        return False
    if not sentinel and np.ptp(axes) > 1e-6:
        return True
    return None


def _tags(moods):
    tags = set()
    for entry in (moods or '').split(','):
        name, _, raw = entry.partition(':')
        try:
            if 0 < float(raw) <= 1:
                tags.add(name.strip().lower())
        except ValueError:
            continue
    return tags


def _singing_limit(tagged, title):
    if tagged or _EDITION.search(title):
        return SILENT_SINGING
    return UNLABELLED_SILENT_SINGING


def _eligible_rows(rows, mode):
    candidates = []
    limits = []
    vectors = []
    for item_id, title, moods, embedding, axis, audio in rows:
        lyrics = _lyrics_state(embedding, axis)
        title = (title or '').strip()
        if lyrics is None or not title:
            continue
        tagged = 'instrumental' in _tags(moods)
        if mode == INSTRUMENTAL:
            if lyrics:
                continue
            limit = _singing_limit(tagged, title)
        elif lyrics and not tagged and not _CONFLICT.search(title):
            limit = SILENT_SINGING
        else:
            continue
        vector = _vector(audio, config.CLAP_EMBEDDING_DIMENSION)
        if vector is not None:
            candidates.append(item_id)
            limits.append(limit)
            vectors.append(vector)
    if not vectors:
        return
    matrix = np.stack(vectors)
    singing = (matrix / np.linalg.norm(matrix, axis=1, keepdims=True)) @ _text_vectors()[0]
    keep = singing <= np.asarray(limits) if mode == INSTRUMENTAL else singing > np.asarray(limits)
    yield from (item_id for item_id, ok in zip(candidates, keep) if ok)


_CANDIDATE_REVISIONS = """
    SELECT s.item_id, s.xmin, l.xmin, c.xmin
    FROM score s JOIN lyrics_embedding l USING (item_id)
    JOIN clap_embedding c USING (item_id)
    WHERE l.axis_vector = %s
"""
_EVIDENCE = """
    SELECT s.item_id, s.title, s.mood_vector,
           l.embedding, l.axis_vector, c.embedding
    FROM score s JOIN lyrics_embedding l USING (item_id)
    JOIN clap_embedding c USING (item_id)
    WHERE s.item_id = ANY(%s)
"""


def _classify(ids, mode):
    from database import get_db

    accepted = set()
    with get_db().cursor() as cur:
        for start in range(0, len(ids), _BATCH):
            cur.execute(_EVIDENCE, (ids[start:start + _BATCH],))
            accepted.update(_eligible_rows(cur.fetchall(), mode))
    return accepted


_verdicts = {}


def _instrumental_ids():
    global _verdicts
    from database import get_db

    with get_db().cursor() as cur:
        cur.execute(_CANDIDATE_REVISIONS, (_no_lyrics_axes(),))
        revisions = cur.fetchall()
    previous = _verdicts
    pending = [row[0] for row in revisions if row not in previous]
    accepted = _classify(pending, INSTRUMENTAL) if pending else set()
    verdicts = {row: previous[row] if row in previous else row[0] in accepted for row in revisions}
    _verdicts = verdicts
    return frozenset(row[0] for row, ok in verdicts.items() if ok)


class VocalFilter:
    def __init__(self, mode):
        self.mode = validate_mode(mode)
        self._checked = {}
        self._masks = {}

    @cached_property
    def instrumentals(self):
        return _instrumental_ids()

    def eligible(self, ids):
        if self.mode == INSTRUMENTAL:
            return self.instrumentals.intersection(ids)
        if self.mode == MIXED:
            return set(ids)
        missing = list(set(ids).difference(self._checked))
        if missing:
            accepted = _classify(missing, VOCALS)
            self._checked.update((i, i in accepted) for i in missing)
        return {i for i in ids if self._checked.get(i)}

    def artist_counts(self, names, server_id):
        from database import get_db
        from .mediaserver import registry

        if not names or not server_id:
            return {}
        sql = "SELECT s.item_id, s.author FROM score s WHERE s.author = ANY(%s) AND "
        sql += registry.availability_sql('s')
        params = [names, server_id, server_id == registry.get_default_server_id()]
        if self.mode == INSTRUMENTAL:
            sql += " AND s.item_id = ANY(%s)"
            params.append(list(self.instrumentals))
        with get_db().cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        allowed = self.eligible([i for i, _ in rows])
        return Counter(name for i, name in rows if i in allowed)

    def mask(self, ids, server_mask, generation):
        if self.mode != INSTRUMENTAL:
            return server_mask
        if generation not in self._masks:
            allowed = self.instrumentals
            self._masks[generation] = np.fromiter(
                (i in allowed for i in ids), dtype=bool, count=len(ids)
            )
        mask = self._masks[generation]
        return mask if server_mask is None else mask & server_mask

    def ranked(self, ids, positions, count):
        selected = []
        batch = min(_BATCH, max(32, count * 2))
        for start in range(0, len(positions), batch):
            block = positions[start:start + batch]
            allowed = self.eligible([ids[pos] for pos in block])
            selected.extend(start + j for j, pos in enumerate(block) if ids[pos] in allowed)
            if len(selected) >= count:
                break
        return selected[:count]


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
