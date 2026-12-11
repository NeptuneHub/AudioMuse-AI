# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Transition requests reuse exact per-song measurements saved on the score row.

Main Features:
* A repeated pair measures nothing again; B's intro and outro hold different
  samples, so its two windows are measured once each
* Replacing B's audio under the same library id invalidates its earlier
  measurements; the new mix may open another cue window on A (beat grid)
* Two concurrent requests both read before either writes, and their merged
  rows keep both new windows and the whole-song measurements
"""

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock

import numpy as np
import psycopg2
import pytest
import soundfile
from flask import Flask
from psycopg2 import sql

import app_recording_search as recording
import config
import database
from tasks import smart_fade_cache as cache
from tasks import smart_fade_levels as levels
from tasks import smart_fade_mix as mix
from tasks import smart_fade_process
from tasks import smart_fade_store as store
from tasks import smart_fade_voice as voice

pytestmark = pytest.mark.integration


@pytest.fixture
def app(shared_pg_dsn, monkeypatch):
    schema = 'smart_fade_test_' + uuid.uuid4().hex

    def connect(**kwargs):
        return psycopg2.connect(shared_pg_dsn, options=f'-c search_path={schema}', **kwargs)

    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
        cur.execute('CREATE TABLE score (item_id TEXT PRIMARY KEY, smart_fade_runtime JSONB)')
        cur.execute("INSERT INTO score VALUES ('a'), ('b'), ('c')")
    conn.close()
    monkeypatch.setattr(database, 'connect_raw', connect)
    monkeypatch.setattr(smart_fade_process, 'transition', smart_fade_process.compute)
    instance = Flask(__name__)
    instance.register_blueprint(recording.recording_search_bp)
    instance.teardown_appcontext(database.close_db)
    cache.clear()
    try:
        yield instance
    finally:
        cache.clear()
        with connect() as conn, conn.cursor() as cur:
            cur.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))
        conn.close()


def test_transition_reuses_song_analysis_after_switching_decks_and_keeps_response_identical(app, tmp_path, monkeypatch):
    for flag, enabled in {'NEURAL_FINGERPRINT_ENABLED': True, 'SMART_FADE_ADVANCED': False,
                          'SMART_FADE_LEVEL_CACHE_SIZE': 128}.items():
        monkeypatch.setattr(config, flag, enabled)
    monkeypatch.setattr(voice, '_detector_revision', lambda kind: kind)

    rate = voice.VAD_RATE
    t = np.arange(100 * rate) / rate
    for n, item_id in enumerate('abc'):
        pulses = (t % 0.5 < 0.08) * np.sin(2 * np.pi * 160 * t)
        signal = (0.12 + n * 0.04) * np.sin(2 * np.pi * (220 + 100 * n) * t) + 0.06 * pulses
        soundfile.write(tmp_path / f'{item_id}.wav', signal, rate)

    def fetch(item_id, folder):
        path = Path(folder) / f'{item_id}.wav'
        os.link(tmp_path / path.name, path)
        return str(path), item_id, None

    lock = Lock()
    scanned = {'energy': [], 'loudness': [], 'singing': [], 'speech': []}
    energy, loudness = mix._measure_levels, levels.song_level
    remember_voice = cache.remember_voice

    def count(kind, function, path, *args):
        with lock:
            scanned[kind].append(path)
        return function(*args)

    monkeypatch.setattr(recording, '_fetch_song', fetch)
    monkeypatch.setattr(mix, '_measure_levels', lambda path: count('energy', energy, Path(path).stem, path))
    monkeypatch.setattr(levels, 'song_level', lambda source: count('loudness', loudness, Path(source['path']).stem, source))
    def remember_counted_voice(window, detector, measure, *, path, revision):
        return remember_voice(window, detector, lambda: count(revision, measure, (Path(path).stem, window)),
                              path=path, revision=revision)

    monkeypatch.setattr(cache, 'remember_voice', remember_counted_voice)
    monkeypatch.setattr(voice, 'sung_spans', lambda audio: [(2.25, 4.75)])
    monkeypatch.setattr(voice, 'spoken_spans', lambda audio: [])

    def transition(a, b):
        cache.clear()
        response = app.test_client().get('/api/recording_search/transition',
                                         query_string={'from_id': a, 'to_id': b, 'out': 96, 'in': 0})
        assert response.status_code == 200, response.get_json()
        return response.get_json()

    first = transition('a', 'b')
    first_windows = set(scanned['singing'])
    assert {song for song, _ in first_windows} == {'a', 'b'}
    assert first_windows == set(scanned['speech'])
    scanned['singing'].clear()
    scanned['speech'].clear()
    second = transition('b', 'c')
    assert sorted(scanned['energy']) == sorted(scanned['loudness']) == ['a', 'b', 'c']
    second_windows = set(scanned['singing'])
    assert {song for song, _ in second_windows} == {'b', 'c'}
    assert second_windows == set(scanned['speech'])
    assert first_windows.isdisjoint(second_windows)
    for calls in scanned.values():
        calls.clear()
    assert transition('a', 'b') == first
    assert transition('b', 'c') == second
    assert all(not calls for calls in scanned.values())

    soundfile.write(tmp_path / 'b.wav', 0.08 * np.sin(2 * np.pi * 540.0 * t), rate)
    replaced = transition('a', 'b')
    assert scanned['energy'] == scanned['loudness'] == ['b']
    changed_windows = set(scanned['singing'])
    assert changed_windows == set(scanned['speech'])
    assert any(song == 'b' for song, _ in changed_windows)
    assert first_windows.isdisjoint(changed_windows)
    for calls in scanned.values():
        calls.clear()
    assert transition('a', 'b') == replaced
    assert all(not calls for calls in scanned.values())


def test_concurrent_requests_merge_new_windows_and_keep_whole_song_measurements(app, tmp_path, monkeypatch):
    monkeypatch.setattr(store, 'MEASUREMENTS_PER_SONG', 3)
    paths = [tmp_path / f'copy-{i}' for i in range(3)]
    for path in paths:
        path.write_bytes(b'same song data')
    gate = Barrier(2)
    expected_energy = np.array([[1.25, 2.5], [3.0, 4.0]], dtype=np.float32, order='F')

    def save(path, start):
        with app.app_context(), cache.transition_measurements([('b', path)]):
            gate.wait(timeout=5)
            cache.remember(path, ('energy',), lambda: {'energy': expected_energy})
            cache.remember(path, ('cues', start), lambda: {'cue': start})

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(save, path, start) for start, path in enumerate(paths[:2])]
        for future in pending:
            future.result(timeout=10)
    cache.clear()
    path = paths[2]
    with app.app_context(), cache.transition_measurements([('b', path)]):
        for start in range(2):
            assert cache.remember(path, ('cues', start), lambda: pytest.fail('lost a concurrent write')) == {'cue': start}
        energy = cache.remember(path, ('energy',), lambda: pytest.fail('lost the whole-song measurement'))['energy']
        assert energy.dtype == np.float32 and energy.flags.f_contiguous
        assert not energy.flags.writeable
        assert np.array_equal(energy, expected_energy)
        cache.remember(path, ('cues', 2), lambda: {'cue': 2})
    with app.app_context(), database.get_db().cursor() as cur:
        cur.execute("SELECT smart_fade_runtime FROM score WHERE item_id = 'b'")
        (entry,) = cur.fetchone()[0].values()
        saved = entry['measurements']
        assert len(saved) == 3 and 'energy:[]' in saved and 'cues:[2]' in saved
