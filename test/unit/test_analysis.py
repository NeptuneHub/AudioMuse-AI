# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Unit tests for the tasks.analysis audio-analysis internals.

Covers the ONNX helper functions and the analyze_track pipeline with mocked
models and audio loading, plus the media-server reachability probe.

Main Features:
* ONNX output-name resolution, run_inference, and numerically stable sigmoid.
* Robust audio load with fallback and analyze_track key/tempo/energy output.
* OOM-to-CPU inference fallback and media-server auth/unreachable detection.
* Chromaprint fail-soft: a failed fingerprint keeps the track's analysis alive
  under its provider id and records the empty-string retry-stop sentinel.
* run_analysis_task scope handling: empty enabled-server list skips instead of
  falling back to the config default server.
* Album prefetch: downloads two ahead, fpcalc beside the download, the next
  decode (fallback decoder included) off the main thread and never repeated; a
  background download with no file is unavailable without a second request; a
  stop does not wait for a download in flight.
"""

import logging
import sys
from pathlib import Path
from threading import Event, current_thread

import librosa
import numpy as np
import pytest
import config
import taskqueue
from unittest.mock import Mock, patch
from error.error_dictionary import ERR_ALBUM_ANALYSIS_FAILED
from tasks.analysis import (
    sigmoid,
    robust_load_audio_with_fallback,
    analyze_track,
)
from tasks.onnx_utils import run_inference, _find_onnx_name
from tasks.analysis.song import (
    _decode_audio_with_pyav,
    _estimate_energy,
    _estimate_key_scale,
    _estimate_tempo,
)


def test_the_worker_prepares_the_next_model_input_while_the_current_one_runs(monkeypatch):
    from tasks import onnx_utils

    monkeypatch.setenv(onnx_utils.ROLE_ENV, onnx_utils.WORKER_ENV_VALUE)
    started = {number: Event() for number in (1, 2, 3)}

    def prepare(number):
        started[number].set()
        return number * 10

    with onnx_utils.prepared_inputs([1, 2, 3], prepare) as inputs:
        assert next(inputs) == 10
        assert started[2].wait(5)
        assert not started[3].is_set()
        assert list(inputs) == [20, 30]


def test_flask_prepares_model_inputs_in_turn(monkeypatch):
    from tasks import onnx_utils

    monkeypatch.setenv(onnx_utils.ROLE_ENV, 'flask')
    prepared = []

    def prepare(number):
        prepared.append(number)
        return number

    with onnx_utils.prepared_inputs(range(3), prepare) as inputs:
        assert next(inputs) == 0
        assert prepared == [0]
        assert list(inputs) == [1, 2]


def test_basic_features_estimate_tempo_and_key_at_once(monkeypatch):
    from tasks.analysis import song

    tempo_started, key_started = Event(), Event()

    def tempo(audio, sr):
        tempo_started.set()
        assert key_started.wait(5)
        return 120.0

    def key(audio, sr):
        key_started.set()
        assert tempo_started.wait(5)
        return 'D', 'minor'

    monkeypatch.setattr(song, '_estimate_tempo', tempo)
    monkeypatch.setattr(song, '_estimate_key_scale', key)
    monkeypatch.setattr(song, '_estimate_energy', lambda audio: 0.25)
    assert song.extract_basic_features(np.ones(16000, dtype=np.float32), 16000) == (120.0, 0.25, 'D', 'minor')


def test_basic_features_match_the_estimators_in_turn():
    from tasks.analysis import song

    audio = (0.1 * np.random.default_rng(3).standard_normal(4 * 16000)).astype(np.float32)
    in_turn = (song._estimate_tempo(audio, 16000), song._estimate_energy(audio)) + song._estimate_key_scale(audio, 16000)
    assert song.extract_basic_features(audio, 16000) == in_turn


def test_musicnn_features_run_beside_the_musicnn_models(monkeypatch):
    from tasks.analysis import song

    features_started, models_started = Event(), Event()

    def features(audio, sr):
        features_started.set()
        assert models_started.wait(5)
        return 120.0, 0.5, 'C', 'major'

    def models(patches, labels, model_paths, sessions, name):
        models_started.set()
        assert features_started.wait(5)
        return np.ones(200, dtype=np.float32), {'happy': 0.9}

    monkeypatch.setattr(song, 'extract_basic_features', features)
    monkeypatch.setattr(song, '_patches_for_track', lambda audio, sr, name: np.zeros((1, 187, 96), dtype=np.float32))
    monkeypatch.setattr(song, '_run_musicnn_models', models)
    analysis, embedding = song.analyze_track(
        'song.mp3', ['happy'], {}, native_audio=np.ones(16000, dtype=np.float32), native_sr=16000,
    )
    assert (analysis['tempo'], analysis['energy'], analysis['key'], analysis['scale']) == (120.0, 0.5, 'C', 'major')
    assert analysis['moods'] == {'happy': 0.9} and embedding.shape == (200,)


def test_the_album_job_runs_blas_on_one_thread(monkeypatch):
    from contextlib import contextmanager
    from tasks.analysis import album

    calls = []

    @contextmanager
    def single_thread_blas():
        calls.append(('limit',))
        yield
        calls.append(('restore',))

    def impl(*args):
        calls.append(('analysis',))
        return {'status': 'SUCCESS'}

    monkeypatch.setattr(album, 'single_thread_blas', single_thread_blas)
    monkeypatch.setattr(album, '_bind_server_context', lambda server_id: None)
    monkeypatch.setattr(album, '_analyze_album_task_impl', impl)
    assert album.analyze_album_task('album1', 'Album One', 5, 'parent1') == {'status': 'SUCCESS'}
    assert calls == [('limit',), ('analysis',), ('restore',)]


def test_union_analysis_runs_each_server_once_with_no_sweeps(monkeypatch):
    import tasks.analysis.main as analysis
    import tasks.multiserver_sync as sync

    servers = [
        {'server_id': 'a', 'name': 'A', 'is_default': True},
        {'server_id': 'b', 'name': 'B', 'is_default': False},
        {'server_id': 'c', 'name': 'C', 'is_default': False},
    ]
    events = []
    monkeypatch.setattr(analysis, '_enabled_analysis_servers', lambda scope: servers)
    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: None)
    monkeypatch.setattr(analysis, '_run_all_index_builds', lambda *args, **kwargs: None)
    monkeypatch.setattr(
        analysis,
        'run_analysis_server_task',
        lambda *args, server_id=None, **kwargs: events.append(('analyze', server_id))
        or {'status': 'SUCCESS'},
    )

    def forbidden_sweep(*args, **kwargs):
        raise AssertionError('analysis must never run an alignment sweep')

    monkeypatch.setattr(sync, 'sweep_all_secondary_servers', forbidden_sweep)

    result = analysis.run_analysis_task(0, 5)

    assert result['status'] == 'SUCCESS'
    assert events == [
        ('analyze', 'a'),
        ('analyze', 'b'),
        ('analyze', 'c'),
    ]


def _union_harness(monkeypatch, phase_results):
    import tasks.analysis.main as analysis
    import tasks.task_run as task_run
    from taskqueue import TaskCancelled

    servers = [
        {'server_id': f's{i}', 'name': name, 'is_default': i == 0}
        for i, (name, _) in enumerate(phase_results)
    ]
    saved = []
    monkeypatch.setattr(analysis, '_enabled_analysis_servers', lambda scope: servers)
    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: None)
    monkeypatch.setattr(analysis, '_run_all_index_builds', lambda *a, **k: None)
    monkeypatch.setattr(
        analysis, '_albums_per_server', lambda servers, n: [[] for _ in servers]
    )

    def _record(task_id, task_type, status, **kwargs):
        saved.append((status, kwargs.get('details') or {}))
        return True

    monkeypatch.setattr(task_run, 'save_task_status', _record)
    by_id = {f's{i}': status for i, (_, status) in enumerate(phase_results)}

    def phase(*a, server_id=None, **k):
        if by_id[server_id] == 'REVOKED':
            raise TaskCancelled(f'{server_id} was revoked')
        if by_id[server_id] == 'AUTH':
            from error.error_dictionary import ERR_MEDIASERVER_AUTH

            raise analysis.AnalysisNotRetryable(
                ERR_MEDIASERVER_AUTH, f'{server_id} refused the credentials'
            )
        return {'status': by_id[server_id]}

    monkeypatch.setattr(analysis, 'run_analysis_server_task', phase)
    try:
        return analysis.run_analysis_task(0, 5), saved
    except Exception as exc:
        return exc, saved


def test_union_analysis_succeeds_when_only_some_servers_fail(monkeypatch):
    result, saved = _union_harness(
        monkeypatch, [('Jellyfin', 'FAIL'), ('Plex', 'SUCCESS')]
    )

    assert result['status'] == 'SUCCESS'
    assert result['failed_servers'] == ['Jellyfin']
    assert 'Jellyfin' in result['message'], (
        'the queue writes the recap from the returned message, so the failed '
        'server has to be named there, not on a row the task wrote itself'
    )
    assert all(status == 'RUNNING' for status, _ in saved), (
        'a task never writes its own terminal row any more'
    )
    assert 'error' not in saved[-1][1]


def test_union_analysis_fails_only_when_every_server_fails(monkeypatch):
    from error.error_dictionary import ERR_ANALYSIS_SERVER_FAILED
    from error.error_manager import AudioMuseError

    result, saved = _union_harness(
        monkeypatch, [('Jellyfin', 'FAIL'), ('Plex', 'FAIL')]
    )

    assert isinstance(result, AudioMuseError), (
        'nothing was analysed, so the run raises and the queue writes FAIL and '
        'decides the retry; a returned dict would have been recorded as SUCCESS'
    )
    assert result.code == ERR_ANALYSIS_SERVER_FAILED
    status, details = saved[-1]
    assert status == 'RUNNING'
    assert details['error']['error_code'] == ERR_ANALYSIS_SERVER_FAILED, (
        'the structured error is recorded on the last progress write so the '
        'terminal row the queue merges over it keeps the error code'
    )


def test_union_analysis_treats_a_wiped_parent_row_as_revoked(monkeypatch):
    import tasks.analysis.main as analysis
    from taskqueue import TaskCancelled

    servers = [
        {'server_id': 's0', 'name': 'A', 'is_default': True},
        {'server_id': 's1', 'name': 'B', 'is_default': False},
    ]
    monkeypatch.setattr(analysis, '_enabled_analysis_servers', lambda scope: servers)
    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: 'union-1')
    monkeypatch.setattr('tasks.task_run._read_task_statuses', lambda _conn, ids: {})
    monkeypatch.setattr(
        analysis, '_albums_per_server', lambda servers, n: [[] for _ in servers]
    )
    ran = []
    monkeypatch.setattr(
        analysis,
        'run_analysis_server_task',
        lambda *a, server_id=None, **k: ran.append(server_id) or {'status': 'SUCCESS'},
    )

    with pytest.raises(TaskCancelled):
        analysis.run_analysis_task(0, 5)

    assert ran == [], "no phase may run after the cancel wiped the row"


def test_dequeued_analysis_with_wiped_claim_stops_before_listing_servers(monkeypatch):
    import tasks.analysis.main as analysis
    from taskqueue import TaskCancelled

    job = Mock(id='analysis-cancelled')
    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: job.id)
    monkeypatch.setattr('tasks.task_run._read_task_statuses', lambda _conn, ids: {})
    list_servers = Mock(side_effect=AssertionError('cancelled job must not do work'))
    monkeypatch.setattr(analysis, '_enabled_analysis_servers', list_servers)
    save = Mock(side_effect=AssertionError('cancelled job must not recreate its row'))
    monkeypatch.setattr('tasks.task_run.save_task_status', save)

    with pytest.raises(TaskCancelled):
        analysis.run_analysis_task(0, 5)

    list_servers.assert_not_called()
    save.assert_not_called()


def test_dequeued_album_with_wiped_parent_stops_before_creating_child(monkeypatch):
    import tasks.analysis.album as album

    job = Mock(id='album-cancelled')
    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: job.id)
    monkeypatch.setattr('tasks.task_run._read_task_statuses', lambda _conn, ids: {})
    tracks = Mock(side_effect=AssertionError('cancelled album must not fetch tracks'))
    monkeypatch.setattr(album, 'get_tracks_from_album', tracks)
    save = Mock(side_effect=AssertionError('cancelled album must not create a row'))
    monkeypatch.setattr(album, 'save_task_status', save)

    from taskqueue import TaskCancelled

    with pytest.raises(TaskCancelled):
        album._analyze_album_task_impl('a1', 'Cancelled', 5, 'parent-1')

    tracks.assert_not_called()
    save.assert_not_called()


def test_dequeued_index_rebuild_with_wiped_parent_does_no_build(monkeypatch):
    import tasks.analysis.index as index

    job = Mock(id='index-cancelled')
    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: job.id)
    monkeypatch.setattr('tasks.task_run._read_task_statuses', lambda _conn, ids: {})
    build = Mock(side_effect=AssertionError('cancelled rebuild must not run'))
    monkeypatch.setattr(index, '_run_all_index_builds', build)

    from taskqueue import TaskCancelled

    with pytest.raises(TaskCancelled):
        index.rebuild_all_indexes_task('parent-1')

    build.assert_not_called()


def test_union_analysis_stops_when_a_phase_is_revoked(monkeypatch):
    from taskqueue import TaskCancelled

    result, _ = _union_harness(monkeypatch, [('Jellyfin', 'REVOKED'), ('Plex', 'SUCCESS')])

    assert isinstance(result, TaskCancelled), (
        'a phase that notices the cancel raises, and the union lets it through '
        'so the queue writes REVOKED once; there is no second phase to run'
    )


def test_run_analysis_task_skips_when_no_enabled_server_matches_scope(monkeypatch):
    import tasks.analysis.main as analysis

    monkeypatch.setattr(analysis, '_enabled_analysis_servers', lambda scope: [])
    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: None)
    statuses = []
    monkeypatch.setattr(
        'tasks.task_run.save_task_status',
        lambda task_id, task_type, status, **kwargs: statuses.append(status),
    )
    server_runs = []
    monkeypatch.setattr(
        analysis,
        'run_analysis_server_task',
        lambda *args, **kwargs: server_runs.append((args, kwargs)),
    )

    result = analysis.run_analysis_task(0, 5, server_scope='default')

    assert result['status'] == 'SKIPPED'
    assert 'default' in result['message']
    assert not server_runs
    assert statuses == [], (
        'the queue writes the terminal row from the returned message; a task that '
        "wrote its own used to win the race and veto the queue's verdict"
    )


def test_enabled_analysis_servers_registry_failure_keeps_config_default(monkeypatch):
    import importlib
    import tasks.analysis.main as analysis

    registry = importlib.import_module('tasks.mediaserver.registry')

    def broken_scope(scope):
        raise RuntimeError('registry down')

    monkeypatch.setattr(registry, 'servers_for_scope', broken_scope)

    assert analysis._enabled_analysis_servers('all') == [None]


def test_enabled_analysis_servers_lost_connection_fails_the_batch_not_shrinks_it(monkeypatch):
    import importlib
    import pytest
    import tasks.analysis.main as analysis
    from psycopg2 import OperationalError

    registry = importlib.import_module('tasks.mediaserver.registry')

    def dropped(scope):
        raise OperationalError('connection lost')

    monkeypatch.setattr(registry, 'servers_for_scope', dropped)

    with pytest.raises(OperationalError):
        analysis._enabled_analysis_servers('all')


_FAKE_EMBEDDING = np.sin(np.arange(1, 201, dtype=np.float32))


def _run_album_impl(monkeypatch, tmp_path, item, known_index, persisted_ids, map_upserts,
                    analyzed_embedding=None, existing_ids_fn=None, persist_calls=None,
                    tracks=None, job=None, clap_broken=False, lyrics_enabled=False,
                    download_fn=None, decode_fn=None, chromaprint_wanted=False,
                    missing_mood_ids=()):
    import importlib
    import tasks.analysis.album as analysis
    import tasks.analysis.helper as helper
    import tasks.analysis.song as song
    import tasks.task_run as task_run
    import tasks.clap_analyzer as clap

    registry = importlib.import_module('tasks.mediaserver.registry')
    album_tracks = tracks if tracks is not None else [item]

    def fake_download(directory, track):
        path = Path(directory) / 'track.flac'
        path.write_bytes(b'audio')
        return str(path)

    monkeypatch.setattr(
        taskqueue, 'current_task_id', lambda: job.id if job is not None else None
    )
    monkeypatch.setattr(analysis, 'save_task_status', lambda *args, **kwargs: None)
    monkeypatch.setattr(task_run, 'save_task_status', lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, 'get_tracks_from_album', lambda album_id: album_tracks)
    monkeypatch.setattr(analysis, 'TEMP_DIR', str(tmp_path))
    monkeypatch.setattr(analysis, 'download_track', download_fn or fake_download)
    monkeypatch.setattr(analysis, '_chromaprint_wanted', lambda: chromaprint_wanted)
    monkeypatch.setattr(song, 'load_musicnn_sessions', lambda model_paths: {})
    monkeypatch.setattr(analysis, 'cleanup_musicnn_sessions', lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, 'cleanup_optional_models', lambda *args, **kwargs: None)
    monkeypatch.setattr(
        analysis, 'comprehensive_memory_cleanup', lambda *args, **kwargs: None
    )
    monkeypatch.setattr(analysis, 'cleanup_cuda_memory', lambda *args, **kwargs: None)
    fake_embedding = (
        _FAKE_EMBEDDING if analyzed_embedding is None else analyzed_embedding
    )
    monkeypatch.setattr(
        analysis, 'decode_audio_once',
        decode_fn or (lambda path: (np.ones(16000, dtype=np.float32), 16000)),
    )
    monkeypatch.setattr(
        analysis,
        'analyze_track',
        lambda *args, **kwargs: (
            {
                'tempo': 120.0,
                'energy': 0.5,
                'key': 'C',
                'scale': 'major',
                'moods': {'happy': 0.9},
                'duration_seconds': 200.0,
            },
            fake_embedding,
        ),
    )
    monkeypatch.setattr(helper, '_fetch_row_duration', lambda item_id: 200.0)

    monkeypatch.setattr(analysis, 'LYRICS_ENABLED', lyrics_enabled)
    monkeypatch.setattr(clap, 'is_clap_available', lambda: True if clap_broken else False)
    if clap_broken:
        monkeypatch.setattr(helper, 'run_clap_for_track', lambda *a, **k: None)
        monkeypatch.setattr(
            clap, 'get_or_cache_other_feature_text_embeddings', lambda: None
        )
    monkeypatch.setattr(registry, 'get_default_server_id', lambda conn=None: 'srv-def')
    monkeypatch.setattr(
        registry,
        'upsert_track_maps',
        lambda server_id, mapping, conn=None: map_upserts.append((server_id, mapping)),
    )

    monkeypatch.setattr(
        helper,
        'attach_catalog_item_ids',
        lambda tracks, server_id=None, conn=None: tracks,
    )
    seeded_catalogue = set(getattr(known_index, '_taken', set()))

    def _default_existing_ids(ids):
        have = seeded_catalogue | set(persisted_ids)
        return {i for i in ids if i in have}

    monkeypatch.setattr(
        helper, 'get_existing_track_ids', existing_ids_fn or _default_existing_ids
    )
    monkeypatch.setattr(
        helper,
        'get_missing_ids_in_table',
        lambda table, ids: (
            set(ids)
            if (clap_broken and table == 'clap_embedding')
            or (lyrics_enabled and table == 'lyrics_embedding')
            else set()
        ),
    )
    monkeypatch.setattr(helper, 'get_missing_base_ids', lambda ids: set())
    monkeypatch.setattr(
        helper, 'get_missing_mood_ids', lambda ids: set(ids) & set(missing_mood_ids)
    )
    monkeypatch.setattr(helper, 'load_fingerprint_index', lambda: known_index)
    monkeypatch.setattr(
        helper, 'upsert_artist_mappings_for_tracks', lambda tracks, album_name=None: None
    )
    monkeypatch.setattr(helper, 'run_song_analyzed_hook', lambda *args, **kwargs: None)

    def fake_persist(track, *args, **kwargs):
        persisted_ids.append(helper.catalog_item_id(track))
        if persist_calls is not None:
            persist_calls.append(kwargs)

    monkeypatch.setattr(helper, 'persist_musicnn_results', fake_persist)
    monkeypatch.setattr(
        helper, 'persist_clap_embedding', lambda *args, **kwargs: False
    )

    return analysis._analyze_album_task_impl('album1', 'Album One', 5, 'parent1')


def test_new_track_persists_under_signature_id_and_maps_it(monkeypatch, tmp_path):
    from tasks import simhash

    item = {'Id': 'prov1', 'Name': 'Song', 'AlbumArtist': 'Artist'}
    persisted_ids, map_upserts = [], []
    result = _run_album_impl(
        monkeypatch, tmp_path, item, simhash.CatalogResolver(), persisted_ids, map_upserts
    )

    expected_id = simhash.canonical_id_str(simhash.embedding_signature(_FAKE_EMBEDDING))
    assert result['status'] == 'SUCCESS'
    assert result['tracks_analyzed'] == 1
    assert persisted_ids == [expected_id]
    assert item['_catalog_item_id'] == expected_id
    assert map_upserts == [('srv-def', {'prov1': (expected_id, 'fingerprint', None)})]


def test_a_catalogued_song_without_mood_tags_gets_only_the_tags(monkeypatch, tmp_path):
    from tasks import simhash
    from tasks.analysis import album, helper, song

    saved, persisted_ids, map_upserts, hooks = [], [], [], []
    monkeypatch.setattr(
        song, 'refresh_moods', lambda item_id, moods: saved.append((item_id, moods)) or True
    )

    def no_identity(*args, **kwargs):
        raise AssertionError('a catalogued song keeps its identity')

    monkeypatch.setattr(helper, 'resolve_track_identity', no_identity)
    item = {'Id': 'prov1', 'Name': 'Song', '_catalog_item_id': 'fp_known'}
    original = album._stage_moods
    monkeypatch.setattr(album, '_stage_moods', lambda *args: hooks.append(args[0]) or original(*args))
    result = _run_album_impl(
        monkeypatch, tmp_path, item, simhash.CatalogResolver(), persisted_ids, map_upserts,
        existing_ids_fn=lambda ids: set(), missing_mood_ids={'fp_known'},
    )

    assert result['status'] == 'SUCCESS' and result['tracks_analyzed'] == 1
    assert saved == [('fp_known', {'happy': 0.9})]
    assert hooks == ['fp_known']
    assert persisted_ids == [] and map_upserts == []


def test_an_unmapped_copy_fills_the_missing_mood_tags_of_its_catalogue_row(monkeypatch, tmp_path):
    from tasks import simhash
    from tasks.analysis import helper, song

    saved, persisted_ids, map_upserts = [], [], []
    monkeypatch.setattr(
        song, 'refresh_moods', lambda item_id, moods: saved.append((item_id, moods)) or True
    )
    monkeypatch.setattr(
        helper, 'resolve_track_identity',
        lambda index, embedding, item, server, duration=None: ('existing', 'fp_known', 'prov2'),
    )
    _run_album_impl(
        monkeypatch, tmp_path, {'Id': 'prov2', 'Name': 'Copy'}, simhash.CatalogResolver(),
        persisted_ids, map_upserts, existing_ids_fn=lambda ids: set(ids) & {'fp_known'},
        missing_mood_ids={'fp_known'},
    )

    assert saved == [('fp_known', {'happy': 0.9})]
    assert persisted_ids == []
    assert [list(mapping) for _server, mapping in map_upserts] == [['prov2']]


@pytest.mark.parametrize('plan_kwargs, wanted', [
    (dict(musicnn=True, clap=False, lyrics=False), True),
    (dict(musicnn=False, clap=False, lyrics=False, moods=True), False),
    (dict(musicnn=False, clap=False, lyrics=True, moods=True), False),
])
def test_tempo_and_key_are_measured_only_for_a_new_song(monkeypatch, plan_kwargs, wanted):
    from tasks.analysis import album, helper

    seen = []

    def analyze(*args, return_audio=False, basic_features=True, **kwargs):
        seen.append(basic_features)
        result = ({'moods': {}}, 'EMB')
        return result + ('AUDIO', 16000) if return_audio else result

    monkeypatch.setattr(album, 'analyze_track', analyze)
    monkeypatch.setattr(album._ah, 'ensure_musicnn_sessions', lambda sessions, *args: sessions, raising=False)
    monkeypatch.setattr(album, 'cleanup_cuda_memory', lambda force: None)
    recycler = type('Recycler', (), {'increment': lambda self: None})()
    album._stage_musicnn('a.mp3', 'Song', helper.TrackPlan(**plan_kwargs), {}, recycler, {}, 'Album')
    assert seen == [wanted]


def test_missing_source_file_is_skipped_and_album_still_succeeds(monkeypatch, tmp_path):
    from tasks import simhash

    ok = {'Id': 'prov_ok', 'Name': 'Present', 'AlbumArtist': 'Artist'}
    gone = {'Id': 'prov_gone', 'Name': 'Deleted', 'AlbumArtist': 'Artist'}

    def _download(temp_dir, track):
        if track['Id'] == 'prov_gone':
            return None
        path = Path(temp_dir) / 'present.flac'
        path.write_bytes(b'audio')
        return str(path)

    persisted_ids, map_upserts = [], []
    result = _run_album_impl(
        monkeypatch, tmp_path, ok, simhash.CatalogResolver(), persisted_ids, map_upserts,
        tracks=[ok, gone], download_fn=_download,
    )

    assert result['status'] == 'SUCCESS'
    assert result['tracks_analyzed'] == 1
    assert result['tracks_unavailable'] == 1


def test_audio_prefetch_decodes_next_track_during_mixed_analysis(monkeypatch, tmp_path):
    from tasks import simhash
    from tasks.analysis import album, helper
    from tasks.mediaserver import context

    tracks = [{'Id': name, 'Name': name} for name in ('lyrics', 'a', 'excluded', 'done', 'b', 'c')]
    downloaded = {name: Event() for name in ('a', 'b', 'c')}
    decoded = {name: Event() for name in downloaded}
    audio = {name: np.ones(16000, dtype=np.float32) for name in downloaded}
    downloads, analyzed = [], []
    plans = {
        'lyrics': helper.TrackPlan(False, False, True),
        'a': helper.TrackPlan(True, True, False),
        'b': helper.TrackPlan(False, False, False, base=True, neural=True),
        'c': helper.TrackPlan(False, False, True, smart_fade=True),
    }
    empty_plan = helper.TrackPlan(False, False, False)
    monkeypatch.setattr(helper, 'plan_track_stages', lambda track_id, **kwargs: plans.get(track_id, empty_plan))
    monkeypatch.setattr(
        helper, 'load_album_analysis_exclusions',
        lambda tracks: {'excluded': {'title': 'excluded', 'artist': 'Unknown'}},
    )

    def download(directory, item):
        name = item['Id']
        downloads.append((name, context.active_server_id()))
        path = Path(directory) / 'same-filename.flac'
        path.write_text(name, encoding='utf-8')
        downloaded[name].set()
        return str(path)

    def predecode(path):
        name = Path(path).read_text(encoding='utf-8')
        decoded[name].set()
        return audio[name], 16000

    def repeated_decode(path):
        pytest.fail(f"Prepared audio was decoded again at {path}")

    def lyrics(item, path, track_audio, track_sr, *args):
        if item['Id'] == 'lyrics':
            assert path is None
            assert downloaded['a'].wait(5)
            assert downloaded['b'].wait(5)
            assert not decoded['a'].is_set()
            analyzed.append('lyrics-only')
        else:
            assert track_audio is audio['c'] and track_sr == 16000
            analyzed.append('lyrics-audio')
        return True

    original_musicnn = album._stage_musicnn

    def chromaprint(item, path, _name, computed):
        assert item['Id'] == 'a'
        assert computed is album._NOT_FINGERPRINTED
        assert Path(path).read_text(encoding='utf-8') == 'a'
        assert downloaded['b'].wait(5)
        analyzed.append('chromaprint')

    def musicnn(path, *args, native_audio, native_sr):
        assert Path(path).read_text(encoding='utf-8') == 'a'
        assert native_audio is audio['a']
        assert decoded['b'].wait(5)
        assert downloaded['c'].wait(5)
        assert not decoded['c'].is_set()
        analyzed.append('musicnn')
        return original_musicnn(path, *args, native_audio=native_audio, native_sr=native_sr)

    def clap(*args, native_audio, native_sr):
        assert native_audio is audio['a']
        analyzed.append('clap')
        return None, True

    def neural(_track_id, _name, native_audio, _rate):
        assert native_audio is audio['b']
        assert decoded['c'].wait(5)
        analyzed.append('neural')
        return True

    def base(*args, native_audio, **kwargs):
        assert native_audio is audio['b']
        analyzed.append('base')
        return True

    def smart_fade(_track_id, _name, native_audio, _rate):
        assert native_audio is audio['c']
        analyzed.append('smart_fade')
        return True

    monkeypatch.setattr(album, 'decode_prefetched_audio', predecode)
    monkeypatch.setattr(album, '_stage_lyrics', lyrics)
    monkeypatch.setattr(album, '_stage_collect_chromaprint', chromaprint)
    monkeypatch.setattr(album, '_stage_musicnn', musicnn)
    monkeypatch.setattr(album, '_stage_clap', clap)
    monkeypatch.setattr(album, '_stage_base', base)
    monkeypatch.setattr(album, '_stage_neural_fingerprint', neural)
    monkeypatch.setattr(album, '_stage_smart_fade', smart_fade)
    with context.use_server({'server_id': 'secondary', 'server_type': 'plex'}):
        result = _run_album_impl(
            monkeypatch, tmp_path, tracks[0], simhash.CatalogResolver(), [], [],
            tracks=tracks, existing_ids_fn=lambda ids: set(ids) & {'lyrics', 'done', 'b', 'c'},
            download_fn=download, decode_fn=repeated_decode,
        )

    assert sorted(downloads) == [('a', 'secondary'), ('b', 'secondary'), ('c', 'secondary')]
    assert analyzed == ['lyrics-only', 'chromaprint', 'musicnn', 'clap', 'base', 'neural', 'smart_fade', 'lyrics-audio']
    assert result['tracks_analyzed'] == 4
    assert result['tracks_skipped'] == result['tracks_not_analyzable'] == 1
    assert list(tmp_path.iterdir()) == []


def _write_download(directory, item):
    path = Path(directory) / (item['Id'] + '.flac')
    path.write_bytes(b'audio')
    return str(path)


def _decoded_in(threads):
    def decode(path):
        threads.append((Path(path).stem, current_thread().name))
        return np.ones(16000, dtype=np.float32), 16000

    return decode


def test_a_background_download_that_raises_is_retried_in_the_track_stage(monkeypatch, tmp_path):
    from tasks import simhash

    tracks = [{'Id': name, 'Name': name} for name in ('a', 'b')]
    downloads = []

    def download(directory, item):
        in_background = Path(directory) != tmp_path
        downloads.append((item['Id'], in_background))
        if in_background:
            raise OSError('download interrupted')
        return _write_download(directory, item)

    result = _run_album_impl(
        monkeypatch, tmp_path, tracks[0], simhash.CatalogResolver(), [], [],
        tracks=tracks, download_fn=download,
    )

    assert result['tracks_analyzed'] == 2
    assert sorted(downloads) == [('a', False), ('a', True), ('b', False), ('b', True)]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('failed_prefetch', ['partial', 'missing_file'])
def test_a_background_download_without_a_file_is_unavailable_and_the_next_track_still_decodes_ahead(
        monkeypatch, tmp_path, failed_prefetch):
    from tasks import simhash
    from tasks.analysis import album

    tracks = [{'Id': name, 'Name': name} for name in ('a', 'b')]
    downloads = []

    def download(directory, item):
        downloads.append((item['Id'], Path(directory) != tmp_path))
        if item['Id'] == 'b':
            return _write_download(directory, item)
        path = Path(directory) / 'a.flac'
        if failed_prefetch == 'missing_file':
            return str(path)
        path.write_bytes(b'partial')
        return None

    monkeypatch.setattr(album, 'decode_prefetched_audio', lambda path: (np.ones(16000, dtype=np.float32), 16000))
    result = _run_album_impl(
        monkeypatch, tmp_path, tracks[0], simhash.CatalogResolver(), [], [],
        tracks=tracks, download_fn=download,
        decode_fn=lambda path: pytest.fail(f'{path} was decoded in its turn instead of ahead'),
    )

    assert result['tracks_analyzed'] == 1
    assert result['tracks_unavailable'] == 1
    assert sorted(downloads) == [('a', True), ('b', True)]
    assert list(tmp_path.iterdir()) == []


def test_a_format_the_fast_reader_refuses_is_decoded_ahead_by_the_full_decoder(monkeypatch, tmp_path):
    from tasks import simhash
    from tasks.analysis import album

    tracks = [{'Id': name, 'Name': name} for name in ('a', 'b')]
    decoded = []

    def predecode(path):
        assert Path(path).parent != tmp_path
        raise RuntimeError('Format not recognised')

    monkeypatch.setattr(album, 'decode_prefetched_audio', predecode)
    result = _run_album_impl(
        monkeypatch, tmp_path, tracks[0], simhash.CatalogResolver(), [], [],
        tracks=tracks, download_fn=_write_download, decode_fn=_decoded_in(decoded),
    )

    assert result['tracks_analyzed'] == 2
    assert [name for name, _thread in decoded] == ['a', 'b']
    assert all(thread.startswith('album-decode') for _name, thread in decoded)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('load_timeout, predecoded', [(600, None), (0, RuntimeError('Format not recognised'))])
def test_audio_kept_out_of_the_buffer_is_decoded_in_the_track_turn(monkeypatch, tmp_path, load_timeout, predecoded):
    from tasks import simhash
    from tasks.analysis import album

    tracks = [{'Id': name, 'Name': name} for name in ('a', 'b')]
    decoded = []

    def predecode(path):
        if isinstance(predecoded, Exception):
            raise predecoded
        return predecoded

    monkeypatch.setattr(album, 'AUDIO_LOAD_TIMEOUT', load_timeout)
    monkeypatch.setattr(album, 'decode_prefetched_audio', predecode)
    result = _run_album_impl(
        monkeypatch, tmp_path, tracks[0], simhash.CatalogResolver(), [], [],
        tracks=tracks, download_fn=_write_download, decode_fn=_decoded_in(decoded),
    )

    assert result['tracks_analyzed'] == 2
    assert decoded == [('a', 'MainThread'), ('b', 'MainThread')]


def test_audio_the_full_decoder_gave_up_on_ahead_is_not_decoded_again(monkeypatch, tmp_path):
    from tasks import simhash
    from tasks.analysis import album

    tracks = [{'Id': name, 'Name': name} for name in ('broken', 'good')]
    decoded, excluded = [], []

    def decode(path):
        decoded.append(Path(path).stem)
        if Path(path).stem == 'broken':
            return None, None
        return np.ones(16000, dtype=np.float32), 16000

    def predecode(path):
        raise RuntimeError('Format not recognised')

    monkeypatch.setattr(album, 'decode_prefetched_audio', predecode)
    monkeypatch.setattr(album, 'record_analysis_exclusion', lambda server_id, provider_id, **kwargs: excluded.append(provider_id))
    result = _run_album_impl(
        monkeypatch, tmp_path, tracks[0], simhash.CatalogResolver(), [], [],
        tracks=tracks, download_fn=_write_download, decode_fn=decode,
    )

    assert decoded == ['broken', 'good']
    assert excluded == ['broken']
    assert result['tracks_analyzed'] == 1
    assert result['tracks_not_analyzable'] == 1


def test_a_stop_does_not_wait_for_a_download_in_flight(monkeypatch, tmp_path):
    import time

    from tasks import simhash
    from tasks.analysis import album
    from taskqueue import TaskCancelled

    tracks = [{'Id': name, 'Name': name} for name in ('a', 'b', 'c')]
    b_started, release, b_finished = Event(), Event(), Event()
    downloaded, checks = [], []

    def cancel(force=False):
        checks.append(force)
        if len(checks) == 3:
            assert b_started.wait(5)
            raise TaskCancelled('album cancelled')

    def download(directory, item):
        downloaded.append(item['Id'])
        if item['Id'] == 'b':
            b_started.set()
            assert release.wait(5)
        path = _write_download(directory, item)
        if item['Id'] == 'b':
            b_finished.set()
        return path

    monkeypatch.setattr(album, 'make_cancel_check', lambda *args, **kwargs: (cancel, lambda: None))
    monkeypatch.setattr(album, 'decode_prefetched_audio', lambda path: (np.ones(16000, dtype=np.float32), 16000))
    try:
        with pytest.raises(TaskCancelled, match='album cancelled'):
            _run_album_impl(
                monkeypatch, tmp_path, tracks[0], simhash.CatalogResolver(), [], [],
                tracks=tracks, download_fn=download,
                decode_fn=lambda path: pytest.fail(f'{path} was decoded in its turn instead of ahead'),
            )
        assert not b_finished.is_set()
    finally:
        release.set()

    assert b_finished.wait(5)
    deadline = time.monotonic() + 5
    while list(tmp_path.iterdir()) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert list(tmp_path.iterdir()) == []
    assert sorted(downloaded) == ['a', 'b', 'c']


def test_chromaprint_runs_beside_the_download_and_the_track_stores_it(monkeypatch, tmp_path):
    from tasks import simhash
    from tasks.analysis import album

    tracks = [{'Id': name, 'Name': name} for name in ('a', 'b')]
    computed, stored = [], []

    def compute(path):
        computed.append((Path(path).stem, current_thread().name))
        return f'print-{Path(path).stem}'.encode()

    monkeypatch.setattr(album.chromaprint, 'compute', compute)
    monkeypatch.setattr(album, 'get_chromaprint', lambda server_id, provider_id: None)
    monkeypatch.setattr(album, 'persist_chromaprint', lambda server_id, provider_id, blob: stored.append((provider_id, blob)))
    result = _run_album_impl(
        monkeypatch, tmp_path, tracks[0], simhash.CatalogResolver(), [], [],
        tracks=tracks, download_fn=_write_download, chromaprint_wanted=True,
    )

    assert result['tracks_analyzed'] == 2
    assert sorted(name for name, _thread in computed) == ['a', 'b']
    assert all(thread.startswith('album-download') for _name, thread in computed)
    assert stored == [('a', b'print-a'), ('b', b'print-b')]
    assert [track['_chromaprint'] for track in tracks] == [b'print-a', b'print-b']


@pytest.mark.parametrize('computed, expected_compute', [(b'ahead', []), (None, []), ('unset', ['now'])])
def test_the_chromaprint_stage_prefers_the_stored_row_then_the_one_made_ahead(monkeypatch, computed, expected_compute):
    from tasks.analysis import album

    calls, stored = [], []
    if computed == 'unset':
        computed = album._NOT_FINGERPRINTED
    monkeypatch.setattr(album, '_chromaprint_wanted', lambda: True)
    monkeypatch.setattr(album.chromaprint, 'compute', lambda path: calls.append('now') or b'now')
    monkeypatch.setattr(album.registry, 'get_default_server_id', lambda conn=None: 'srv')
    monkeypatch.setattr(album, 'persist_chromaprint', lambda server_id, provider_id, blob: stored.append(blob))

    monkeypatch.setattr(album, 'get_chromaprint', lambda server_id, provider_id: b'stored')
    item = {'Id': 'p1'}
    album._stage_collect_chromaprint(item, 'song.flac', 'Song', computed)
    assert item['_chromaprint'] == b'stored' and calls == [] and stored == []

    monkeypatch.setattr(album, 'get_chromaprint', lambda server_id, provider_id: None)
    item = {'Id': 'p1'}
    album._stage_collect_chromaprint(item, 'song.flac', 'Song', computed)
    expected = b'now' if expected_compute else computed
    assert item['_chromaprint'] == expected
    assert calls == expected_compute
    assert stored == [expected]


def test_album_downloads_two_tracks_ahead_and_decodes_only_the_next(monkeypatch, tmp_path):
    from tasks import simhash
    from tasks.analysis import album, helper

    names = ('a', 'b', 'c', 'd')
    tracks = [{'Id': name, 'Name': name} for name in names]
    started = {name: Event() for name in names}
    decoded = {name: Event() for name in names}
    audio = {name: np.ones(16000, dtype=np.float32) for name in names}
    analyzed = []
    monkeypatch.setattr(
        helper, 'plan_track_stages',
        lambda track_id, **kwargs: helper.TrackPlan(False, False, False, smart_fade=True),
    )

    def download(directory, item):
        name = item['Id']
        started[name].set()
        if name == 'a':
            assert started['b'].wait(5)
        path = Path(directory) / f'{name}.flac'
        path.write_text(name, encoding='utf-8')
        return str(path)

    def predecode(path):
        name = Path(path).read_text(encoding='utf-8')
        decoded[name].set()
        return audio[name], 16000

    def smart_fade(track_id, _name, native_audio, _rate):
        name = next(key for key, value in audio.items() if value is native_audio)
        if name == 'a':
            assert started['c'].wait(5)
            assert not started['d'].is_set()
            assert decoded['b'].wait(5)
            assert not decoded['c'].is_set()
        analyzed.append(name)
        return True

    monkeypatch.setattr(album, 'decode_prefetched_audio', predecode)
    monkeypatch.setattr(album, '_stage_smart_fade', smart_fade)
    result = _run_album_impl(
        monkeypatch, tmp_path, tracks[0], simhash.CatalogResolver(), [], [],
        tracks=tracks, existing_ids_fn=lambda ids: set(ids), download_fn=download,
        decode_fn=lambda path: pytest.fail(f'Prepared audio was decoded again at {path}'),
    )

    assert analyzed == list(names)
    assert result['tracks_analyzed'] == 4
    assert list(tmp_path.iterdir()) == []


def test_album_fails_when_every_track_source_is_unavailable(monkeypatch, tmp_path):
    import pytest
    from tasks import simhash

    gone = {'Id': 'prov_gone', 'Name': 'Deleted', 'AlbumArtist': 'Artist'}
    persisted_ids, map_upserts = [], []
    with pytest.raises(RuntimeError):
        _run_album_impl(
            monkeypatch, tmp_path, gone, simhash.CatalogResolver(), persisted_ids,
            map_upserts, tracks=[gone], download_fn=lambda temp_dir, track: None,
        )


def test_same_audio_skips_persist_and_just_maps_the_server(monkeypatch, tmp_path):
    from tasks import simhash

    known_id = simhash.canonical_id_str(simhash.embedding_signature(_FAKE_EMBEDDING))
    catalog = simhash.CatalogResolver()
    catalog.register(known_id, embedding=_FAKE_EMBEDDING, duration=201.0)

    item = {'Id': 'prov1', 'Name': 'Song', 'AlbumArtist': 'Artist'}
    persisted_ids, map_upserts = [], []
    result = _run_album_impl(
        monkeypatch, tmp_path, item, catalog, persisted_ids, map_upserts
    )

    assert result['status'] == 'SUCCESS'
    assert result['tracks_analyzed'] == 1
    assert persisted_ids == []
    assert map_upserts == [('srv-def', {'prov1': (known_id, 'fingerprint', None)})]


def test_same_audio_with_different_duration_gets_its_own_id(monkeypatch, tmp_path):
    from tasks import simhash

    known_id = simhash.canonical_id_str(simhash.embedding_signature(_FAKE_EMBEDDING))
    catalog = simhash.CatalogResolver()
    catalog.register(known_id, embedding=_FAKE_EMBEDDING, duration=300.0)

    item = {'Id': 'prov1', 'Name': 'Song', 'AlbumArtist': 'Artist'}
    persisted_ids, map_upserts = [], []
    result = _run_album_impl(
        monkeypatch, tmp_path, item, catalog, persisted_ids, map_upserts
    )

    assert result['status'] == 'SUCCESS'
    assert len(persisted_ids) == 1
    assert persisted_ids[0] != known_id
    assert persisted_ids[0].startswith(simhash.CURRENT_ID_HEAD)


def test_same_audio_with_unknown_catalogue_duration_gets_its_own_id(
    monkeypatch, tmp_path
):
    from tasks import simhash

    known_id = simhash.canonical_id_str(simhash.embedding_signature(_FAKE_EMBEDDING))
    catalog = simhash.CatalogResolver()
    catalog.register(known_id, embedding=_FAKE_EMBEDDING)

    item = {'Id': 'prov1', 'Name': 'Song', 'AlbumArtist': 'Artist'}
    persisted_ids, map_upserts = [], []
    result = _run_album_impl(
        monkeypatch, tmp_path, item, catalog, persisted_ids, map_upserts
    )

    assert result['status'] == 'SUCCESS'
    assert len(persisted_ids) == 1
    assert persisted_ids[0] != known_id
    assert persisted_ids[0].startswith(simhash.CURRENT_ID_HEAD)


def test_same_signature_different_audio_gets_its_own_id(monkeypatch, tmp_path):
    from tasks import simhash

    half = simhash.SIGNATURE_BITS // 2
    first = np.concatenate([np.full(half, 1.0), np.full(half, -1.0)]).astype(np.float32)
    second = first.copy()
    second[0:half:2] = 2.0
    second[1:half:2] = 0.1
    second[half::2] = -2.0
    second[half + 1::2] = -0.1
    assert simhash.embedding_signature(first) == simhash.embedding_signature(second)
    assert simhash.cosine_distance(first, second) > 0.01

    taken_id = simhash.canonical_id_str(simhash.embedding_signature(first))
    catalog = simhash.CatalogResolver()
    catalog.register(taken_id, embedding=first)

    item = {'Id': 'prov1', 'Name': 'Song', 'AlbumArtist': 'Artist'}
    persisted_ids, map_upserts = [], []
    result = _run_album_impl(
        monkeypatch, tmp_path, item, catalog, persisted_ids, map_upserts,
        analyzed_embedding=second,
    )

    assert result['status'] == 'SUCCESS'
    assert len(persisted_ids) == 1
    assert persisted_ids[0] != taken_id
    assert persisted_ids[0].startswith(simhash.CURRENT_ID_HEAD)
    assert map_upserts == [('srv-def', {'prov1': (persisted_ids[0], 'fingerprint', None)})]


def test_degenerate_embedding_is_still_mapped_so_it_is_not_re_analyzed_forever(
    monkeypatch, tmp_path
):
    from tasks import simhash

    item = {'Id': 'prov-degenerate', 'Name': 'Song', 'AlbumArtist': 'Artist'}
    persisted_ids, map_upserts = [], []
    result = _run_album_impl(
        monkeypatch,
        tmp_path,
        item,
        simhash.CatalogResolver(),
        persisted_ids,
        map_upserts,
        analyzed_embedding=np.zeros(simhash.SIGNATURE_BITS, dtype=np.float32),
        existing_ids_fn=lambda ids: {i for i in ids if i in persisted_ids},
    )

    expected_id = simhash.unsignable_canonical_id('srv-def', 'prov-degenerate')
    assert result['status'] == 'SUCCESS'
    assert expected_id.startswith('fp_0'), "never a raw provider id in the catalogue"
    assert not simhash.signature_from_canonical_id(expected_id), (
        "and never mistakable for a signature id"
    )
    assert persisted_ids == [expected_id]
    assert map_upserts == [
        ('srv-def', {'prov-degenerate': (expected_id, 'analysis', None)})
    ]
    assert simhash.unsignable_canonical_id('srv-def', 'prov-degenerate') == expected_id, (
        "deterministic, or the track is re-analyzed on every run"
    )
    assert simhash.unsignable_canonical_id('srv-b', 'prov-degenerate') != expected_id, (
        "server-scoped, or two servers' provider ids collide in one namespace"
    )


def test_two_duplicate_files_on_one_server_both_get_a_map_row(monkeypatch, tmp_path):
    from tasks import simhash

    expected_id = simhash.canonical_id_str(simhash.embedding_signature(_FAKE_EMBEDDING))
    track_a = {'Id': 'provA', 'Name': 'Song', 'AlbumArtist': 'Artist'}
    track_b = {'Id': 'provB', 'Name': 'Song (copy)', 'AlbumArtist': 'Artist'}
    persisted_ids, map_upserts = [], []
    result = _run_album_impl(
        monkeypatch, tmp_path, track_a, simhash.CatalogResolver(),
        persisted_ids, map_upserts, tracks=[track_a, track_b],
    )

    assert result['status'] == 'SUCCESS'
    assert result['tracks_analyzed'] == 2
    assert persisted_ids == [expected_id]

    assert len(map_upserts) == 2
    assert {sid for sid, _ in map_upserts} == {'srv-def'}
    merged = {}
    for _sid, mapping in map_upserts:
        merged.update(mapping)
    assert merged == {
        'provA': (expected_id, 'fingerprint', None),
        'provB': (expected_id, 'fingerprint', None),
    }


def test_a_signature_collision_is_refuted_against_the_catalogue_not_the_cache(
    monkeypatch,
):
    import tasks.analysis.helper as helper
    from tasks import simhash

    mine = _FAKE_EMBEDDING
    theirs = np.cos(np.arange(1, 201, dtype=np.float32))
    assert simhash.cosine_distance(mine, theirs) > 0.01, "must be different audio"

    minted = simhash.canonical_id_str(simhash.embedding_signature(mine))
    resolver = simhash.CatalogResolver()
    resolver.register(minted, embedding=mine)

    monkeypatch.setattr(
        helper, 'get_existing_track_ids', lambda ids: {i for i in ids if i == minted}
    )
    monkeypatch.setattr(
        helper, 'catalogue_embedding', lambda item_id: theirs if item_id == minted else None
    )

    kind, settled = helper.claim_new_canonical_id(resolver, minted, mine)

    assert kind == 'new', "a collision with DIFFERENT audio must never be adopted"
    assert settled != minted, "it must step to the next free id, not clobber the row"
    cached = resolver._embedding_for(minted)
    assert simhash.cosine_distance(theirs, cached) <= 0.01, (
        "the refused id must now cache the CATALOGUE's embedding, or the next "
        "copy of this audio resolves straight back onto the row we just refused"
    )


def test_a_failing_stage_never_blocks_a_later_one(monkeypatch, tmp_path):
    import tasks.analysis.helper as helper
    from tasks import simhash

    item = {'Id': 'prov1', 'Name': 'Song', 'AlbumArtist': 'Artist'}
    lyrics_ran = []
    monkeypatch.setattr(
        helper,
        'run_lyrics_for_track',
        lambda *a, **k: lyrics_ran.append(True) or True,
    )

    persisted_ids, map_upserts = [], []
    result = _run_album_impl(
        monkeypatch, tmp_path, item, simhash.CatalogResolver(),
        persisted_ids, map_upserts, clap_broken=True, lyrics_enabled=True,
        existing_ids_fn=lambda ids: set(ids),
    )

    assert result['status'] == 'SUCCESS'
    assert lyrics_ran, "a CLAP failure must not stop lyrics from being analyzed"
    assert result['tracks_not_analyzable'] == 0


def test_a_clap_failure_never_throws_away_a_completed_musicnn_analysis(
    monkeypatch, tmp_path
):
    from tasks import simhash

    item = {'Id': 'prov1', 'Name': 'Song', 'AlbumArtist': 'Artist'}
    persisted_ids, map_upserts = [], []
    result = _run_album_impl(
        monkeypatch, tmp_path, item, simhash.CatalogResolver(),
        persisted_ids, map_upserts, clap_broken=True,
    )

    expected_id = simhash.canonical_id_str(simhash.embedding_signature(_FAKE_EMBEDDING))
    assert result['status'] == 'SUCCESS'
    assert persisted_ids == [expected_id], (
        "the MusiCNN analysis must be persisted even though CLAP produced nothing"
    )
    assert map_upserts == [('srv-def', {'prov1': (expected_id, 'fingerprint', None)})], (
        "and the map row must be written, or the track is re-analyzed forever"
    )
    assert result['tracks_not_analyzable'] == 0, (
        "a CLAP miss on an otherwise-analyzed track is not an unanalyzable track"
    )


def test_every_server_records_its_own_path_on_its_own_map_row(monkeypatch, tmp_path):
    from tasks import simhash
    from tasks.mediaserver import context as ms_context

    item = {
        'Id': 'prov1', 'Name': 'Song', 'AlbumArtist': 'Artist',
        'FilePath': '/music/song.flac',
    }

    default_maps = []
    _run_album_impl(
        monkeypatch, tmp_path, dict(item), simhash.CatalogResolver(), [], default_maps,
    )
    assert default_maps[0][1]['prov1'][2] == '/music/song.flac'

    secondary_item = dict(item, FilePath='/plex-media/song.flac')
    secondary_maps = []
    with ms_context.use_server({'server_id': 'srv-b', 'server_type': 'plex'}):
        _run_album_impl(
            monkeypatch, tmp_path, secondary_item, simhash.CatalogResolver(),
            [], secondary_maps,
        )
    assert secondary_maps[0][0] == 'srv-b'
    assert secondary_maps[0][1]['prov1'][2] == '/plex-media/song.flac'


def test_persist_musicnn_results_never_writes_a_path_to_the_shared_row(monkeypatch):
    import tasks.analysis.helper as helper
    import tasks.analysis.song as song

    calls = []

    def _capture(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(song, 'save_track_analysis_and_embedding', _capture)
    item = {
        'Id': 'p1', 'Name': 'Song', 'AlbumArtist': 'Artist',
        'FilePath': '/music/song.flac', '_catalog_item_id': 'fp_2abc',
    }
    analysis = {
        'tempo': 120.0, 'energy': 0.5, 'key': 'C', 'scale': 'major',
        'duration_seconds': 231.4,
    }
    top_moods = {'happy': 0.9}

    helper.persist_musicnn_results(item, analysis, top_moods, b'emb', 'happy:0.90')

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == (
        'fp_2abc', 'Song', 'Artist', 120.0, 'C', 'major', top_moods, b'emb',
    )
    assert kwargs['energy'] == 0.5
    assert kwargs['other_features'] == 'happy:0.90'
    assert kwargs['duration'] == analysis['duration_seconds']
    assert 'file_path' not in kwargs
    assert item['FilePath'] not in args
    assert item['FilePath'] not in kwargs.values()


def test_revocation_is_checked_once_per_album_not_once_per_track(monkeypatch, tmp_path):
    from unittest.mock import MagicMock
    from tasks import simhash
    import tasks.analysis.album as analysis

    tracks = [
        {'Id': f'prov{i}', 'Name': f'Song {i}', 'AlbumArtist': 'Artist'}
        for i in range(4)
    ]
    job = MagicMock()
    job.id = 'job-1'
    job.meta = {}

    status_calls = []
    monkeypatch.setattr(
        analysis,
        'get_task_statuses',
        lambda ids: status_calls.append(list(ids)) or {i: 'RUNNING' for i in ids if i},
    )
    cancel_reads = []
    monkeypatch.setattr(
        'tasks.task_run._read_task_statuses',
        lambda _conn, ids: cancel_reads.append(list(ids)) or {i: 'RUNNING' for i in ids},
    )
    monkeypatch.setattr(analysis, 'ANALYSIS_MONITOR_DB_INTERVAL', 10_000_000)

    result = _run_album_impl(
        monkeypatch, tmp_path, tracks[0], simhash.CatalogResolver(), [], [],
        tracks=tracks, job=job,
    )

    assert result['status'] == 'SUCCESS'
    assert cancel_reads == [['job-1', 'parent1']], (
        'the pre-flight parent check IS the shared cancel check forced once at '
        'entry, throttled to ANALYSIS_MONITOR_DB_INTERVAL, so the entry check plus '
        'four tracks cost one read of the album row and its parent, not five; the '
        'album has no second reader of its own'
    )


class _AnalysisClock:
    def __init__(self, step_minutes):
        self.now = 1_000_000.0
        self.step_seconds = step_minutes * 60.0
        self.sleeps = 0

    def time(self):
        return self.now

    def monotonic(self):
        return self.now

    def sleep(self, _seconds):
        self.sleeps += 1
        if self.sleeps > 2000:
            raise AssertionError(
                'the analysis drain loop never returned; the parent is hung on an '
                'album job that will never finish'
            )
        self.now += self.step_seconds

    @property
    def elapsed_minutes(self):
        return (self.now - 1_000_000.0) / 60.0


def _run_parent_phase(monkeypatch, albums, tracks_by_album, work_map,
                      baseline_read_error=None, status_calls=None,
                      child_rows=None, extra_jobs=None, wedged=None, cancelled=None,
                      all_live_new=False, wedge_forever=False, busy_sibling=None,
                      neural_available=False):
    import importlib
    import tasks.analysis.main as analysis
    import tasks.analysis.helper as helper
    import tasks.clap_analyzer as clap
    import tasks.task_run as task_run

    registry = importlib.import_module('tasks.mediaserver.registry')

    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: None)

    def _record_status(*args, **kwargs):
        if status_calls is not None:
            status_calls.append(kwargs.get('details') or {})

    def _end_child(task_id, parent_task_id, status, message, error_code=None):
        assert status == config.TASK_STATUS_FAILURE
        assert parent_task_id == 'parent-1'
        assert error_code == ERR_ALBUM_ANALYSIS_FAILED, (
            'an album the stall valve gave up on must carry a structured error code '
            'on its row, or the dashboard shows it as an unknown 9999 failure'
        )
        if status_calls is not None:
            status_calls.append({'message': message})
        if wedged is not None and task_id in wedged:
            wedged.remove(task_id)
            given_up.append(task_id)
        if busy_sibling is not None and task_id == busy_sibling:
            sibling_ended.append(task_id)
        if cancelled is not None:
            cancelled.append(task_id)
        return True

    monkeypatch.setattr(task_run, 'save_task_status', _record_status)
    monkeypatch.setattr(taskqueue, 'end_child', _end_child)
    monkeypatch.setattr(analysis, 'clean_temp', lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, 'get_recent_albums', lambda limit: albums)
    monkeypatch.setattr(
        analysis, 'get_tracks_from_album', lambda album_id: tracks_by_album[album_id]
    )
    monkeypatch.setattr(analysis, '_run_all_index_builds', lambda *a, **k: None)
    monkeypatch.setattr(analysis, 'LYRICS_ENABLED', False)
    monkeypatch.setattr(clap, 'is_clap_available', lambda: False)
    import tasks.neural_fingerprint as neural_fp

    monkeypatch.setattr(neural_fp, 'is_available', lambda: neural_available)
    monkeypatch.setattr(registry, 'get_default_server_id', lambda conn=None: 'srv-def')
    monkeypatch.setattr(
        helper, 'load_server_work_map', lambda *args, **kwargs: work_map
    )

    def forbidden(*args, **kwargs):
        raise AssertionError('the album loop must not query the DB per album')

    for name in ('get_existing_track_ids', 'get_missing_ids_in_table',
                 'get_missing_base_ids', 'get_missing_mood_ids', 'attach_catalog_item_ids'):
        monkeypatch.setattr(helper, name, forbidden)

    enqueued = []
    queued_ids = []

    def _fake_enqueue(func, args=None, **kwargs):
        task_id = kwargs.get('task_id') or f'job-{len(enqueued)}'
        enqueued.append(args)
        queued_ids.append(task_id)
        return task_id

    pending_ids = list(
        row['task_id'] for row in (child_rows or [])
        if row['status'] in (config.TASK_STATUS_NEW, config.TASK_STATUS_RUNNING)
    )
    already_terminal_rows = [
        {
            'task_id': row['task_id'],
            'status': row['status'],
            'sub_type_identifier': row['sub_type_identifier'],
            'details': row.get('details') or {},
        }
        for row in (child_rows or [])
        if row['status'] not in (config.TASK_STATUS_NEW, config.TASK_STATUS_RUNNING)
    ]
    carried_over_read_done = []

    given_up = []
    worker_freed = []
    sibling_ended = []

    def _fake_reap(parent_task_id, conn=None):
        if not carried_over_read_done:
            carried_over_read_done.append(True)
            if baseline_read_error is not None:
                raise baseline_read_error
            return already_terminal_rows
        if wedged is not None:
            wedged.extend(queued_ids)
            queued_ids.clear()
            drained, given_up[:] = list(given_up), []
            if drained:
                worker_freed.append(True)
                return [
                    {
                        'task_id': task_id,
                        'status': config.TASK_STATUS_FAILURE,
                        'sub_type_identifier': f'album-for-{task_id}',
                        'details': {'message': 'gave up'},
                    }
                    for task_id in drained
                ]
            if sibling_ended and wedged:
                worker_freed.append(True)
                return [{
                    'task_id': sibling_ended.pop(0),
                    'status': config.TASK_STATUS_FAILURE,
                    'sub_type_identifier': None,
                    'details': {'message': 'gave up'},
                }]
            if worker_freed and wedged and not wedge_forever:
                return [{
                    'task_id': wedged.pop(0),
                    'status': config.TASK_STATUS_SUCCESS,
                    'sub_type_identifier': 'album-freed',
                    'details': {'tracks_analyzed': 1},
                }]
            return []
        pending_ids.extend(queued_ids)
        queued_ids.clear()
        reaped = [
            {
                'task_id': task_id,
                'status': config.TASK_STATUS_SUCCESS,
                'sub_type_identifier': f'album-for-{task_id}',
                'details': {'tracks_analyzed': 1},
            }
            for task_id in pending_ids
        ]
        pending_ids.clear()
        return reaped

    monkeypatch.setattr(taskqueue, 'enqueue', _fake_enqueue)
    monkeypatch.setattr(taskqueue, 'reap_finished_children', _fake_reap)
    def _fake_live_children(parent_task_id, conn=None):
        if wedged is not None:
            rows = [
                {
                    'task_id': task_id,
                    'sub_type_identifier': f'album-for-{task_id}',
                    'progress': 40 if index == 0 else 0,
                    'status': (
                        config.TASK_STATUS_NEW
                        if all_live_new
                        else (
                            config.TASK_STATUS_RUNNING if index == 0
                            else config.TASK_STATUS_NEW
                        )
                    ),
                    'task_type': 'album_analysis',
                }
                for index, task_id in enumerate(wedged)
            ]
            if busy_sibling is not None and not sibling_ended:
                rows.insert(0, {
                    'task_id': busy_sibling,
                    'sub_type_identifier': None,
                    'progress': 0,
                    'status': config.TASK_STATUS_RUNNING,
                    'task_type': 'index_rebuild',
                })
            return rows
        return [
            {'task_id': row['task_id'], 'sub_type_identifier': row['sub_type_identifier']}
            for row in (child_rows or [])
            if row['status'] in (config.TASK_STATUS_NEW, config.TASK_STATUS_RUNNING)
        ]

    monkeypatch.setattr(taskqueue, 'live_children', _fake_live_children)
    if child_rows:
        monkeypatch.setattr(analysis.time, 'sleep', lambda *a, **k: None)

    from error.error_manager import AudioMuseError

    try:
        result = analysis._run_analysis_server_task_impl(
            0, 5, server_id='srv-def', task_id='parent-1'
        )
    except AudioMuseError as exc:
        result = {'status': 'FAIL', 'message': str(exc)}
    return result, enqueued


def test_union_run_counts_albums_across_every_server(monkeypatch):
    import tasks.analysis.main as analysis

    servers = [
        {'server_id': 'a', 'name': 'A', 'is_default': True},
        {'server_id': 'b', 'name': 'B', 'is_default': False},
    ]
    albums_by_server = {'a': [{'Id': 'a1'}, {'Id': 'a2'}], 'b': [{'Id': 'b1'}]}
    monkeypatch.setattr(analysis, '_enabled_analysis_servers', lambda scope: servers)
    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: None)
    monkeypatch.setattr(analysis, '_run_all_index_builds', lambda *a, **k: None)
    monkeypatch.setattr(
        analysis,
        '_albums_per_server',
        lambda servers_, limit: [albums_by_server[s['server_id']] for s in servers_],
    )

    calls = []

    def fake_phase(*args, server_id=None, albums=None, albums_offset=0,
                   albums_total=None, **kwargs):
        calls.append((server_id, len(albums), albums_offset, albums_total))
        return {'status': 'SUCCESS'}

    monkeypatch.setattr(analysis, 'run_analysis_server_task', fake_phase)

    analysis.run_analysis_task(0, 5)

    assert calls == [('a', 2, 0, 3), ('b', 1, 2, 3)]


def test_settled_library_enqueues_nothing_and_never_queries_per_album(monkeypatch):
    import tasks.analysis.helper as helper

    albums = [{'Id': f'al{i}', 'Name': f'Album {i}'} for i in range(3)]
    tracks_by_album = {
        f'al{i}': [{'Id': f'p{i}-{t}', 'Name': 't'} for t in range(2)]
        for i in range(3)
    }
    work_map = {
        f'p{i}-{t}': helper.WORK_MUSICNN | helper.WORK_BASE
        for i in range(3) for t in range(2)
    }

    result, enqueued = _run_parent_phase(monkeypatch, albums, tracks_by_album, work_map)

    assert result['status'] == 'SUCCESS'
    assert enqueued == []
    assert result['message'] == 'Albums 3/3'


def test_a_track_without_its_neural_fingerprint_gets_its_album_enqueued_only_when_the_model_exists(monkeypatch):
    import tasks.analysis.helper as helper

    albums = [{'Id': 'al0', 'Name': 'Album 0'}]
    tracks_by_album = {'al0': [{'Id': 'done', 'Name': 't'}, {'Id': 'no-neural', 'Name': 't'}]}
    work_map = {
        'done': helper.WORK_MUSICNN | helper.WORK_BASE | helper.WORK_NEURAL,
        'no-neural': helper.WORK_MUSICNN | helper.WORK_BASE,
    }

    result, enqueued = _run_parent_phase(monkeypatch, albums, tracks_by_album, dict(work_map))
    assert result['status'] == 'SUCCESS'
    assert enqueued == []

    result, enqueued = _run_parent_phase(
        monkeypatch, albums, tracks_by_album, dict(work_map), neural_available=True
    )
    assert result['status'] == 'SUCCESS'
    assert [args[0] for args in enqueued] == ['al0']
    assert helper.work_done_bits(False, False, True) == (
        helper.WORK_MUSICNN | helper.WORK_BASE | helper.WORK_NEURAL
    )


def test_album_with_one_unanalyzed_track_is_still_enqueued(monkeypatch):
    import tasks.analysis.helper as helper

    albums = [{'Id': 'al0', 'Name': 'Album 0'}, {'Id': 'al1', 'Name': 'Album 1'}]
    tracks_by_album = {
        'al0': [{'Id': 'done-1', 'Name': 't'}, {'Id': 'done-2', 'Name': 't'}],
        'al1': [{'Id': 'done-3', 'Name': 't'}, {'Id': 'missing', 'Name': 't'}],
    }
    work_map = {
        'done-1': helper.WORK_MUSICNN | helper.WORK_BASE,
        'done-2': helper.WORK_MUSICNN | helper.WORK_BASE,
        'done-3': helper.WORK_MUSICNN | helper.WORK_BASE,
    }

    result, enqueued = _run_parent_phase(monkeypatch, albums, tracks_by_album, work_map)

    assert result['status'] == 'SUCCESS'
    assert [args[0] for args in enqueued] == ['al1']
    assert result['message'] == 'Albums 2/2'


def test_phase_outcome_never_reports_more_albums_than_the_total():
    import tasks.analysis.main as analysis

    message, status, _ = analysis._phase_outcome(
        7523, 6949, albums_launched=10, failed_count=0,
        failed_errors=[], albums_work_check_failed=0,
    )

    assert message == 'Albums 6949/6949'
    assert status == 'SUCCESS'


def test_retry_with_stale_child_rows_counts_each_album_once(monkeypatch):
    albums = [{'Id': f'al{i}', 'Name': f'Album {i}'} for i in range(3)]
    tracks_by_album = {f'al{i}': [{'Id': f'p{i}', 'Name': 't'}] for i in range(3)}
    work_map = {}
    child_rows = [
        {
            'task_id': 'stale-done-1', 'status': 'SUCCESS',
            'sub_type_identifier': 'al0', 'details': {'tracks_analyzed': 4},
        }
    ]

    status_calls = []
    result, enqueued = _run_parent_phase(
        monkeypatch, albums, tracks_by_album, work_map,
        child_rows=child_rows, status_calls=status_calls,
    )

    assert result['status'] == 'SUCCESS'
    assert result['message'] == 'Albums 3/3'
    assert result['albums_completed'] == 3
    assert [args[0] for args in enqueued] == ['al0', 'al1', 'al2']
    assert result['tracks_analyzed'] == 7
    reported = [d['albums_completed'] for d in status_calls if 'albums_completed' in d]
    assert reported
    assert max(reported) <= 3


def test_baseline_read_failure_is_absorbed_and_does_not_inflate_the_track_tally(
    monkeypatch, caplog
):
    import logging

    albums = [{'Id': f'al{i}', 'Name': f'Album {i}'} for i in range(3)]
    tracks_by_album = {f'al{i}': [{'Id': f'p{i}', 'Name': 't'}] for i in range(3)}
    work_map = {}

    status_calls = []
    with caplog.at_level(logging.ERROR, logger='tasks.analysis.main'):
        result, enqueued = _run_parent_phase(
            monkeypatch, albums, tracks_by_album, work_map,
            baseline_read_error=RuntimeError('db blip while reading the baseline'),
            status_calls=status_calls,
        )

    assert any(
        'Could not clear the finished album jobs' in record.getMessage()
        for record in caplog.records
    )
    assert result['status'] == 'SUCCESS'
    assert result['message'] == 'Albums 3/3'
    assert result['albums_completed'] == 3
    assert [args[0] for args in enqueued] == ['al0', 'al1', 'al2']
    assert result['tracks_analyzed'] == 3
    reported = [d['albums_completed'] for d in status_calls if 'albums_completed' in d]
    assert reported
    assert max(reported) <= 3


def test_retry_adopts_previous_attempts_running_album_instead_of_duplicating(monkeypatch):
    albums = [{'Id': 'al0', 'Name': 'Album 0'}]
    tracks_by_album = {'al0': [{'Id': 'p0', 'Name': 't'}]}
    work_map = {}
    child_rows = [
        {'task_id': 'stale-1', 'status': 'RUNNING', 'sub_type_identifier': 'al0'}
    ]
    result, enqueued = _run_parent_phase(
        monkeypatch, albums, tracks_by_album, work_map, child_rows=child_rows,
    )

    assert result['status'] == 'SUCCESS'
    assert enqueued == []
    assert result['message'] == 'Albums 1/1'


def test_the_monitor_lists_the_live_children_inside_the_reap_transaction(monkeypatch):
    from unittest.mock import MagicMock
    import tasks.analysis.main as analysis
    from tasks import recovery

    db = MagicMock()
    monkeypatch.setattr(analysis, 'get_db', lambda: db)
    seen = []

    def spy(parent_task_id, prefix=None, conn=None):
        seen.append(conn)
        return recovery.child_marks(parent_task_id, prefix=prefix, conn=conn)

    monkeypatch.setattr(analysis, 'child_marks', spy)
    clock = _AnalysisClock(step_minutes=30)
    monkeypatch.setattr(analysis, 'time', clock)
    monkeypatch.setattr(analysis, 'ANALYSIS_MONITOR_DB_INTERVAL', 0)
    wedged, cancelled = [], []
    _run_parent_phase(
        monkeypatch,
        [{'Id': 'al0', 'Name': 'Album 0'}],
        {'al0': [{'Id': 'p0', 'Name': 't'}]},
        {},
        child_rows=[],
        wedged=wedged,
        cancelled=cancelled,
    )

    assert seen
    assert all(conn is db for conn in seen), (
        'the reap and the list of live children are one transaction: listing on '
        'its own connection resolves get_db(), the SAME Flask connection the reap '
        'is open on, and COMMITS it, so the rollback the monitor promises on a '
        'later failure undoes nothing while the restored counters forget the '
        'albums the committed reap already deleted'
    )


class TestAnalysisStallValve:
    @staticmethod
    def _drive(monkeypatch, step_minutes):
        import tasks.analysis.main as analysis

        clock = _AnalysisClock(step_minutes=step_minutes)
        monkeypatch.setattr(analysis, 'time', clock)
        monkeypatch.setattr(analysis, 'ANALYSIS_MONITOR_DB_INTERVAL', 0)
        wedged, cancelled, status_calls = [], [], []
        result, enqueued = _run_parent_phase(
            monkeypatch,
            [{'Id': 'al0', 'Name': 'Album 0'}],
            {'al0': [{'Id': 'p0', 'Name': 't'}]},
            {},
            child_rows=[],
            wedged=wedged,
            cancelled=cancelled,
            status_calls=status_calls,
        )
        return result, cancelled, clock, status_calls

    def test_an_album_that_never_returns_is_given_up_on_and_the_run_finishes(
        self, monkeypatch
    ):
        result, cancelled, clock, status_calls = self._drive(monkeypatch, 30)

        assert len(cancelled) == 1, (
            'the album job holds its advisory lock while its worker is alive, so '
            'reclaim will never take it and only the parent can end this wait'
        )
        assert clock.elapsed_minutes >= config.ANALYSIS_STALL_TIMEOUT_MINUTES
        assert any(
            'gave up on this job' in str(details.get('message', ''))
            for details in status_calls
        ), 'the album row has to say why it was ended, not just stop'

    def test_a_wedge_while_the_dispatch_queue_is_full_is_given_up_on_too(
        self, monkeypatch
    ):
        import tasks.analysis.main as analysis

        monkeypatch.setattr(analysis, 'MAX_QUEUED_ANALYSIS_JOBS', 1)
        clock = _AnalysisClock(step_minutes=30)
        monkeypatch.setattr(analysis, 'time', clock)
        monkeypatch.setattr(analysis, 'ANALYSIS_MONITOR_DB_INTERVAL', 0)
        wedged, cancelled = [], []

        _run_parent_phase(
            monkeypatch,
            [{'Id': 'al0', 'Name': 'Album 0'}, {'Id': 'al1', 'Name': 'Album 1'}],
            {'al0': [{'Id': 'p0', 'Name': 't'}], 'al1': [{'Id': 'p1', 'Name': 't'}]},
            {},
            child_rows=[], wedged=wedged, cancelled=cancelled,
        )

        assert cancelled, (
            'the parent blocks here, not in the tail drain, for any library bigger '
            'than MAX_QUEUED_ANALYSIS_JOBS: the queue fills, one album wedges, and '
            'no later album is ever dispatched, so a valve on the tail alone never '
            'runs. Its own progress writes also keep the parent row fresh, so the '
            'wedged-main nudge cannot see this either'
        )

    def test_only_the_album_holding_the_worker_is_given_up_on(self, monkeypatch):
        import tasks.analysis.main as analysis

        clock = _AnalysisClock(step_minutes=30)
        monkeypatch.setattr(analysis, 'time', clock)
        monkeypatch.setattr(analysis, 'ANALYSIS_MONITOR_DB_INTERVAL', 0)
        albums = [{'Id': f'al{i}', 'Name': f'Album {i}'} for i in range(3)]
        wedged, cancelled = [], []

        result, _enqueued = _run_parent_phase(
            monkeypatch,
            albums,
            {a['Id']: [{'Id': f"p{a['Id']}", 'Name': 't'}] for a in albums},
            {},
            child_rows=[], wedged=wedged, cancelled=cancelled,
        )

        assert len(cancelled) == 1, (
            'only one album is held by a worker; the other two are queued behind it '
            'and are not wedged at all. Failing them too would burn a whole '
            'MAX_QUEUED_ANALYSIS_JOBS window of albums nothing had even started, and '
            'save_task_status NULLs func/payload on a terminal row so they could '
            'never be claimed again'
        )
        assert '2 could not be analyzed' not in result['message']
        assert result['message'].startswith('Albums 3/3'), (
            'once the album holding the worker is ended the worker is free, so the '
            'albums queued behind it still get analysed in this same run'
        )

    def test_the_index_rebuild_hogging_the_only_worker_is_the_victim(
        self, monkeypatch
    ):
        import tasks.analysis.main as analysis

        clock = _AnalysisClock(step_minutes=30)
        monkeypatch.setattr(analysis, 'time', clock)
        monkeypatch.setattr(analysis, 'ANALYSIS_MONITOR_DB_INTERVAL', 0)
        albums = [{'Id': f'al{i}', 'Name': f'Album {i}'} for i in range(3)]
        wedged, cancelled = [], []

        result, _enqueued = _run_parent_phase(
            monkeypatch,
            albums,
            {a['Id']: [{'Id': f"p{a['Id']}", 'Name': 't'}] for a in albums},
            {},
            child_rows=[], wedged=wedged, cancelled=cancelled,
            all_live_new=True, busy_sibling='rebuild-1',
        )

        assert cancelled == ['rebuild-1'], (
            'this task puts index_rebuild children on the SAME single-worker default '
            'queue as its albums, so while one runs no album can start. Counting only '
            'the albums made that look like total silence and failed every queued '
            'album instead of the rebuild that was starving them'
        )
        assert result['message'].startswith('Albums 3/3'), (
            'ending the rebuild frees the one worker, so the albums it was starving '
            'are analysed in this same run'
        )

    def test_the_abandoned_album_is_reported_as_a_failure_not_as_analysed(
        self, monkeypatch
    ):
        result, _cancelled, _clock, _status = self._drive(monkeypatch, 30)

        assert 'could not be analyzed' in result['message'], (
            'giving up on an album must land in the failure tally the run reports; '
            'counting it as done would claim a library was analysed when it was not'
        )

    def test_a_worker_that_wedges_on_every_album_ends_the_run_at_the_cap(
        self, monkeypatch
    ):
        import tasks.analysis.main as analysis

        monkeypatch.setattr(analysis, 'MAX_QUEUED_ANALYSIS_JOBS', 1)
        monkeypatch.setattr(analysis, 'ANALYSIS_MAX_STALL_GIVE_UPS', 2)
        clock = _AnalysisClock(step_minutes=30)
        monkeypatch.setattr(analysis, 'time', clock)
        monkeypatch.setattr(analysis, 'ANALYSIS_MONITOR_DB_INTERVAL', 0)
        albums = [{'Id': f'al{i}', 'Name': f'Album {i}'} for i in range(10)]
        wedged, cancelled = [], []

        result, enqueued = _run_parent_phase(
            monkeypatch,
            albums,
            {a['Id']: [{'Id': f"p{a['Id']}", 'Name': 't'}] for a in albums},
            {},
            child_rows=[], wedged=wedged, cancelled=cancelled,
            wedge_forever=True,
        )

        assert len(enqueued) <= 3, (
            'every album this worker claims wedges, so without a bound the valve '
            'just fires once per album and the run lasts one stall window times '
            'the whole library instead of ending; the parent keeps its own row '
            'fresh while it waits, so the wedged-main nudge never sees it either'
        )
        assert 'Albums ' in result['message'], (
            'the run has to finish and report what it did analyse, not hang'
        )
        assert clock.sleeps < 2000

    def test_all_queued_albums_with_nothing_running_are_cleared_out(self, monkeypatch):
        import tasks.analysis.main as analysis

        clock = _AnalysisClock(step_minutes=30)
        monkeypatch.setattr(analysis, 'time', clock)
        monkeypatch.setattr(analysis, 'ANALYSIS_MONITOR_DB_INTERVAL', 0)
        albums = [{'Id': f'al{i}', 'Name': f'Album {i}'} for i in range(3)]
        wedged, cancelled = [], []

        result, _enqueued = _run_parent_phase(
            monkeypatch,
            albums,
            {a['Id']: [{'Id': f"p{a['Id']}", 'Name': 't'}] for a in albums},
            {},
            child_rows=[], wedged=wedged, cancelled=cancelled,
            all_live_new=True,
        )

        assert len(cancelled) == 3, (
            'with nothing RUNNING and nothing progressing for the whole window, '
            'the queue itself is the wedge: every queued album is failed so the '
            'run ends instead of waiting forever on workers that never pick them up'
        )
        assert '3 could not be analyzed' in result['message']


def test_retry_reenqueues_an_album_whose_child_row_is_gone(monkeypatch):
    albums = [{'Id': 'al0', 'Name': 'Album 0'}]
    tracks_by_album = {'al0': [{'Id': 'p0', 'Name': 't'}]}
    work_map = {}

    result, enqueued = _run_parent_phase(
        monkeypatch, albums, tracks_by_album, work_map, child_rows=[],
    )

    assert result['status'] == 'SUCCESS'
    assert [args[0] for args in enqueued] == ['al0']
    assert result['message'] == 'Albums 1/1'


def test_unknown_catalogue_track_requires_real_musicnn_analysis():
    from tasks.analysis.helper import TrackPlan, plan_track_stages

    assert plan_track_stages(
        'provider-new',
        existing_ids={'fp_existing'},
        missing_clap_ids={'provider-new'},
        missing_lyrics_ids={'provider-new'},
        missing_base_ids=set(),
        lyrics_enabled=True,
    ) == TrackPlan(musicnn=True, clap=True, lyrics=True)


def test_a_song_missing_only_its_mood_tags_is_not_a_new_song():
    from tasks.analysis.helper import TrackPlan, plan_track_stages

    plan = plan_track_stages(
        'fp_known', existing_ids=set(), missing_clap_ids={'fp_known'}, missing_lyrics_ids=set(),
        missing_base_ids=set(), lyrics_enabled=True, missing_mood_ids={'fp_known'},
    )
    assert plan == TrackPlan(musicnn=False, clap=True, lyrics=False, moods=True)
    assert plan.needs_audio and plan.describe() == 'MusiCNN moods + CLAP'
    only_moods = TrackPlan(musicnn=False, clap=False, lyrics=False, moods=True)
    assert only_moods.any_stage and only_moods.needs_audio


class TestFindOnnxName:
    def test_direct_match(self):
        names = ['model/Placeholder', 'model/dense/BiasAdd']
        result = _find_onnx_name('model/Placeholder', names)
        assert result == 'model/Placeholder'

    def test_strip_colon_suffix(self):
        names = ['model/Placeholder', 'model/dense/BiasAdd']
        result = _find_onnx_name('model/Placeholder:0', names)
        assert result == 'model/Placeholder'

    def test_extract_last_part_after_slash(self):
        names = ['Placeholder', 'BiasAdd']
        result = _find_onnx_name('model/dense/Placeholder:0', names)
        assert result == 'Placeholder'

    def test_replace_slash_with_underscore(self):
        names = ['model_Placeholder', 'model_dense_BiasAdd']
        result = _find_onnx_name('model/Placeholder:0', names)
        assert result == 'model_Placeholder'

    def test_fallback_to_first_name(self):
        names = ['first_input', 'second_input']
        result = _find_onnx_name('completely_unknown_name', names)
        assert result == 'first_input'

    def test_empty_names_list(self):
        names = []
        result = _find_onnx_name('any_name', names)
        assert result is None

    def test_complex_tensorflow_name(self):
        names = ['serving_default_model_Placeholder']
        result = _find_onnx_name('serving_default_model_Placeholder:0', names)
        assert result == 'serving_default_model_Placeholder'

    def test_nested_path_extraction(self):
        names = ['BiasAdd']
        result = _find_onnx_name('model/layer1/layer2/BiasAdd:0', names)
        assert result == 'BiasAdd'


class TestRunInference:
    def test_successful_inference_direct_match(self):
        mock_session = Mock()

        mock_input = Mock()
        mock_input.name = 'model/Placeholder'
        mock_session.get_inputs.return_value = [mock_input]

        mock_output = Mock()
        mock_output.name = 'model/dense/BiasAdd'
        mock_session.get_outputs.return_value = [mock_output]

        expected_result = np.array([[0.1, 0.2, 0.3]])
        mock_session.run.return_value = [expected_result]

        feed_dict = {'model/Placeholder': np.random.rand(1, 10)}
        result = run_inference(mock_session, feed_dict, 'model/dense/BiasAdd')

        assert result is not None
        np.testing.assert_array_equal(result, expected_result)
        mock_session.run.assert_called_once()

    def test_inference_with_tensorflow_style_names(self):
        mock_session = Mock()

        mock_input = Mock()
        mock_input.name = 'model_Placeholder'
        mock_session.get_inputs.return_value = [mock_input]

        mock_output = Mock()
        mock_output.name = 'output'
        mock_session.get_outputs.return_value = [mock_output]

        expected_result = np.array([[0.5]])
        mock_session.run.return_value = [expected_result]

        feed_dict = {'model/Placeholder:0': np.random.rand(1, 5)}
        result = run_inference(mock_session, feed_dict)

        assert result is not None
        np.testing.assert_array_equal(result, expected_result)

    def test_inference_without_output_tensor_name(self):
        mock_session = Mock()

        mock_input = Mock()
        mock_input.name = 'input'
        mock_session.get_inputs.return_value = [mock_input]

        mock_output1 = Mock()
        mock_output1.name = 'first_output'
        mock_output2 = Mock()
        mock_output2.name = 'second_output'
        mock_session.get_outputs.return_value = [mock_output1, mock_output2]

        expected_result = np.array([[1.0, 2.0]])
        mock_session.run.return_value = [expected_result]

        feed_dict = {'input': np.random.rand(1, 3)}
        result = run_inference(mock_session, feed_dict, output_tensor_name=None)

        assert result is not None
        mock_session.run.assert_called_with(['first_output'], {'input': feed_dict['input']})

    def test_inference_with_multiple_inputs(self):
        mock_session = Mock()

        mock_input1 = Mock()
        mock_input1.name = 'input1'
        mock_input2 = Mock()
        mock_input2.name = 'input2'
        mock_session.get_inputs.return_value = [mock_input1, mock_input2]

        mock_output = Mock()
        mock_output.name = 'output'
        mock_session.get_outputs.return_value = [mock_output]

        expected_result = np.array([[0.7]])
        mock_session.run.return_value = [expected_result]

        rng = np.random.default_rng(0)
        feed_dict = {'input1': rng.random((1, 5)), 'input2': rng.random((1, 3))}
        result = run_inference(mock_session, feed_dict)

        assert result is not None
        call_args = mock_session.run.call_args
        assert 'input1' in call_args[0][1]
        assert 'input2' in call_args[0][1]

    def test_inference_returns_none_when_input_mapping_fails(self):
        mock_session = Mock()

        mock_session.get_inputs.return_value = []

        mock_output = Mock()
        mock_output.name = 'output'
        mock_session.get_outputs.return_value = [mock_output]

        feed_dict = {'unknown_input': np.random.rand(1, 5)}
        result = run_inference(mock_session, feed_dict)

        assert result is None

    def test_inference_returns_none_when_no_outputs(self):
        mock_session = Mock()

        mock_input = Mock()
        mock_input.name = 'input'
        mock_session.get_inputs.return_value = [mock_input]

        mock_session.get_outputs.return_value = []

        feed_dict = {'input': np.random.rand(1, 5)}
        result = run_inference(mock_session, feed_dict)

        assert result is None

    def test_inference_with_path_based_name_mapping(self):
        mock_session = Mock()

        mock_input = Mock()
        mock_input.name = 'Placeholder'
        mock_session.get_inputs.return_value = [mock_input]

        mock_output = Mock()
        mock_output.name = 'BiasAdd'
        mock_session.get_outputs.return_value = [mock_output]

        expected_result = np.array([[0.3, 0.4]])
        mock_session.run.return_value = [expected_result]

        feed_dict = {'model/dense/Placeholder:0': np.random.rand(1, 8)}
        result = run_inference(mock_session, feed_dict, 'model/dense/BiasAdd:0')

        assert result is not None
        np.testing.assert_array_equal(result, expected_result)

    def test_inference_with_underscore_conversion(self):
        mock_session = Mock()

        mock_input = Mock()
        mock_input.name = 'model_Placeholder'
        mock_session.get_inputs.return_value = [mock_input]

        mock_output = Mock()
        mock_output.name = 'model_output'
        mock_session.get_outputs.return_value = [mock_output]

        expected_result = np.array([[0.6]])
        mock_session.run.return_value = [expected_result]

        feed_dict = {'model/Placeholder': np.random.rand(1, 4)}
        result = run_inference(mock_session, feed_dict, 'model/output')

        assert result is not None
        np.testing.assert_array_equal(result, expected_result)

    def test_inference_result_unwrapping(self):
        mock_session = Mock()

        mock_input = Mock()
        mock_input.name = 'input'
        mock_session.get_inputs.return_value = [mock_input]

        mock_output = Mock()
        mock_output.name = 'output'
        mock_session.get_outputs.return_value = [mock_output]

        expected_array = np.array([[1.0, 2.0, 3.0]])
        mock_session.run.return_value = [expected_array]

        feed_dict = {'input': np.random.rand(1, 5)}
        result = run_inference(mock_session, feed_dict)

        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, expected_array)

    def test_inference_with_empty_result_list(self):
        mock_session = Mock()

        mock_input = Mock()
        mock_input.name = 'input'
        mock_session.get_inputs.return_value = [mock_input]

        mock_output = Mock()
        mock_output.name = 'output'
        mock_session.get_outputs.return_value = [mock_output]

        mock_session.run.return_value = []

        feed_dict = {'input': np.random.rand(1, 5)}
        result = run_inference(mock_session, feed_dict)

        assert result == []


class TestSigmoid:
    def test_sigmoid_basic(self):
        result = sigmoid(0)
        assert np.isclose(result, 0.5)

    def test_sigmoid_positive(self):
        result = sigmoid(2.0)
        assert result > 0.5
        assert result < 1.0

    def test_sigmoid_negative(self):
        result = sigmoid(-2.0)
        assert result > 0.0
        assert result < 0.5

    def test_sigmoid_array(self):
        x = np.array([0, 1, -1, 2, -2])
        result = sigmoid(x)

        assert len(result) == 5
        assert np.all(result > 0)
        assert np.all(result < 1)
        assert np.isclose(result[0], 0.5)

    def test_sigmoid_numerical_stability_large_positive(self):
        result = sigmoid(100)
        assert np.isfinite(result)
        assert np.isclose(result, 1.0)

    def test_sigmoid_numerical_stability_large_negative(self):
        result = sigmoid(-100)
        assert np.isfinite(result)
        assert np.isclose(result, 0.0)

    def test_sigmoid_symmetry(self):
        x = 1.5
        assert np.isclose(sigmoid(x) + sigmoid(-x), 1.0)


class TestRobustLoadAudioWithFallback:
    @patch('tasks.analysis.song.librosa.load')
    def test_successful_direct_load(self, mock_librosa_load):
        expected_audio = np.random.rand(16000)
        expected_sr = 16000
        mock_librosa_load.return_value = (expected_audio, expected_sr)

        audio, sr = robust_load_audio_with_fallback('test.mp3', target_sr=16000)

        assert audio is not None
        assert sr == expected_sr
        np.testing.assert_array_equal(audio, expected_audio)
        mock_librosa_load.assert_called_once()

    @patch('tasks.analysis.song.librosa.load')
    def test_direct_load_with_custom_sample_rate(self, mock_librosa_load):
        expected_audio = np.random.rand(22050)
        expected_sr = 22050
        mock_librosa_load.return_value = (expected_audio, expected_sr)

        audio, sr = robust_load_audio_with_fallback('test.wav', target_sr=22050)

        assert sr == 22050
        mock_librosa_load.assert_called_once_with('test.wav', sr=22050, mono=True, duration=600)

    @patch('tasks.analysis.song.librosa.load')
    @patch('tasks.analysis.song._decode_audio_isolated')
    def test_fallback_on_librosa_failure(self, mock_pyav_decode, mock_librosa_load):
        mock_librosa_load.side_effect = Exception("Librosa failed")
        mock_pyav_decode.return_value = (np.random.rand(16000).astype(np.float32), 16000)

        audio, sr = robust_load_audio_with_fallback('corrupted.mp3')

        assert audio is not None
        assert sr == 16000
        mock_pyav_decode.assert_called_once_with('corrupted.mp3', 16000)

    @patch('tasks.analysis.song.librosa.load')
    @patch('tasks.analysis.song._decode_audio_isolated')
    def test_returns_none_on_empty_audio(self, mock_pyav_decode, mock_librosa_load):
        mock_librosa_load.return_value = (np.array([]), 16000)
        mock_pyav_decode.return_value = (np.array([], dtype=np.float32), None)

        audio, sr = robust_load_audio_with_fallback('empty.mp3')

        assert audio is None
        assert sr is None

    @patch('tasks.analysis.song.librosa.load')
    @patch('tasks.analysis.song._decode_audio_isolated')
    def test_returns_none_on_none_audio(self, mock_pyav_decode, mock_librosa_load):
        mock_librosa_load.return_value = (None, 16000)
        mock_pyav_decode.return_value = (np.array([], dtype=np.float32), None)

        audio, sr = robust_load_audio_with_fallback('invalid.mp3')

        assert audio is None
        assert sr is None

    @patch('tasks.analysis.song.librosa.load')
    @patch('tasks.analysis.song._decode_audio_isolated')
    def test_fallback_handles_silent_audio(self, mock_pyav_decode, mock_librosa_load):
        mock_librosa_load.side_effect = Exception("Librosa failed")
        mock_pyav_decode.return_value = (np.zeros(16000, dtype=np.float32), 16000)

        audio, sr = robust_load_audio_with_fallback('silent.mp3')

        assert audio is None
        assert sr is None

    @patch('tasks.analysis.song.librosa.load')
    @patch('tasks.analysis.song._decode_audio_isolated')
    def test_fallback_handles_decode_failure(self, mock_pyav_decode, mock_librosa_load):
        mock_librosa_load.side_effect = Exception("Librosa failed")
        mock_pyav_decode.side_effect = Exception("PyAV failed")

        audio, sr = robust_load_audio_with_fallback('corrupted.mp3')

        assert audio is None
        assert sr is None

    @patch('tasks.analysis.song.librosa.load')
    @patch('tasks.analysis.song._decode_audio_isolated')
    def test_an_interrupted_decode_is_raised_instead_of_reported_unreadable(
        self, mock_pyav_decode, mock_librosa_load
    ):
        from tasks.analysis.song import AudioDecodeInterrupted

        mock_librosa_load.side_effect = Exception("Librosa failed")
        mock_pyav_decode.side_effect = AudioDecodeInterrupted("killed")

        with pytest.raises(AudioDecodeInterrupted):
            robust_load_audio_with_fallback('corrupted.mp3')

    @patch('tasks.analysis.song.librosa.load')
    def test_uses_audio_load_timeout_config(self, mock_librosa_load):
        mock_librosa_load.return_value = (np.random.rand(16000), 16000)

        robust_load_audio_with_fallback('test.mp3', target_sr=16000)

        call_args = mock_librosa_load.call_args
        assert 'duration' in call_args.kwargs
        assert call_args.kwargs['duration'] == 600


class TestPyAVRejectsWhatIsMostlyLost:
    RATE = 44100

    def _write_mp3(self, path, seconds):
        import av

        with av.open(str(path), 'w') as container:
            stream = container.add_stream('mp3', rate=self.RATE)
            stream.layout = 'stereo'
            n = int(self.RATE * seconds)
            t = np.arange(n, dtype=np.float32) / self.RATE
            data = np.vstack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 660 * t)])
            data = (data * 0.5 * 32767).astype(np.int16)
            frame = av.AudioFrame.from_ndarray(
                data.T.reshape(1, -1), format='s16', layout='stereo'
            )
            frame.sample_rate = self.RATE
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)

    def test_a_lightly_damaged_file_stays_above_the_floor(self, tmp_path):
        good = tmp_path / 'good.mp3'
        bad = tmp_path / 'nicked.mp3'
        self._write_mp3(good, 10.0)
        raw = bytearray(good.read_bytes())
        offset = len(raw) // 2
        raw[offset:offset + 383] = (bytes([0x0b, 0x4e, 0x88, 0xf9]) * 383)[:383]
        bad.write_bytes(bytes(raw))

        audio, sr = _decode_audio_with_pyav(str(bad), None)

        assert audio.size / sr > 9.0

    def test_losing_most_of_the_declared_duration_is_rejected(self, tmp_path, caplog):
        good = tmp_path / 'good.mp3'
        stump = tmp_path / 'stump.mp3'
        self._write_mp3(good, 10.0)
        raw = good.read_bytes()
        stump.write_bytes(raw[: len(raw) // 4])

        with caplog.at_level(logging.ERROR, logger='tasks.pyav_decode'):
            audio, _sr = _decode_audio_with_pyav(str(stump), None)

        assert audio.size == 0
        assert 'not decodable' in caplog.text

    def test_the_floor_only_applies_once_librosa_has_given_up(self, tmp_path):
        good = tmp_path / 'good.mp3'
        stump = tmp_path / 'stump.mp3'
        self._write_mp3(good, 10.0)
        raw = good.read_bytes()
        stump.write_bytes(raw[: len(raw) // 4])

        kept, _sr = robust_load_audio_with_fallback(str(stump), target_sr=None)
        assert kept is not None
        assert kept.size > 0

        with patch('tasks.analysis.song.librosa.load', side_effect=RuntimeError('boom')):
            audio, sr = robust_load_audio_with_fallback(str(stump), target_sr=None)

        assert audio is None
        assert sr is None

    def test_lowering_the_floor_to_zero_accepts_anything_that_decodes(self, tmp_path):
        from tasks.analysis import song as song_mod

        good = tmp_path / 'good.mp3'
        stump = tmp_path / 'stump.mp3'
        self._write_mp3(good, 10.0)
        raw = good.read_bytes()
        stump.write_bytes(raw[: len(raw) // 4])

        with patch.object(song_mod, 'AUDIO_MIN_DECODED_FRACTION', 0.0):
            audio, _sr = _decode_audio_with_pyav(str(stump), None)

        assert audio.size > 0

    def test_the_load_timeout_cap_is_not_mistaken_for_a_loss(self, tmp_path):
        from tasks.analysis import song as song_mod

        path = tmp_path / 'long.mp3'
        self._write_mp3(path, 4.0)
        with patch.object(song_mod, 'AUDIO_LOAD_TIMEOUT', 2):
            audio, sr = _decode_audio_with_pyav(str(path), None)

        assert audio.size > 0
        assert audio.size / sr <= 2.5

    def test_an_unknown_declared_duration_never_rejects(self):
        from tasks import pyav_decode

        assert pyav_decode._enough_survived(np.ones(10, dtype=np.float32), 10, None, 'x', 0.5)


class TestPyAVSurvivesCorruptPackets:
    RATE = 44100

    def _write_mp3(self, path, seconds):
        import av

        with av.open(str(path), 'w') as container:
            stream = container.add_stream('mp3', rate=self.RATE)
            stream.layout = 'stereo'
            n = int(self.RATE * seconds)
            t = np.arange(n, dtype=np.float32) / self.RATE
            data = np.vstack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 660 * t)])
            data = (data * 0.5 * 32767).astype(np.int16)
            frame = av.AudioFrame.from_ndarray(
                data.T.reshape(1, -1), format='s16', layout='stereo'
            )
            frame.sample_rate = self.RATE
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)

    def _corrupt_middle(self, src, dst, nbytes=383):
        raw = bytearray(src.read_bytes())
        offset = len(raw) // 2
        pattern = bytes([0x0b, 0x4e, 0x88, 0xf9])
        raw[offset:offset + nbytes] = (pattern * nbytes)[:nbytes]
        dst.write_bytes(bytes(raw))

    def test_a_corrupt_packet_mid_file_keeps_the_audio_that_decoded(self, tmp_path, caplog):
        good = tmp_path / 'good.mp3'
        bad = tmp_path / 'bad.mp3'
        self._write_mp3(good, 10.0)
        self._corrupt_middle(good, bad)

        with caplog.at_level(logging.WARNING, logger='tasks.pyav_decode'):
            audio, sr = _decode_audio_with_pyav(str(bad), None)

        assert 'corrupt audio packet' in caplog.text
        assert audio.size > 0
        assert sr == self.RATE
        assert audio.size / sr > 5.0

    def test_a_clean_file_matches_a_plain_librosa_decode_and_skips_nothing(self, tmp_path, caplog):
        good = tmp_path / 'clean.mp3'
        self._write_mp3(good, 2.0)

        with caplog.at_level(logging.WARNING, logger='tasks.pyav_decode'):
            audio, sr = _decode_audio_with_pyav(str(good), None)
        reference, ref_sr = librosa.load(str(good), sr=None, mono=True)

        assert 'corrupt audio packet' not in caplog.text
        assert sr == ref_sr
        assert audio.size == reference.size
        np.testing.assert_allclose(audio, reference, atol=1e-4)


class TestPyAVSkipsFramesOfAnotherLayout:
    RATE = 44100

    def _write_adts(self, path, layout, channels, seconds, rate=RATE, bit_rate=None, noise=None):
        import av

        with av.open(str(path), 'w', format='adts') as container:
            stream = container.add_stream('aac', rate=rate, layout=layout)
            if bit_rate:
                stream.bit_rate = bit_rate
            t = np.arange(int(rate * seconds), dtype=np.float32) / rate
            if noise is None:
                data = np.stack(
                    [0.3 * np.sin(2 * np.pi * 220 * (i + 1) * t) for i in range(channels)]
                ).astype(np.float32)
            else:
                data = np.random.default_rng(7).uniform(
                    -noise, noise, size=(channels, t.size)
                ).astype(np.float32)
            frame = av.AudioFrame.from_ndarray(
                np.ascontiguousarray(data.T).reshape(1, -1), format='flt', layout=layout
            )
            frame.sample_rate = rate
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)

    def _stereo_then_surround(self, tmp_path):
        stereo = tmp_path / 'stereo.aac'
        surround = tmp_path / 'surround.aac'
        switched = tmp_path / 'switched.aac'
        self._write_adts(stereo, 'stereo', 2, 6.0)
        self._write_adts(surround, '5.1', 6, 3.0)
        switched.write_bytes(stereo.read_bytes() + surround.read_bytes())
        return switched

    @pytest.mark.parametrize('target_sr', [None, 16000])
    def test_frames_after_a_layout_switch_are_skipped_as_corrupt(self, tmp_path, caplog, target_sr):
        from tasks.analysis import song as song_mod

        path = self._stereo_then_surround(tmp_path)

        with patch.object(song_mod, 'AUDIO_MIN_DECODED_FRACTION', 0.0), \
                caplog.at_level(logging.WARNING, logger='tasks.pyav_decode'):
            audio, sr = _decode_audio_with_pyav(str(path), target_sr)

        assert 'corrupt audio packet' in caplog.text
        assert sr == (target_sr or self.RATE)
        assert 5.9 < audio.size / sr < 6.2

    def test_a_frame_claiming_another_channel_count_is_skipped(self):
        from tasks import pyav_decode

        def frame(channels):
            return Mock(layout=Mock(channels=[Mock()] * channels))

        good, torn = frame(2), frame(42)
        packet = Mock(decode=Mock(return_value=[good, torn, good]))
        container = Mock(demux=Mock(return_value=[packet]))
        stats = {'packets': 0, 'skipped': 0}

        frames = list(pyav_decode._tolerant_frames(container, Mock(), stats))

        assert frames == [good, good]
        assert stats == {'packets': 1, 'skipped': 1}

    def test_a_damaged_first_frame_does_not_become_the_reference(self):
        from tasks import pyav_decode

        torn = Mock(layout=Mock(channels=[Mock()] * 42))
        goods = [Mock(layout=Mock(channels=[Mock()] * 2)) for _ in range(12)]
        container = Mock(demux=Mock(return_value=[
            Mock(decode=Mock(return_value=[item])) for item in [torn, *goods]
        ]))
        stats = {'packets': 0, 'skipped': 0}

        frames = list(pyav_decode._tolerant_frames(container, Mock(), stats))

        assert frames == goods
        assert stats == {'packets': 13, 'skipped': 1}

    def test_raw_adts_with_a_corrupt_packet_is_judged_by_its_packets(self, tmp_path, caplog):
        import av

        quiet, loud, joined = tmp_path / 'q.aac', tmp_path / 'l.aac', tmp_path / 'ql.aac'
        self._write_adts(quiet, 'stereo', 2, 3.0, bit_rate=32000, noise=0.002)
        self._write_adts(loud, 'stereo', 2, 9.0, bit_rate=256000, noise=0.5)
        raw = bytearray(quiet.read_bytes() + loud.read_bytes())
        middle = len(raw) * 3 // 4
        raw[middle:middle + 400] = (bytes([0x0b, 0x4e, 0x88, 0xf9]) * 100)
        joined.write_bytes(bytes(raw))
        with av.open(str(joined)) as container:
            declared = container.duration / av.time_base
        if declared < 24.0:
            pytest.skip(f'this FFmpeg estimates {declared:.1f}s, close enough to the real 12s')

        with caplog.at_level(logging.WARNING, logger='tasks.pyav_decode'):
            audio, sr = _decode_audio_with_pyav(str(joined), None)

        assert 'corrupt audio packet' in caplog.text
        assert 11.0 < audio.size / sr < 12.2

    def test_a_valid_7_1_stream_decodes_instead_of_crashing(self, tmp_path):
        from tasks.analysis import song as song_mod

        path = tmp_path / 'surround71.aac'
        self._write_adts(path, '7.1', 8, 3.0)

        audio, sr = song_mod._decode_audio_isolated(str(path), None)

        assert sr == self.RATE
        assert 2.9 < audio.size / sr < 3.1
        assert np.isfinite(audio).all()

    @pytest.mark.parametrize('target_sr', [None, 16000])
    def test_a_sample_rate_change_mid_stream_keeps_the_timeline(self, tmp_path, target_sr):
        first, second, joined = tmp_path / 'a.aac', tmp_path / 'b.aac', tmp_path / 'ab.aac'
        self._write_adts(first, 'stereo', 2, 3.0, rate=44100)
        self._write_adts(second, 'stereo', 2, 3.0, rate=48000)
        joined.write_bytes(first.read_bytes() + second.read_bytes())

        audio, sr = _decode_audio_with_pyav(str(joined), target_sr)

        assert sr == (target_sr or 44100)
        assert 5.9 < audio.size / sr < 6.2

    def test_a_clean_stream_with_a_far_too_long_declared_duration_is_kept(self, tmp_path):
        import av

        quiet, loud, joined = tmp_path / 'q.aac', tmp_path / 'l.aac', tmp_path / 'ql.aac'
        self._write_adts(quiet, 'stereo', 2, 3.0, bit_rate=32000, noise=0.002)
        self._write_adts(loud, 'stereo', 2, 9.0, bit_rate=256000, noise=0.5)
        joined.write_bytes(quiet.read_bytes() + loud.read_bytes())
        with av.open(str(joined)) as container:
            declared = container.duration / av.time_base
        if declared < 24.0:
            pytest.skip(f'this FFmpeg estimates {declared:.1f}s, close enough to the real 12s')

        audio, sr = _decode_audio_with_pyav(str(joined), None)

        assert 11.8 < audio.size / sr < 12.2


class TestPyAVDecodeDownmix:
    RATE = 16000

    def _write_wav(self, path, channels, layout):
        import av

        with av.open(str(path), 'w') as container:
            stream = container.add_stream('pcm_f32le', rate=self.RATE, layout=layout)
            frame = av.AudioFrame.from_ndarray(
                np.stack(channels).astype(np.float32), format='fltp', layout=layout
            )
            frame.sample_rate = self.RATE
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)

    def test_stereo_downmix_averages_channels_instead_of_scaling_by_sqrt2(self, tmp_path):
        path = tmp_path / 'stereo.wav'
        left = np.full(self.RATE, 0.5, dtype=np.float32)
        right = np.full(self.RATE, 0.25, dtype=np.float32)
        self._write_wav(path, [left, right], 'stereo')

        audio, sr = _decode_audio_with_pyav(str(path), self.RATE)

        assert sr == self.RATE
        assert audio.ndim == 1
        assert audio.dtype == np.float32
        np.testing.assert_allclose(audio, 0.375, atol=1e-5)
        assert not np.allclose(audio, 0.75 / np.sqrt(2), atol=1e-3)

    def test_stereo_downmix_matches_librosa_mono_load(self, tmp_path):
        import librosa

        path = tmp_path / 'stereo_music.wav'
        t = np.arange(self.RATE * 2, dtype=np.float32) / self.RATE
        left = (0.6 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        right = (0.3 * np.sin(2 * np.pi * 660 * t + 0.7)).astype(np.float32)
        self._write_wav(path, [left, right], 'stereo')

        pyav_audio, _ = _decode_audio_with_pyav(str(path), self.RATE)
        librosa_audio, _ = librosa.load(str(path), sr=self.RATE, mono=True)

        assert len(pyav_audio) == len(librosa_audio)
        np.testing.assert_allclose(pyav_audio, librosa_audio, atol=1e-6)

    def test_mono_source_passes_through_unscaled(self, tmp_path):
        path = tmp_path / 'mono.wav'
        signal = np.full(self.RATE, 0.4, dtype=np.float32)
        self._write_wav(path, [signal], 'mono')

        audio, sr = _decode_audio_with_pyav(str(path), self.RATE)

        assert sr == self.RATE
        assert audio.ndim == 1
        np.testing.assert_allclose(audio, 0.4, atol=1e-5)

    def test_multichannel_source_averages_every_channel(self, tmp_path):
        path = tmp_path / 'surround.wav'
        channels = [np.full(self.RATE, 0.1 * (i + 1), dtype=np.float32) for i in range(6)]
        self._write_wav(path, channels, '5.1')

        audio, sr = _decode_audio_with_pyav(str(path), self.RATE)

        assert sr == self.RATE
        assert audio.ndim == 1
        np.testing.assert_allclose(audio, 0.35, atol=1e-5)

    def test_native_rate_decode_reports_source_sample_rate(self, tmp_path):
        path = tmp_path / 'native.wav'
        left = np.full(self.RATE, 0.5, dtype=np.float32)
        right = np.full(self.RATE, 0.25, dtype=np.float32)
        self._write_wav(path, [left, right], 'stereo')

        audio, sr = _decode_audio_with_pyav(str(path), None)

        assert sr == self.RATE
        assert audio.ndim == 1
        np.testing.assert_allclose(audio, 0.375, atol=1e-5)


class TestAnalyzeTrack:
    @patch('tasks.analysis.song.ort.InferenceSession')
    @patch('tasks.analysis.song._estimate_key_scale')
    @patch('tasks.analysis.song._estimate_energy')
    @patch('tasks.analysis.song._estimate_tempo')
    @patch('tasks.analysis.song.librosa.feature.melspectrogram')
    @patch('tasks.analysis.song.robust_load_audio_with_fallback')
    def test_successful_track_analysis(
        self, mock_audio_load, mock_mel, mock_tempo, mock_energy, mock_key_scale, mock_onnx_session
    ):
        mock_audio = np.random.rand(16000)
        mock_audio_load.return_value = (mock_audio, 16000)

        mock_tempo.return_value = 120.0
        mock_energy.return_value = 0.5
        mock_key_scale.return_value = ('C', 'major')
        mock_mel.return_value = np.random.rand(96, 1000)

        mock_session = Mock()
        mock_input = Mock()
        mock_input.name = 'input'
        mock_output = Mock()
        mock_output.name = 'output'
        mock_session.get_inputs.return_value = [mock_input]
        mock_session.get_outputs.return_value = [mock_output]
        mock_session.run.return_value = [np.random.rand(5, 200)]
        mock_onnx_session.return_value = mock_session

        mood_labels = ['happy', 'sad', 'energetic', 'calm', 'aggressive']
        model_paths = {
            'embedding': '/path/to/embedding.onnx',
            'prediction': '/path/to/prediction.onnx',
            'danceable': '/path/to/danceable.onnx',
            'aggressive': '/path/to/aggressive.onnx',
            'happy': '/path/to/happy.onnx',
            'party': '/path/to/party.onnx',
            'relaxed': '/path/to/relaxed.onnx',
            'sad': '/path/to/sad.onnx',
        }

        result, embeddings = analyze_track('test.mp3', mood_labels, model_paths)

        assert result is not None
        assert embeddings is not None
        assert 'tempo' in result
        assert 'key' in result
        assert 'scale' in result
        assert 'moods' in result
        assert 'energy' in result
        assert isinstance(result['moods'], dict)
        assert len(result['moods']) == len(mood_labels)

    @patch('tasks.analysis.song.robust_load_audio_with_fallback')
    def test_returns_none_on_audio_load_failure(self, mock_audio_load):
        mock_audio_load.return_value = (None, None)

        mood_labels = ['happy', 'sad']
        model_paths = {'embedding': '/path/to/model.onnx'}

        result, embeddings = analyze_track('bad_file.mp3', mood_labels, model_paths)

        assert result is None
        assert embeddings is None

    @patch('tasks.analysis.song.robust_load_audio_with_fallback')
    def test_returns_none_on_empty_audio(self, mock_audio_load):
        mock_audio_load.return_value = (np.array([]), 16000)

        mood_labels = ['happy']
        model_paths = {'embedding': '/path/to/model.onnx'}

        result, embeddings = analyze_track('empty.mp3', mood_labels, model_paths)

        assert result is None
        assert embeddings is None

    @patch('tasks.analysis.song.robust_load_audio_with_fallback')
    def test_returns_none_on_silent_audio(self, mock_audio_load):
        mock_audio_load.return_value = (np.zeros(16000), 16000)

        mood_labels = ['happy']
        model_paths = {'embedding': '/path/to/model.onnx'}

        result, embeddings = analyze_track('silent.mp3', mood_labels, model_paths)

        assert result is None
        assert embeddings is None

    @patch('tasks.analysis.song.librosa.feature.melspectrogram')
    @patch('tasks.analysis.song._estimate_key_scale')
    @patch('tasks.analysis.song._estimate_energy')
    @patch('tasks.analysis.song._estimate_tempo')
    @patch('tasks.analysis.song.robust_load_audio_with_fallback')
    def test_returns_none_on_short_audio(
        self, mock_audio_load, mock_tempo, mock_energy, mock_key_scale, mock_mel
    ):
        mock_audio = np.random.rand(100)
        mock_audio_load.return_value = (mock_audio, 16000)

        mock_tempo.return_value = 120.0
        mock_energy.return_value = 0.5
        mock_key_scale.return_value = ('C', 'major')
        mock_mel.return_value = np.random.rand(96, 10)

        mood_labels = ['happy']
        model_paths = {'embedding': '/path/to/model.onnx'}

        result, embeddings = analyze_track('short.mp3', mood_labels, model_paths)

        assert result is None
        assert embeddings is None

    @patch('tasks.analysis.song.ort.InferenceSession')
    @patch('tasks.analysis.song._estimate_key_scale')
    @patch('tasks.analysis.song._estimate_energy')
    @patch('tasks.analysis.song._estimate_tempo')
    @patch('tasks.analysis.song.librosa.feature.melspectrogram')
    @patch('tasks.analysis.song.robust_load_audio_with_fallback')
    def test_spectrogram_dtype_conversion(
        self, mock_audio_load, mock_mel, mock_tempo, mock_energy, mock_key_scale, mock_onnx_session
    ):
        mock_audio = np.random.rand(16000).astype(np.float64)
        mock_audio_load.return_value = (mock_audio, 16000)

        mock_tempo.return_value = 120.0
        mock_energy.return_value = 0.5
        mock_key_scale.return_value = ('C', 'major')
        mock_mel.return_value = np.random.rand(96, 1000).astype(np.float64)

        captured_input = None
        call_count = [0]

        def capture_run(output_names, feed_dict):
            nonlocal captured_input
            call_count[0] += 1
            if call_count[0] == 1:
                for key, val in feed_dict.items():
                    captured_input = val
            return [np.random.rand(5, 200).astype(np.float32)]

        mock_session = Mock()
        mock_input = Mock()
        mock_input.name = 'input'
        mock_output = Mock()
        mock_output.name = 'output'
        mock_session.get_inputs.return_value = [mock_input]
        mock_session.get_outputs.return_value = [mock_output]
        mock_session.run.side_effect = capture_run
        mock_onnx_session.return_value = mock_session

        mood_labels = ['happy']
        model_paths = {
            'embedding': '/path/to/embedding.onnx',
            'prediction': '/path/to/prediction.onnx',
            'danceable': '/path/to/danceable.onnx',
            'aggressive': '/path/to/aggressive.onnx',
            'happy': '/path/to/happy.onnx',
            'party': '/path/to/party.onnx',
            'relaxed': '/path/to/relaxed.onnx',
            'sad': '/path/to/sad.onnx',
        }

        analyze_track('test.mp3', mood_labels, model_paths)

        assert captured_input is not None
        assert captured_input.dtype == np.dtype('float32')

    @patch('tasks.analysis.song.ort.InferenceSession')
    @patch('tasks.analysis.song._estimate_key_scale')
    @patch('tasks.analysis.song._estimate_energy')
    @patch('tasks.analysis.song._estimate_tempo')
    @patch('tasks.analysis.song.librosa.feature.melspectrogram')
    @patch('tasks.analysis.song.robust_load_audio_with_fallback')
    def test_key_detection_logic(
        self, mock_audio_load, mock_mel, mock_tempo, mock_energy, mock_key_scale, mock_onnx_session
    ):
        mock_audio = np.random.rand(16000)
        mock_audio_load.return_value = (mock_audio, 16000)

        mock_tempo.return_value = 120.0
        mock_energy.return_value = 0.5

        mock_key_scale.return_value = ('C', 'major')
        mock_mel.return_value = np.random.rand(96, 1000)

        mock_session = Mock()
        mock_input = Mock()
        mock_input.name = 'input'
        mock_output = Mock()
        mock_output.name = 'output'
        mock_session.get_inputs.return_value = [mock_input]
        mock_session.get_outputs.return_value = [mock_output]
        mock_session.run.return_value = [np.random.rand(5, 200)]
        mock_onnx_session.return_value = mock_session

        mood_labels = ['happy']
        model_paths = {
            'embedding': '/path/to/embedding.onnx',
            'prediction': '/path/to/prediction.onnx',
            'danceable': '/path/to/danceable.onnx',
            'aggressive': '/path/to/aggressive.onnx',
            'happy': '/path/to/happy.onnx',
            'party': '/path/to/party.onnx',
            'relaxed': '/path/to/relaxed.onnx',
            'sad': '/path/to/sad.onnx',
        }

        result, _ = analyze_track('test.mp3', mood_labels, model_paths)

        assert result is not None
        assert 'key' in result
        assert 'scale' in result
        assert result['key'] in ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        assert result['scale'] in ['major', 'minor']

    @patch('tasks.analysis.song.ort.InferenceSession')
    @patch('tasks.analysis.song._estimate_key_scale')
    @patch('tasks.analysis.song._estimate_energy')
    @patch('tasks.analysis.song._estimate_tempo')
    @patch('tasks.analysis.song.librosa.feature.melspectrogram')
    @patch('tasks.analysis.song.robust_load_audio_with_fallback')
    def test_model_inference_failure_handling(
        self, mock_audio_load, mock_mel, mock_tempo, mock_energy, mock_key_scale, mock_onnx_session
    ):
        mock_audio = np.random.rand(16000)
        mock_audio_load.return_value = (mock_audio, 16000)

        mock_tempo.return_value = 120.0
        mock_energy.return_value = 0.5
        mock_key_scale.return_value = ('C', 'major')
        mock_mel.return_value = np.random.rand(96, 1000)

        mock_onnx_session.side_effect = Exception("Model loading failed")

        mood_labels = ['happy']
        model_paths = {'embedding': '/path/to/embedding.onnx'}

        result, embeddings = analyze_track('test.mp3', mood_labels, model_paths)

        assert result is None
        assert embeddings is None

    @patch('tasks.analysis.song.ort.InferenceSession')
    @patch('tasks.analysis.song._estimate_key_scale')
    @patch('tasks.analysis.song._estimate_energy')
    @patch('tasks.analysis.song._estimate_tempo')
    @patch('tasks.analysis.song.librosa.feature.melspectrogram')
    @patch('tasks.analysis.song.robust_load_audio_with_fallback')
    def test_tempo_extraction(
        self, mock_audio_load, mock_mel, mock_tempo, mock_energy, mock_key_scale, mock_onnx_session
    ):
        mock_audio = np.random.rand(16000)
        mock_audio_load.return_value = (mock_audio, 16000)

        expected_tempo = 128.5
        mock_tempo.return_value = expected_tempo
        mock_energy.return_value = 0.5
        mock_key_scale.return_value = ('C', 'major')
        mock_mel.return_value = np.random.rand(96, 1000)

        mock_session = Mock()
        mock_input = Mock()
        mock_input.name = 'input'
        mock_output = Mock()
        mock_output.name = 'output'
        mock_session.get_inputs.return_value = [mock_input]
        mock_session.get_outputs.return_value = [mock_output]
        mock_session.run.return_value = [np.random.rand(5, 200)]
        mock_onnx_session.return_value = mock_session

        mood_labels = ['happy']
        model_paths = {
            'embedding': '/path/to/embedding.onnx',
            'prediction': '/path/to/prediction.onnx',
            'danceable': '/path/to/danceable.onnx',
            'aggressive': '/path/to/aggressive.onnx',
            'happy': '/path/to/happy.onnx',
            'party': '/path/to/party.onnx',
            'relaxed': '/path/to/relaxed.onnx',
            'sad': '/path/to/sad.onnx',
        }

        result, _ = analyze_track('test.mp3', mood_labels, model_paths)

        assert result is not None
        assert result['tempo'] == expected_tempo
        assert isinstance(result['tempo'], float)

    @patch('tasks.analysis.song.ort.InferenceSession')
    @patch('tasks.analysis.song._estimate_key_scale')
    @patch('tasks.analysis.song._estimate_energy')
    @patch('tasks.analysis.song._estimate_tempo')
    @patch('tasks.analysis.song.librosa.feature.melspectrogram')
    @patch('tasks.analysis.song.robust_load_audio_with_fallback')
    def test_energy_calculation(
        self, mock_audio_load, mock_mel, mock_tempo, mock_energy, mock_key_scale, mock_onnx_session
    ):
        mock_audio = np.random.rand(16000)
        mock_audio_load.return_value = (mock_audio, 16000)

        mock_tempo.return_value = 120.0

        expected_energy = 0.75
        mock_energy.return_value = expected_energy
        mock_key_scale.return_value = ('C', 'major')
        mock_mel.return_value = np.random.rand(96, 1000)

        mock_session = Mock()
        mock_input = Mock()
        mock_input.name = 'input'
        mock_output = Mock()
        mock_output.name = 'output'
        mock_session.get_inputs.return_value = [mock_input]
        mock_session.get_outputs.return_value = [mock_output]
        mock_session.run.return_value = [np.random.rand(5, 200)]
        mock_onnx_session.return_value = mock_session

        mood_labels = ['happy']
        model_paths = {
            'embedding': '/path/to/embedding.onnx',
            'prediction': '/path/to/prediction.onnx',
            'danceable': '/path/to/danceable.onnx',
            'aggressive': '/path/to/aggressive.onnx',
            'happy': '/path/to/happy.onnx',
            'party': '/path/to/party.onnx',
            'relaxed': '/path/to/relaxed.onnx',
            'sad': '/path/to/sad.onnx',
        }

        result, _ = analyze_track('test.mp3', mood_labels, model_paths)

        assert result is not None
        assert np.isclose(result['energy'], expected_energy)
        assert isinstance(result['energy'], float)


def _named_session(output_rows):
    session = Mock()
    session.get_inputs.return_value = [Mock()]
    session.get_inputs.return_value[0].name = 'input'
    session.get_outputs.return_value = [Mock()]
    session.get_outputs.return_value[0].name = 'output'
    session.run.return_value = [output_rows]
    return session


def test_a_cuda_out_of_memory_raised_as_fail_still_falls_back_to_cpu():
    import onnxruntime as ort
    from tasks import onnx_utils

    gpu = _named_session(None)
    gpu.run.side_effect = ort.capi.onnxruntime_pybind11_state.Fail(
        '[ONNXRuntimeError] : 1 : FAIL : CUDA failure 2: out of memory ; GPU=0'
    )
    cpu = _named_session(np.ones((2, 3)))

    with patch.object(onnx_utils.ort, 'InferenceSession', return_value=cpu) as make_session, \
            patch.object(onnx_utils, 'comprehensive_memory_cleanup'):
        result, session = onnx_utils.run_inference_with_oom_fallback(
            gpu, {'input': np.zeros((2, 3))}, 'output', '/m.onnx', 'embedding', 'a.flac'
        )

    assert session is cpu, (
        'onnxruntime reports a cuDNN out-of-memory as Fail, not RuntimeException; '
        'catching only the latter let it escape and the track lost its analysis'
    )
    assert make_session.call_args.kwargs['providers'] == ['CPUExecutionProvider']
    assert result.shape == (2, 3)


def test_a_non_memory_onnx_failure_is_not_retried_on_cpu():
    import onnxruntime as ort
    from tasks import onnx_utils

    gpu = _named_session(None)
    gpu.run.side_effect = ort.capi.onnxruntime_pybind11_state.InvalidArgument(
        'Got invalid dimensions for input'
    )

    with patch.object(onnx_utils.ort, 'InferenceSession') as make_session:
        with pytest.raises(ort.capi.onnxruntime_pybind11_state.InvalidArgument):
            onnx_utils.run_inference_with_oom_fallback(
                gpu, {'input': np.zeros((2, 3))}, 'output', '/m.onnx', 'embedding', 'a.flac'
            )

    make_session.assert_not_called()


def test_host_ram_running_out_does_not_load_a_second_session():
    from tasks import onnx_utils

    session = _named_session(None)
    session.run.side_effect = MemoryError()

    with patch.object(onnx_utils.ort, 'InferenceSession') as make_session:
        with pytest.raises(MemoryError):
            onnx_utils.run_inference_with_oom_fallback(
                session, {'input': np.zeros((2, 3))}, 'output', '/m.onnx', 'embedding', 'a.flac'
            )

    assert make_session.call_count == 0, (
        'a MemoryError is the host itself out of RAM: nothing the runtime owns is freed, '
        'so a CPU session would only load into memory that is already exhausted'
    )


class TestOOMFallback:
    @patch('tasks.analysis.song.ort.InferenceSession')
    @patch('tasks.analysis.song._estimate_key_scale')
    @patch('tasks.analysis.song._estimate_energy')
    @patch('tasks.analysis.song._estimate_tempo')
    @patch('tasks.analysis.song.librosa.feature.melspectrogram')
    @patch('tasks.analysis.song.robust_load_audio_with_fallback')
    @patch('tasks.analysis.song.ort.get_available_providers')
    def test_embedding_oom_fallback_to_cpu(
        self,
        mock_providers,
        mock_audio_load,
        mock_mel,
        mock_tempo,
        mock_energy,
        mock_key_scale,
        mock_onnx_session,
    ):
        mock_providers.return_value = ['CUDAExecutionProvider', 'CPUExecutionProvider']

        mock_audio = np.random.rand(16000)
        mock_audio_load.return_value = (mock_audio, 16000)

        mock_tempo.return_value = 120.0
        mock_energy.return_value = 0.5
        mock_key_scale.return_value = ('C', 'major')
        mock_mel.return_value = np.random.rand(96, 1000)

        gpu_session_call_count = [0]
        cpu_session_call_count = [0]

        def gpu_run(output_names, feed_dict):
            gpu_session_call_count[0] += 1
            if gpu_session_call_count[0] == 1:
                import onnxruntime as ort

                raise ort.capi.onnxruntime_pybind11_state.RuntimeException(
                    "Failed to allocate memory for requested buffer of size 765249024"
                )
            return [np.random.rand(5, 200)]

        def cpu_run(output_names, feed_dict):
            cpu_session_call_count[0] += 1
            return [np.random.rand(5, 200)]

        sessions_created = []

        def create_session(model_path, providers=None, provider_options=None, **kwargs):
            mock_session = Mock()
            mock_input = Mock()
            mock_input.name = 'input'
            mock_output = Mock()
            mock_output.name = 'output'
            mock_session.get_inputs.return_value = [mock_input]
            mock_session.get_outputs.return_value = [mock_output]

            if (
                isinstance(providers, list)
                and 'CPUExecutionProvider' in providers
                and len(providers) == 1
            ):
                mock_session.run.side_effect = cpu_run
                sessions_created.append('CPU')
            else:
                mock_session.run.side_effect = gpu_run
                sessions_created.append('GPU')

            return mock_session

        mock_onnx_session.side_effect = create_session

        mood_labels = ['happy']
        model_paths = {
            'embedding': '/path/to/embedding.onnx',
            'prediction': '/path/to/prediction.onnx',
            'danceable': '/path/to/danceable.onnx',
            'aggressive': '/path/to/aggressive.onnx',
            'happy': '/path/to/happy.onnx',
            'party': '/path/to/party.onnx',
            'relaxed': '/path/to/relaxed.onnx',
            'sad': '/path/to/sad.onnx',
        }

        result, embeddings = analyze_track('test.mp3', mood_labels, model_paths)

        assert result is not None
        assert embeddings is not None
        assert 'CPU' in sessions_created
        assert cpu_session_call_count[0] > 0

    @patch('tasks.analysis.song.ort.InferenceSession')
    @patch('tasks.analysis.song._estimate_key_scale')
    @patch('tasks.analysis.song._estimate_energy')
    @patch('tasks.analysis.song._estimate_tempo')
    @patch('tasks.analysis.song.librosa.feature.melspectrogram')
    @patch('tasks.analysis.song.robust_load_audio_with_fallback')
    @patch('tasks.analysis.song.ort.get_available_providers')
    def test_prediction_oom_fallback_to_cpu(
        self,
        mock_providers,
        mock_audio_load,
        mock_mel,
        mock_tempo,
        mock_energy,
        mock_key_scale,
        mock_onnx_session,
    ):
        mock_providers.return_value = ['CUDAExecutionProvider', 'CPUExecutionProvider']

        mock_audio = np.random.rand(16000)
        mock_audio_load.return_value = (mock_audio, 16000)

        mock_tempo.return_value = 120.0
        mock_energy.return_value = 0.5
        mock_key_scale.return_value = ('C', 'major')
        mock_mel.return_value = np.random.rand(96, 1000)

        gpu_session_call_count = [0]
        cpu_session_call_count = [0]

        def gpu_run(output_names, feed_dict):
            gpu_session_call_count[0] += 1
            if gpu_session_call_count[0] == 2:
                import onnxruntime as ort

                raise ort.capi.onnxruntime_pybind11_state.RuntimeException(
                    "Failed to allocate memory for requested buffer"
                )
            return [np.random.rand(5, 200)]

        def cpu_run(output_names, feed_dict):
            cpu_session_call_count[0] += 1
            return [np.random.rand(5, 200)]

        sessions_created = []

        def create_session(model_path, providers=None, provider_options=None, **kwargs):
            mock_session = Mock()
            mock_input = Mock()
            mock_input.name = 'input'
            mock_output = Mock()
            mock_output.name = 'output'
            mock_session.get_inputs.return_value = [mock_input]
            mock_session.get_outputs.return_value = [mock_output]

            if (
                isinstance(providers, list)
                and 'CPUExecutionProvider' in providers
                and len(providers) == 1
            ):
                mock_session.run.side_effect = cpu_run
                sessions_created.append('CPU')
            else:
                mock_session.run.side_effect = gpu_run
                sessions_created.append('GPU')

            return mock_session

        mock_onnx_session.side_effect = create_session

        mood_labels = ['happy']
        model_paths = {
            'embedding': '/path/to/embedding.onnx',
            'prediction': '/path/to/prediction.onnx',
            'danceable': '/path/to/danceable.onnx',
            'aggressive': '/path/to/aggressive.onnx',
            'happy': '/path/to/happy.onnx',
            'party': '/path/to/party.onnx',
            'relaxed': '/path/to/relaxed.onnx',
            'sad': '/path/to/sad.onnx',
        }

        result, embeddings = analyze_track('test.mp3', mood_labels, model_paths)

        assert result is not None
        assert embeddings is not None
        assert 'CPU' in sessions_created
        assert cpu_session_call_count[0] > 0

    @patch('tasks.analysis.song.ort.InferenceSession')
    @patch('tasks.analysis.song._estimate_key_scale')
    @patch('tasks.analysis.song._estimate_energy')
    @patch('tasks.analysis.song._estimate_tempo')
    @patch('tasks.analysis.song.librosa.feature.melspectrogram')
    @patch('tasks.analysis.song.robust_load_audio_with_fallback')
    @patch('tasks.analysis.song.ort.get_available_providers')
    def test_non_oom_exception_is_reraised(
        self,
        mock_providers,
        mock_audio_load,
        mock_mel,
        mock_tempo,
        mock_energy,
        mock_key_scale,
        mock_onnx_session,
    ):
        mock_providers.return_value = ['CUDAExecutionProvider', 'CPUExecutionProvider']

        mock_audio = np.random.rand(16000)
        mock_audio_load.return_value = (mock_audio, 16000)

        mock_tempo.return_value = 120.0
        mock_energy.return_value = 0.5
        mock_key_scale.return_value = ('C', 'major')
        mock_mel.return_value = np.random.rand(96, 1000)

        def gpu_run(output_names, feed_dict):
            import onnxruntime as ort

            raise ort.capi.onnxruntime_pybind11_state.RuntimeException(
                "Model execution error: Invalid input shape"
            )

        mock_session = Mock()
        mock_input = Mock()
        mock_input.name = 'input'
        mock_output = Mock()
        mock_output.name = 'output'
        mock_session.get_inputs.return_value = [mock_input]
        mock_session.get_outputs.return_value = [mock_output]
        mock_session.run.side_effect = gpu_run
        mock_onnx_session.return_value = mock_session

        mood_labels = ['happy']
        model_paths = {
            'embedding': '/path/to/embedding.onnx',
            'prediction': '/path/to/prediction.onnx',
            'danceable': '/path/to/danceable.onnx',
            'aggressive': '/path/to/aggressive.onnx',
            'happy': '/path/to/happy.onnx',
            'party': '/path/to/party.onnx',
            'relaxed': '/path/to/relaxed.onnx',
            'sad': '/path/to/sad.onnx',
        }

        result, embeddings = analyze_track('test.mp3', mood_labels, model_paths)

        assert result is None
        assert embeddings is None

    @patch('tasks.analysis.song.ort.InferenceSession')
    @patch('tasks.analysis.song._estimate_key_scale')
    @patch('tasks.analysis.song._estimate_energy')
    @patch('tasks.analysis.song._estimate_tempo')
    @patch('tasks.analysis.song.librosa.feature.melspectrogram')
    @patch('tasks.analysis.song.robust_load_audio_with_fallback')
    @patch('tasks.analysis.song.ort.get_available_providers')
    def test_successful_gpu_inference_no_fallback(
        self,
        mock_providers,
        mock_audio_load,
        mock_mel,
        mock_tempo,
        mock_energy,
        mock_key_scale,
        mock_onnx_session,
    ):
        mock_providers.return_value = ['CUDAExecutionProvider', 'CPUExecutionProvider']

        mock_audio = np.random.rand(16000)
        mock_audio_load.return_value = (mock_audio, 16000)

        mock_tempo.return_value = 120.0
        mock_energy.return_value = 0.5
        mock_key_scale.return_value = ('C', 'major')
        mock_mel.return_value = np.random.rand(96, 1000)

        cpu_fallback_used = [False]

        def create_session(model_path, providers=None, provider_options=None, **kwargs):
            if (
                isinstance(providers, list)
                and 'CPUExecutionProvider' in providers
                and len(providers) == 1
            ):
                cpu_fallback_used[0] = True

            mock_session = Mock()
            mock_input = Mock()
            mock_input.name = 'input'
            mock_output = Mock()
            mock_output.name = 'output'
            mock_session.get_inputs.return_value = [mock_input]
            mock_session.get_outputs.return_value = [mock_output]

            call_count = [0]

            def successful_run(output_names, feed_dict):
                call_count[0] += 1
                if call_count[0] <= 2:
                    return [np.random.rand(5, 200)]
                else:
                    return [np.random.rand(5, 2)]

            mock_session.run.side_effect = successful_run
            return mock_session

        mock_onnx_session.side_effect = create_session

        mood_labels = ['happy']
        model_paths = {
            'embedding': '/path/to/embedding.onnx',
            'prediction': '/path/to/prediction.onnx',
            'danceable': '/path/to/danceable.onnx',
            'aggressive': '/path/to/aggressive.onnx',
            'happy': '/path/to/happy.onnx',
            'party': '/path/to/party.onnx',
            'relaxed': '/path/to/relaxed.onnx',
            'sad': '/path/to/sad.onnx',
        }

        result, embeddings = analyze_track('test.mp3', mood_labels, model_paths)

        assert result is not None
        assert embeddings is not None
        assert cpu_fallback_used[0] is False


class TestMediaServerProbe:
    def test_probe_detects_auth_failure_from_flag(self):
        from tasks.analysis import _probe_looks_like_auth_failure

        assert _probe_looks_like_auth_failure({'ok': False, 'auth_failed': True}) is True

    def test_probe_detects_auth_failure_from_message(self):
        from tasks.analysis import _probe_looks_like_auth_failure

        assert (
            _probe_looks_like_auth_failure({'ok': False, 'error': 'HTTP 401 Unauthorized'}) is True
        )

    def test_probe_ignores_generic_failure(self):
        from tasks.analysis import _probe_looks_like_auth_failure

        assert (
            _probe_looks_like_auth_failure({'ok': False, 'error': 'connection timed out'}) is False
        )

    def test_verify_consults_the_media_server_and_returns_silently_when_reachable(self):
        from tasks.analysis import _verify_media_server_reachable

        with patch(
            'tasks.analysis.main.mediaserver_test_connection', return_value={'ok': True}
        ) as probe:
            assert _verify_media_server_reachable() is None

        probe.assert_called_once_with()

    def test_verify_raises_auth_error_on_bad_credentials(self):
        from tasks.analysis import _verify_media_server_reachable
        from error.error_manager import AudioMuseError
        from error.error_dictionary import ERR_MEDIASERVER_AUTH

        with patch(
            'tasks.analysis.main.mediaserver_test_connection',
            return_value={'ok': False, 'auth_failed': True, 'error': 'Wrong username or password'},
        ):
            with pytest.raises(AudioMuseError) as exc_info:
                _verify_media_server_reachable()
        assert exc_info.value.code == ERR_MEDIASERVER_AUTH

    def test_verify_raises_unreachable_on_generic_failure(self):
        from tasks.analysis import _verify_media_server_reachable
        from error.error_manager import AudioMuseError
        from error.error_dictionary import ERR_MEDIASERVER_UNREACHABLE

        with patch(
            'tasks.analysis.main.mediaserver_test_connection',
            return_value={'ok': False, 'error': 'connection refused'},
        ):
            with pytest.raises(AudioMuseError) as exc_info:
                _verify_media_server_reachable()
        assert exc_info.value.code == ERR_MEDIASERVER_UNREACHABLE


@pytest.mark.parametrize('terminal_status', ['REVOKED', 'FAIL', 'SUCCESS'])
def test_a_requeued_job_refuses_to_rerun_a_terminal_task(monkeypatch, terminal_status):
    import tasks.analysis.main as analysis
    from taskqueue import TaskCancelled

    monkeypatch.setattr(
        'tasks.task_run._read_task_statuses',
        lambda _conn, ids: {i: terminal_status for i in ids},
    )

    def forbidden(*args, **kwargs):
        raise AssertionError(
            'a cancelled, failed or completed task must never run again'
        )

    monkeypatch.setattr(analysis, '_enabled_analysis_servers', forbidden)
    monkeypatch.setattr(analysis, '_run_all_index_builds', forbidden)
    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: 'root-1')

    with pytest.raises(TaskCancelled):
        analysis.run_analysis_task(0, 5)


def test_a_run_cancelled_during_the_album_phases_never_reaches_the_index_rebuild(monkeypatch):
    import tasks.analysis.main as analysis

    servers = [
        {'server_id': 'a', 'name': 'A', 'is_default': True},
        {'server_id': 'b', 'name': 'B', 'is_default': False},
    ]
    from taskqueue import TaskCancelled

    statuses = {'value': 'RUNNING'}
    monkeypatch.setattr(analysis, '_enabled_analysis_servers', lambda scope: servers)
    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: 'union-2')
    monkeypatch.setattr(
        'tasks.task_run._read_task_statuses',
        lambda _conn, ids: {i: statuses['value'] for i in ids},
    )
    monkeypatch.setattr(
        analysis, '_albums_per_server', lambda servers_, limit: [[], []]
    )

    def finish_phase(*args, **kwargs):
        statuses['value'] = 'REVOKED'
        return {'status': 'SUCCESS'}

    monkeypatch.setattr(analysis, 'run_analysis_server_task', finish_phase)

    def forbidden(*args, **kwargs):
        raise AssertionError('the tail phases must not run after a cancel')

    monkeypatch.setattr(analysis, '_run_all_index_builds', forbidden)

    with pytest.raises(TaskCancelled):
        analysis.run_analysis_task(0, 5)


def test_a_live_run_is_not_blocked_by_the_terminal_guard(monkeypatch):
    import tasks.analysis.main as analysis

    monkeypatch.setattr(
        'tasks.task_run._read_task_statuses',
        lambda _conn, ids: {i: 'RUNNING' for i in ids},
    )
    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: 'root-1')
    monkeypatch.setattr(analysis, '_enabled_analysis_servers', lambda scope: [])

    result = analysis.run_analysis_task(0, 5)

    assert result['status'] == 'SKIPPED'


def test_an_unreadable_status_lets_the_run_proceed_rather_than_stalling(monkeypatch):
    import tasks.analysis.main as analysis

    def boom(_conn, ids):
        raise RuntimeError('db down')

    monkeypatch.setattr('tasks.task_run._read_task_statuses', boom)
    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: 'root-1')
    monkeypatch.setattr(analysis, '_enabled_analysis_servers', lambda scope: [])

    result = analysis.run_analysis_task(0, 5)

    assert result['status'] == 'SKIPPED', (
        'a database blip is not a cancel: the shared cancel check reads nothing '
        'and lets the run go on, exactly as the old guard did'
    )


def test_index_rebuild_reports_as_a_child_of_the_analysis_that_spawned_it(monkeypatch):
    import tasks.analysis.index as index

    job = Mock(id='index-1')
    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: job.id)
    monkeypatch.setattr('database.get_task_statuses', lambda ids: {ids[0]: 'RUNNING'})
    monkeypatch.setattr(index, '_run_all_index_builds', lambda **kwargs: None)

    captured = {}

    def fake_reporter(task_id, task_type, message, **kwargs):
        captured['task_type'] = task_type
        captured['parent_task_id'] = kwargs.get('parent_task_id')
        return lambda *a, **k: None

    monkeypatch.setattr(index, 'make_task_reporter', fake_reporter)

    index.rebuild_all_indexes_task('parent-1')

    assert captured['task_type'] == 'index_rebuild'
    assert captured['parent_task_id'] == 'parent-1'


class TestARetryKeepsTheSongsItAlreadyAnalysed:
    @staticmethod
    def _child(task_id, status, tracks=None, album='Album A'):
        details = {}
        if tracks is not None:
            details = {'final_summary_details': {'tracks_analyzed': tracks}}
        return {
            'task_id': task_id, 'status': status,
            'sub_type_identifier': album, 'details': details,
        }

    def test_successes_are_carried_over_and_failures_are_dropped(self, monkeypatch):
        from tasks.analysis import main as analysis_main

        monkeypatch.setattr(
            analysis_main.taskqueue, 'reap_finished_children',
            lambda _pid: [
                self._child('a', config.TASK_STATUS_SUCCESS, tracks=12),
                self._child('b', config.TASK_STATUS_SUCCESS, tracks=7),
                self._child('c', config.TASK_STATUS_FAILURE),
            ],
        )

        assert analysis_main._carried_over_tracks('parent-1') == 19, (
            'the songs a previous attempt analysed are real work and stay in the '
            'recap; only its failures are dropped, or failed_count >= albums_launched '
            'reports a fully successful retry as a failed phase'
        )

    def test_a_first_run_has_nothing_to_carry(self, monkeypatch):
        from tasks.analysis import main as analysis_main

        monkeypatch.setattr(
            analysis_main.taskqueue, 'reap_finished_children', lambda _pid: []
        )

        assert analysis_main._carried_over_tracks('parent-1') == 0

    def test_an_unreadable_child_list_carries_nothing_instead_of_raising(
        self, monkeypatch
    ):
        from tasks.analysis import main as analysis_main

        def boom(_pid):
            raise RuntimeError('database went away')

        monkeypatch.setattr(analysis_main.taskqueue, 'reap_finished_children', boom)

        assert analysis_main._carried_over_tracks('parent-1') == 0

    def test_the_index_rebuild_child_carries_no_album_count(self, monkeypatch):
        from tasks.analysis import main as analysis_main

        rebuild = self._child('r', config.TASK_STATUS_SUCCESS, tracks=99)
        rebuild['sub_type_identifier'] = None
        monkeypatch.setattr(
            analysis_main.taskqueue, 'reap_finished_children', lambda _pid: [rebuild]
        )

        assert analysis_main._carried_over_tracks('parent-1') == 0, (
            'an index rebuild is a child of the same parent but is not an album'
        )


CHROMA_C_MAJOR = [1.0, 0.05, 0.5, 0.05, 0.8, 0.5, 0.05, 0.9, 0.05, 0.5, 0.05, 0.4]
CHROMA_A_MINOR = [0.8, 0.05, 0.4, 0.05, 0.9, 0.4, 0.05, 0.5, 0.05, 1.0, 0.05, 0.5]


def _chroma_frames(weights):
    return np.tile(np.array(weights, dtype=float).reshape(12, 1), (1, 50))


def _patched_chroma(weights):
    return patch(
        'tasks.analysis.song.librosa.feature.chroma_cqt',
        return_value=_chroma_frames(weights),
    )


class TestEstimateKeyScale:
    def test_tonic_weighted_white_key_chroma_returns_c_major(self):
        with _patched_chroma(CHROMA_C_MAJOR):
            assert _estimate_key_scale(np.ones(1000, dtype=np.float32), 16000) == ('C', 'major')

    def test_tonic_weighted_white_key_chroma_returns_a_minor(self):
        with _patched_chroma(CHROMA_A_MINOR):
            assert _estimate_key_scale(np.ones(1000, dtype=np.float32), 16000) == ('A', 'minor')

    def test_relative_major_and_minor_share_pitch_classes_but_are_distinguished(self):
        major_classes = sorted(np.nonzero(np.array(CHROMA_C_MAJOR) > 0.1)[0].tolist())
        minor_classes = sorted(np.nonzero(np.array(CHROMA_A_MINOR) > 0.1)[0].tolist())
        assert major_classes == minor_classes
        audio = np.ones(1000, dtype=np.float32)
        with _patched_chroma(CHROMA_C_MAJOR):
            major = _estimate_key_scale(audio, 16000)
        with _patched_chroma(CHROMA_A_MINOR):
            minor = _estimate_key_scale(audio, 16000)
        assert major == ('C', 'major')
        assert minor == ('A', 'minor')

    def test_major_scale_is_reachable_at_all(self):
        with _patched_chroma(CHROMA_C_MAJOR):
            _, scale = _estimate_key_scale(np.ones(1000, dtype=np.float32), 16000)
        assert scale == 'major'

    @pytest.mark.parametrize('shift,expected', [(0, 'C'), (3, 'D#'), (5, 'F'), (7, 'G')])
    def test_transposing_the_chroma_transposes_the_detected_key(self, shift, expected):
        with _patched_chroma(np.roll(CHROMA_C_MAJOR, shift)):
            key, scale = _estimate_key_scale(np.ones(1000, dtype=np.float32), 16000)
        assert (key, scale) == (expected, 'major')

    def test_all_zero_chroma_falls_back_to_c_major(self):
        with patch(
            'tasks.analysis.song.librosa.feature.chroma_cqt',
            return_value=np.zeros((12, 50)),
        ):
            assert _estimate_key_scale(np.ones(1000, dtype=np.float32), 16000) == ('C', 'major')

    def test_empty_audio_falls_back_to_c_major(self):
        assert _estimate_key_scale(np.array([], dtype=np.float32), 16000) == ('C', 'major')


class TestEstimateEnergy:
    def test_digital_silence_maps_to_zero(self):
        assert _estimate_energy(np.zeros(32000, dtype=np.float32)) == 0.0

    def test_near_full_scale_signal_maps_close_to_one(self):
        rng = np.random.default_rng(0)
        signal = (rng.standard_normal(32000) * 0.9).astype(np.float32)
        assert _estimate_energy(signal) > 0.95

    def test_energy_increases_monotonically_with_level(self):
        rng = np.random.default_rng(0)
        values = [
            _estimate_energy(
                (rng.standard_normal(32000) * 10 ** (db / 20.0)).astype(np.float32)
            )
            for db in (-40, -30, -20, -10)
        ]
        assert values == sorted(values)

    def test_silent_frames_are_not_lifted_by_a_loud_peak(self):
        rng = np.random.default_rng(0)
        loud_then_silent = np.concatenate([
            (rng.standard_normal(16000) * 10.0).astype(np.float32),
            np.zeros(16000, dtype=np.float32),
        ])
        assert _estimate_energy(loud_then_silent) < 0.6

    def test_typical_music_levels_land_inside_the_configured_range(self):
        rng = np.random.default_rng(0)
        for db in (-30, -20, -12, -8):
            value = _estimate_energy(
                (rng.standard_normal(32000) * 10 ** (db / 20.0)).astype(np.float32)
            )
            assert config.ENERGY_MIN <= value <= config.ENERGY_MAX

    def test_empty_audio_maps_to_zero(self):
        assert _estimate_energy(np.array([], dtype=np.float32)) == 0.0


def _patched_raw_tempo(raw):
    return patch(
        'tasks.analysis.song.librosa.beat.beat_track',
        return_value=(np.array([raw]), None),
    )


class TestEstimateTempo:
    @pytest.mark.parametrize('raw', [60.0, 110.0, 174.0, 180.0])
    def test_in_range_tempo_is_returned_unchanged(self, raw):
        with _patched_raw_tempo(raw):
            assert _estimate_tempo(np.ones(1000, dtype=np.float32), 16000) == raw

    @pytest.mark.parametrize('raw', [40.0, 200.0])
    def test_tempo_exactly_on_a_configured_bound_is_returned_unchanged(self, raw):
        with _patched_raw_tempo(raw):
            assert _estimate_tempo(np.ones(1000, dtype=np.float32), 16000) == raw

    @pytest.mark.parametrize('raw,expected', [(35.0, 70.0), (20.0, 40.0)])
    def test_tempo_below_the_configured_minimum_is_doubled_into_range(self, raw, expected):
        with _patched_raw_tempo(raw):
            assert _estimate_tempo(np.ones(1000, dtype=np.float32), 16000) == expected

    @pytest.mark.parametrize('raw,expected', [(260.0, 130.0), (410.0, 102.5)])
    def test_tempo_above_the_configured_maximum_is_halved_into_range(self, raw, expected):
        with _patched_raw_tempo(raw):
            assert _estimate_tempo(np.ones(1000, dtype=np.float32), 16000) == expected

    @pytest.mark.parametrize('raw', [12.0, 33.0, 95.0, 210.0, 333.0, 640.0])
    def test_folding_never_leaves_the_configured_range(self, raw):
        with _patched_raw_tempo(raw):
            value = _estimate_tempo(np.ones(1000, dtype=np.float32), 16000)
        assert config.TEMPO_MIN_BPM <= value <= config.TEMPO_MAX_BPM

    def test_non_positive_tempo_maps_to_zero(self):
        with _patched_raw_tempo(0.0):
            assert _estimate_tempo(np.ones(1000, dtype=np.float32), 16000) == 0.0

    def test_empty_audio_maps_to_zero(self):
        assert _estimate_tempo(np.array([], dtype=np.float32), 16000) == 0.0


class _StageCalls:
    def __init__(self):
        self.downloads = 0
        self.decodes = 0
        self.native_seen = {}

    def download(self, temp_dir, item):
        self.downloads += 1
        return f'/nonexistent/track-{self.downloads}.mp3'

    def decode(self, path):
        self.decodes += 1
        return ('NATIVE_AUDIO', 44100)


def _run_single_track(plan, calls, monkeypatch, overrides=None, item=None):
    from tasks.analysis import album as album_mod
    from tasks.analysis.helper import TrackPlan

    monkeypatch.setattr(album_mod, 'download_track', calls.download)
    monkeypatch.setattr(album_mod, 'decode_audio_once', calls.decode)
    monkeypatch.setattr(album_mod._ah, 'catalog_item_id', lambda item: 'track-1')
    monkeypatch.setattr(album_mod._ah, 'run_song_analyzed_hook', lambda *a, **k: None)
    monkeypatch.setattr(album_mod._ah, 'top_moods_from', lambda *a, **k: {'rock': 0.5})
    monkeypatch.setattr(album_mod, '_stage_collect_chromaprint', lambda *a, **k: None)
    monkeypatch.setattr(album_mod, '_stage_persist_musicnn', lambda *a, **k: None)

    def fake_musicnn(path, name, plan_, *a, native_audio=None, native_sr=None, **k):
        calls.native_seen['musicnn'] = (native_audio, native_sr)
        track_audio, track_sr = ('MUSICNN_AUDIO', 16000) if plan_.lyrics else (None, None)
        return (None, {'duration_seconds': 1.0}, 'EMB', track_audio, track_sr)

    def fake_identity(item, plan_, name, emb, index, pending, track_duration=None):
        return index, plan_, 'track-1', True

    def fake_base(path, tid, name, native_audio=None, native_sr=None, precomputed=None):
        calls.native_seen['base'] = (native_audio, native_sr)
        return True

    def fake_clap(path, tid, name, labels, native_audio=None, native_sr=None):
        calls.native_seen['clap'] = (native_audio, native_sr)
        return 'CLAP_EMB', True

    def fake_lyrics(item, path, audio, sr, name, moods, ensure_download):
        calls.native_seen['lyrics_path'] = ensure_download()
        return True

    monkeypatch.setattr(album_mod, '_stage_musicnn', fake_musicnn)
    monkeypatch.setattr(album_mod, '_stage_identity', fake_identity)
    monkeypatch.setattr(album_mod, '_stage_base', fake_base)
    monkeypatch.setattr(album_mod, '_stage_clap', fake_clap)
    monkeypatch.setattr(album_mod, '_stage_lyrics', fake_lyrics)

    for _name, _fake in (overrides or {}).items():
        monkeypatch.setattr(album_mod, _name, _fake)

    assert isinstance(plan, TrackPlan)
    album_mod._analyze_single_track(
        item or {'Id': 'x', 'Name': 'x'}, plan, 'Artist - Track', 'album-1', 'Album',
        'parent-1', 3, {}, Mock(), None, None, None, {}, {},
    )
    return calls


def test_successful_smart_fade_save_logs_bpm_and_key_once_without_reading_a_stored_profile(monkeypatch, caplog):
    import logging

    from tasks.analysis import album

    profile = {'summary': {'bpm': 104.0, 'key': ['C', 'major', 0.2]}}
    seen = []
    monkeypatch.setattr(album.smart_fade_analysis, 'stored', lambda ids: pytest.fail('the stage must not read a stored profile'))

    def analyze(audio, rate, complete):
        seen.append(complete)
        return profile

    monkeypatch.setattr(album.smart_fade_analysis, 'analyze', analyze)
    monkeypatch.setattr(album.smart_fade_analysis, 'persist', lambda item_id, profile: True)
    with caplog.at_level(logging.INFO):
        assert album._stage_smart_fade('track-1', 'Song 1', np.zeros(22_050, dtype=np.float32), 22_050)
    assert seen == [True]
    assert [record.getMessage().strip() for record in caplog.records] == [
        "- Smart Fade BPM saved for 'Song 1' (104.00)",
        "- Smart Fade key saved for 'Song 1' (C major)",
    ]


def test_a_song_cut_at_the_load_timeout_is_analysed_as_incomplete_and_a_missing_score_row_is_logged(monkeypatch, caplog):
    import logging

    from tasks.analysis import album

    seen = []
    monkeypatch.setattr(album, 'AUDIO_LOAD_TIMEOUT', 600)
    monkeypatch.setattr(album.smart_fade_analysis, 'analyze',
                        lambda audio, rate, complete: seen.append(complete) or {'summary': {'bpm': None, 'key': None}})
    monkeypatch.setattr(album.smart_fade_analysis, 'persist', lambda item_id, profile: False)
    with caplog.at_level(logging.WARNING):
        assert not album._stage_smart_fade('track-1', 'Song 1', np.zeros(600 * 100, dtype=np.float32), 100)
    assert seen == [False]
    assert "Smart Fade analysis of 'Song 1' was not saved: no score row for track-1" in caplog.text


def test_the_analysis_accepts_only_the_current_smart_fade_profile():
    from tasks.analysis import helper
    from tasks.smart_fade_analysis import VERSION

    for sql in helper._work_sql(False, False, False, True):
        assert f"smart_fade_analysis->>'version' = '{VERSION}'" in sql


class TestAudioIsFetchedOncePerTrack:
    def test_a_brand_new_song_downloads_once_and_decodes_once(self, monkeypatch):
        from tasks.analysis.helper import TrackPlan

        calls = _run_single_track(
            TrackPlan(musicnn=True, clap=True, lyrics=True, base=False),
            _StageCalls(), monkeypatch,
        )
        assert calls.downloads == 1
        assert calls.decodes == 1

    def test_a_base_only_reanalysis_downloads_once_and_decodes_once(self, monkeypatch):
        from tasks.analysis.helper import TrackPlan

        calls = _run_single_track(
            TrackPlan(musicnn=False, clap=False, lyrics=False, base=True),
            _StageCalls(), monkeypatch,
        )
        assert calls.downloads == 1
        assert calls.decodes == 1

    def test_existing_track_with_missing_smart_fade_only_reuses_the_normal_decode(self, monkeypatch):
        from tasks.analysis.helper import WORK_SMART_FADE, plan_track_stages, work_done_bits

        saved = []
        plan = plan_track_stages('track-1', {'track-1'}, set(), set(), set(), False,
                                 missing_smart_fade_ids={'track-1'})
        assert plan.smart_fade and not plan.musicnn and not plan.base
        assert work_done_bits(False, False, smart_fade_available=True) & WORK_SMART_FADE

        def stage(item_id, name, audio, rate):
            saved.append((item_id, audio, rate))
            return True

        calls = _run_single_track(plan, _StageCalls(), monkeypatch, {'_stage_smart_fade': stage})
        assert calls.downloads == calls.decodes == 1
        assert saved == [('track-1', 'NATIVE_AUDIO', 44100)]

    def test_base_plus_clap_reanalysis_downloads_once_and_decodes_once(self, monkeypatch):
        from tasks.analysis.helper import TrackPlan

        calls = _run_single_track(
            TrackPlan(musicnn=False, clap=True, lyrics=False, base=True),
            _StageCalls(), monkeypatch,
        )
        assert calls.downloads == 1
        assert calls.decodes == 1

    def test_every_stage_receives_the_same_decoded_audio(self, monkeypatch):
        from tasks.analysis.helper import TrackPlan

        calls = _run_single_track(
            TrackPlan(musicnn=True, clap=True, lyrics=False, base=True),
            _StageCalls(), monkeypatch,
        )
        assert calls.decodes == 1
        assert calls.native_seen['musicnn'] == ('NATIVE_AUDIO', 44100)
        assert calls.native_seen['clap'] == ('NATIVE_AUDIO', 44100)
        assert calls.native_seen['base'] == ('NATIVE_AUDIO', 44100)

    def test_a_lyrics_only_plan_still_downloads_exactly_once(self, monkeypatch):
        from tasks.analysis.helper import TrackPlan

        calls = _run_single_track(
            TrackPlan(musicnn=False, clap=False, lyrics=True, base=False),
            _StageCalls(), monkeypatch,
        )
        assert calls.downloads == 1
        assert calls.decodes == 0


class _UndecodableCalls(_StageCalls):
    def decode(self, path):
        self.decodes += 1
        return (None, None)


class TestEverySingleStageRerunHandlesUndecodableAudio:
    PLANS = {
        'musicnn only': dict(musicnn=True, clap=False, lyrics=False, base=False),
        'base only': dict(musicnn=False, clap=False, lyrics=False, base=True),
        'clap only': dict(musicnn=False, clap=True, lyrics=False, base=False),
        'lyrics only': dict(musicnn=False, clap=False, lyrics=True, base=False),
    }

    def _plan(self, name):
        from tasks.analysis.helper import TrackPlan

        return TrackPlan(**self.PLANS[name])

    @pytest.mark.parametrize('plan_name', ['base only', 'clap only'])
    def test_an_undecodable_file_is_marked_cacheable_on_the_audio_only_stages(
        self, plan_name, monkeypatch
    ):
        from tasks.analysis import album as album_mod

        overrides = {
            '_stage_base': lambda *a, **k: False,
            '_stage_clap': lambda *a, **k: (None, False),
        }
        monkeypatch.setattr(
            album_mod, 'robust_load_audio_with_fallback', lambda *a, **k: (None, None)
        )
        plan = self._plan(plan_name)
        calls = _UndecodableCalls()
        with pytest.raises(album_mod.TrackNotAnalyzable) as excinfo:
            _run_single_track(plan, calls, monkeypatch, overrides)

        assert excinfo.value.cacheable is True, f"{plan_name} would loop forever"

    def test_the_musicnn_stage_turns_an_undecodable_file_into_a_cacheable_mark(self, monkeypatch):
        from tasks.analysis import album as album_mod
        from tasks.analysis.helper import TrackPlan
        from tasks.analysis.song import AudioNotDecodableError

        def dead_analyze(*a, **k):
            raise AudioNotDecodableError('no decodable audio')

        monkeypatch.setattr(album_mod._ah, 'ensure_musicnn_sessions', lambda *a, **k: {})
        monkeypatch.setattr(album_mod, 'analyze_track', dead_analyze)
        plan = TrackPlan(musicnn=True, clap=False, lyrics=False, base=False)
        recycler = Mock()
        with pytest.raises(album_mod.TrackNotAnalyzable) as excinfo:
            album_mod._stage_musicnn(
                '/nonexistent.mp3', 'Artist - Track', plan, {}, recycler, None, 'Album',
            )

        assert excinfo.value.cacheable is True

    def test_the_lyrics_stage_turns_an_undecodable_file_into_a_cacheable_mark(self, monkeypatch):
        from tasks.analysis import album as album_mod
        from tasks.analysis.song import AudioNotDecodableError

        def dead_lyrics(*a, **k):
            raise AudioNotDecodableError('no decodable audio for lyrics ASR')

        monkeypatch.setattr(album_mod._ah, 'run_lyrics_for_track', dead_lyrics)
        with pytest.raises(album_mod.TrackNotAnalyzable) as excinfo:
            album_mod._stage_lyrics(
                {'Id': 'x'}, None, None, None, 'Artist - Track', None, lambda: None
            )

        assert excinfo.value.cacheable is True

    def test_lyrics_that_simply_are_not_found_is_not_a_cacheable_mark(self, monkeypatch):
        from tasks.analysis import album as album_mod

        monkeypatch.setattr(album_mod._ah, 'run_lyrics_for_track', lambda *a, **k: False)
        assert album_mod._stage_lyrics(
            {'Id': 'x'}, None, None, None, 'Artist - Track', None, lambda: None
        ) is False

    @pytest.mark.parametrize('plan_name', list(PLANS))
    def test_a_single_stage_rerun_reads_the_file_at_most_once(self, plan_name, monkeypatch):
        from tasks.analysis import album as album_mod

        reloads = []
        monkeypatch.setattr(
            album_mod, 'robust_load_audio_with_fallback',
            lambda *a, **k: reloads.append(a[0] if a else None) or (
                np.ones(160, dtype=np.float32), 16000
            ),
        )
        calls = _run_single_track(self._plan(plan_name), _StageCalls(), monkeypatch)

        assert calls.decodes + len(reloads) <= 1, (
            f"{plan_name} read the audio {calls.decodes + len(reloads)} times"
        )


class TestAudioIsReadFromDiskOnlyOnce:
    def test_a_failed_decode_reaches_no_stage_at_all(self, monkeypatch):
        from tasks.analysis import album as album_mod
        from tasks.analysis.helper import TrackPlan

        def boom(name):
            def _fail(*a, **k):
                pytest.fail(f"{name} ran on undecodable audio")
            return _fail

        calls = _UndecodableCalls()
        plan = TrackPlan(musicnn=True, clap=True, lyrics=True, base=False)
        overrides = {
            '_stage_musicnn': boom('musicnn'),
            '_stage_base': boom('base'),
            '_stage_clap': boom('clap'),
            '_stage_lyrics': boom('lyrics'),
        }
        with pytest.raises(album_mod.TrackNotAnalyzable) as excinfo:
            _run_single_track(plan, calls, monkeypatch, overrides)

        assert calls.decodes == 1
        assert excinfo.value.cacheable is True

    @pytest.mark.parametrize('plan_kwargs', [
        dict(musicnn=False, clap=False, lyrics=False, base=True),
        dict(musicnn=False, clap=True, lyrics=False, base=False),
        dict(musicnn=False, clap=True, lyrics=True, base=True),
    ])
    def test_no_stage_runs_after_a_failed_decode_whatever_the_plan(self, plan_kwargs, monkeypatch):
        from tasks.analysis import album as album_mod
        from tasks.analysis.helper import TrackPlan

        def boom(*a, **k):
            pytest.fail('a stage ran on undecodable audio')

        calls = _UndecodableCalls()
        plan = TrackPlan(**plan_kwargs)
        overrides = {'_stage_base': boom, '_stage_clap': boom, '_stage_lyrics': boom}
        with pytest.raises(album_mod.TrackNotAnalyzable):
            _run_single_track(plan, calls, monkeypatch, overrides)
        assert calls.decodes == 1

    def test_lyrics_reuses_the_single_decode_instead_of_reading_the_file_again(self, monkeypatch):
        from tasks.analysis import album as album_mod
        from tasks.analysis.helper import TrackPlan

        monkeypatch.setattr(album_mod, 'resample_audio', lambda a, o, t: 'RESAMPLED')
        seen = {}

        def fake_lyrics(item, path, audio, sr, name, moods, ensure_download):
            seen['audio'] = audio
            seen['sr'] = sr
            return True

        calls = _run_single_track(
            TrackPlan(musicnn=False, clap=False, lyrics=True, base=True),
            _StageCalls(), monkeypatch, {'_stage_lyrics': fake_lyrics},
        )

        assert calls.decodes == 1
        assert seen['audio'] == 'RESAMPLED'
        assert seen['sr'] == 16000

    def test_the_native_buffer_is_released_before_the_lyrics_stage_runs(self, monkeypatch):
        from tasks.analysis import album as album_mod
        from tasks.analysis.helper import TrackPlan

        monkeypatch.setattr(album_mod, 'resample_audio', lambda a, o, t: 'RESAMPLED')
        seen = {}

        def fake_lyrics(item, path, audio, sr, name, moods, ensure_download):
            frame = sys._getframe(1)
            seen['native_audio'] = frame.f_locals.get('native_audio')
            return True

        _run_single_track(
            TrackPlan(musicnn=False, clap=False, lyrics=True, base=True),
            _StageCalls(), monkeypatch, {'_stage_lyrics': fake_lyrics},
        )

        assert seen['native_audio'] is None


class TestUndecodableAudioOnAReanalysisIsMarkedNotAnalyzable:
    _BARREN = {
        '_stage_base': lambda *a, **k: False,
        '_stage_clap': lambda *a, **k: (None, False),
        '_stage_lyrics': lambda *a, **k: False,
    }

    def _run(self, plan, calls, monkeypatch, overrides=None):
        from tasks.analysis import album as album_mod

        with pytest.raises(album_mod.TrackNotAnalyzable) as excinfo:
            _run_single_track(plan, calls, monkeypatch, overrides or self._BARREN)
        return excinfo.value

    def test_a_base_only_reanalysis_that_cannot_decode_is_cacheable(self, monkeypatch):
        from tasks.analysis.helper import TrackPlan

        error = self._run(
            TrackPlan(musicnn=False, clap=False, lyrics=False, base=True),
            _UndecodableCalls(), monkeypatch,
        )
        assert error.cacheable is True

    def test_a_clap_only_reanalysis_that_cannot_decode_is_cacheable(self, monkeypatch):
        from tasks.analysis.helper import TrackPlan

        error = self._run(
            TrackPlan(musicnn=False, clap=True, lyrics=False, base=False),
            _UndecodableCalls(), monkeypatch,
        )
        assert error.cacheable is True

    def test_a_barren_stage_on_decodable_audio_stays_uncacheable(self, monkeypatch):
        from tasks.analysis.helper import TrackPlan

        error = self._run(
            TrackPlan(musicnn=False, clap=False, lyrics=False, base=True),
            _StageCalls(), monkeypatch,
        )
        assert error.cacheable is False


def _tone(samples, rate=16000):
    return (0.2 * np.sin(2 * np.pi * 440 * np.arange(samples) / rate)).astype(np.float32)


class TestATrackShorterThanOnePatchIsMarkedNotAnalyzable:
    ONE_PATCH = 512 + 186 * 256

    def _error(self, monkeypatch, samples, item=None, song_overrides=None):
        from tasks.analysis import album as album_mod, song
        from tasks.analysis.helper import TrackPlan

        real_stage = album_mod._stage_musicnn
        monkeypatch.setattr(album_mod._ah, 'ensure_musicnn_sessions', lambda *a, **k: {})
        monkeypatch.setattr(song, 'extract_basic_features', lambda audio, sr: (120.0, 0.5, 'C', 'major'))
        for name, fake in (song_overrides or {}).items():
            monkeypatch.setattr(song, name, fake)
        plan = TrackPlan(musicnn=True, clap=True, lyrics=False)
        calls = _StageCalls()
        overrides = {'_stage_musicnn': real_stage, 'decode_audio_once': lambda path: (_tone(samples), 16000)}
        track = {'Id': 'x', 'Name': 'x', **(item or {})}
        with pytest.raises(album_mod.TrackNotAnalyzable) as excinfo:
            _run_single_track(plan, calls, monkeypatch, overrides, item=track)
        return excinfo.value

    @staticmethod
    def _failed_models(*args, **kwargs):
        return None, None

    @pytest.mark.parametrize('samples', [100, 13000, ONE_PATCH - 1])
    def test_a_track_under_one_patch_is_cacheable(self, monkeypatch, samples):
        error = self._error(monkeypatch, samples)
        assert error.cacheable is True
        assert 'too short' in str(error)

    def test_the_limit_is_exactly_the_first_length_that_yields_a_patch(self):
        from tasks.analysis import song

        assert song._MIN_PATCH_SAMPLES == self.ONE_PATCH
        assert song.prepare_spectrogram_patches(_tone(self.ONE_PATCH - 1), 16000) is None
        assert song.prepare_spectrogram_patches(_tone(self.ONE_PATCH), 16000).shape == (1, 187, 96)

    def test_failed_inference_on_a_track_with_one_patch_is_retried(self, monkeypatch):
        error = self._error(monkeypatch, self.ONE_PATCH, song_overrides={'_run_musicnn_models': self._failed_models})
        assert error.cacheable is False

    def test_a_spectrogram_error_on_a_long_enough_track_is_retried(self, monkeypatch):
        def broken(audio, sr):
            raise MemoryError('no memory for the spectrogram')

        error = self._error(monkeypatch, self.ONE_PATCH, song_overrides={'prepare_spectrogram_patches': broken})
        assert error.cacheable is False

    @pytest.mark.parametrize('listed', [
        {'DurationSeconds': 215}, {'RunTimeTicks': 2_150_000_000}, {'duration': 215.0},
    ])
    def test_a_cut_off_download_of_a_longer_track_is_retried(self, monkeypatch, listed):
        assert self._error(monkeypatch, 13000, item=listed).cacheable is False

    @pytest.mark.parametrize('listed', [
        {}, {'DurationSeconds': None}, {'DurationSeconds': 0}, {'DurationSeconds': 1}, {'RunTimeTicks': 8_100_000},
    ])
    def test_a_short_or_unknown_listed_length_is_cacheable(self, monkeypatch, listed):
        assert self._error(monkeypatch, 13000, item=listed).cacheable is True

    @pytest.mark.parametrize('error', [ConnectionError('server went away'), TimeoutError('timed out'), OSError('disk')])
    def test_a_generic_error_never_becomes_a_not_analyzable_mark(self, monkeypatch, error):
        from tasks.analysis.helper import TrackPlan

        def broken(*args, **kwargs):
            raise error

        plan = TrackPlan(musicnn=True, clap=False, lyrics=False)
        calls = _StageCalls()
        expected = type(error)
        with pytest.raises(expected):
            _run_single_track(plan, calls, monkeypatch, {'_stage_musicnn': broken})

    def test_the_next_run_skips_the_short_track_without_downloading_it(self, monkeypatch, tmp_path):
        from tasks import simhash
        from tasks.analysis import album, helper, song

        item = {'Id': 'short', 'Name': 'Filler', 'AlbumArtist': 'Artist'}
        downloads, exclusions = [], {}

        def download(directory, track):
            downloads.append(track['Id'])
            return _write_download(directory, track)

        def record(server_id, provider_id, **row):
            exclusions[provider_id] = {'server_id': server_id, **row}

        def musicnn(path, *args, native_audio, native_sr):
            return song.analyze_track_for_album(path, ['happy'], {}, native_audio=native_audio, native_sr=native_sr)

        monkeypatch.setattr(album, '_stage_musicnn', musicnn)
        monkeypatch.setattr(album, 'record_analysis_exclusion', record)
        monkeypatch.setattr(helper, 'load_album_analysis_exclusions', lambda tracks: dict(exclusions))

        def run():
            return _run_album_impl(
                monkeypatch, tmp_path, item, simhash.CatalogResolver(), [], [],
                download_fn=download, decode_fn=lambda path: (_tone(35000, 44100), 44100),
            )

        first = run()
        assert first['status'] == 'SUCCESS'
        assert first['tracks_not_analyzable'] == 1
        assert exclusions['short']['server_id'] == 'srv-def'
        assert exclusions['short']['reason_code'] == 2007
        assert downloads == ['short']

        second = run()
        assert second['status'] == 'SUCCESS'
        assert second['tracks_not_analyzable'] == 1
        assert downloads == ['short']


class _BaseCalls:
    def __init__(self):
        self.downloads = 0
        self.decodes = 0
        self.musicnn_runs = 0
        self.feature_computations = 0
        self.written = []

    def download(self, temp_dir, item):
        self.downloads += 1
        return f'/nonexistent/track-{self.downloads}.mp3'

    def decode(self, path):
        self.decodes += 1
        return ('NATIVE_AUDIO', 44100)


def _run_track(plan, calls, monkeypatch, catalogued_elsewhere=False):
    from tasks.analysis import album as album_mod

    monkeypatch.setattr(album_mod, 'download_track', calls.download)
    monkeypatch.setattr(album_mod, 'decode_audio_once', calls.decode)
    monkeypatch.setattr(album_mod._ah, 'catalog_item_id', lambda item: 'track-1')
    monkeypatch.setattr(album_mod._ah, 'run_song_analyzed_hook', lambda *a, **k: None)
    monkeypatch.setattr(album_mod._ah, 'top_moods_from', lambda *a, **k: {'rock': 0.5})
    monkeypatch.setattr(album_mod, '_stage_collect_chromaprint', lambda *a, **k: None)
    monkeypatch.setattr(album_mod, '_stage_persist_musicnn', lambda *a, **k: None)
    monkeypatch.setattr(album_mod, '_stage_clap', lambda *a, **k: (None, True))
    monkeypatch.setattr(album_mod, '_stage_lyrics', lambda *a, **k: True)

    analysis = {
        'tempo': 128.0, 'energy': 0.75, 'key': 'C', 'scale': 'major',
        'duration_seconds': 200.0,
    }

    def fake_musicnn(path, name, plan_, *a, native_audio=None, native_sr=None, **k):
        calls.musicnn_runs += 1
        calls.feature_computations += 1
        return (None, dict(analysis), 'EMB', None, None)

    def fake_identity(item, plan_, name, emb, index, pending, track_duration=None):
        if catalogued_elsewhere:
            return index, plan_._replace(musicnn=False, base=True), 'canonical-9', False
        return index, plan_, 'track-1', True

    def fake_extract(audio, sr):
        calls.feature_computations += 1
        return (128.0, 0.75, 'C', 'major')

    def fake_refresh(tid, tempo, energy, key, scale):
        calls.written.append((tid, tempo, energy, key, scale))
        return True

    monkeypatch.setattr(album_mod, '_stage_musicnn', fake_musicnn)
    monkeypatch.setattr(album_mod, '_stage_identity', fake_identity)
    monkeypatch.setattr(album_mod, 'extract_basic_features', fake_extract)
    monkeypatch.setattr(album_mod, 'resample_audio', lambda a, o, t: np.ones(16000, dtype=np.float32))
    monkeypatch.setattr(album_mod._ah, 'refresh_base_features', fake_refresh)

    album_mod._analyze_single_track(
        {'Id': 'x', 'Name': 'x'}, plan, 'Artist - Track', 'album-1', 'Album',
        'parent-1', 3, {}, Mock(), None, None, None, {}, {},
    )
    return calls


class TestBaseFeaturesAreComputedExactlyOnce:
    def test_an_already_analyzed_track_never_runs_musicnn_for_a_base_refresh(
        self, monkeypatch
    ):
        from tasks.analysis.helper import TrackPlan

        calls = _run_track(
            TrackPlan(musicnn=False, clap=False, lyrics=False, base=True),
            _BaseCalls(), monkeypatch,
        )
        assert calls.musicnn_runs == 0
        assert calls.feature_computations == 1
        assert calls.downloads == 1
        assert calls.decodes == 1
        assert calls.written == [('track-1', 128.0, 0.75, 'C', 'major')]

    def test_a_brand_new_track_computes_base_features_only_once(self, monkeypatch):
        from tasks.analysis.helper import TrackPlan

        calls = _run_track(
            TrackPlan(musicnn=True, clap=True, lyrics=True, base=False),
            _BaseCalls(), monkeypatch,
        )
        assert calls.musicnn_runs == 1
        assert calls.feature_computations == 1
        assert calls.downloads == 1
        assert calls.decodes == 1

    def test_a_duplicate_resolved_to_a_catalogue_row_reuses_the_features_already_computed(
        self, monkeypatch
    ):
        from tasks.analysis.helper import TrackPlan

        calls = _run_track(
            TrackPlan(musicnn=True, clap=False, lyrics=False, base=False),
            _BaseCalls(), monkeypatch, catalogued_elsewhere=True,
        )
        assert calls.musicnn_runs == 1
        assert calls.feature_computations == 1
        assert calls.decodes == 1
        assert calls.written == [('canonical-9', 128.0, 0.75, 'C', 'major')]

    def test_a_base_refresh_falls_back_to_computing_when_nothing_was_precomputed(self):
        from tasks.analysis.album import _base_features_from

        assert _base_features_from(None) is None
        assert _base_features_from({}) is None
        assert _base_features_from({'tempo': 1.0, 'energy': 0.5, 'key': 'C'}) is None
        assert _base_features_from(
            {'tempo': 1.0, 'energy': 0.5, 'key': 'C', 'scale': 'major'}
        ) == (1.0, 0.5, 'C', 'major')


def test_index_builds_recycle_the_db_connection_between_steps(monkeypatch):
    """The REAL _run_all_index_builds must close g.db after every step.

    A Postgres backend never hands memory back to the OS while its session
    lives, so one connection shared across all nine builds accumulates the
    union of their peaks.
    """
    import tasks.analysis.index as index

    order = []

    def stub(label):
        def _build(*args, **kwargs):
            order.append(f"build:{label}")
        return _build

    monkeypatch.setattr("tasks.ivf_manager.build_and_store_ivf_index", stub("ivf"))
    monkeypatch.setattr("tasks.clap_text_search.build_and_store_clap_index", stub("clap"))
    monkeypatch.setattr("tasks.lyrics_manager.build_and_store_lyrics_index", stub("lyrics"))
    monkeypatch.setattr(
        "tasks.lyrics_manager.build_and_store_lyrics_axes_index", stub("lyrics_axes")
    )
    monkeypatch.setattr(
        "tasks.sem_grove_manager.build_and_store_sem_grove_index", stub("semgrove")
    )
    monkeypatch.setattr(
        "tasks.artist_gmm_manager.build_and_store_artist_index", stub("artist")
    )
    monkeypatch.setattr(index, "build_and_store_map_projection", stub("map"))
    monkeypatch.setattr(index, "build_and_store_artist_projection", stub("artist_map"))
    monkeypatch.setattr(
        "tasks.hyperbolic_manager.backfill_hyperbolic_columns", stub("hyper_backfill")
    )
    monkeypatch.setattr(
        "tasks.hyperbolic_manager.build_hyperbolic_tree_cache", stub("hyper_tree")
    )
    monkeypatch.setattr(
        "tasks.hyperbolic_index.build_and_store_hyperbolic_index", stub("hyper_index")
    )
    monkeypatch.setattr(
        "tasks.neural_fingerprint_index.build_and_store_neural_fingerprint_index", stub("neural")
    )

    monkeypatch.setattr(index, "get_db", lambda: object())
    monkeypatch.setattr(index, "close_db", lambda: order.append("close_db"))
    monkeypatch.setattr(index, "_checkpoint_postgres", lambda: None)
    monkeypatch.setattr(index.taskqueue, "publish_event", lambda *a, **k: None)
    monkeypatch.setattr(index, "release_memory_to_os", lambda: None)

    index._run_all_index_builds()

    builds = [entry for entry in order if entry.startswith("build:")]
    closes = [entry for entry in order if entry == "close_db"]
    assert builds, "no build step ran"
    assert len(closes) == 10
    assert order[-1] == "close_db"


def test_a_failing_index_build_still_recycles_the_connection(monkeypatch):
    import tasks.analysis.index as index

    closed = []
    monkeypatch.setattr(index, "close_db", lambda: closed.append(1))

    try:
        try:
            raise RuntimeError("build blew up")
        finally:
            index._recycle_db_connection()
    except RuntimeError:
        pass

    assert closed == [1]


def test_connection_recycle_never_propagates_a_close_failure(monkeypatch):
    import tasks.analysis.index as index

    def boom():
        raise RuntimeError("connection already gone")

    monkeypatch.setattr(index, "close_db", boom)

    index._recycle_db_connection()


def test_checkpoint_postgres_runs_checkpoint_commit_and_close(monkeypatch):
    """The post-build CHECKPOINT runs on its own connection and closes it."""
    import tasks.analysis.index as index

    seen = []

    class FakeCursor:
        def execute(self, sql):
            seen.append(sql)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeConn:
        def cursor(self):
            return FakeCursor()

        def commit(self):
            seen.append("commit")

    monkeypatch.setattr(index, "get_db", lambda: FakeConn())
    monkeypatch.setattr(index, "close_db", lambda: seen.append("close"))

    index._checkpoint_postgres()

    assert seen == ["CHECKPOINT", "commit", "close"]


def test_checkpoint_postgres_swallows_a_database_failure(monkeypatch):
    import tasks.analysis.index as index

    def boom():
        raise RuntimeError("db unreachable")

    monkeypatch.setattr(index, "get_db", boom)

    index._checkpoint_postgres()


def test_index_builds_end_with_a_database_checkpoint(monkeypatch):
    """The full rebuild issues CHECKPOINT after the last step's recycle."""
    import tasks.analysis.index as index

    order = []

    def stub(label):
        def _build(*args, **kwargs):
            order.append(f"build:{label}")
        return _build

    monkeypatch.setattr("tasks.ivf_manager.build_and_store_ivf_index", stub("ivf"))
    monkeypatch.setattr("tasks.clap_text_search.build_and_store_clap_index", stub("clap"))
    monkeypatch.setattr("tasks.lyrics_manager.build_and_store_lyrics_index", stub("lyrics"))
    monkeypatch.setattr(
        "tasks.lyrics_manager.build_and_store_lyrics_axes_index", stub("lyrics_axes")
    )
    monkeypatch.setattr(
        "tasks.sem_grove_manager.build_and_store_sem_grove_index", stub("semgrove")
    )
    monkeypatch.setattr(
        "tasks.artist_gmm_manager.build_and_store_artist_index", stub("artist")
    )
    monkeypatch.setattr(index, "build_and_store_map_projection", stub("map"))
    monkeypatch.setattr(index, "build_and_store_artist_projection", stub("artist_map"))
    monkeypatch.setattr(
        "tasks.hyperbolic_manager.backfill_hyperbolic_columns", stub("hyper_backfill")
    )
    monkeypatch.setattr(
        "tasks.hyperbolic_manager.build_hyperbolic_tree_cache", stub("hyper_tree")
    )
    monkeypatch.setattr(
        "tasks.hyperbolic_index.build_and_store_hyperbolic_index", stub("hyper_index")
    )
    monkeypatch.setattr(
        "tasks.neural_fingerprint_index.build_and_store_neural_fingerprint_index", stub("neural")
    )
    monkeypatch.setattr(index, "get_db", lambda: object())
    monkeypatch.setattr(index, "close_db", lambda: order.append("close_db"))
    monkeypatch.setattr(index, "_checkpoint_postgres", lambda: order.append("checkpoint"))
    monkeypatch.setattr(index.taskqueue, "publish_event", lambda *a, **k: None)
    monkeypatch.setattr(index, "release_memory_to_os", lambda: None)

    index._run_all_index_builds()

    assert order[-1] == "checkpoint"
    assert sum(1 for e in order if e.startswith("build:")) == 12
    assert order.count("close_db") == 10


def test_union_analysis_where_every_server_refused_the_credentials_is_never_retried(
    monkeypatch
):
    from taskqueue import TaskFailed
    from error.error_dictionary import ERR_ANALYSIS_SERVER_FAILED

    result, _saved = _union_harness(monkeypatch, [('Jellyfin', 'AUTH'), ('Plex', 'AUTH')])

    assert isinstance(result, TaskFailed), (
        'bad credentials do not heal on a retry, so the queue fails the row once and '
        'the next scheduled run is the retry, as cleaning already does'
    )
    assert result.code == ERR_ANALYSIS_SERVER_FAILED


def test_union_analysis_with_a_server_down_for_another_reason_keeps_the_retry(monkeypatch):
    from taskqueue import TaskFailed
    from error.error_manager import AudioMuseError

    result, _saved = _union_harness(monkeypatch, [('Jellyfin', 'AUTH'), ('Plex', 'FAIL')])

    assert isinstance(result, AudioMuseError)
    assert not isinstance(result, TaskFailed), (
        'a server that failed for a reason a retry may fix keeps the backed-off retry'
    )


def test_a_media_server_that_refuses_the_credentials_is_a_permanent_failure(monkeypatch):
    import tasks.analysis.main as analysis
    from taskqueue import TaskFailed

    monkeypatch.setattr(
        analysis, 'mediaserver_test_connection',
        lambda: {'ok': False, 'auth_failed': True, 'error': '401 Unauthorized'},
    )

    with pytest.raises(TaskFailed):
        analysis._verify_media_server_reachable()


def test_a_media_server_that_is_unreachable_is_still_retried(monkeypatch):
    import tasks.analysis.main as analysis
    from taskqueue import TaskFailed
    from error.error_manager import AudioMuseError

    monkeypatch.setattr(
        analysis, 'mediaserver_test_connection',
        lambda: {'ok': False, 'error': 'connection refused'},
    )

    with pytest.raises(AudioMuseError) as raised:
        analysis._verify_media_server_reachable()

    assert not isinstance(raised.value, TaskFailed)
