# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Distance math, index loading, and lookups in ivf_manager.

Covers direct distance functions, string/mood parsing, cached-vector priming,
IVF index load/query guards, playlist creation, search, and the result cache.

Main Features:
* Euclidean/cosine/direct distance including None, zero, and dtype edge cases
* String normalization, same-song matching, and mood-feature parsing
* Vector lookup prefers primed f32 over the index; load and neighbor queries raise
  when the index or id maps are unloaded
* On-demand loading for processes that never preload (queue workers), including the
  retry cooldown that keeps a missing index from being re-read per call
* create_playlist_from_ids error paths and the LRU/TTL _ResultCache behavior
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, Mock, patch


class TestDirectEuclideanDistance:
    def test_identical_vectors_return_zero(self):
        from tasks.ivf_manager import _get_direct_euclidean_distance

        v1 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        v2 = np.array([1.0, 2.0, 3.0], dtype=np.float32)

        dist = _get_direct_euclidean_distance(v1, v2)

        assert dist == 0.0

    def test_known_distance(self):
        from tasks.ivf_manager import _get_direct_euclidean_distance

        v1 = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([3.0, 4.0, 0.0], dtype=np.float32)

        dist = _get_direct_euclidean_distance(v1, v2)

        assert abs(dist - 5.0) < 1e-5

    def test_none_vector_returns_inf(self):
        from tasks.ivf_manager import _get_direct_euclidean_distance

        v1 = np.array([1.0, 2.0], dtype=np.float32)

        assert _get_direct_euclidean_distance(None, v1) == float('inf')
        assert _get_direct_euclidean_distance(v1, None) == float('inf')
        assert _get_direct_euclidean_distance(None, None) == float('inf')

    def test_handles_different_dtypes(self):
        from tasks.ivf_manager import _get_direct_euclidean_distance

        v1 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        v2 = np.array([1.0, 2.0, 3.0], dtype=np.float32)

        dist = _get_direct_euclidean_distance(v1, v2)

        assert dist == 0.0


class TestDirectCosineDistance:
    def test_identical_vectors_return_zero(self):
        from tasks.ivf_manager import _get_direct_cosine_distance

        v1 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        v2 = np.array([1.0, 2.0, 3.0], dtype=np.float32)

        dist = _get_direct_cosine_distance(v1, v2)

        assert abs(dist) < 1e-5

    def test_orthogonal_vectors_return_one(self):
        from tasks.ivf_manager import _get_direct_cosine_distance

        v1 = np.array([1.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0], dtype=np.float32)

        dist = _get_direct_cosine_distance(v1, v2)

        assert abs(dist - 1.0) < 1e-5

    def test_opposite_vectors_return_two(self):
        from tasks.ivf_manager import _get_direct_cosine_distance

        v1 = np.array([1.0, 0.0], dtype=np.float32)
        v2 = np.array([-1.0, 0.0], dtype=np.float32)

        dist = _get_direct_cosine_distance(v1, v2)

        assert abs(dist - 2.0) < 1e-5

    def test_none_vector_returns_inf(self):
        from tasks.ivf_manager import _get_direct_cosine_distance

        v1 = np.array([1.0, 2.0], dtype=np.float32)

        assert _get_direct_cosine_distance(None, v1) == float('inf')
        assert _get_direct_cosine_distance(v1, None) == float('inf')

    def test_zero_vector_returns_inf(self):
        from tasks.ivf_manager import _get_direct_cosine_distance

        v1 = np.array([0.0, 0.0], dtype=np.float32)
        v2 = np.array([1.0, 1.0], dtype=np.float32)

        dist = _get_direct_cosine_distance(v1, v2)

        assert dist == float('inf')

    def test_parallel_vectors_different_magnitude(self):
        from tasks.ivf_manager import _get_direct_cosine_distance

        v1 = np.array([1.0, 1.0], dtype=np.float32)
        v2 = np.array([10.0, 10.0], dtype=np.float32)

        dist = _get_direct_cosine_distance(v1, v2)

        assert abs(dist) < 1e-5


class TestGetDirectDistance:
    @patch('tasks.ivf_manager.IVF_METRIC', 'angular')
    def test_uses_cosine_for_angular_metric(self):
        from tasks.ivf_manager import get_direct_distance

        v1 = np.array([1.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0], dtype=np.float32)

        dist = get_direct_distance(v1, v2)

        assert abs(dist - 1.0) < 1e-5

    @patch('tasks.ivf_manager.IVF_METRIC', 'euclidean')
    def test_uses_euclidean_for_euclidean_metric(self):
        from tasks.ivf_manager import get_direct_distance

        v1 = np.array([0.0, 0.0], dtype=np.float32)
        v2 = np.array([3.0, 4.0], dtype=np.float32)

        dist = get_direct_distance(v1, v2)

        assert abs(dist - 5.0) < 1e-5


class TestNormalizeString:
    def test_lowercase_and_strip(self):
        from tasks.ivf_manager import _normalize_string

        assert _normalize_string("  Hello World  ") == "hello world"
        assert _normalize_string("UPPERCASE") == "uppercase"
        assert _normalize_string("  mixed CASE  ") == "mixed case"

    def test_empty_string(self):
        from tasks.ivf_manager import _normalize_string

        assert _normalize_string("") == ""
        assert _normalize_string("   ") == ""

    def test_none_returns_empty(self):
        from tasks.ivf_manager import _normalize_string

        assert _normalize_string(None) == ""


class TestIsSameSong:
    def test_exact_match(self):
        from tasks.search_shaping import is_same_song as _is_same_song

        assert _is_same_song("Song Title", "Artist", "Song Title", "Artist") is True

    def test_case_insensitive_match(self):
        from tasks.search_shaping import is_same_song as _is_same_song

        assert _is_same_song("SONG TITLE", "ARTIST", "song title", "artist") is True
        assert _is_same_song("Song Title", "Artist Name", "song title", "artist name") is True

    def test_whitespace_insensitive(self):
        from tasks.search_shaping import is_same_song as _is_same_song

        assert _is_same_song("  Song Title  ", "  Artist  ", "Song Title", "Artist") is True

    def test_different_title_returns_false(self):
        from tasks.search_shaping import is_same_song as _is_same_song

        assert _is_same_song("Song A", "Artist", "Song B", "Artist") is False

    def test_different_artist_returns_false(self):
        from tasks.search_shaping import is_same_song as _is_same_song

        assert _is_same_song("Song", "Artist A", "Song", "Artist B") is False

    def test_empty_fields(self):
        from tasks.search_shaping import is_same_song as _is_same_song

        assert _is_same_song("", "", "", "") is True
        assert _is_same_song("Song", "", "Song", "") is True
        assert _is_same_song("", "Artist", "", "Artist") is True


class TestParseMoodFeatures:
    def test_parses_valid_format(self):
        from tasks.ivf_manager import _parse_mood_features

        features_str = "danceable:0.5,aggressive:0.2,happy:0.8"

        result = _parse_mood_features(features_str)

        assert result['danceable'] == 0.5
        assert result['aggressive'] == 0.2
        assert result['happy'] == 0.8

    def test_handles_whitespace(self):
        from tasks.ivf_manager import _parse_mood_features

        features_str = " danceable : 0.5 , aggressive : 0.2 "

        result = _parse_mood_features(features_str)

        assert result['danceable'] == 0.5
        assert result['aggressive'] == 0.2

    def test_empty_string_returns_empty_dict(self):
        from tasks.ivf_manager import _parse_mood_features

        result = _parse_mood_features("")

        assert result == {}

    def test_invalid_format_returns_empty_dict(self):
        from tasks.ivf_manager import _parse_mood_features

        result = _parse_mood_features("danceable0.5")
        assert result == {}

    def test_non_numeric_value_returns_empty(self):
        from tasks.ivf_manager import _parse_mood_features

        result = _parse_mood_features("danceable:notanumber")

        assert result == {}


class TestGetVectorById:
    @patch('tasks.ivf_manager.ivf_index', None)
    def test_returns_none_when_index_not_loaded(self):
        from tasks.ivf_manager import get_vector_by_id

        result = get_vector_by_id('some-item-id')

        assert result is None

    @patch('tasks.ivf_manager.reverse_id_map', {'item-123': 0})
    @patch('tasks.ivf_manager.ivf_index')
    def test_returns_vector_when_found(self, mock_index):
        from tasks.ivf_manager import _get_cached_vector

        expected_vector = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        mock_index.get_vector.return_value = expected_vector

        result = _get_cached_vector('item-123')

        np.testing.assert_array_equal(result, expected_vector)
        mock_index.get_vector.assert_called_once_with(0)

    @patch('tasks.ivf_manager.reverse_id_map', {})
    @patch('tasks.ivf_manager.ivf_index', Mock())
    def test_returns_none_when_item_not_in_map(self):
        from tasks.ivf_manager import _get_cached_vector

        result = _get_cached_vector('unknown-item')

        assert result is None

    def test_prefers_primed_exact_f32_over_index_int8(self):
        import tasks.ivf_manager as im

        exact = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        mock_index = Mock()
        mock_index.get_vector.return_value = np.array([9.0, 9.0, 9.0], dtype=np.float32)
        with (
            patch.object(im, 'ivf_index', mock_index),
            patch.object(im, 'reverse_id_map', {'item-123': 0}),
        ):
            im._prime_request_f32({'item-123': exact})
            try:
                np.testing.assert_array_equal(im._get_cached_vector('item-123'), exact)
                mock_index.get_vector.assert_not_called()
            finally:
                im._clear_request_f32()
            np.testing.assert_array_equal(
                im._get_cached_vector('item-123'), np.array([9.0, 9.0, 9.0], dtype=np.float32)
            )


class TestLoadIVFIndex:
    @patch('tasks.ivf_manager.ivf_index', Mock())
    def test_skips_reload_if_already_loaded(self):
        from tasks.ivf_manager import load_ivf_index_for_querying

        with patch('database.get_db') as mock_get_db:
            load_ivf_index_for_querying(force_reload=False)

            mock_get_db.assert_not_called()

    @patch('tasks.ivf_manager.ivf_index', None)
    @patch('tasks.ivf_manager.id_map', None)
    @patch('tasks.ivf_manager.reverse_id_map', None)
    def test_loads_index_from_database(self):
        import tasks.ivf_manager as vm

        with patch('database.get_db') as mock_get_db:
            mock_get_db.return_value = Mock()
            with patch('tasks.paged_ivf.load_paged_ivf_index') as mock_load:
                mock_index = Mock()
                mock_load.return_value = (mock_index, {0: 'item-1'}, {'item-1': 0})

                from tasks.ivf_manager import load_ivf_index_for_querying

                load_ivf_index_for_querying(force_reload=True)

                mock_load.assert_called_once()
                assert vm.ivf_index is mock_index

    def test_index_missing_from_database_clears_stale_index_and_result_caches(self):
        import tasks.ivf_manager as vm
        from tasks.ivf_manager import _ResultCache, load_ivf_index_for_querying

        neighbor_cache = _ResultCache(60, 10)
        max_distance_cache = _ResultCache(60, 10)
        neighbor_cache.put('stale-neighbors', [{'item_id': 'item-1'}])
        max_distance_cache.put('stale-max', {'max_distance': 1.0})

        with (
            patch.object(vm, 'ivf_index', Mock()),
            patch.object(vm, 'id_map', {0: 'item-1'}),
            patch.object(vm, 'reverse_id_map', {'item-1': 0}),
            patch.object(vm, '_neighbor_result_cache', neighbor_cache),
            patch.object(vm, '_max_distance_cache', max_distance_cache),
            patch('database.get_db', return_value=Mock()),
            patch('tasks.paged_ivf.load_paged_ivf_index', return_value=None) as mock_load,
        ):
            load_ivf_index_for_querying(force_reload=True)

            mock_load.assert_called_once()
            assert vm.ivf_index is None
            assert vm.id_map is None
            assert vm.reverse_id_map is None
            assert neighbor_cache.get('stale-neighbors') is None
            assert max_distance_cache.get('stale-max') is None


class TestEnsureIvfIndexLoaded:
    def test_multi_query_loads_the_index_when_the_process_never_preloaded_it(self):
        import tasks.ivf_manager as im

        mock_index = Mock()
        mock_index.query.return_value = ([0], [0.1])

        def _fake_load(force_reload=False):
            im.ivf_index = mock_index
            im.id_map = {0: 'item-1'}
            im.reverse_id_map = {'item-1': 0}

        with (
            patch.object(im, 'ivf_index', None),
            patch.object(im, 'id_map', None),
            patch.object(im, 'reverse_id_map', None),
            patch.object(im, '_lazy_load_retry_after', 0.0),
            patch.object(im, 'load_ivf_index_for_querying', side_effect=_fake_load) as mock_load,
        ):
            found = im.multi_query_ids([np.zeros(3, dtype=np.float32)], 5)

            mock_load.assert_called_once()
            assert found == ['item-1']

    def test_already_loaded_index_is_not_reloaded(self):
        import tasks.ivf_manager as im

        with (
            patch.object(im, 'ivf_index', Mock()),
            patch.object(im, '_lazy_load_retry_after', 0.0),
            patch.object(im, 'load_ivf_index_for_querying') as mock_load,
        ):
            assert im.ensure_ivf_index_loaded() is True
            mock_load.assert_not_called()

    def test_missing_index_is_not_reloaded_until_the_cooldown_elapses(self):
        import tasks.ivf_manager as im

        with (
            patch.object(im, 'ivf_index', None),
            patch.object(im, 'id_map', None),
            patch.object(im, '_lazy_load_retry_after', 0.0),
            patch.object(im, 'load_ivf_index_for_querying') as mock_load,
        ):
            assert im.ensure_ivf_index_loaded() is False
            assert im.ensure_ivf_index_loaded() is False

            mock_load.assert_called_once()

    def test_load_failure_leaves_the_caller_with_an_empty_result(self):
        import tasks.ivf_manager as im

        with (
            patch.object(im, 'ivf_index', None),
            patch.object(im, 'id_map', None),
            patch.object(im, '_lazy_load_retry_after', 0.0),
            patch.object(
                im, 'load_ivf_index_for_querying', side_effect=RuntimeError('no database')
            ),
        ):
            assert im.multi_query_ids([np.zeros(3, dtype=np.float32)], 5) == []


class TestFindNearestNeighborsById:
    @pytest.mark.parametrize('radius', [False, True])
    def test_empty_deduplicated_pool_retries_once_with_same_filters(self, monkeypatch, radius):
        import database
        import tasks.ivf_manager as im

        vector = np.array([0.6, 0.8], dtype=np.float32)
        monkeypatch.setattr(im, 'ivf_index', MagicMock(__len__=lambda self: 200))
        monkeypatch.setattr(im, 'id_map', {0: 'seed'})
        monkeypatch.setattr(im, 'reverse_id_map', {'seed': 0})
        monkeypatch.setattr(im, '_neighbor_result_cache', im._ResultCache(0, 1))
        monkeypatch.setattr(database, 'get_db', Mock())
        monkeypatch.setattr(im, '_load_target_for_neighbor_search', Mock(return_value=({}, 0)))
        monkeypatch.setattr(im, '_resolve_neighbor_query_vector', Mock(return_value=(vector, vector)))
        first, second = [{'item_id': 'duplicate'}], [{'item_id': 'neighbor'}]
        query = Mock(side_effect=[first, second])
        monkeypatch.setattr(im, '_query_and_rerank_neighbors', query)
        filter_pool = Mock(side_effect=[[], second])
        if radius:
            monkeypatch.setattr(im, '_radius_walk_get_candidates', filter_pool)
            monkeypatch.setattr(im, '_execute_radius_walk', lambda **kwargs: kwargs['candidate_data'])
        else:
            monkeypatch.setattr(im, '_finalize_nonradius_neighbors', filter_pool)

        assert im.find_nearest_neighbors_by_id('seed', 5, True, False, radius) == second
        pools = [call.args[2] for call in query.call_args_list]
        assert len(pools) == 2 and pools[0] < pools[1] <= 200
        if radius:
            assert [call.kwargs['initial_results'] for call in filter_pool.call_args_list] == [first, second]
            assert all(call.kwargs['eliminate_duplicates'] and not call.kwargs['mood_similarity']
                       for call in filter_pool.call_args_list)
        else:
            assert [call.args[0] for call in filter_pool.call_args_list] == [first, second]
            assert all(call.args[4:6] == (False, True) for call in filter_pool.call_args_list)

    @pytest.mark.parametrize('mode,exhausted,retries', [
        ('mixed', False, False),
        ('instrumental_only', False, True),
        ('vocals_only', False, True),
        ('vocals_only', True, False),
    ])
    def test_a_short_filtered_list_from_a_full_pool_retries_once(self, monkeypatch, mode, exhausted, retries):
        import database
        import tasks.ivf_manager as im
        from tasks import instrumental_manager as instrumental

        vector = np.array([0.6, 0.8], dtype=np.float32)
        monkeypatch.setattr(im, 'ivf_index', MagicMock(__len__=lambda self: 200))
        monkeypatch.setattr(im, 'id_map', {0: 'seed'})
        monkeypatch.setattr(im, 'reverse_id_map', {'seed': 0})
        monkeypatch.setattr(im, '_neighbor_result_cache', im._ResultCache(0, 1))
        monkeypatch.setattr(database, 'get_db', Mock())
        monkeypatch.setattr(im, '_load_target_for_neighbor_search', Mock(return_value=({}, 0)))
        monkeypatch.setattr(im, '_resolve_neighbor_query_vector', Mock(return_value=(vector, vector)))
        query = Mock(side_effect=lambda *args: [{'item_id': f'c{i}'} for i in range(args[2] - exhausted)])
        monkeypatch.setattr(im, '_query_and_rerank_neighbors', query)
        short, full = [{'item_id': 'one'}], [{'item_id': f'n{i}'} for i in range(5)]
        monkeypatch.setattr(im, '_finalize_nonradius_neighbors', Mock(side_effect=[short, full]))
        with instrumental.use_mode(mode):
            found = im.find_nearest_neighbors_by_id('seed', 5, True, False, False)
        assert found == (full if retries else short)
        assert query.call_count == (2 if retries else 1)

    @patch('tasks.ivf_manager.ivf_index', None)
    def test_raises_when_index_not_loaded(self):
        from tasks.ivf_manager import find_nearest_neighbors_by_id

        with pytest.raises(RuntimeError, match="IVF index is not loaded"):
            find_nearest_neighbors_by_id('item-123', n=10)

    @patch('tasks.ivf_manager.ivf_index', Mock())
    @patch('tasks.ivf_manager.id_map', None)
    def test_raises_when_id_map_not_loaded(self):
        from tasks.ivf_manager import find_nearest_neighbors_by_id

        with pytest.raises(RuntimeError, match="IVF index is not loaded"):
            find_nearest_neighbors_by_id('item-123', n=10)

    @patch('tasks.ivf_manager.ivf_index', Mock())
    @patch('tasks.ivf_manager.id_map', {0: 'item-1'})
    @patch('tasks.ivf_manager.reverse_id_map', None)
    def test_raises_when_reverse_id_map_not_loaded(self):
        from tasks.ivf_manager import find_nearest_neighbors_by_id

        with pytest.raises(RuntimeError, match="IVF index is not loaded"):
            find_nearest_neighbors_by_id('item-123', n=10)


class TestFindNearestNeighborsByVector:
    @patch('tasks.ivf_manager.ivf_index', None)
    def test_raises_when_index_not_loaded(self):
        from tasks.ivf_manager import find_nearest_neighbors_by_vector

        query_vec = np.array([1.0, 2.0], dtype=np.float32)

        with pytest.raises(RuntimeError, match="IVF index is not loaded"):
            find_nearest_neighbors_by_vector(query_vec, n=10)

    @patch('tasks.ivf_manager.ivf_index', Mock())
    @patch('tasks.ivf_manager.id_map', None)
    def test_raises_when_id_map_not_loaded(self):
        from tasks.ivf_manager import find_nearest_neighbors_by_vector

        query_vec = np.array([1.0, 2.0], dtype=np.float32)

        with pytest.raises(RuntimeError, match="IVF index is not loaded"):
            find_nearest_neighbors_by_vector(query_vec, n=10)


class TestCreatePlaylistFromIds:
    @patch('tasks.mediaserver.create_instant_playlist')
    def test_calls_mediaserver_create_playlist(self, mock_create):
        from tasks.ivf_manager import create_playlist_from_ids

        mock_create.return_value = {'Id': 'playlist-123', 'Name': 'Test Playlist'}

        result = create_playlist_from_ids('Test Playlist', ['track-1', 'track-2'])

        assert result == 'playlist-123'
        mock_create.assert_called_once_with(
            'Test Playlist', ['track-1', 'track-2'], user_creds=None
        )

    @patch('tasks.mediaserver.create_instant_playlist')
    def test_raises_on_creation_failure(self, mock_create):
        from tasks.ivf_manager import create_playlist_from_ids

        mock_create.return_value = None

        with pytest.raises(Exception, match="Playlist creation failed"):
            create_playlist_from_ids('Test Playlist', ['track-1'])

    @patch('tasks.mediaserver.create_instant_playlist')
    def test_raises_on_missing_playlist_id(self, mock_create):
        from tasks.ivf_manager import create_playlist_from_ids

        mock_create.return_value = {'Name': 'Test'}

        with pytest.raises(Exception, match="did not include a playlist ID"):
            create_playlist_from_ids('Test Playlist', ['track-1'])

    @patch('tasks.mediaserver.create_instant_playlist')
    def test_passes_user_credentials(self, mock_create):
        from tasks.ivf_manager import create_playlist_from_ids

        mock_create.return_value = {'Id': 'playlist-123'}
        user_creds = {'user_id': 'user1', 'token': 'token123'}

        create_playlist_from_ids('Test', ['track-1'], user_creds=user_creds)

        mock_create.assert_called_once_with('Test', ['track-1'], user_creds=user_creds)


class TestSearchTracksByTitleAndArtist:
    def test_search_with_single_keyword(self):
        with patch('database.get_db') as mock_get_db:
            mock_conn = Mock()
            mock_cursor = Mock()
            mock_get_db.return_value = mock_conn
            mock_conn.cursor.return_value = mock_cursor
            mock_cursor.fetchall.return_value = [
                {'item_id': 'item-1', 'title': 'Test Song', 'author': 'Artist 1'},
                {'item_id': 'item-2', 'title': 'Song 2', 'author': 'Test Artist'},
            ]

            from tasks.ivf_manager import search_tracks_unified

            results = search_tracks_unified("test", limit=10)

            mock_cursor.execute.assert_called_once()

            query, params = mock_cursor.execute.call_args[0]
            assert query.count("search_u LIKE") == 1
            assert "AND search_u LIKE" not in query
            assert query.count("CASE WHEN lower(unaccent(title))") == 1
            assert query.count("CASE WHEN lower(unaccent(author))") == 1
            assert query.count("CASE WHEN lower(unaccent(album))") == 1
            assert "%test%" in params
            assert len(results) == 2
            assert {r['item_id'] for r in results} == {"item-1", "item-2"}

    def test_search_with_two_keywords(self):
        with patch('database.get_db') as mock_get_db:
            mock_conn = Mock()
            mock_cursor = Mock()
            mock_get_db.return_value = mock_conn
            mock_conn.cursor.return_value = mock_cursor
            mock_cursor.fetchall.return_value = [
                {'item_id': 'item-1', 'title': 'Test Song', 'author': 'Artist 1'},
                {'item_id': 'item-2', 'title': 'Song 2', 'author': 'Test Artist'},
            ]

            from tasks.ivf_manager import search_tracks_unified

            results = search_tracks_unified("test song", limit=10)

            mock_cursor.execute.assert_called_once()

            query, params = mock_cursor.execute.call_args[0]
            assert query.count("search_u LIKE") == 2
            assert query.count("AND search_u LIKE") == 1
            assert query.count("CASE WHEN lower(unaccent(title))") == 2
            assert query.count("CASE WHEN lower(unaccent(author))") == 2
            assert query.count("CASE WHEN lower(unaccent(album))") == 2
            assert "%test%" in params
            assert "%song%" in params
            assert len(results) == 2
            assert {r['item_id'] for r in results} == {"item-1", "item-2"}

    def test_returns_empty_for_no_query(self):
        with patch('database.get_db') as mock_get_db:
            mock_conn = Mock()
            mock_cursor = Mock()
            mock_get_db.return_value = mock_conn
            mock_conn.cursor.return_value = mock_cursor

            from tasks.ivf_manager import search_tracks_unified

            results = search_tracks_unified('')

            assert results == []


class TestGetItemIdByTitleAndArtist:
    def test_finds_exact_match(self):
        with patch('database.get_db') as mock_get_db:
            mock_conn = Mock()
            mock_cursor = Mock()
            mock_get_db.return_value = mock_conn
            mock_conn.cursor.return_value = mock_cursor
            mock_cursor.fetchone.return_value = {'item_id': 'found-item'}

            from tasks.ivf_manager import get_item_id_by_title_and_artist

            result = get_item_id_by_title_and_artist('Song Title', 'Artist Name')

            assert result == 'found-item'

    def test_returns_none_when_not_found(self):
        with patch('database.get_db') as mock_get_db:
            mock_conn = Mock()
            mock_cursor = Mock()
            mock_get_db.return_value = mock_conn
            mock_conn.cursor.return_value = mock_cursor
            mock_cursor.fetchone.return_value = None

            from tasks.ivf_manager import get_item_id_by_title_and_artist

            result = get_item_id_by_title_and_artist('Unknown', 'Unknown')

            assert result is None


class TestGetMaxDistanceForId:
    @pytest.fixture(autouse=True)
    def _clear_max_distance_cache(self):
        from tasks.ivf_manager import _max_distance_cache

        _max_distance_cache.clear()
        yield

    @patch('tasks.ivf_manager.ivf_index', None)
    def test_raises_when_index_not_loaded(self):
        from tasks.ivf_manager import get_max_distance_for_id

        with pytest.raises(RuntimeError, match="IVF index is not loaded"):
            get_max_distance_for_id('item-123')

    @patch('tasks.ivf_manager.ivf_index')
    @patch('tasks.ivf_manager.id_map', {0: 'item-1', 1: 'item-2', 2: 'item-3'})
    @patch('tasks.ivf_manager.reverse_id_map', {'item-1': 0, 'item-2': 1, 'item-3': 2})
    def test_finds_farthest_item(self, mock_index):
        mock_index.get_max_distance.return_value = (1.5, 2)
        mock_index.__len__ = Mock(return_value=3)

        from tasks.ivf_manager import get_max_distance_for_id

        result = get_max_distance_for_id('item-1')

        assert result['max_distance'] == 1.5
        assert result['farthest_item_id'] == 'item-3'

    @patch('tasks.ivf_manager.ivf_index')
    @patch('tasks.ivf_manager.id_map', {0: 'item-1'})
    @patch('tasks.ivf_manager.reverse_id_map', {'item-1': 0})
    def test_single_item_index(self, mock_index):
        mock_index.get_max_distance.return_value = (0.0, None)
        mock_index.__len__ = Mock(return_value=1)

        from tasks.ivf_manager import get_max_distance_for_id

        result = get_max_distance_for_id('item-1')

        assert result['max_distance'] == 0.0
        assert result['farthest_item_id'] is None

    @patch('tasks.ivf_manager.ivf_index')
    @patch('tasks.ivf_manager.id_map', {})
    @patch('tasks.ivf_manager.reverse_id_map', {})
    def test_unknown_item_returns_none(self, mock_index):
        from tasks.ivf_manager import get_max_distance_for_id

        result = get_max_distance_for_id('unknown-item')

        assert result is None


class TestResultCache:
    def test_lru_eviction_and_clear(self):
        from tasks.ivf_manager import _ResultCache

        c = _ResultCache(100, 2)
        c.put("a", 1)
        c.put("b", 2)
        c.put("cc", 3)
        assert c.get("a") is None
        assert c.get("b") == 2
        assert c.get("cc") == 3
        c.clear()
        assert c.get("b") is None

    def test_ttl_expiry(self):
        import time
        from tasks.ivf_manager import _ResultCache

        c = _ResultCache(0.05, 10)
        c.put("k", 42)
        assert c.get("k") == 42
        time.sleep(0.1)
        assert c.get("k") is None

    def test_sweep_expired_drops_only_expired_entries(self):
        import time
        from tasks.ivf_manager import _ResultCache

        c = _ResultCache(0.05, 10)
        c.put("old", 1)
        time.sleep(0.1)
        c.put("fresh", 2)
        c.sweep_expired()
        assert c.get("old") is None
        assert c.get("fresh") == 2

    def test_sweep_expired_leaves_entries_untouched_when_ttl_zero(self):
        import time
        from tasks.ivf_manager import _ResultCache

        c = _ResultCache(0, 10)
        c._data["k"] = (time.monotonic() - 1.0, 42)

        c.sweep_expired()

        assert list(c._data.keys()) == ["k"]
        assert c._data["k"][1] == 42

    def test_disabled_when_ttl_zero(self):
        from tasks.ivf_manager import _ResultCache

        c = _ResultCache(0, 10)
        c.put("k", 1)
        assert c.get("k") is None


class TestNeighborResultDeduplication:
    """A migration merges duplicate recordings into one catalogue row and points
    both of their index slots at it. Their vectors are near-identical, so both
    slots hit on the same query - the results must still name the track once."""

    def test_two_slots_naming_one_track_yield_it_once(self):
        from tasks import ivf_manager

        with patch.object(
            ivf_manager, 'id_map',
            {0: 'fp_2a', 1: 'fp_2b', 2: 'fp_2a', 3: 'fp_2c'},
        ):
            results = ivf_manager._build_initial_neighbor_results(
                [0, 1, 2, 3], [0.01, 0.02, 0.011, 0.03], 'fp_2seed'
            )

        assert [r['item_id'] for r in results] == ['fp_2a', 'fp_2b', 'fp_2c']
        assert results[0]['distance'] == pytest.approx(0.01)

    def test_target_and_unknown_slots_are_dropped(self):
        from tasks import ivf_manager

        with patch.object(ivf_manager, 'id_map', {0: 'seed', 1: None, 2: 'fp_2b'}):
            results = ivf_manager._build_initial_neighbor_results(
                [0, 1, 2], [0.0, 0.1, 0.2], 'seed'
            )

        assert [r['item_id'] for r in results] == ['fp_2b']


class TestSearchEscapesTheUsersOwnWildcards:
    """A song search is a LIKE over title, author and album. The token used to be
    interpolated as f"%{token}%", so a '%' or '_' the user typed became a SQL
    wildcard: searching for "100%" silently dropped the percent and searching for
    "%" alone matched the whole catalogue. database.like_contains_pattern is the
    escaper the rest of the app already uses for exactly this, and this file
    already imports it for the fuzzy match a few hundred lines above."""

    def _patterns(self, search_query):
        from tasks import ivf_manager

        cur = Mock()
        cur.fetchall.return_value = []
        conn = Mock()
        conn.cursor.return_value = cur
        with patch('database.get_db', return_value=conn):
            ivf_manager.search_tracks_unified(search_query, limit=5)
        return [p for p in cur.execute.call_args[0][1] if isinstance(p, str)]

    def test_a_percent_the_user_typed_is_a_literal_not_a_wildcard(self):
        assert all(r'\%' in p for p in self._patterns('100%')), (
            'an unescaped % matched every row, so searching for a title like '
            '"100%" returned arbitrary songs instead of that song'
        )

    def test_an_underscore_the_user_typed_is_a_literal_too(self):
        assert all(r'\_' in p for p in self._patterns('a_b'))

    def test_a_backslash_the_user_typed_is_escaped(self):
        assert all(r'\\' in p for p in self._patterns('a\\b'))

    def test_an_ordinary_query_is_still_a_contains_match(self):
        patterns = self._patterns('love')
        assert patterns and all(p == '%love%' for p in patterns)

    def test_no_search_path_anywhere_builds_a_contains_pattern_by_hand(self):
        import pathlib
        import re

        repo = pathlib.Path(__file__).resolve().parents[2]
        offenders = []
        for path in repo.rglob('*.py'):
            parts = set(path.parts)
            if parts & {'.venv', 'SAE', 'dist', 'build', 'test', 'node_modules'}:
                continue
            for number, line in enumerate(path.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
                if re.search(r"""f["']%\{[A-Za-z_][A-Za-z0-9_]*\}%["']""", line):
                    offenders.append(f'{path.relative_to(repo)}:{number}: {line.strip()[:70]}')
        assert not offenders, (
            'a LIKE contains-pattern built with an f-string leaves the user\'s own '
            '% and _ acting as wildcards, so a search for "100%" silently drops the '
            'percent and "_" matches everything. database.like_contains_pattern is '
            f'the one escaper. Offenders: {offenders}'
        )
