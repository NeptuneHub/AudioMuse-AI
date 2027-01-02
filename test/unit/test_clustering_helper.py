# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Parameter generation and model fitting in clustering_helper.

Covers the random/mutated parameter builders for each clustering method, the
L2 row normalization that puts the model on cosine, and the model-application
path that runs the chosen algorithm.

Main Features:
* _mutate_param clamps to min/max for ints and floats
* Random and mutated parameters for kmeans, dbscan, gmm, and spectral stay in range
* _prepare_and_normalize_data honors the embeddings flag; _apply_clustering_model runs
  kmeans/dbscan and rejects invalid params; stratified subset excludes prior ids
"""

import numpy as np
import pytest
import random
from unittest.mock import patch
from tasks.clustering_helper import (
    _mutate_param,
    _generate_random_parameters,
    _mutate_parameters,
    _prepare_and_normalize_data,
    _apply_clustering_model,
    _get_stratified_song_subset,
    _get_track_primary_genre,
)


class TestMutateParam:
    def test_mutate_param_clamps_at_max(self):
        value = 98
        min_val = 0
        max_val = 100
        delta = 10

        for _ in range(10):
            mutated = _mutate_param(value, min_val, max_val, delta)
            assert mutated <= max_val

    def test_mutate_param_clamps_at_min(self):
        value = 2
        min_val = 0
        max_val = 100
        delta = 10

        for _ in range(10):
            mutated = _mutate_param(value, min_val, max_val, delta)
            assert mutated >= min_val


class TestGenerateRandomParameters:
    def test_generates_kmeans_parameters(self):
        data = np.random.rand(100, 50)
        method = 'kmeans'
        pca_ranges = {'components_min': 0, 'components_max': 30}
        num_clust_ranges = (5, 20)

        params = _generate_random_parameters(method, data, pca_ranges, num_clust_ranges, {}, {}, {})

        assert 'pca_config' in params
        assert 'clustering_method_config' in params
        assert params['clustering_method_config']['method'] == 'kmeans'
        n_clusters = params['clustering_method_config']['params']['n_clusters']
        assert 2 <= n_clusters <= min(20, data.shape[0])

    def test_generates_dbscan_parameters(self):
        data = np.random.rand(100, 50)
        method = 'dbscan'
        pca_ranges = {'components_min': 0, 'components_max': 30}
        db_ranges = {'eps_min': 0.1, 'eps_max': 2.0, 'samples_min': 2, 'samples_max': 10}

        params = _generate_random_parameters(method, data, pca_ranges, (), db_ranges, {}, {})

        assert params['clustering_method_config']['method'] == 'dbscan'
        dbscan_params = params['clustering_method_config']['params']
        assert 0.1 <= dbscan_params['eps'] <= 2.0
        assert 2 <= dbscan_params['min_samples'] <= 10

    def test_generates_gmm_parameters(self):
        data = np.random.rand(100, 50)
        method = 'gmm'
        pca_ranges = {'components_min': 0, 'components_max': 30}
        gmm_ranges = {'n_components_min': 2, 'n_components_max': 15}

        params = _generate_random_parameters(method, data, pca_ranges, (), {}, gmm_ranges, {})

        assert params['clustering_method_config']['method'] == 'gmm'
        n_components = params['clustering_method_config']['params']['n_components']
        assert 2 <= n_components <= min(15, data.shape[0])

    def test_generates_spectral_parameters(self):
        data = np.random.rand(100, 50)
        method = 'spectral'
        pca_ranges = {'components_min': 0, 'components_max': 30}
        spec_ranges = {'n_clusters_min': 3, 'n_clusters_max': 12}

        params = _generate_random_parameters(method, data, pca_ranges, (), {}, {}, spec_ranges)

        assert params['clustering_method_config']['method'] == 'spectral'
        spectral_params = params['clustering_method_config']['params']
        assert 'n_clusters' in spectral_params
        assert 'random_state' in spectral_params
        n_clusters = spectral_params['n_clusters']
        assert 2 <= n_clusters < data.shape[0]


class TestMutateParameters:
    def test_mutates_kmeans_parameters(self):
        elite_params = {
            'pca_config': {'enabled': True, 'components': 10},
            'clustering_method_config': {'method': 'kmeans', 'params': {'n_clusters': 10}},
        }
        data = np.random.rand(100, 50)
        mutation_cfg = {'int_abs_delta': 2, 'float_abs_delta': 0.1}
        pca_ranges = {'components_min': 0, 'components_max': 30}
        num_clust_ranges = (5, 20)

        mutated = _mutate_parameters(
            elite_params, mutation_cfg, 'kmeans', data, pca_ranges, num_clust_ranges, {}, {}, {}
        )

        assert 'pca_config' in mutated
        assert 'clustering_method_config' in mutated
        n_clusters = mutated['clustering_method_config']['params']['n_clusters']
        assert 5 <= n_clusters <= 20

    def test_mutates_dbscan_parameters(self):
        elite_params = {
            'pca_config': {'enabled': False, 'components': 0},
            'clustering_method_config': {
                'method': 'dbscan',
                'params': {'eps': 0.5, 'min_samples': 5},
            },
        }
        data = np.random.rand(100, 50)
        mutation_cfg = {'int_abs_delta': 1, 'float_abs_delta': 0.1}
        pca_ranges = {'components_min': 0, 'components_max': 30}
        db_ranges = {'eps_min': 0.1, 'eps_max': 2.0, 'samples_min': 2, 'samples_max': 10}

        mutated = _mutate_parameters(
            elite_params, mutation_cfg, 'dbscan', data, pca_ranges, (), db_ranges, {}, {}
        )

        dbscan_params = mutated['clustering_method_config']['params']
        assert 0.1 <= dbscan_params['eps'] <= 2.0
        assert 2 <= dbscan_params['min_samples'] <= 10


class TestPrepareAndNormalizeData:
    def test_uses_embeddings_when_enabled(self):
        X_feat = np.random.rand(50, 20)
        X_embed = np.random.rand(50, 128)

        normalized_data = _prepare_and_normalize_data(X_feat, X_embed, use_embeddings=True)

        assert normalized_data.shape == (50, 128)

    def test_uses_features_when_embeddings_disabled(self):
        X_feat = np.random.rand(50, 20)
        X_embed = np.random.rand(50, 128)

        normalized_data = _prepare_and_normalize_data(X_feat, X_embed, use_embeddings=False)

        assert normalized_data.shape == (50, 20)

    def test_gives_every_row_unit_length_so_the_model_sees_cosine(self):
        X_feat = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

        normalized_data = _prepare_and_normalize_data(X_feat, None, use_embeddings=False)

        row_norms = np.linalg.norm(normalized_data, axis=1)
        assert np.allclose(row_norms, 1.0, atol=1e-6)


class TestApplyClusteringModel:
    @patch('tasks.clustering_helper.clustering_use_gpu', lambda: False)
    def test_applies_kmeans_successfully(self):
        data = np.random.rand(50, 10)
        method_config = {'method': 'kmeans', 'params': {'n_clusters': 5}}

        labels, centers, model = _apply_clustering_model(data, method_config, "Test", 1)

        assert labels is not None
        assert len(labels) == 50
        assert len(set(labels)) <= 5

    @patch('tasks.clustering_helper.clustering_use_gpu', lambda: False)
    def test_applies_dbscan_successfully(self):
        data = np.random.rand(50, 10)
        method_config = {'method': 'dbscan', 'params': {'eps': 0.5, 'min_samples': 3}}

        labels, centers, model = _apply_clustering_model(data, method_config, "Test", 1)

        assert labels is not None
        assert len(labels) == 50

    @patch('tasks.clustering_helper.clustering_use_gpu', lambda: False)
    def test_rejects_invalid_kmeans_params(self):
        data = np.random.rand(50, 10)
        method_config = {'method': 'kmeans', 'params': {'n_clusters': 1}}

        labels, centers, model = _apply_clustering_model(data, method_config, "Test", 1)

        assert labels is None


class TestGetStratifiedSongSubset:
    def test_rotation_keeps_the_subset_at_the_exact_configured_size(self, monkeypatch):
        from tasks import clustering_helper

        monkeypatch.setattr(clustering_helper, 'CLUSTERING_SUBSET_SONGS', 4)
        genre_map = {
            'rock': [
                {'item_id': f'r{i}', 'mood_vector': 'rock:0.9'} for i in range(10)
            ],
        }
        prev_ids = ['r0', 'r1', 'r2', 'r3']

        subset = _get_stratified_song_subset(
            genre_map, 2, prev_ids=prev_ids, percent_change=0.5
        )

        assert len(subset) == 4
        assert len({track['item_id'] for track in subset}) == 4

    def test_fresh_runs_draw_different_random_tracks_with_equal_genre_counts(
        self, monkeypatch
    ):
        from tasks import clustering_helper

        monkeypatch.setattr(clustering_helper, 'CLUSTERING_SUBSET_SONGS', 30)
        genre_map = {
            genre: [
                {'item_id': f'{genre}-{i}', 'mood_vector': f'{genre}:0.9'}
                for i in range(100)
            ]
            for genre in ('rock', 'pop', 'jazz')
        }

        random.seed(101)
        first = _get_stratified_song_subset(genre_map, target_per_genre=10)
        random.seed(202)
        second = _get_stratified_song_subset(genre_map, target_per_genre=10)

        first_ids = {track['item_id'] for track in first}
        second_ids = {track['item_id'] for track in second}
        assert first_ids != second_ids
        for genre in ('rock', 'pop', 'jazz'):
            assert sum(track['item_id'].startswith(f'{genre}-') for track in first) == 10
            assert sum(track['item_id'].startswith(f'{genre}-') for track in second) == 10

    def test_rotation_changes_configured_fraction_in_every_genre(self, monkeypatch):
        from tasks import clustering_helper

        monkeypatch.setattr(clustering_helper, 'CLUSTERING_SUBSET_SONGS', 30)
        genre_map = {
            genre: [
                {'item_id': f'{genre}-{i}', 'mood_vector': f'{genre}:0.9'}
                for i in range(100)
            ]
            for genre in ('rock', 'pop', 'jazz')
        }
        previous = _get_stratified_song_subset(genre_map, target_per_genre=10)
        previous_ids = {track['item_id'] for track in previous}

        rotated = _get_stratified_song_subset(
            genre_map,
            target_per_genre=10,
            prev_ids=previous_ids,
            percent_change=0.2,
        )
        rotated_ids = {track['item_id'] for track in rotated}

        assert len(rotated_ids) == 30
        assert len(previous_ids & rotated_ids) == 24


class TestGetTrackPrimaryGenre:
    def test_returns_other_when_no_stratified_genre(self):
        track_data = {'mood_vector': 'UnknownMood:0.9'}

        genre = _get_track_primary_genre(track_data)

        assert genre == '__other__'

    def test_returns_other_when_no_mood_vector(self):
        track_data = {}

        genre = _get_track_primary_genre(track_data)

        assert genre == '__other__'


class TestAIPlaylistNaming:
    @staticmethod
    def _call(
        monkeypatch,
        ai_result,
        naming_evidence=None,
        avoid=None,
        ideas=None,
        cluster_name='Old_Cluster_Name',
    ):
        from tasks import clustering_helper

        monkeypatch.setattr(clustering_helper, 'LYRICS_ENABLED', False)

        def fail_if_lyrics_are_queried(_ids):
            raise AssertionError('lyrics DB must not be queried when disabled')

        monkeypatch.setattr(
            clustering_helper,
            'get_lyrics_axis_vectors',
            fail_if_lyrics_are_queried,
        )
        monkeypatch.setattr(
            clustering_helper,
            'get_score_data_by_ids',
            lambda _ids: [{'mood_vector': 'indie:0.8', 'other_features': 'party:0.8'}],
        )
        monkeypatch.setattr(
            clustering_helper,
            'build_naming_context',
            lambda *args, **kwargs: {
                'genre': 'Indie',
                'ideas': ['bittersweet', 'solitude'] if ideas is None else ideas,
                'naming_brief': 'melancholic lyrics over upbeat music',
                'naming_dimension': 'contrast',
                'naming_evidence': naming_evidence or (
                    'melancholic lyrics contrasted with upbeat energetic music'
                ),
                'instrumental': False,
                'axis_labels': {'AXIS_3_EMOTIONAL_VALENCE': 'MELANCHOLIC'},
            },
        )
        received = {}

        def fake_ai(
            genre,
            naming_dimension,
            naming_evidence,
            config,
            instrumental=False,
            avoid_names=None,
        ):
            received.update(
                genre=genre,
                naming_dimension=naming_dimension,
                naming_evidence=naming_evidence,
                instrumental=instrumental,
                provider=config['provider'],
                avoid_names=avoid_names,
            )
            return ai_result

        monkeypatch.setattr(clustering_helper, 'get_ai_playlist_name', fake_ai)
        result = clustering_helper._try_ai_name_playlist(
            cluster_name,
            [('i1', 'Song', 'Artist')],
            {cluster_name: {'party': 0.8}},
            'OLLAMA',
            'http://localhost:11434/api/generate',
            'qwen3.5:9b',
            '', '', '', '', '', '', '',
            avoid if avoid is not None else ['Existing Indie Name'],
        )
        return result, received

    def test_grounded_context_is_sent_to_the_ai(self, monkeypatch):
        result, received = self._call(monkeypatch, 'Bittersweet Indie Solitude')

        assert result == 'Bittersweet Indie Solitude'
        assert received == {
            'genre': 'Indie',
            'naming_dimension': 'contrast',
            'naming_evidence': (
                'melancholic lyrics contrasted with upbeat energetic music'
            ),
            'instrumental': False,
            'provider': 'OLLAMA',
            'avoid_names': ['Existing Indie Name'],
        }

    def test_tag_style_names_are_filtered_from_the_ai_avoid_list(self, monkeypatch):
        _result, received = self._call(
            monkeypatch,
            'Calm Indie',
            avoid=[
                'Rock_Pop_Medium_Happy_Party_1_automatic',
                'Bubbly Pop_automatic',
                'Indie_Rock_Medium_Sad_Happy',
            ],
        )

        assert received['avoid_names'] == ['Bubbly Pop_automatic']

    def test_failed_ai_naming_composes_a_name_from_the_cluster_ideas(self, monkeypatch):
        result, _received = self._call(monkeypatch, None)

        assert result == 'Bittersweet Indie'

    def test_composed_fallback_skips_an_idea_already_used_by_another_playlist(
        self, monkeypatch
    ):
        result, _received = self._call(monkeypatch, None, avoid=['Bittersweet Indie'])

        assert result == 'Solitude Indie'

    def test_failed_ai_naming_without_ideas_keeps_the_tag_based_cluster_name(
        self, monkeypatch
    ):
        result, _received = self._call(monkeypatch, None, ideas=[])

        assert result == 'Old_Cluster_Name'

    def test_general_purpose_cluster_still_reaches_the_ai(self, monkeypatch):
        result, received = self._call(
            monkeypatch,
            'Invented Indie Mood',
            naming_evidence='general-purpose listening',
        )

        assert result == 'Invented Indie Mood'
        assert received['naming_evidence'] == 'general-purpose listening'

    def test_general_purpose_cluster_recovers_evidence_from_the_tag_name(
        self, monkeypatch
    ):
        result, received = self._call(
            monkeypatch,
            'Chill Indie',
            naming_evidence='general-purpose listening',
            cluster_name='Indie_Rock_Medium_Danceable_Relaxed_automatic',
        )

        assert result == 'Chill Indie'
        assert received['naming_dimension'] == 'mood'
        assert received['naming_evidence'] == 'mid-tempo, danceable, relaxed music'

    def test_disabled_ai_keeps_the_tag_based_cluster_name_without_db_or_ai_calls(
        self, monkeypatch
    ):
        from tasks import clustering_helper

        def must_not_run(*_args, **_kwargs):
            raise AssertionError('AI-disabled naming must not touch the DB or AI')

        monkeypatch.setattr(clustering_helper, 'get_score_data_by_ids', must_not_run)
        monkeypatch.setattr(clustering_helper, 'build_naming_context', must_not_run)
        monkeypatch.setattr(clustering_helper, 'get_ai_playlist_name', must_not_run)

        result = clustering_helper._try_ai_name_playlist(
            'Rock_Aggressive_Fast_Danceable',
            [('i1', 'Song', 'Artist')],
            {},
            'NONE',
            '', '', '', '', '', '', '', '', '',
        )

        assert result == 'Rock_Aggressive_Fast_Danceable'


def test_playlist_scores_and_names_count_a_weak_tag_that_most_songs_carry():
    from tasks import clustering_helper as helper

    moods = ['rock', 'pop']
    features = np.array([[0.5, 0.5, 0.6 if i < 3 else 0.0, 0.05] + [0.0] * 6 for i in range(10)])
    untouched = features.copy()
    tracks = [
        {'item_id': str(i), 'title': '', 'author': str(i), 'mood_vector': 'pop:0.050'}
        for i in range(10)
    ]
    points = np.zeros((10, 2))
    scores = {}
    for metric in ('mood_diversity', 'mood_purity'):
        result = helper._format_and_score_iteration_result(
            np.zeros(10, dtype=int), tracks, features, points, {0: np.zeros(2)}, None, moods,
            {'clustering_method_config': {'method': 'kmeans'}}, 0, 1, True, {metric: 1.0}, 'test',
        )
        scores[metric] = result['fitness_score']
    assert list(result['named_playlists']) == ['Pop_Rock_Medium']
    assert result['playlist_centroids']['Pop_Rock_Medium']['pop'] == pytest.approx(0.5125)
    np.testing.assert_array_equal(features, untouched)
    stats = helper.LN_MOOD_PURITY_EMBEDING_STATS
    purity = 3 * 0.65 + 7 * 0.5125
    assert scores['mood_purity'] == pytest.approx((np.log1p(purity) - stats['mean']) / stats['sd'])
