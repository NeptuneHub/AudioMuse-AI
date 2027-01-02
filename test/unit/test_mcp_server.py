# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""MCP tool implementations backing the AI music assistant.

Covers the database, similarity, brainstorm, and text-search tools in
tasks.ai.tool_impl plus library-context caching in tasks.mcp_helper.

Main Features:
* Genre/mood regex anchoring, energy normalization, and SQL filter construction
  in the database query; recipe clamping to the vocabulary and JSON extraction;
  LIMIT applies to the relevance order itself, and a male-only voice filter
  excludes the female tags while female stays a positive filter
* Song, artist, and alchemy similarity lookups with fuzzy and reverse-map fallbacks
* AI brainstorm fuses per-channel results, dedups, caps, and applies the year gate;
  text search gates on CLAP being enabled and surfaces errors safely
* With a server selected, the database search and the artist-seed songs keep only
  that server's songs before the LIMIT; one server alone needs no filter
"""

import json
import re
import os
import sys
import importlib.util
import pytest
from unittest.mock import Mock, MagicMock, patch

from tasks.commons import TAG_PRESENT_SCORE


def _import_mcp_server():
    mod_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tasks', 'mcp_helper.py'
    )
    mod_path = os.path.normpath(mod_path)
    mod_name = 'tasks.mcp_helper'
    if mod_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(mod_name, mod_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[mod_name]


def _import_ai_mcp_client():
    mod_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tasks', 'ai', 'tools.py'
    )
    mod_path = os.path.normpath(mod_path)
    mod_name = 'tasks.ai.tools'
    if mod_name not in sys.modules:
        _import_mcp_server()
        _import_mcp_impl()
        spec = importlib.util.spec_from_file_location(mod_name, mod_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[mod_name]


def _import_mcp_impl():
    mod_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tasks', 'ai', 'tool_impl.py'
    )
    mod_path = os.path.normpath(mod_path)
    mod_name = 'tasks.ai.tool_impl'
    if mod_name not in sys.modules:
        _import_mcp_server()
        spec = importlib.util.spec_from_file_location(mod_name, mod_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[mod_name]


def _make_dict_row(mapping: dict):
    class FakeRow(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError:
                raise AttributeError(name) from None

    return FakeRow(mapping)


def _make_connection(cursor):
    conn = MagicMock()
    conn.cursor.return_value = cursor
    conn.close = Mock()
    return conn


@pytest.mark.unit
class TestGenreRegexPattern:
    def _emit(self, genre):
        mod = _import_mcp_impl()
        cur = MagicMock()
        cur.__enter__ = Mock(return_value=cur)
        cur.__exit__ = Mock(return_value=False)
        cur.fetchall = Mock(return_value=[])
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        with patch.object(mod, 'get_db_connection', return_value=conn):
            mod._database_genre_query_sync(genres=[genre], get_songs=10)

        return cur.execute.call_args[0][0], cur.execute.call_args[0][1]

    def test_genre_filter_emits_the_score_capturing_regex_for_scoring_and_for_the_threshold(self):
        sql, params = self._emit("rock")
        assert "SUBSTRING(mood_vector FROM %s)" in sql
        assert params == [
            r"(?i)(?:^|,)\s*rock:(\d+\.?\d*)",
            r"(?i)(?:^|,)\s*rock:(\d+\.?\d*)",
            TAG_PRESENT_SCORE,
            10,
        ]

    def test_emitted_genre_regex_matches_a_whole_label_but_never_a_substring_of_one(self):
        _, params = self._emit("rock")
        pattern = params[0]
        assert re.search(pattern, "rock:0.82,pop:0.45")
        assert re.search(pattern, "pop:0.45,rock:0.82")
        assert re.search(pattern, "pop:0.45, rock:0.82")
        assert re.search(pattern, "POP:0.45,Rock:0.82")
        assert not re.search(pattern, "indie rock:0.31,pop:0.45")
        assert not re.search(pattern, "jazz:0.90")

    def test_emitted_genre_regex_escapes_regex_metacharacters_in_the_label(self):
        _, params = self._emit("hip-hop (old.school)")
        pattern = params[0]
        assert re.search(pattern, "hip-hop (old.school):0.61,rock:0.20")
        assert not re.search(pattern, "hip-hop (oldXschool):0.61")


@pytest.mark.unit
class TestGetLibraryContext:
    def _reset_cache(self):
        mod = _import_mcp_server()
        mod._library_context_cache = None

    def test_returns_expected_keys(self):
        mod = _import_mcp_server()
        self._reset_cache()
        cur = MagicMock()
        cur.__enter__ = Mock(return_value=cur)
        cur.__exit__ = Mock(return_value=False)

        cur.fetchone = Mock(
            side_effect=[
                _make_dict_row({"cnt": 500, "artists": 80}),
                _make_dict_row({"ymin": 1965, "ymax": 2024}),
                _make_dict_row({"rated": 200}),
            ]
        )

        cur.fetchall = Mock(
            side_effect=[
                [
                    _make_dict_row({"name": "rock", "cnt": 120}),
                    _make_dict_row({"name": "pop", "cnt": 90}),
                ],
                [_make_dict_row({"scale": "major"}), _make_dict_row({"scale": "minor"})],
                [
                    _make_dict_row({"name": "danceable", "cnt": 80}),
                    _make_dict_row({"name": "happy", "cnt": 60}),
                ],
            ]
        )

        conn = _make_connection(cur)

        with patch.object(mod, 'get_db_connection', return_value=conn):
            ctx = mod.get_library_context(force_refresh=True)

        assert ctx["total_songs"] == 500
        assert ctx["unique_artists"] == 80
        assert ctx["year_min"] == 1965
        assert ctx["year_max"] == 2024
        assert ctx["has_ratings"] is True
        assert ctx["rated_songs_pct"] == 40.0
        assert "rock" in ctx["top_genres"]
        assert "danceable" in ctx["top_moods"]
        assert "major" in ctx["scales"]
        conn.close.assert_called_once()

    def test_caching_returns_same_result(self):
        mod = _import_mcp_server()
        self._reset_cache()
        cur = MagicMock()
        cur.__enter__ = Mock(return_value=cur)
        cur.__exit__ = Mock(return_value=False)
        cur.fetchone = Mock(
            return_value=_make_dict_row(
                {"cnt": 100, "artists": 10, "ymin": 2000, "ymax": 2020, "rated": 50}
            )
        )
        cur.__iter__ = Mock(return_value=iter([]))
        cur.fetchall = Mock(return_value=[])
        conn = _make_connection(cur)
        mock_get_conn = Mock(return_value=conn)

        with patch.object(mod, 'get_db_connection', mock_get_conn):
            ctx1 = mod.get_library_context(force_refresh=True)
            ctx2 = mod.get_library_context(force_refresh=False)

        assert mock_get_conn.call_count == 1
        assert ctx1 is ctx2

    def test_empty_library_returns_defaults(self):
        mod = _import_mcp_server()
        self._reset_cache()
        cur = MagicMock()
        cur.__enter__ = Mock(return_value=cur)
        cur.__exit__ = Mock(return_value=False)
        cur.fetchone = Mock(
            return_value=_make_dict_row(
                {"cnt": 0, "artists": 0, "ymin": None, "ymax": None, "rated": 0}
            )
        )
        cur.__iter__ = Mock(return_value=iter([]))
        cur.fetchall = Mock(return_value=[])
        conn = _make_connection(cur)

        with patch.object(mod, 'get_db_connection', return_value=conn):
            ctx = mod.get_library_context(force_refresh=True)

        assert ctx["total_songs"] == 0
        assert ctx["unique_artists"] == 0
        assert ctx["has_ratings"] is False


@pytest.mark.unit
class TestEnergyNormalization:
    @pytest.mark.parametrize(
        "normalized,expected_raw",
        [(0.0, 0.01), (0.25, 0.045), (0.5, 0.08), (0.75, 0.115), (1.0, 0.15)],
    )
    def test_scale_energy_maps_the_zero_to_one_scale_onto_the_configured_raw_range(
        self, monkeypatch, normalized, expected_raw
    ):
        ai_mod = _import_ai_mcp_client()
        import config as cfg

        monkeypatch.setattr(cfg, 'ENERGY_MIN', 0.01)
        monkeypatch.setattr(cfg, 'ENERGY_MAX', 0.15)
        assert ai_mod._scale_energy(normalized) == pytest.approx(expected_raw)

    def test_scale_energy_reads_the_bounds_from_config_rather_than_hard_coding_them(
        self, monkeypatch
    ):
        ai_mod = _import_ai_mcp_client()
        import config as cfg

        monkeypatch.setattr(cfg, 'ENERGY_MIN', 1.0)
        monkeypatch.setattr(cfg, 'ENERGY_MAX', 3.0)
        assert ai_mod._scale_energy(0.5) == pytest.approx(2.0)

    def test_scale_energy_passes_none_through_so_an_absent_bound_stays_absent(self):
        ai_mod = _import_ai_mcp_client()
        assert ai_mod._scale_energy(None) is None


@pytest.mark.unit
class TestDatabaseGenreQuery:
    def _setup_mock_conn(self):
        cur = MagicMock()
        cur.__enter__ = Mock(return_value=cur)
        cur.__exit__ = Mock(return_value=False)
        cur.fetchall = Mock(return_value=[])
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)
        return conn, cur

    def test_genre_filter_builds_regex_condition(self):
        mod = _import_mcp_impl()
        conn, cur = self._setup_mock_conn()

        with patch.object(mod, 'get_db_connection', return_value=conn):
            mod._database_genre_query_sync(genres=["rock"], get_songs=10)

        call_args = cur.execute.call_args
        sql = call_args[0][0]
        params = call_args[0][1] if len(call_args[0]) > 1 else []
        assert "SUBSTRING(mood_vector FROM" in sql
        found_regex = any("rock:" in str(p) for p in params) if params else False
        assert found_regex or "rock" in sql
        assert any("(?i)" in str(p) for p in params), "genre regex must use (?i)"

    def test_tempo_range_filter(self):
        mod = _import_mcp_impl()
        conn, cur = self._setup_mock_conn()

        with patch.object(mod, 'get_db_connection', return_value=conn):
            mod._database_genre_query_sync(tempo_min=120, tempo_max=140, get_songs=10)

        sql = cur.execute.call_args[0][0]
        assert "tempo >=" in sql
        assert "tempo <=" in sql

    def test_key_filter_uppercased(self):
        mod = _import_mcp_impl()
        conn, cur = self._setup_mock_conn()

        with patch.object(mod, 'get_db_connection', return_value=conn):
            mod._database_genre_query_sync(key="c", get_songs=10)

        sql = cur.execute.call_args[0][0]
        params = cur.execute.call_args[0][1]
        assert "key = %s" in sql
        assert "C" in params

    def test_scale_filter_case_insensitive(self):
        mod = _import_mcp_impl()
        conn, cur = self._setup_mock_conn()

        with patch.object(mod, 'get_db_connection', return_value=conn):
            mod._database_genre_query_sync(scale="Major", get_songs=10)

        sql = cur.execute.call_args[0][0]
        assert "LOWER(scale)" in sql

    def test_year_range_filter(self):
        mod = _import_mcp_impl()
        conn, cur = self._setup_mock_conn()

        with patch.object(mod, 'get_db_connection', return_value=conn):
            mod._database_genre_query_sync(year_min=1980, year_max=1989, get_songs=10)

        sql = cur.execute.call_args[0][0]
        assert "year >=" in sql
        assert "year <=" in sql

    def test_min_rating_filter(self):
        mod = _import_mcp_impl()
        conn, cur = self._setup_mock_conn()

        with patch.object(mod, 'get_db_connection', return_value=conn):
            mod._database_genre_query_sync(min_rating=4, get_songs=10)

        sql = cur.execute.call_args[0][0]
        assert "rating >=" in sql

    def test_mood_filter_uses_score_threshold(self):
        mod = _import_mcp_impl()
        conn, cur = self._setup_mock_conn()

        with patch.object(mod, 'get_db_connection', return_value=conn):
            mod._database_genre_query_sync(moods=["aggressive"], get_songs=10)

        call_args = cur.execute.call_args
        sql = call_args[0][0]
        params = call_args[0][1] if len(call_args[0]) > 1 else []
        assert "SUBSTRING(other_features FROM" in sql
        assert any(isinstance(p, float) and 0.5 <= p < 1 for p in params)
        assert any("aggressive:" in str(p) for p in params)
        assert any("(?i)" in str(p) for p in params), "mood regex must use (?i)"
        assert "relevance_score DESC" in sql

    def test_the_score_threshold_of_the_six_moods_never_cuts_musicnn_tags(self):
        mod = _import_mcp_impl()
        conn, cur = self._setup_mock_conn()

        with patch.object(mod, 'get_db_connection', return_value=conn):
            mod._database_genre_query_sync(
                genres=["rock"], voices=["female vocalists"], instrumental=True,
                moods=["sad"], score_threshold=0.4, get_songs=10,
            )

        params = cur.execute.call_args[0][1]
        limits = [p for p in params if isinstance(p, float)]
        assert limits == [TAG_PRESENT_SCORE] * 3 + [0.4]

    def test_excluded_genres_and_male_singers_use_the_same_tag_limit(self):
        mod = _import_mcp_impl()
        conn, cur = self._setup_mock_conn()

        with patch.object(mod, 'get_db_connection', return_value=conn):
            mod._database_genre_query_sync(
                voices=["male vocalists"], exclude_genres=["rock"], instrumental=False, get_songs=10,
            )

        params = cur.execute.call_args[0][1]
        limits = [p for p in params if isinstance(p, float)]
        assert TAG_PRESENT_SCORE == 0.1
        assert limits and set(limits) == {TAG_PRESENT_SCORE}

    def test_alchemy_keeps_only_songs_that_really_have_a_seed_genre(self):
        mod = _import_mcp_impl()
        cur = MagicMock()
        cur.fetchall = Mock(return_value=[])
        cur.__iter__ = Mock(side_effect=[
            iter([{'tag': 'rock:0.300'}, {'tag': 'jazz:0.099'}, {'tag': 'blues:0.120'}]),
            iter([
                {'item_id': 'a', 'mood_vector': 'rock:0.200'},
                {'item_id': 'b', 'mood_vector': 'pop:0.400,rock:0.050'},
                {'item_id': 'c', 'mood_vector': 'jazz:0.500'},
                {'item_id': 'd', 'mood_vector': 'blues:0.100'},
            ]),
        ])
        songs = [{'item_id': i} for i in 'abcd']
        with patch.object(mod, '_alchemy_collect_seed_ids', return_value=['seed']):
            kept = mod._alchemy_apply_genre_filter(cur, songs, [{'id': 'seed'}], [])
        assert [s['item_id'] for s in kept] == ['a', 'd']

    def test_mood_filter_does_not_use_bare_like(self):
        mod = _import_mcp_impl()
        conn, cur = self._setup_mock_conn()

        with patch.object(mod, 'get_db_connection', return_value=conn):
            mod._database_genre_query_sync(moods=["aggressive"], get_songs=10)

        sql = cur.execute.call_args[0][0]
        assert "other_features LIKE" not in sql

    def test_combined_filters_use_and(self):
        mod = _import_mcp_impl()
        conn, cur = self._setup_mock_conn()

        with patch.object(mod, 'get_db_connection', return_value=conn):
            mod._database_genre_query_sync(
                genres=["rock"],
                tempo_min=120,
                energy_min=0.05,
                key="C",
                scale="major",
                year_min=2000,
                min_rating=3,
                get_songs=10,
            )

        sql = cur.execute.call_args[0][0]
        assert sql.count("AND") >= 5

    def test_each_row_becomes_a_song_whose_artist_key_carries_the_author_column(self):
        mod = _import_mcp_impl()
        conn, cur = self._setup_mock_conn()
        cur.fetchall = Mock(
            return_value=[
                _make_dict_row(
                    {
                        "item_id": "1",
                        "title": "Song A",
                        "author": "Artist A",
                        "album": "Album",
                        "album_artist": "AA",
                        "tempo": 120,
                        "key": "C",
                        "scale": "major",
                        "energy": 0.08,
                        "mood_vector": "rock:0.82",
                        "other_features": "danceable",
                    }
                ),
            ]
        )

        with patch.object(mod, 'get_db_connection', return_value=conn):
            result = mod._database_genre_query_sync(genres=["rock"], get_songs=10)

        assert result["songs"] == [
            {"item_id": "1", "title": "Song A", "artist": "Artist A", "album": "Album"}
        ]

    def test_a_float_get_songs_reaches_the_limit_placeholder_as_an_int(self):
        mod = _import_mcp_impl()
        conn, cur = self._setup_mock_conn()

        with patch.object(mod, 'get_db_connection', return_value=conn):
            mod._database_genre_query_sync(genres=["rock"], get_songs=50.0)

        limit_param = cur.execute.call_args[0][1][-1]
        assert limit_param == 50
        assert isinstance(limit_param, int)

    def _executed(self, **kwargs):
        mod = _import_mcp_impl()
        conn, cur = self._setup_mock_conn()
        with patch.object(mod, 'get_db_connection', return_value=conn):
            mod._database_genre_query_sync(get_songs=10, **kwargs)
        sql, params = cur.execute.call_args[0][0], cur.execute.call_args[0][1]
        return mod, " ".join(sql.split()), list(params)

    def test_scored_query_applies_the_limit_to_the_relevance_order_itself(self):
        _mod, sql, params = self._executed(moods=["aggressive"])
        assert "DISTINCT" not in sql
        assert sql.count("SELECT") == 1
        assert sql.endswith("ORDER BY relevance_score DESC, RANDOM() LIMIT %s")
        assert sql.count("%s") == len(params)

    def test_unscored_query_is_a_single_random_limited_select(self):
        _mod, sql, params = self._executed(tempo_min=120)
        assert "DISTINCT" not in sql
        assert sql.count("SELECT") == 1
        assert sql.endswith("ORDER BY RANDOM() LIMIT %s")
        assert sql.count("%s") == len(params)

    def test_male_voice_is_applied_as_exclude_female(self):
        mod, sql, params = self._executed(voices=["male vocalists"])
        male_prefix = "(?i)(?:^|,)\\s*male vocalists:"
        assert not any(isinstance(p, str) and p.startswith(male_prefix) for p in params)
        for female in ("female vocalists", "female vocalist"):
            regex = f"(?i)(?:^|,)\\s*{re.escape(female)}:(\\d+\\.?\\d*)"
            assert regex in params
            assert params[params.index(regex) + 1] == mod._EXCLUDE_GENRE_SCORE
        assert sql.count("NUMERIC), 0) < %s") == 2
        assert "relevance_score" not in sql

    def test_female_voice_stays_a_positive_scored_filter(self):
        _mod, sql, params = self._executed(voices=["female vocalists"])
        assert "NUMERIC), 0) >= %s" in sql
        assert "NUMERIC), 0) < %s" not in sql
        assert "relevance_score DESC" in sql

    def test_male_and_female_together_keep_the_positive_filter(self):
        _mod, sql, _params = self._executed(voices=["male vocalists", "female vocalists"])
        assert "NUMERIC), 0) < %s" not in sql
        assert " OR " in sql


@pytest.mark.unit
class TestRerouteOtherFeatureLabels:
    def test_rerouting_applied_in_database_query(self):
        mod = _import_mcp_impl()
        cur = MagicMock()
        cur.__enter__ = Mock(return_value=cur)
        cur.__exit__ = Mock(return_value=False)
        cur.fetchall = Mock(return_value=[])
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        with patch.object(mod, 'get_db_connection', return_value=conn):
            result = mod._database_genre_query_sync(genres=["aggressive"], get_songs=10)

        sql = cur.execute.call_args[0][0]
        assert "SUBSTRING(mood_vector FROM" not in sql
        assert "SUBSTRING(other_features FROM" in sql
        assert "Rerouted" in result["message"]


@pytest.mark.unit
class TestExtractJsonObject:
    def _fn(self):
        return _import_mcp_impl()._extract_json_object

    def test_plain_object(self):
        assert self._fn()('{"a": 1}') == {"a": 1}

    def test_fenced_object(self):
        assert self._fn()('```json\n{"a": 1}\n```') == {"a": 1}

    def test_think_preamble_stripped(self):
        assert self._fn()('<think>reasoning...</think>\n{"a": 2}') == {"a": 2}

    def test_object_embedded_in_prose(self):
        assert self._fn()('Sure, here: {"a": 3} hope it helps') == {"a": 3}

    def test_array_is_rejected(self):
        assert self._fn()('[{"a": 1}]') is None

    def test_garbage_returns_none(self):
        assert self._fn()('no json here at all') is None

    def test_empty_returns_none(self):
        assert self._fn()('') is None


@pytest.mark.unit
class TestClampRecipe:
    def _fn(self):
        return _import_mcp_impl()._clamp_recipe

    def test_genres_clamped_to_vocab_case_and_punct_insensitive(self):
        out = self._fn()({"filters": {"genres": ["hip hop", "ROCK", "not-a-genre"]}})
        assert out["filters"]["genres"] == ["Hip-Hop", "rock"]

    def test_moods_and_voices_clamped(self):
        out = self._fn()({"filters": {"moods": ["Party", "bogus"], "voices": ["female vocalist"]}})
        assert out["filters"]["moods"] == ["party"]
        assert out["filters"]["voices"] == ["female vocalist"]

    def test_year_range_reversed_is_swapped(self):
        out = self._fn()({"filters": {"year_min": 2009, "year_max": 1990}})
        assert out["filters"]["year_min"] == 1990
        assert out["filters"]["year_max"] == 2009

    def test_energy_clamped_then_swapped(self):
        out = self._fn()({"filters": {"energy_min": 2.0, "energy_max": -1.0}})
        assert out["filters"]["energy_min"] == pytest.approx(0.0)
        assert out["filters"]["energy_max"] == pytest.approx(1.0)

    def test_lists_deduped_and_capped(self):
        import config as cfg

        out = self._fn()(
            {
                "sound_descriptions": ["a", "a", "b", "c", "d", "e"],
                "seed_artists": ["X", "x", "Y", "Z", "W", "V"],
                "lyric_themes": ["t1", "t2", "t3"],
            }
        )
        assert out["sound_descriptions"][:2] == ["a", "b"]
        assert len(out["sound_descriptions"]) <= cfg.AI_BRAINSTORM_SOUND_DESCRIPTIONS_MAX
        assert len(out["seed_artists"]) <= cfg.AI_BRAINSTORM_SEED_ARTISTS_MAX
        assert len(out["lyric_themes"]) <= cfg.AI_BRAINSTORM_LYRIC_THEMES_MAX

    def test_missing_filters_yields_empty_defaults(self):
        out = self._fn()({})
        f = out["filters"]
        assert f["genres"] == [] and f["moods"] == [] and f["voices"] == []
        assert f["year_min"] is None and f["energy_max"] is None
        assert out["sound_descriptions"] == [] and out["seed_artists"] == []

    def test_non_list_fields_are_coerced(self):
        out = self._fn()({"sound_descriptions": "just one", "filters": {"genres": "rock"}})
        assert out["sound_descriptions"] == ["just one"]
        assert out["filters"]["genres"] == ["rock"]

    def test_seed_artists_suppressed_when_disabled(self):
        mod = _import_mcp_impl()
        import config as cfg

        with patch.object(cfg, "AI_BRAINSTORM_USE_ARTIST_SEEDS", False):
            out = mod._clamp_recipe({"seed_artists": ["Artist A", "Artist-Z"]})
        assert out["seed_artists"] == []


@pytest.mark.unit
class TestExecuteMcpToolEnergyConversion:
    def test_search_database_hands_the_query_raw_energy_bounds_not_the_normalized_ones(
        self, monkeypatch
    ):
        ai_mod = _import_ai_mcp_client()

        mock_query = Mock(return_value={"songs": []})
        import config as cfg

        monkeypatch.setattr(cfg, 'ENERGY_MIN', 0.01)
        monkeypatch.setattr(cfg, 'ENERGY_MAX', 0.15)
        with patch.object(ai_mod, '_database_genre_query_sync', mock_query):
            ai_mod.execute_mcp_tool(
                "search_database",
                {"genres": ["rock"], "energy_min": 0.5, "energy_max": 0.8},
                {},
            )

        mock_query.assert_called_once()
        positional = mock_query.call_args[0]
        assert positional[5] == pytest.approx(0.08)
        assert positional[6] == pytest.approx(0.122)

    def test_unknown_tool_returns_error(self):
        ai_mod = _import_ai_mcp_client()
        result = ai_mod.execute_mcp_tool("nonexistent_tool", {}, {})
        assert "error" in result


class TestToolSurface:
    def test_tool_schemas_cap_arrays_with_max_items_and_carry_no_unique_items(self):
        ai_mod = _import_ai_mcp_client()

        def array_schemas(value):
            if isinstance(value, dict):
                if value.get('type') == 'array':
                    yield value
                for child in value.values():
                    yield from array_schemas(child)
            elif isinstance(value, list):
                for child in value:
                    yield from array_schemas(child)

        seen = 0
        for tool in ai_mod.get_mcp_tools():
            for array_schema in array_schemas(tool['inputSchema']):
                seen += 1
                assert 'uniqueItems' not in array_schema
                assert 'maxItems' in array_schema
        assert seen

    def test_no_llm_facing_get_songs_or_dead_params(self):
        ai_mod = _import_ai_mcp_client()
        for tool in ai_mod.get_mcp_tools():
            props = tool['inputSchema']['properties']
            assert 'get_songs' not in props
            if tool['name'] == 'text_match':
                assert 'tempo_filter' not in props
                assert 'energy_filter' not in props

    def test_voices_enum_is_single_spelling(self):
        ai_mod = _import_ai_mcp_client()
        tools = {t['name']: t for t in ai_mod.get_mcp_tools()}
        enum = tools['search_database']['inputSchema']['properties']['voices']['items']['enum']
        assert enum == ['female vocalists', 'male vocalists']

    def test_expand_voice_spellings_adds_catalog_variant(self):
        ai_mod = _import_ai_mcp_client()
        out = ai_mod._expand_voice_spellings(['female vocalists'])
        assert set(out) == {'female vocalists', 'female vocalist'}
        assert ai_mod._expand_voice_spellings(['male vocalists']) == ['male vocalists']
        assert ai_mod._expand_voice_spellings(None) is None

    def test_key_flats_normalized_to_sharps(self):
        impl = _import_mcp_impl()
        assert impl._normalize_key_name('Eb') == 'D#'
        assert impl._normalize_key_name('bb') == 'A#'
        assert impl._normalize_key_name('C') == 'C'
        assert impl._normalize_key_name('F#') == 'F#'

    def test_artist_substring_fallback_on_zero_exact(self):
        ai_mod = _import_ai_mcp_client()
        calls = []

        def fake_query(*args, **kwargs):
            calls.append(kwargs.get('fuzzy_match', False))
            if kwargs.get('fuzzy_match'):
                return {"songs": [{"item_id": "x", "title": "t", "artist": "a"}], "message": ""}
            return {"songs": [], "message": ""}

        with patch.object(ai_mod, '_database_genre_query_sync', side_effect=fake_query):
            result = ai_mod.execute_mcp_tool("search_database", {"artist": "delta band"}, {})
        assert calls == [False, True]
        assert result['songs']
        assert 'whole-word' in result['message']


@pytest.mark.unit
class TestSongSimilarityLookup:
    def test_exact_match_case_insensitive(self):
        mod = _import_mcp_impl()
        cur = MagicMock()
        cur.__enter__ = Mock(return_value=cur)
        cur.__exit__ = Mock(return_value=False)
        cur.fetchone = Mock(
            return_value=_make_dict_row(
                {"item_id": "123", "title": "Song E", "author": "Band Q"}
            )
        )
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        mock_nn = Mock(
            return_value=[
                {"item_id": "123", "distance": 0.0},
                {"item_id": "456", "distance": 0.1},
            ]
        )
        mock_ivf = MagicMock()
        mock_ivf.find_nearest_neighbors_by_id = mock_nn
        with (
            patch.object(mod, 'get_db_connection', return_value=conn),
            patch.dict(sys.modules, {'tasks.ivf_manager': mock_ivf}),
        ):
            mod._song_similarity_api_sync("song e", "band q", 10)

        assert cur.execute.called

    def test_an_unresolvable_seed_returns_no_songs_and_says_it_was_not_found(self):
        mod = _import_mcp_impl()
        cur = MagicMock()
        cur.__enter__ = Mock(return_value=cur)
        cur.__exit__ = Mock(return_value=False)
        cur.fetchone = Mock(return_value=None)
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        with patch.object(mod, 'get_db_connection', return_value=conn):
            result = mod._song_similarity_api_sync("nonexistent song", "unknown artist", 10)

        assert result["songs"] == []
        assert (
            "Song 'nonexistent song' by 'unknown artist' not found in database"
            in result["message"]
        )


@pytest.mark.unit
class TestArtistSimilarityApiSync:
    def _setup_cursor(self):
        cur = MagicMock()
        cur.__enter__ = Mock(return_value=cur)
        cur.__exit__ = Mock(return_value=False)
        return cur

    def _setup_gmm_module(self, find_return=None, reverse_map=None, tracks_per_artist=None):
        mock_mod = MagicMock()
        mock_mod.find_similar_artists = Mock(return_value=find_return or [])
        mock_mod.reverse_artist_map = reverse_map if reverse_map is not None else {}
        counts = tracks_per_artist if tracks_per_artist is not None else {}
        mock_mod.get_artist_tracks = Mock(side_effect=lambda name: [
            {'item_id': f'{name}-{i}', 'title': f'{name} {i}', 'author': name}
            for i in range(counts.get(name, 1))
        ])
        return mock_mod

    def test_exact_match_returns_songs(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()

        cur.fetchone = Mock(return_value=_make_dict_row({"author": "Band A"}))
        cur.fetchall = Mock(
            return_value=[
                _make_dict_row({"item_id": "1", "title": "Song C", "author": "Band A"}),
                _make_dict_row({"item_id": "2", "title": "Song D", "author": "Band B"}),
            ]
        )
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        gmm_mod = self._setup_gmm_module(find_return=[{"artist": "Band B", "distance": 0.1}])

        with (
            patch.object(mod, 'get_db_connection', return_value=conn),
            patch.dict(sys.modules, {'tasks.artist_gmm_manager': gmm_mod}),
        ):
            result = mod._artist_similarity_api_sync("Band A", count=5, get_songs=10)

        assert "songs" in result
        assert len(result["songs"]) > 0

    def test_fuzzy_match_fallback(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()

        cur.fetchone = Mock(
            side_effect=[
                None,
                _make_dict_row({"author": "A/B Band", "len": 5}),
            ]
        )
        cur.fetchall = Mock(
            return_value=[
                _make_dict_row({"item_id": "10", "title": "Song F", "author": "A/B Band"}),
            ]
        )
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        gmm_mod = self._setup_gmm_module(find_return=[{"artist": "Band N' C", "distance": 0.2}])

        with (
            patch.object(mod, 'get_db_connection', return_value=conn),
            patch.dict(sys.modules, {'tasks.artist_gmm_manager': gmm_mod}),
        ):
            result = mod._artist_similarity_api_sync("A B Band", count=5, get_songs=10)

        assert "songs" in result
        assert cur.fetchone.call_count == 2

    def test_no_match_returns_empty(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()

        cur.fetchone = Mock(return_value=None)
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        gmm_mod = self._setup_gmm_module(find_return=[])

        with (
            patch.object(mod, 'get_db_connection', return_value=conn),
            patch.dict(sys.modules, {'tasks.artist_gmm_manager': gmm_mod}),
        ):
            result = mod._artist_similarity_api_sync("ZZZ Unknown", count=5, get_songs=10)

        assert result["songs"] == []
        assert "message" in result

    def test_mid_word_substring_is_not_taken_as_the_seed(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()

        cur.fetchone = Mock(side_effect=[None, _make_dict_row({"author": "Grabcd Band & Artist X"})])
        cur.fetchall = Mock(return_value=[])
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        gmm_mod = self._setup_gmm_module(
            find_return=[], reverse_map={"grabcd band & artist x": 0}
        )

        with (
            patch.object(mod, 'get_db_connection', return_value=conn),
            patch.dict(sys.modules, {'tasks.artist_gmm_manager': gmm_mod}),
        ):
            result = mod._artist_similarity_api_sync("Abcd", count=5, get_songs=10)

        assert result["songs"] == []
        called = [c.args[0] for c in gmm_mod.find_similar_artists.call_args_list]
        assert "Grabcd Band & Artist X" not in called
        assert "grabcd band & artist x" not in called

    def _fuzzy_tier(self, mod, requested, candidate_author):
        cur = self._setup_cursor()
        cur.fetchall = Mock(return_value=[
            _make_dict_row({"item_id": "1", "title": "Song 1", "author": candidate_author, "album": "Album X"})
        ])
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)
        return mod._fuzzy_match_author_title(conn, requested)

    def test_fuzzy_tier_never_matches_on_the_word_the_alone(self):
        mod = _import_mcp_impl()
        assert self._fuzzy_tier(mod, "The Zyxw", "The") is None
        hit = self._fuzzy_tier(mod, "The Band Qrstu", "The Band Qrstv")
        assert hit is not None and hit["author"] == "The Band Qrstv"

    def test_exact_tier_also_accepts_the_seed_without_a_leading_the(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()
        cur.fetchone = Mock(return_value=_make_dict_row({"author": "Band Z"}))
        cur.fetchall = Mock(return_value=[])
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        gmm_mod = self._setup_gmm_module(find_return=[{"artist": "Band Y", "distance": 0.1}])

        with (
            patch.object(mod, 'get_db_connection', return_value=conn),
            patch.dict(sys.modules, {'tasks.artist_gmm_manager': gmm_mod}),
        ):
            mod._artist_similarity_api_sync("The Band Z", count=5, get_songs=10)

        assert cur.execute.call_args_list[0].args[1] == ("The Band Z", "Band Z", "The Band Z")
        assert gmm_mod.find_similar_artists.call_args_list[0].args[0] == "Band Z"

    def test_gmm_empty_fallback_to_reverse_artist_map(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()

        cur.fetchone = Mock(return_value=_make_dict_row({"author": "Band Q"}))
        cur.fetchall = Mock(
            return_value=[
                _make_dict_row({"item_id": "5", "title": "Song G", "author": "Band Q"}),
            ]
        )
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        gmm_mod = MagicMock()
        gmm_mod.find_similar_artists = Mock(
            side_effect=[
                [],
                [{"artist": "Artist E", "distance": 0.3}],
            ]
        )
        gmm_mod.reverse_artist_map = {"band q": 0, "artist e": 1}

        with (
            patch.object(mod, 'get_db_connection', return_value=conn),
            patch.dict(sys.modules, {'tasks.artist_gmm_manager': gmm_mod}),
        ):
            result = mod._artist_similarity_api_sync("Band Q", count=5, get_songs=10)

        assert gmm_mod.find_similar_artists.call_count >= 2
        assert "songs" in result

    def test_special_chars_fallback_via_resub(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()

        cur.fetchone = Mock(return_value=_make_dict_row({"author": "B!rd"}))
        cur.fetchall = Mock(
            return_value=[
                _make_dict_row({"item_id": "20", "title": "Song H", "author": "B!rd"}),
            ]
        )
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        gmm_mod = MagicMock()
        gmm_mod.find_similar_artists = Mock(
            side_effect=[
                [],
                [{"artist": "Artist F", "distance": 0.4}],
            ]
        )
        gmm_mod.reverse_artist_map = {}

        with (
            patch.object(mod, 'get_db_connection', return_value=conn),
            patch.dict(sys.modules, {'tasks.artist_gmm_manager': gmm_mod}),
        ):
            result = mod._artist_similarity_api_sync("B!rd", count=5, get_songs=10)

        assert gmm_mod.find_similar_artists.call_count >= 2
        assert "songs" in result

    def test_result_structure_has_required_keys(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()

        cur.fetchone = Mock(return_value=_make_dict_row({"author": "Band G"}))
        cur.fetchall = Mock(
            return_value=[
                _make_dict_row(
                    {"item_id": "30", "title": "Song I", "author": "Band G"}
                ),
                _make_dict_row({"item_id": "31", "title": "Song J", "author": "Band H"}),
            ]
        )
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        gmm_mod = self._setup_gmm_module(find_return=[{"artist": "Band H", "distance": 0.15}])

        with (
            patch.object(mod, 'get_db_connection', return_value=conn),
            patch.dict(sys.modules, {'tasks.artist_gmm_manager': gmm_mod}),
        ):
            result = mod._artist_similarity_api_sync("Band G", count=5, get_songs=10)

        assert "songs" in result
        assert "similar_artists" in result
        assert "component_matches" in result
        assert "message" in result

    def test_component_matches_includes_original_artist(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()

        cur.fetchone = Mock(return_value=_make_dict_row({"author": "The Band I"}))
        cur.fetchall = Mock(
            return_value=[
                _make_dict_row({"item_id": "40", "title": "Song K", "author": "The Band I"}),
                _make_dict_row({"item_id": "41", "title": "Song L", "author": "Artist J"}),
            ]
        )
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        gmm_mod = self._setup_gmm_module(find_return=[{"artist": "Artist J", "distance": 0.1}])

        with (
            patch.object(mod, 'get_db_connection', return_value=conn),
            patch.dict(sys.modules, {'tasks.artist_gmm_manager': gmm_mod}),
        ):
            result = mod._artist_similarity_api_sync("The Band I", count=5, get_songs=10)

        original_entries = [c for c in result["component_matches"] if c.get("is_original") is True]
        assert len(original_entries) >= 1
        assert original_entries[0]["artist"] == "The Band I"

    def test_get_songs_limits_results(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()

        cur.fetchone = Mock(return_value=_make_dict_row({"author": "Band K"}))
        many_songs = [
            _make_dict_row({"item_id": str(i), "title": f"Song {i}", "author": "Band K"})
            for i in range(50)
        ]
        cur.fetchall = Mock(return_value=many_songs)
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        gmm_mod = self._setup_gmm_module(
            find_return=[{"artist": "Band L", "distance": 0.2}],
            tracks_per_artist={"Band K": 50, "Band L": 50},
        )

        with (
            patch.object(mod, 'get_db_connection', return_value=conn),
            patch.dict(sys.modules, {'tasks.artist_gmm_manager': gmm_mod}),
        ):
            result = mod._artist_similarity_api_sync("Band K", count=5, get_songs=5)

        assert len(result["songs"]) == 5

    def _run_with_track_source(self, mod, seed, similar, tracks_per_artist, get_songs):
        cur = self._setup_cursor()
        cur.fetchone = Mock(return_value=_make_dict_row({"author": seed}))
        cur.fetchall = Mock(return_value=[])
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        gmm_mod = self._setup_gmm_module(
            find_return=[{"artist": a, "distance": 0.1 * i} for i, a in enumerate(similar, 1)]
        )
        gmm_mod.get_artist_tracks = Mock(side_effect=lambda name: [
            {'item_id': f'{name}-{i}', 'title': f'{name} {i}', 'author': name}
            for i in range(tracks_per_artist.get(name, 0))
        ])

        with (
            patch.object(mod, 'get_db_connection', return_value=conn),
            patch.dict(sys.modules, {'tasks.artist_gmm_manager': gmm_mod}),
        ):
            return mod._artist_similarity_api_sync(seed, count=len(similar), get_songs=get_songs)

    def test_songs_come_from_get_artist_tracks_not_a_hand_rolled_query(self):
        mod = _import_mcp_impl()
        similar = [f"Similar {i}" for i in range(1, 16)]
        tracks = {"Artist M": 300}
        tracks.update({a: 40 for a in similar})
        result = self._run_with_track_source(mod, "Artist M", similar, tracks, 200)

        assert len(result["songs"]) == 200
        assert len({s["artist"] for s in result["songs"]}) == 16

    def test_a_prolific_seed_artist_cannot_consume_the_whole_limit(self):
        mod = _import_mcp_impl()
        similar = [f"Similar {i}" for i in range(1, 16)]
        tracks = {"Artist M": 300}
        tracks.update({a: 40 for a in similar})
        result = self._run_with_track_source(mod, "Artist M", similar, tracks, 200)

        seed_rows = [s for s in result["songs"] if s["artist"] == "Artist M"]
        assert len(seed_rows) <= 20
        assert len(result["songs"]) - len(seed_rows) >= 150

    def test_the_seed_artist_still_leads_the_returned_list(self):
        mod = _import_mcp_impl()
        result = self._run_with_track_source(
            mod, "Artist M", ["Artist N", "Artist O"],
            {"Artist M": 10, "Artist N": 10, "Artist O": 10}, 9,
        )
        assert result["songs"][0]["artist"] == "Artist M"
        assert [s["artist"] for s in result["songs"][:3]] == ["Artist M", "Artist N", "Artist O"]

    def test_an_artist_with_no_tracks_does_not_stall_the_interleave(self):
        mod = _import_mcp_impl()
        result = self._run_with_track_source(
            mod, "Artist M", ["Artist N", "Artist O"],
            {"Artist M": 2, "Artist N": 0, "Artist O": 5}, 10,
        )
        assert {s["artist"] for s in result["songs"]} == {"Artist M", "Artist O"}
        assert len(result["songs"]) == 7

    def test_chat_artist_search_applies_the_vocal_mode_before_interleaving(self):
        from tasks import instrumental_manager as vocals

        with vocals.use_mode(vocals.INSTRUMENTAL):
            vocals.current().instrumentals = {"Artist B-0", "Artist B-1"}
            result = self._run_with_track_source(
                _import_mcp_impl(), "Artist A", ["Artist B"], {"Artist A": 2, "Artist B": 2}, 2,
            )
        assert {s["item_id"] for s in result["songs"]} == {"Artist B-0", "Artist B-1"}

    def test_a_selected_server_fills_the_count_from_its_own_tracks_only(self):
        mod = _import_mcp_impl()
        available = {f'Artist B-{i}' for i in range(10)} | {'Artist A-0'}
        with patch.object(mod, '_available_on_server', return_value=available):
            result = self._run_with_track_source(
                mod, "Artist A", ["Artist B", "Artist C"],
                {"Artist A": 10, "Artist B": 10, "Artist C": 10}, 8,
            )
        ids = [s["item_id"] for s in result["songs"]]
        assert len(ids) == 8
        assert set(ids) <= available


@pytest.mark.unit
class TestServerScopedSearch:
    def _filter(self, mod, scope, default_id='default', secondaries=False):
        with (
            patch.object(mod, 'active_availability_scope', return_value=scope),
            patch.object(mod.registry, 'get_default_server_id', return_value=default_id),
            patch.object(mod.registry, 'has_secondary_servers', return_value=secondaries),
        ):
            return mod._server_availability_filter()

    def test_no_filter_outside_a_server_scope(self):
        mod = _import_mcp_impl()
        assert self._filter(mod, None) == ('', [])

    def test_no_filter_when_the_default_server_is_the_only_one(self):
        mod = _import_mcp_impl()
        assert self._filter(mod, 'default') == ('', [])

    def test_the_default_server_keeps_its_legacy_rows_next_to_other_servers(self):
        mod = _import_mcp_impl()
        sql, params = self._filter(mod, 'default', secondaries=True)
        assert sql == mod.registry.availability_sql('score')
        assert params == ['default', True]

    def test_a_secondary_server_keeps_exactly_its_mapped_rows(self):
        mod = _import_mcp_impl()
        sql, params = self._filter(mod, 'second', secondaries=True)
        assert sql == mod.registry.availability_sql('score')
        assert params == ['second', False]

    def test_search_database_filters_by_server_before_the_limit(self):
        mod = _import_mcp_impl()
        cur = MagicMock()
        cur.__enter__ = Mock(return_value=cur)
        cur.__exit__ = Mock(return_value=False)
        cur.fetchall = Mock(return_value=[])
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)
        with (
            patch.object(mod, 'get_db_connection', return_value=conn),
            patch.object(mod, '_server_availability_filter', return_value=('AVAILABLE(%s, %s)', ['second', False])),
        ):
            mod._database_genre_query_sync(genres=['rock'], get_songs=10)
        sql, params = cur.execute.call_args[0]
        where = sql.split('WHERE', 1)[1].split('ORDER BY', 1)[0]
        assert 'AVAILABLE(%s, %s)' in where
        assert sql.count('%s') == len(params)
        assert params[-1] == 10
        start = params.index('second')
        assert params[start:start + 2] == ['second', False]


@pytest.mark.unit
class TestSongAlchemySync:
    def _setup_alchemy_module(self, return_value=None, side_effect=None):
        mock_mod = MagicMock()
        if side_effect:
            mock_mod.song_alchemy = Mock(side_effect=side_effect)
        else:
            mock_mod.song_alchemy = Mock(return_value=return_value or {"results": []})
        return mock_mod

    def test_correct_args_passed(self):
        mod = _import_mcp_impl()

        add = [{"type": "song", "id": "s1"}, {"type": "artist", "id": "a1"}]
        sub = [{"type": "song", "id": "s2"}]
        alchemy_mod = self._setup_alchemy_module(
            return_value={"results": [{"item_id": "r1", "title": "Result", "artist": "Art"}]}
        )

        with patch.dict(sys.modules, {'tasks.song_alchemy': alchemy_mod}):
            result = mod._song_alchemy_sync(add_items=add, subtract_items=sub, get_songs=10)

        alchemy_mod.song_alchemy.assert_called_once_with(
            add_items=add, subtract_items=sub, n_results=10
        )
        assert "songs" in result

    def test_empty_add_items(self):
        mod = _import_mcp_impl()

        alchemy_mod = self._setup_alchemy_module(return_value={"results": []})

        with patch.dict(sys.modules, {'tasks.song_alchemy': alchemy_mod}):
            result = mod._song_alchemy_sync(add_items=[], subtract_items=None, get_songs=10)

        alchemy_mod.song_alchemy.assert_called_once()
        assert result["songs"] == []

    def test_exception_returns_error(self):
        mod = _import_mcp_impl()

        alchemy_mod = self._setup_alchemy_module(side_effect=Exception("IVF index missing"))

        with patch.dict(sys.modules, {'tasks.song_alchemy': alchemy_mod}):
            result = mod._song_alchemy_sync(
                add_items=[{"type": "song", "id": "s1"}], subtract_items=None, get_songs=10
            )

        assert result["songs"] == []
        assert "error" in result["message"].lower()

    def test_result_structure(self):
        mod = _import_mcp_impl()

        alchemy_mod = self._setup_alchemy_module(
            return_value={"results": [{"item_id": "r1", "title": "T", "artist": "A"}]}
        )

        with patch.dict(sys.modules, {'tasks.song_alchemy': alchemy_mod}):
            result = mod._song_alchemy_sync(add_items=[{"type": "song", "id": "s1"}], get_songs=10)

        assert "songs" in result
        assert "message" in result

    def test_title_by_artist_song_seed_resolved_to_item_id(self):
        mod = _import_mcp_impl()

        alchemy_mod = self._setup_alchemy_module(return_value={"results": []})
        row = {"item_id": "real-123", "title": "Song Ten", "author": "Duo P"}

        with patch.dict(sys.modules, {'tasks.song_alchemy': alchemy_mod}), \
                patch.object(mod, 'get_db_connection', return_value=MagicMock()), \
                patch.object(mod, '_resolve_song_row', return_value=row) as resolver:
            result = mod._song_alchemy_sync(
                add_items=[
                    {"type": "song", "id": "Song Ten by Duo P"},
                    {"type": "artist", "id": "Composer A"},
                ],
                get_songs=10,
            )

        resolver.assert_called_once()
        assert resolver.call_args[0][1] == "Song Ten"
        assert resolver.call_args[0][2] == "Duo P"
        alchemy_mod.song_alchemy.assert_called_once_with(
            add_items=[
                {"type": "song", "id": "real-123"},
                {"type": "artist", "id": "Composer A"},
            ],
            subtract_items=None,
            n_results=10,
        )
        assert "resolved 'Song Ten by Duo P'" in result["message"]

    def test_unresolvable_song_seed_skipped_with_note(self):
        mod = _import_mcp_impl()

        alchemy_mod = self._setup_alchemy_module(return_value={"results": []})

        with patch.dict(sys.modules, {'tasks.song_alchemy': alchemy_mod}), \
                patch.object(mod, 'get_db_connection', return_value=MagicMock()), \
                patch.object(mod, '_resolve_song_row', return_value=None):
            result = mod._song_alchemy_sync(
                add_items=[
                    {"type": "song", "id": "Ghost Song by Nobody"},
                    {"type": "artist", "id": "Composer A"},
                ],
                get_songs=10,
            )

        alchemy_mod.song_alchemy.assert_called_once_with(
            add_items=[{"type": "artist", "id": "Composer A"}],
            subtract_items=None,
            n_results=10,
        )
        assert "not found in library" in result["message"]

    def test_subtract_song_seed_also_resolved(self):
        mod = _import_mcp_impl()

        alchemy_mod = self._setup_alchemy_module(return_value={"results": []})
        row = {"item_id": "real-456", "title": "Track2", "author": "Band S"}

        with patch.dict(sys.modules, {'tasks.song_alchemy': alchemy_mod}), \
                patch.object(mod, 'get_db_connection', return_value=MagicMock()), \
                patch.object(mod, '_resolve_song_row', return_value=row):
            mod._song_alchemy_sync(
                add_items=[{"type": "artist", "id": "Band R"}],
                subtract_items=[{"type": "song", "id": "Track2 by Band S"}],
                get_songs=10,
            )

        alchemy_mod.song_alchemy.assert_called_once_with(
            add_items=[{"type": "artist", "id": "Band R"}],
            subtract_items=[{"type": "song", "id": "real-456"}],
            n_results=10,
        )


@pytest.mark.unit
class TestAiBrainstormSync:
    def _make_ai_module(self, response):
        mock_mod = MagicMock()
        mock_mod.generate_text = Mock(return_value=response)
        return mock_mod

    def _make_ai_config(self):
        return {"provider": "gemini", "gemini_key": "fake-key", "gemini_model": "gemini-pro"}

    def _recipe(self, **over):
        base = {
            "filters": {"genres": ["rock"]},
            "sound_descriptions": ["driving guitar rock"],
            "seed_artists": [],
            "lyric_themes": [],
        }
        base.update(over)
        return json.dumps(base)

    def _patch_channels(self, mod, audio=None, artist=None, lyrics=None, filt=None):
        empty = {"songs": []}
        return (
            patch.object(
                mod, '_text_search_sync', return_value=audio if audio is not None else empty
            ),
            patch.object(
                mod,
                '_artist_similarity_api_sync',
                return_value=artist if artist is not None else empty,
            ),
            patch.object(
                mod, '_lyrics_search_sync', return_value=lyrics if lyrics is not None else empty
            ),
            patch.object(
                mod, '_database_genre_query_sync', return_value=filt if filt is not None else empty
            ),
        )

    def test_ai_error_returns_empty(self):
        mod = _import_mcp_impl()
        ai_mod = self._make_ai_module("Error: API rate limit exceeded")
        with patch.dict(sys.modules, {'tasks.ai.api': ai_mod}):
            result = mod._ai_brainstorm_sync("rock classics", self._make_ai_config(), 10)
        assert result["songs"] == []

    def test_unparseable_returns_empty_without_traceback(self):
        mod = _import_mcp_impl()
        ai_mod = self._make_ai_module("here are some great rock songs, but no json")
        with patch.dict(sys.modules, {'tasks.ai.api': ai_mod}):
            result = mod._ai_brainstorm_sync("rock", self._make_ai_config(), 10)
        assert result["songs"] == []
        assert "Traceback" not in result["message"]

    def test_recipe_drives_channels_and_fuses(self):
        mod = _import_mcp_impl()
        ai_mod = self._make_ai_module(self._recipe(seed_artists=["Band G"]))
        p_audio, p_artist, p_lyrics, p_filt = self._patch_channels(
            mod,
            audio={"songs": [{"item_id": "1", "title": "A", "artist": "X"}]},
            artist={"songs": [{"item_id": "2", "title": "B", "artist": "Band G"}]},
            filt={"songs": [{"item_id": "3", "title": "C", "artist": "Z"}]},
        )
        with (
            patch.dict(sys.modules, {'tasks.ai.api': ai_mod}),
            p_audio as a,
            p_artist as ar,
            p_lyrics,
            p_filt as f,
        ):
            result = mod._ai_brainstorm_sync("90s rock like Band G", self._make_ai_config(), 50)
        ids = sorted(s["item_id"] for s in result["songs"])
        assert ids == ["1", "2", "3"]
        assert a.called and ar.called and f.called

    def test_dedup_across_channels(self):
        mod = _import_mcp_impl()
        ai_mod = self._make_ai_module(self._recipe(seed_artists=["Band G"]))
        dup = {"songs": [{"item_id": "1", "title": "A", "artist": "X"}]}
        p_audio, p_artist, p_lyrics, p_filt = self._patch_channels(
            mod, audio=dup, artist=dup, filt=dup
        )
        with patch.dict(sys.modules, {'tasks.ai.api': ai_mod}), p_audio, p_artist, p_lyrics, p_filt:
            result = mod._ai_brainstorm_sync("x", self._make_ai_config(), 50)
        assert len(result["songs"]) == 1

    def test_get_songs_cap_respected(self):
        mod = _import_mcp_impl()
        ai_mod = self._make_ai_module(self._recipe())
        many = {
            "songs": [{"item_id": str(i), "title": f"T{i}", "artist": f"A{i}"} for i in range(100)]
        }
        p_audio, p_artist, p_lyrics, p_filt = self._patch_channels(mod, audio=many)
        with patch.dict(sys.modules, {'tasks.ai.api': ai_mod}), p_audio, p_artist, p_lyrics, p_filt:
            result = mod._ai_brainstorm_sync("x", self._make_ai_config(), 10)
        assert len(result["songs"]) == 10

    def test_float_get_songs_does_not_raise(self):
        mod = _import_mcp_impl()
        ai_mod = self._make_ai_module(self._recipe())
        p_audio, p_artist, p_lyrics, p_filt = self._patch_channels(mod)
        with patch.dict(sys.modules, {'tasks.ai.api': ai_mod}), p_audio, p_artist, p_lyrics, p_filt:
            result = mod._ai_brainstorm_sync("test", self._make_ai_config(), 50.0)
        assert "songs" in result

    def test_year_gate_excludes_out_of_era_sound_results(self):
        mod = _import_mcp_impl()
        ai_mod = self._make_ai_module(
            json.dumps(
                {
                    "filters": {"genres": ["rock"], "year_min": 1990, "year_max": 1999},
                    "sound_descriptions": ["driving guitar rock"],
                    "seed_artists": [],
                    "lyric_themes": [],
                }
            )
        )
        audio = {
            "songs": [
                {"item_id": "in", "title": "In Era", "artist": "X"},
                {"item_id": "out", "title": "Out Era", "artist": "Y"},
            ]
        }
        in_era = {"in"}

        def _db(*args, **kwargs):
            cids = kwargs.get("candidate_item_ids")
            if cids:
                return {
                    "songs": [
                        s for s in audio["songs"] if s["item_id"] in cids and s["item_id"] in in_era
                    ]
                }
            return {"songs": []}

        with (
            patch.dict(sys.modules, {'tasks.ai.api': ai_mod}),
            patch.object(mod, '_text_search_sync', return_value=audio),
            patch.object(mod, '_artist_similarity_api_sync', return_value={"songs": []}),
            patch.object(mod, '_lyrics_search_sync', return_value={"songs": []}),
            patch.object(mod, '_database_genre_query_sync', side_effect=_db),
        ):
            result = mod._ai_brainstorm_sync("best rock of the 90s", self._make_ai_config(), 50)

        ids = {s["item_id"] for s in result["songs"]}
        assert "in" in ids
        assert "out" not in ids


@pytest.mark.unit
class TestTextSearchSync:
    def _setup_cursor(self):
        cur = MagicMock()
        cur.__enter__ = Mock(return_value=cur)
        cur.__exit__ = Mock(return_value=False)
        cur.fetchall = Mock(return_value=[])
        return cur

    def _make_clap_module(self, results=None, side_effect=None):
        mock_mod = MagicMock()
        if side_effect:
            mock_mod.search_by_text = Mock(side_effect=side_effect)
        else:
            mock_mod.search_by_text = Mock(return_value=results if results is not None else [])
        return mock_mod

    def test_clap_disabled_returns_message(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        clap_mod = self._make_clap_module()
        import config as cfg

        orig = cfg.CLAP_ENABLED
        try:
            cfg.CLAP_ENABLED = False
            with (
                patch.object(mod, 'get_db_connection', return_value=conn),
                patch.dict(sys.modules, {'tasks.clap_text_search': clap_mod}),
            ):
                result = mod._text_search_sync("dreamy soundscape", None, None, 10)
        finally:
            cfg.CLAP_ENABLED = orig

        assert result["songs"] == []
        assert "not enabled" in result["message"]

    def test_empty_description_returns_empty(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        clap_mod = self._make_clap_module()
        import config as cfg

        orig = cfg.CLAP_ENABLED
        try:
            cfg.CLAP_ENABLED = True
            with (
                patch.object(mod, 'get_db_connection', return_value=conn),
                patch.dict(sys.modules, {'tasks.clap_text_search': clap_mod}),
            ):
                result = mod._text_search_sync("", None, None, 10)
        finally:
            cfg.CLAP_ENABLED = orig

        assert result["songs"] == []

    def test_no_clap_results(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        clap_mod = self._make_clap_module(results=[])
        import config as cfg

        orig = cfg.CLAP_ENABLED
        try:
            cfg.CLAP_ENABLED = True
            with (
                patch.object(mod, 'get_db_connection', return_value=conn),
                patch.dict(sys.modules, {'tasks.clap_text_search': clap_mod}),
            ):
                result = mod._text_search_sync("ambient forest", None, None, 10)
        finally:
            cfg.CLAP_ENABLED = orig

        assert result["songs"] == []

    def test_no_filters_returns_clap_results_directly(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        clap_results = [
            {"item_id": "c1", "title": "Ambient Song", "author": "Artist A"},
            {"item_id": "c2", "title": "Dreamy Track", "author": "Artist B"},
        ]
        clap_mod = self._make_clap_module(results=clap_results)
        import config as cfg

        orig = cfg.CLAP_ENABLED
        try:
            cfg.CLAP_ENABLED = True
            with (
                patch.object(mod, 'get_db_connection', return_value=conn),
                patch.dict(sys.modules, {'tasks.clap_text_search': clap_mod}),
            ):
                result = mod._text_search_sync("ambient dreamy", None, None, 10)
        finally:
            cfg.CLAP_ENABLED = orig

        assert len(result["songs"]) == 2
        assert result["songs"][0]["item_id"] == "c1"

    def test_tempo_filter_ignored_pool_returned_as_is(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()

        clap_results = [
            {"item_id": "c1", "title": "Slow Song", "author": "A1"},
            {"item_id": "c2", "title": "Fast Song", "author": "A2"},
        ]
        clap_mod = self._make_clap_module(results=clap_results)
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        import config as cfg

        orig = cfg.CLAP_ENABLED
        try:
            cfg.CLAP_ENABLED = True
            with (
                patch.object(mod, 'get_db_connection', return_value=conn),
                patch.dict(sys.modules, {'tasks.clap_text_search': clap_mod}),
            ):
                result = mod._text_search_sync("chill music", "slow", None, 10)
        finally:
            cfg.CLAP_ENABLED = orig

        assert len(result["songs"]) == 2
        assert [s["item_id"] for s in result["songs"]] == ["c1", "c2"]

    def test_energy_filter_ignored_pool_returned_as_is(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()

        clap_results = [
            {"item_id": "c1", "title": "High Energy", "author": "A1"},
            {"item_id": "c2", "title": "Low Energy", "author": "A2"},
        ]
        clap_mod = self._make_clap_module(results=clap_results)
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        import config as cfg

        orig = cfg.CLAP_ENABLED
        try:
            cfg.CLAP_ENABLED = True
            with (
                patch.object(mod, 'get_db_connection', return_value=conn),
                patch.dict(sys.modules, {'tasks.clap_text_search': clap_mod}),
            ):
                result = mod._text_search_sync("energetic music", None, "high", 10)
        finally:
            cfg.CLAP_ENABLED = orig

        assert len(result["songs"]) == 2
        assert [s["item_id"] for s in result["songs"]] == ["c1", "c2"]

    def test_combined_tempo_and_energy_filters_ignored(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()

        clap_results = [
            {"item_id": "c1", "title": "Perfect Match", "author": "A1"},
            {"item_id": "c2", "title": "No Match", "author": "A2"},
            {"item_id": "c3", "title": "Also Match", "author": "A3"},
        ]
        clap_mod = self._make_clap_module(results=clap_results)
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        import config as cfg

        orig = cfg.CLAP_ENABLED
        try:
            cfg.CLAP_ENABLED = True
            with (
                patch.object(mod, 'get_db_connection', return_value=conn),
                patch.dict(sys.modules, {'tasks.clap_text_search': clap_mod}),
            ):
                result = mod._text_search_sync("upbeat dance", "fast", "high", 10)
        finally:
            cfg.CLAP_ENABLED = orig

        assert len(result["songs"]) == 3
        assert [s["item_id"] for s in result["songs"]] == ["c1", "c2", "c3"]

    def test_get_songs_passed_as_clap_limit(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        clap_results = [
            {"item_id": f"c{i}", "title": f"Song {i}", "author": f"Artist {i}"} for i in range(10)
        ]
        clap_mod = self._make_clap_module(results=clap_results)

        import config as cfg

        orig = cfg.CLAP_ENABLED
        try:
            cfg.CLAP_ENABLED = True
            with (
                patch.object(mod, 'get_db_connection', return_value=conn),
                patch.dict(sys.modules, {'tasks.clap_text_search': clap_mod}),
            ):
                result = mod._text_search_sync("anything", None, None, 10)
        finally:
            cfg.CLAP_ENABLED = orig

        clap_mod.search_by_text.assert_called_once_with("anything", limit=10, steering=None)
        assert len(result["songs"]) == 10

    def test_instrument_steering_reaches_the_clap_search(self):
        mod = _import_mcp_impl()
        clap_mod = self._make_clap_module(results=[{"item_id": "c1", "title": "Song 1", "author": "Artist 1"}])
        steering = [{'term': 'viola', 'weight': 3.0, 'direction': 'more'}]

        import config as cfg

        orig = cfg.CLAP_ENABLED
        try:
            cfg.CLAP_ENABLED = True
            with patch.dict(sys.modules, {'tasks.clap_text_search': clap_mod}):
                result = mod._text_search_sync("pop viola", None, None, 10, steering=steering)
        finally:
            cfg.CLAP_ENABLED = orig

        clap_mod.search_by_text.assert_called_once_with("pop viola", limit=10, steering=steering)
        assert 'viola x3' in result["message"]

    def test_exception_returns_empty_with_message(self):
        mod = _import_mcp_impl()
        cur = self._setup_cursor()
        conn = _make_connection(cur)
        conn.cursor = Mock(return_value=cur)

        clap_mod = self._make_clap_module(side_effect=RuntimeError("CLAP model not loaded"))

        import config as cfg

        orig = cfg.CLAP_ENABLED
        try:
            cfg.CLAP_ENABLED = True
            with (
                patch.object(mod, 'get_db_connection', return_value=conn),
                patch.dict(sys.modules, {'tasks.clap_text_search': clap_mod}),
            ):
                result = mod._text_search_sync("test query", None, None, 10)
        finally:
            cfg.CLAP_ENABLED = orig

        assert result["songs"] == []
        assert "error" in result["message"].lower()


class TestClampRecipeGrounding:
    def _fn(self):
        return _import_mcp_impl()._clamp_recipe

    def _recipe(self, **filters):
        base = {"genres": [], "moods": [], "voices": [], "year_min": None,
                "year_max": None, "energy_min": None, "energy_max": None,
                "tempo_min": None, "tempo_max": None}
        base.update(filters)
        return {"filters": base, "sound_descriptions": ["warm"],
                "seed_artists": [], "lyric_themes": []}

    def test_absent_grounding_filter_leaves_the_recipe_filters_as_the_llm_wrote_them(self):
        clamp = self._fn()
        out = clamp(self._recipe(genres=["jazz"], year_min=1990), None)
        assert out["filters"]["genres"] == ["jazz"]
        assert out["filters"]["year_min"] == 1990
        assert out["filters"]["year_max"] is None
        assert out["sound_descriptions"] == ["warm"]

    def test_grounding_genres_union_with_the_recipe_genres(self):
        clamp = self._fn()
        out = clamp(self._recipe(genres=["jazz"]), {"genres": ["rock"]})
        assert set(out["filters"]["genres"]) == {"rock", "jazz"}

    def test_grounding_genres_are_not_duplicated_when_the_recipe_repeats_them(self):
        clamp = self._fn()
        out = clamp(self._recipe(genres=["rock"]), {"genres": ["rock"]})
        assert out["filters"]["genres"] == ["rock"]

    def test_grounding_year_range_overrides_the_recipe_guess(self):
        clamp = self._fn()
        out = clamp(
            self._recipe(year_min=1970, year_max=1979),
            {"year_min": 2010, "year_max": 2019},
        )
        assert out["filters"]["year_min"] == 2010
        assert out["filters"]["year_max"] == 2019

    def test_grounding_energy_and_tempo_override_the_recipe_guess(self):
        clamp = self._fn()
        out = clamp(
            self._recipe(energy_min=0.1, tempo_min=60),
            {"energy_min": 0.7, "tempo_min": 120},
        )
        assert out["filters"]["energy_min"] == 0.7
        assert out["filters"]["tempo_min"] == 120

    def test_grounding_genre_outside_stratified_genres_survives_the_clamp(self):
        clamp = self._fn()
        out = clamp(self._recipe(), {"genres": ["dance"]})
        assert out["filters"]["genres"] == ["dance"]

    def test_grounding_moods_and_voices_union_without_duplicates(self):
        clamp = self._fn()
        out = clamp(
            self._recipe(moods=["happy"], voices=["female vocalists"]),
            {"moods": ["happy", "party"], "voices": ["female vocalists"]},
        )
        assert set(out["filters"]["moods"]) == {"happy", "party"}
        assert out["filters"]["voices"].count("female vocalists") == 1


class TestKnowledgeLookupDispatch:
    def test_grounding_and_gate_filters_are_absent_from_the_llm_facing_schema(self):
        ai_mod = _import_ai_mcp_client()
        tool = next(t for t in ai_mod.get_mcp_tools() if t['name'] == 'knowledge_lookup')
        props = tool['inputSchema']['properties']
        assert 'grounding_filter' not in props
        assert 'gate_filter' not in props

    def test_execute_mcp_tool_forwards_grounding_and_gate_to_the_brainstorm(self):
        ai_mod = _import_ai_mcp_client()
        captured = {}

        def fake_brainstorm(request, cfg, get_songs, grounding_filter=None, gate_filter=None):
            captured['grounding'] = grounding_filter
            captured['gate'] = gate_filter
            return {"songs": [], "message": "ok"}

        orig = ai_mod._ai_brainstorm_sync
        ai_mod._ai_brainstorm_sync = fake_brainstorm
        try:
            ai_mod.execute_mcp_tool(
                'knowledge_lookup',
                {
                    'user_request': 'best of the 90s',
                    'grounding_filter': {'genres': ['rock']},
                    'gate_filter': {'exclude_artists': ['Band R']},
                },
                {},
            )
        finally:
            ai_mod._ai_brainstorm_sync = orig

        assert captured['grounding'] == {'genres': ['rock']}
        assert captured['gate'] == {'exclude_artists': ['Band R']}


class TestGenreVocabCoverage:
    def test_brainstorm_prompt_and_recipe_clamp_use_the_same_genre_vocabulary(self):
        _import_mcp_impl()
        from tasks.ai.prompts import build_ai_brainstorm_prompt
        from tasks.ai.vocab import GENRE_VOCAB

        prompt = build_ai_brainstorm_prompt('best of the 90s')
        for genre in GENRE_VOCAB:
            assert genre in prompt

    def test_genre_enum_is_a_superset_of_stratified_genres(self):
        import config
        from tasks.ai.vocab import GENRE_VOCAB

        assert set(config.STRATIFIED_GENRES) <= set(GENRE_VOCAB)


class TestAiChatDbConnection:
    def test_chat_uses_the_standard_connection_helper_read_only(self, mcp_server_mod):
        import database

        conn = MagicMock()
        with patch.object(database, 'connect_raw', return_value=conn) as connect_raw:
            assert mcp_server_mod.get_db_connection() is conn
        connect_raw.assert_called_once_with(application_name='audiomuse-ai-chat', read_only=True)

    def test_connect_raw_read_only_adds_the_server_side_session_default(self):
        import config
        import database

        with patch.object(database.psycopg2, 'connect', return_value=MagicMock()) as connect:
            database.connect_raw(application_name='audiomuse-ai-chat', read_only=True)
        assert connect.call_args.args == (config.DATABASE_URL,)
        options = connect.call_args.kwargs['options']
        assert options.startswith(database._CONNECT_OPTIONS)
        assert options.endswith(' -c default_transaction_read_only=on')
        assert connect.call_args.kwargs['application_name'] == 'audiomuse-ai-chat'
        assert connect.return_value.set_session.call_count == 0

    def test_connect_raw_stays_read_write_by_default(self):
        import database

        with patch.object(database.psycopg2, 'connect', return_value=MagicMock()) as connect:
            database.connect_raw()
        assert 'default_transaction_read_only' not in connect.call_args.kwargs['options']
