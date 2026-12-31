# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Vocabulary aliasing, filter normalization, the rescue plan and the re-rank.

Covers what happens to a plan after the request was understood: the words of
a filter become the library's own labels, contradictions inside it are settled,
and the songs found are cut and ranked. test_request_form covers the step before.

Main Features:
* Vocabulary aliases map short female/male tokens to voices and drop unknowns; exact canonical moods win over energy aliases
* A filter routes voices written as moods, drops unknown genres with a note, and lets an exclusion win over the same wanted genre
* Hints of the words: years and 4-digit decades, energy phrases, negated genres, track length
* Exclusions are a hard cut, reverted with a note when nothing would be left; a short filter result is broadened and re-ranked
* The rescue plan uses the words as typed, never an open library search; a year alone becomes a filter
* knowledge_lookup gets the filter inside its recipe and is never filtered afterwards; each search fetches twice the playlist length
* Similarity-blended re-rank with skit demotion, the instrumental dimension and male voices
"""

import importlib
import sys
import types


def _ensure_config_stub():
    if 'config' in sys.modules:
        return
    cfg = types.ModuleType('config')
    cfg.MOOD_LABELS = [
        'rock',
        'pop',
        'alternative',
        'indie',
        'electronic',
        'female vocalists',
        'dance',
        '00s',
        'alternative rock',
        'jazz',
        'beautiful',
        'metal',
        'chillout',
        'male vocalists',
        'classic rock',
        'soul',
        'indie rock',
        'Mellow',
        'electronica',
        '80s',
        'folk',
        '90s',
        'chill',
        'instrumental',
        'punk',
        'oldies',
        'blues',
        'hard rock',
        'ambient',
        'acoustic',
        'experimental',
        'female vocalist',
        'guitar',
        'Hip-Hop',
        '70s',
        'party',
        'country',
        'easy listening',
        'sexy',
        'catchy',
        'funk',
        'electro',
        'heavy metal',
        'Progressive rock',
        '60s',
        'rnb',
        'indie pop',
        'sad',
        'House',
        'happy',
    ]
    cfg.OTHER_FEATURE_LABELS = ['danceable', 'aggressive', 'happy', 'party', 'relaxed', 'sad']
    cfg.VOICE_VOCAB = ['female vocalists', 'female vocalist', 'male vocalists']
    cfg.AI_BRAINSTORM_SOUND_DESCRIPTIONS_MAX = 4
    cfg.AI_BRAINSTORM_SEED_ARTISTS_MAX = 4
    cfg.AI_BRAINSTORM_LYRIC_THEMES_MAX = 3
    cfg.AI_TOOLCALL_TEMPERATURE = 0.7
    cfg.CLAP_ENABLED = True
    cfg.LYRICS_ENABLED = True
    cfg.STRATIFIED_GENRES = [
        'rock',
        'pop',
        'alternative',
        'indie',
        'electronic',
        'jazz',
        'metal',
        'classic rock',
        'soul',
        'indie rock',
        'electronica',
        'folk',
        'punk',
        'blues',
        'hard rock',
        'ambient',
        'acoustic',
        'experimental',
        'Hip-Hop',
        'country',
        'funk',
        'electro',
        'heavy metal',
        'Progressive rock',
        'rnb',
        'indie pop',
        'House',
    ]
    sys.modules['config'] = cfg


def _vocab():
    _ensure_config_stub()
    import tasks.ai.vocab as v

    importlib.reload(v)
    return v


def _plan():
    _ensure_config_stub()
    import tasks.ai.planner as p

    importlib.reload(p)
    return p


class TestVocabAliases:
    def test_female_alone_maps_to_voices(self):
        v = _vocab()
        mv, of = v.normalize_mood('female')
        assert 'female vocalists' in mv
        assert 'female vocalist' in mv
        assert of == []

    def test_male_alone_maps_to_voices(self):
        v = _vocab()
        mv, of = v.normalize_mood('male')
        assert 'male vocalists' in mv
        assert of == []

    def test_female_voice_phrase_maps_to_voices(self):
        v = _vocab()
        mv, _ = v.normalize_mood('female voice')
        assert 'female vocalists' in mv
        assert 'female vocalist' in mv

    def test_unknown_short_token_dropped_not_remapped(self):
        v = _vocab()
        mv, of = v.normalize_mood('xz')
        assert mv == [] and of == []

    def test_remap_with_logging(self):
        v = _vocab()
        notes = []
        mv, of = v.normalize_mood('aggresive', notes=notes)
        assert 'aggressive' in of
        assert any("remapped mood" in n for n in notes)


class TestNormalizeMoodList:
    def test_voices_split_out_from_mood_vector(self):
        v = _vocab()
        result = v.normalize_mood_list(['female voice', 'happy'])
        assert 'female vocalists' in result['voices']
        assert 'female vocalist' in result['voices']
        assert 'happy' in result['other_features']
        assert result['mood_vector'] == []

    def test_energy_phrase_extracted(self):
        v = _vocab()
        result = v.normalize_mood_list(['chill'])
        assert abs(result['energy_min'] - 0.0) < 1e-9
        assert abs(result['energy_max'] - 0.35) < 1e-9

    def test_drop_notes_emitted_for_unknown(self):
        v = _vocab()
        result = v.normalize_mood_list(['totally-fake-mood-zzz'])
        assert any("dropped unrecognized mood" in n for n in result['notes'])


class TestNormalizeVoicesList:
    def test_voices_canonical_passthrough(self):
        v = _vocab()
        result = v.normalize_voices_list(['female vocalists', 'male vocalists'])
        assert result['voices'] == ['female vocalists', 'female vocalist', 'male vocalists']
        assert result['dropped'] == []

    def test_aliased_voices_normalized(self):
        v = _vocab()
        result = v.normalize_voices_list(['female voice', 'man singer'])
        assert 'female vocalists' in result['voices']
        assert 'male vocalists' in result['voices']

    def test_non_voice_dropped(self):
        v = _vocab()
        result = v.normalize_voices_list(['rock'])
        assert result['voices'] == []
        assert 'rock' in result['dropped']


class TestVocabExactMoodPrecedence:
    def test_relaxed_stays_a_mood(self):
        v = _vocab()
        result = v.normalize_mood_list(['relaxed'])
        assert result['other_features'] == ['relaxed']
        assert result['energy_min'] is None
        assert result['energy_max'] is None

    def test_chill_still_maps_to_energy(self):
        v = _vocab()
        result = v.normalize_mood_list(['chill'])
        assert abs(result['energy_min'] - 0.0) < 1e-9
        assert abs(result['energy_max'] - 0.35) < 1e-9


class TestFilterNormalization:
    def _filter(self, filt):
        notes = []
        return _plan()._normalize_filter_inplace(filt, notes), notes

    def test_moods_are_routed_to_voices(self):
        filt, _notes = self._filter({'moods': ['female voice', 'happy']})
        assert 'female vocalists' in filt['voices'] and 'happy' in filt['moods']

    def test_voices_pass_through(self):
        assert 'female vocalists' in self._filter({'voices': ['female voice']})[0]['voices']

    def test_a_short_female_token_is_remapped_to_both_spellings(self):
        filt, _notes = self._filter({'moods': ['female']})
        assert {'female vocalists', 'female vocalist'} <= set(filt['voices']) and 'moods' not in filt

    def test_an_unknown_genre_is_dropped_with_a_note(self):
        filt, notes = self._filter({'genres': ['rock', 'definitelynotagenre']})
        assert filt['genres'] == ['rock'] and any('unrecognized' in n.lower() or 'dropped' in n.lower() for n in notes)

    def test_exclusions_are_normalized_and_listed_once(self):
        filt, _notes = self._filter({'exclude_genres': ['rap'], 'exclude_artists': ['Artist P', 'Artist P', '']})
        assert filt == {'exclude_genres': ['Hip-Hop'], 'exclude_artists': ['Artist P']}

    def test_an_excluded_genre_is_not_a_wanted_one(self):
        filt, notes = self._filter({'genres': ['Hip-Hop'], 'exclude_genres': ['rap']})
        assert filt == {'exclude_genres': ['Hip-Hop']} and notes

    def test_an_exclusion_alone_counts_as_a_filter(self):
        assert _plan()._has_filter_content({'exclude_artists': ['X']})


class TestIntentPreextract:
    def test_year_detected(self):
        _ensure_config_stub()
        from tasks.ai.planner import extract_hints

        h = extract_hints("2026 songs")
        assert h['year_min'] == 2026
        assert h['year_max'] == 2026

    def test_decade_detected(self):
        _ensure_config_stub()
        from tasks.ai.planner import extract_hints

        h = extract_hints("90s pop")
        assert h['year_min'] == 1990
        assert h['year_max'] == 1999

    def test_four_digit_decade_detected(self):
        _ensure_config_stub()
        from tasks.ai.planner import extract_hints

        h = extract_hints("chill jazzy hip hop from the 2000s")
        assert h['year_min'] == 2000
        assert h['year_max'] == 2009
        h = extract_hints("best of the 1970s")
        assert h['year_min'] == 1970
        assert h['year_max'] == 1979

    def test_energy_phrase_detected(self):
        _ensure_config_stub()
        from tasks.ai.planner import extract_hints

        h = extract_hints("chill jazz")
        assert abs(h['energy_min'] - 0.0) < 1e-9
        assert abs(h['energy_max'] - 0.35) < 1e-9

    def test_explicit_energy_floor(self):
        _ensure_config_stub()
        from tasks.ai.planner import extract_hints

        h = extract_hints("songs with energy above 0.5")
        assert h['energy_min'] == 0.5


class TestGenreAndNegationHints:
    def test_negated_genre_detected(self):
        p = _plan()
        h = p.extract_hints("upbeat party songs but absolutely no rap")
        assert h.get('exclude_genres') == ['Hip-Hop']
        assert 'genres' not in h

    def test_positive_genre_detected(self):
        p = _plan()
        h = p.extract_hints("pop songs that talk about love")
        assert h.get('genres') == ['pop']

    def test_positive_and_negated_split(self):
        p = _plan()
        h = p.extract_hints("rock songs but not metal")
        assert h.get('genres') == ['rock']
        assert h.get('exclude_genres') == ['metal']

    def test_track_length_becomes_a_duration_bound(self):
        p = _plan()
        h = p.extract_hints("short punchy songs under 3 minutes")
        assert h.get('duration_max') == 180.0
        assert not h.get('unsupported')

    def test_hate_cue_marks_a_genre_as_negated_not_positive(self):
        p = _plan()
        hints = p.extract_hints('party music, I hate country')
        assert hints.get('exclude_genres') == ['country']
        assert 'country' not in [g.lower() for g in hints.get('genres') or []]


class TestArtistWordRegex:
    def test_word_boundary_pattern(self):
        _ensure_config_stub()
        from tasks.ai.tool_impl import _artist_word_regex

        assert _artist_word_regex('Tom') == r'\mTom\M'
        assert _artist_word_regex('  A/B ') == r'\mA/B\M'


class TestRerankSimilarityBlend:
    def _pool(self):
        songs = [
            {'item_id': 'a', 'title': 'Song A'},
            {'item_id': 'b', 'title': 'Song B'},
            {'item_id': 'c', 'title': 'Song C'},
        ]
        feats = {
            'a': {'other_features': 'party:0.50'},
            'b': {'other_features': 'party:0.52'},
            'c': {'other_features': 'party:0.60'},
        }
        return songs, feats

    def test_without_sim_pure_filter_order(self):
        from tasks.ai import rerank
        songs, feats = self._pool()
        final, matched, _moved = rerank.rerank(songs, {'moods': ['party']}, feats, [])
        assert [s['item_id'] for s in final] == ['c', 'b', 'a']
        assert matched == 3

    def test_sim_rank_blended_into_order(self):
        from tasks.ai import rerank
        songs, feats = self._pool()
        final, _matched, _moved = rerank.rerank(
            songs,
            {'moods': ['party']},
            feats,
            [],
            sim_by_id={'a': 1.0, 'b': 0.0, 'c': 0.9},
        )
        assert [s['item_id'] for s in final] == ['c', 'a', 'b']

    def test_skit_title_demoted_to_end(self):
        from tasks.ai import rerank
        songs = [
            {'item_id': 'a', 'title': 'Party Anthem'},
            {'item_id': 'b', 'title': 'Party Interlude'},
            {'item_id': 'c', 'title': 'Dance Night'},
        ]
        feats = {
            'a': {'other_features': 'party:0.50'},
            'b': {'other_features': 'party:0.90'},
            'c': {'other_features': 'party:0.60'},
        }
        final, _matched, _moved = rerank.rerank(songs, {'moods': ['party']}, feats, [])
        assert [s['item_id'] for s in final] == ['c', 'a', 'b']


class TestInstrumentalRerank:
    def test_dim_scores_instrumental_true(self):
        from tasks.ai import rerank
        s = rerank._filter_dim_scores(
            {'instrumental': True}, {'mood_vector': 'instrumental:0.62,jazz:0.30'}
        )
        assert abs(s['instrumental'] - 0.62) < 1e-9
        s = rerank._filter_dim_scores({'instrumental': True}, {'mood_vector': 'pop:0.50'})
        assert abs(s['instrumental'] - 0.0) < 1e-9

    def test_dim_scores_instrumental_false(self):
        from tasks.ai import rerank
        s = rerank._filter_dim_scores(
            {'instrumental': False}, {'mood_vector': 'instrumental:0.80'}
        )
        assert abs(s['instrumental'] - 0.2) < 1e-9

    def test_instrumental_tracks_rank_first(self):
        from tasks.ai import rerank
        songs = [
            {'item_id': 'v', 'title': 'Vocal Hit'},
            {'item_id': 'i', 'title': 'Guitar Study'},
        ]
        feats = {
            'v': {'mood_vector': 'pop:0.90'},
            'i': {'mood_vector': 'instrumental:0.60'},
        }
        final, matched, _moved = rerank.rerank(
            songs, {'instrumental': True}, feats, [], sim_by_id={'v': 1.0, 'i': 0.5}
        )
        assert [s['item_id'] for s in final] == ['i', 'v']
        assert matched == 1


class TestMaleVoiceExcludesFemale:
    def test_female_exclusions_only_for_a_male_only_request(self):
        v = _vocab()
        assert v.female_voice_exclusions(['male vocalists']) == ['female vocalists', 'female vocalist']
        assert v.female_voice_exclusions([' Male Vocalists ']) == ['female vocalists', 'female vocalist']
        assert v.female_voice_exclusions(['female vocalists']) == []
        assert v.female_voice_exclusions(['male vocalists', 'female vocalist']) == []
        assert v.female_voice_exclusions([]) == []
        assert v.female_voice_exclusions(None) == []

    def test_dim_score_is_one_without_a_female_tag_and_zero_with_one(self):
        from tasks.ai import rerank
        filt = {'voices': ['male vocalists']}
        assert rerank._filter_dim_scores(filt, {'mood_vector': 'rock:0.50'})['voices'] == 1.0
        assert rerank._filter_dim_scores(filt, {'mood_vector': 'female vocalists:0.60'})['voices'] == 0.0
        assert rerank._filter_dim_scores(filt, {'mood_vector': 'female vocalist:0.40'})['voices'] == 0.0
        assert rerank._filter_dim_scores(filt, {'mood_vector': 'female vocalists:0.10'})['voices'] == 1.0

    def test_songs_without_a_female_tag_rank_first(self):
        from tasks.ai import rerank
        songs = [
            {'item_id': 'f', 'title': 'Song 1'},
            {'item_id': 'm', 'title': 'Song 2'},
        ]
        feats = {
            'f': {'mood_vector': 'female vocalists:0.70,pop:0.50'},
            'm': {'mood_vector': 'rock:0.60'},
        }
        final, matched, _moved = rerank.rerank(
            songs, {'voices': ['male vocalists']}, feats, [], sim_by_id={'f': 1.0, 'm': 0.5}
        )
        assert [s['item_id'] for s in final] == ['m', 'f']
        assert matched == 1


class TestUnderfilledBroadening:
    def _run(self, monkeypatch, strict_songs, broad_songs, feats, target=3):
        p = _plan()
        import tasks.ai.tools as tools_mod
        import tasks.ai.tool_impl as impl_mod

        seen_args = []

        def fake_exec(name, args, cfg):
            seen_args.append(args)
            if args.get('moods'):
                return {'songs': list(strict_songs), 'message': 'strict'}
            return {'songs': list(broad_songs), 'message': 'broad'}

        monkeypatch.setattr(tools_mod, 'execute_mcp_tool', fake_exec)
        monkeypatch.setattr(impl_mod, '_fetch_pool_features', lambda ids: feats)

        logs = []
        result = p._run_search_database_with_relax(
            {'moods': ['relaxed'], 'get_songs': 200},
            {'provider': 'NONE'},
            target,
            logs,
            pool_target=1000,
        )
        return result, logs, seen_args

    def test_underfilled_hard_cut_broadens_and_soft_reranks(self, monkeypatch):
        strict = [{'item_id': 'r2', 'title': 'R2', 'artist': 'B'}]
        broad = [
            {'item_id': 'r1', 'title': 'R1', 'artist': 'A'},
            {'item_id': 'r2', 'title': 'R2', 'artist': 'B'},
            {'item_id': 'r3', 'title': 'R3', 'artist': 'C'},
        ]
        feats = {
            'r1': {'other_features': 'relaxed:0.20'},
            'r2': {'other_features': 'relaxed:0.90'},
            'r3': {'other_features': 'relaxed:0.50'},
        }
        result, logs, seen_args = self._run(monkeypatch, strict, broad, feats)
        assert [s['item_id'] for s in result['songs']] == ['r2', 'r3', 'r1']
        assert seen_args[-1].get('get_songs') == 1000
        assert 'moods' not in seen_args[-1]
        assert any('underfilled' in ln for ln in logs)

    def test_filled_hard_cut_not_broadened(self, monkeypatch):
        strict = [
            {'item_id': 's1', 'title': 'S1', 'artist': 'A'},
            {'item_id': 's2', 'title': 'S2', 'artist': 'B'},
            {'item_id': 's3', 'title': 'S3', 'artist': 'C'},
        ]
        result, logs, seen_args = self._run(monkeypatch, strict, [], {}, target=3)
        assert [s['item_id'] for s in result['songs']] == ['s1', 's2', 's3']
        assert all(a.get('moods') for a in seen_args)
        assert not any('underfilled' in ln for ln in logs)


class TestExclusionsHardCut:
    def test_exclude_artist_and_genre(self):
        p = _plan()
        songs = [
            {'item_id': '1', 'title': 'S1', 'artist': 'Artist P'},
            {'item_id': '2', 'title': 'S2', 'artist': 'Artist E'},
            {'item_id': '3', 'title': 'S3', 'artist': 'Band M'},
        ]
        feats = {
            '1': {'author': 'Artist P', 'mood_vector': ''},
            '2': {'author': 'Artist E', 'mood_vector': 'pop:0.1'},
            '3': {'author': 'Band M', 'mood_vector': 'Hip-Hop:0.8'},
        }
        kept = p._apply_exclusions(
            songs,
            {'exclude_artists': ['artist p'], 'exclude_genres': ['Hip-Hop']},
            feats,
            [],
        )
        assert [s['item_id'] for s in kept] == ['2']

    def test_no_exclusions_is_noop(self):
        p = _plan()
        songs = [{'item_id': '1', 'title': 'S1', 'artist': 'X'}]
        assert p._apply_exclusions(songs, {'genres': ['rock']}, {}, []) == songs

    def test_exclusions_that_would_empty_the_pool_are_reverted_with_a_note(self):
        p = _plan()
        pool = [{'item_id': 'a', 'title': 'T', 'artist': 'Artist M'}]
        feats = {'a': {'author': 'Artist M', 'mood_vector': ''}}
        notes = []
        kept = p._apply_exclusions(
            pool, {'exclude_artists': ['Artist M']}, feats, [], notes=notes
        )
        assert kept == pool
        assert notes


def _drive(gen):
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return stop.value


class TestRescuePlan:
    def _plan_for(self, request):
        p = _plan()
        return p._synthesize_rescue_plan(request, p._wishes_of_words(request, None), [])

    def test_the_words_as_typed_are_searched_and_their_hints_filter(self):
        plan = self._plan_for('fast 170 bpm rock from the 90s')
        assert plan.primaries == [
            {'name': 'text_match', 'arguments': {'query': 'fast 170 bpm rock from the 90s', 'mode': 'audio'}}
        ]
        assert (plan.filter['year_min'], plan.filter['year_max']) == (1990, 1999)
        assert (plan.filter['tempo_min'], plan.filter['tempo_max']) == (160.0, 180.0)
        assert plan.filter['genres'] == ['rock']

    def test_a_year_alone_becomes_a_filter_because_text_match_rejects_it(self):
        plan = self._plan_for('songs from 1985')
        assert plan.primaries == [] and plan.filter == {'year_min': 1985, 'year_max': 1985}

    def test_the_library_is_never_searched_without_a_limit(self):
        for request in ('music', 'something good', 'surprise me'):
            plan = self._plan_for(request)
            assert plan.filter is None and [call['name'] for call in plan.primaries] == ['text_match']

    def test_a_track_length_reaches_the_filter(self):
        assert self._plan_for('short punchy songs under 3 minutes').filter['duration_max'] == 180.0


class TestKnowledgeLookupGrounding:
    def _grounded(self, filt):
        p = _plan()
        plan = p.ToolPlan(
            primaries=[{'name': 'knowledge_lookup', 'arguments': {'user_request': 'famous hits'}}], filter=filt
        )
        p._ground_knowledge_lookup(plan, [])
        return plan, plan.primaries[0]['arguments']

    def test_the_wanted_values_go_into_the_call(self):
        plan, args = self._grounded({'genres': ['Hip-Hop'], 'energy_min': 0.7, 'year_min': 2010, 'year_max': 2019})
        assert args['grounding_filter'] == {'genres': ['Hip-Hop'], 'energy_min': 0.7, 'year_min': 2010, 'year_max': 2019}
        assert plan.filter is None

    def test_the_exclusions_are_a_gate(self):
        _done, args = self._grounded({'exclude_artists': ['Band V'], 'duration_max': 240.0})
        assert args['gate_filter'] == {'exclude_artists': ['Band V'], 'duration_max': 240.0}

    def test_an_artist_is_left_out_with_a_note(self):
        plan, args = self._grounded({'artist': 'Band F'})
        assert 'grounding_filter' not in args and 'gate_filter' not in args
        assert any('Band F' in note for note in plan.notes)

    def test_nothing_filters_the_songs_afterwards(self, monkeypatch):
        import tasks.ai.tools as tools_mod

        p = _plan()
        seen = []
        monkeypatch.setattr(tools_mod, 'execute_mcp_tool', lambda name, args, cfg: seen.append(name) or {
            'songs': [{'item_id': 'x1', 'title': 'T', 'artist': 'A'}], 'message': 'ok'})
        plan = p.ToolPlan(
            primaries=[{'name': 'knowledge_lookup', 'arguments': {'user_request': 'famous 90s hits'}}],
            filter={'year_min': 1990, 'year_max': 1999},
        )
        result = _drive(p._finish_plan(plan, {}, {}, []))
        assert seen == ['knowledge_lookup'] and result['filter_applied'] is False


class TestRetrievalBudget:
    def _budget_for(self, monkeypatch, target):
        p = _plan()
        import tasks.ai.tools as tools_mod
        import tasks.ai.tool_impl as impl_mod

        seen = []

        def fake_exec(name, args, cfg):
            seen.append(args.get('get_songs'))
            return {'songs': [], 'message': ''}

        monkeypatch.setattr(tools_mod, 'execute_mcp_tool', fake_exec)
        monkeypatch.setattr(impl_mod, '_fetch_pool_features', lambda ids: {})

        plan = p.ToolPlan(
            primaries=[{'name': 'text_match', 'arguments': {'query': 'calm piano'}}]
        )
        _drive(
            p._execute_plan(
                plan, {'provider': 'NONE'}, [], target_song_count=target
            )
        )
        return seen[0]

    def test_budget_over_fetches_twice_the_target_so_dedup_and_diversity_have_slack(
        self, monkeypatch
    ):
        assert self._budget_for(monkeypatch, 200) == 400
        assert self._budget_for(monkeypatch, 500) == 1000

    def test_budget_keeps_its_200_floor_for_short_playlists(self, monkeypatch):
        assert self._budget_for(monkeypatch, 10) == 200
        assert self._budget_for(monkeypatch, 50) == 200

    def test_budget_at_the_legacy_100_target_is_unchanged(self, monkeypatch):
        assert self._budget_for(monkeypatch, 100) == 200
