# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Unit tests for scripts/lyrics_student/train_lyrics_student.py.

Main Features:
* The scores that decide whether the student is good enough: a perfect student
  gets full marks, a random one gets chance level, a song never competes with
  another copy of its own lyrics.
* An artist belongs to one split only, whatever the spelling of the case.
* A line of the lyrics is counted in the window where most of it is sung, and a
  song is cut on the same grid.
* A song can be cut 15 seconds later, with the lyrics of the new windows.
* The song title reaches every window and the whole song, and a song without a
  title still works.
* The songs come from one plain SQLite table: plan cuts them in blocks without a
  copy of the held-out lyrics, titles embeds their names.
* The script answers --help without torch, onnxruntime or a database.
"""

import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import types

import numpy as np
import pytest

import config

_SCRIPT = os.path.join(os.path.dirname(config.__file__), 'scripts', 'lyrics_student', 'train_lyrics_student.py')


@pytest.fixture(scope='module')
def student():
    spec = importlib.util.spec_from_file_location('train_lyrics_student', _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def vectors(student):
    rng = np.random.default_rng(0)
    return student.unit(rng.normal(size=(50, 64))), student.unit(rng.normal(size=(5000, 64)))


def test_a_perfect_student_gets_full_marks(student, vectors):
    truth, bank = vectors
    row = student.judge(truth.copy(), truth, bank)
    assert row['median_place'] == 1
    assert row['in_first_10'] == row['same_top_10'] == 1.0
    assert student.typed_search_agreement(truth, truth, bank[:20]) == 1.0


def test_a_random_student_stays_at_chance_level(student, vectors):
    truth, bank = vectors
    guess = student.unit(np.random.default_rng(1).normal(size=truth.shape))
    row = student.judge(guess, truth, bank)
    assert 1500 < row['median_place'] < 3500
    assert row['in_first_10'] < 0.1
    assert row['same_top_10'] < 0.05


def test_copies_of_the_same_lyrics_do_not_count_as_rivals(student, vectors):
    truth, bank = vectors
    guess = student.unit(truth + 0.02 * np.random.default_rng(2).normal(size=truth.shape))
    alone = student.judge(guess, truth, bank)
    with_copies = student.judge(guess, truth, np.concatenate([bank, truth, truth]))
    assert with_copies['median_place'] == alone['median_place'] == 1


def test_an_artist_is_in_one_split_whatever_the_case(student):
    names = [f'artist {number}' for number in range(3000)]
    splits = [student.split_of(student.artist_key(name)) for name in names]
    assert splits == [student.split_of(student.artist_key(f' {name.upper()} ')) for name in names]
    assert {name: round(splits.count(name) / len(names), 1) for name in set(splits)} == {
        'train': 0.7,
        'validation': 0.1,
        'test': 0.2,
    }


def test_a_line_belongs_to_the_window_where_most_of_it_is_sung(student):
    lines = [[10.0, 'again'], [29.0, 'late'], [33.0, ''], [61.0, 'again'], [250.0, 'too far']]
    assert student.window_texts(lines)[:3] == ['again', 'late', 'again']
    assert student.window_texts(lines)[3:] == [''] * 5
    assert student.window_texts(lines, 7, 15) == ['late', 'again', '', '', '', '', '']


def test_windows_follow_the_same_grid_and_drop_a_short_rest(student):
    second = student.SAMPLE_RATE
    assert [len(piece) // second for piece in student.cut_windows(np.zeros(64 * second))] == [30, 30]
    assert [len(piece) // second for piece in student.cut_windows(np.zeros(70 * second))] == [30, 30, 10]
    assert len(student.cut_windows(np.zeros(900 * second))) == student.MAX_WINDOWS
    assert len(student.cut_windows(np.zeros(second))) == 1


def test_names_are_compared_without_case_accents_and_signs(student):
    assert student.plain("  Caf\u00e9 (Don't) - Stop!  ") == 'cafe dont stop'
    assert student.plain(None) == ''


def test_a_title_loses_the_notes_that_are_not_part_of_the_name(student):
    wanted = {
        'One Two (Remastered 2011)': 'One Two', 'One Two - Live at X - 2004 Remaster': 'One Two',
        'One (Two)': 'One (Two)', 'One - Two [feat. X]': 'One - Two', 'Live': 'Live', None: '',
    }
    assert {title: student.bare_title(title) for title in wanted} == wanted


def test_every_window_gets_the_title_of_its_song_and_some_songs_hide_it(student, tmp_path):
    torch = pytest.importorskip('torch')
    (tmp_path / 'blocks').mkdir()
    student.write_block(str(tmp_path), 'held', [{'item_id': item} for item in 'abc'])
    stored = np.random.default_rng(0).normal(size=(2, student.DIM)).astype(np.float16)
    np.savez(tmp_path / 'titles.npz', item_id=np.array(['c', 'a']), vectors=stored)
    rows = np.array([0, 0, 1, 2])
    vectors, title_of = student.load_titles(str(tmp_path), ['held'], True)
    given = title_of('held', rows)
    assert np.array_equal(vectors, stored) and np.array_equal(given, stored[[1, 1, 0, 0]] * [[1], [1], [0], [1]])
    assert not student.load_titles(str(tmp_path), ['held'], False)[1]('held', rows).any()
    song = np.repeat(np.arange(-1, 999), 3)
    shown = student.hide_titles(torch.ones(len(song), 4), song, np.random.default_rng(0)).numpy()[:, 0].reshape(-1, 3)
    assert (shown == shown[:, :1]).all() and 0.86 < shown.mean() < 0.94


@pytest.mark.parametrize('decoder', [False, True])
def test_the_title_changes_nothing_at_the_start_and_is_learned(student, decoder):
    torch = pytest.importorskip('torch')
    torch.manual_seed(0)

    class Layer(torch.nn.Linear):
        def forward(self, hidden, mask, frames, encoder_attention_mask, use_cache):
            return super().forward(hidden + hidden.mean(dim=1, keepdim=True))

    parts = torch.nn.ModuleList([Layer(student.DIM, student.DIM)]), torch.nn.LayerNorm(student.DIM)
    words = (*parts, torch.randn(5, student.DIM)) if decoder else None
    head = student.build_head(student.DIM, 1, 0.0, words=words, title=True).eval()
    head.usual.normal_()
    frames, empty = torch.randn(4, 20, student.DIM), torch.zeros(4, 20, dtype=torch.bool)
    name = torch.randn(4, student.DIM)[[0, 0, 1, 2]]
    seats = torch.tensor([0, 0, 1, -1]), torch.tensor([0, 1, 5, 0]), 2

    def song(name):
        told = head(frames, empty, name)
        return told[0], head.whole(*told, *seats, name)

    before, joined = song(name)
    assert torch.allclose(before, song(name * 0)[0]) and torch.allclose(joined, song(name * 0)[1])
    assert torch.allclose(joined, student.join_windows(before, head(frames, empty, name)[1], seats[0], 2), atol=1e-6)
    joined[:, 0].sum().backward()
    assert head.guess[4].weight.grad.abs().sum() > 0 and head.hint[1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        head.hint[1].weight.normal_(std=0.1)
        head.guess[4].weight.normal_(std=0.1)
    other = song(name * torch.tensor([1.0, 1.0, 0.0, 1.0])[:, None])
    assert torch.allclose(other[0][:2], song(name)[0][:2]) and not torch.allclose(other[0][2], song(name)[0][2], atol=1e-3)
    assert torch.allclose(other[1][0], song(name)[1][0]) and not torch.allclose(other[1][1], song(name)[1][1], atol=1e-3)
    with torch.no_grad():
        head.hint[1].weight.zero_()
    assert not torch.allclose(song(name)[1], song(name * 0)[1], atol=1e-3)


def songs_table(path, rows):
    db = sqlite3.connect(path)
    db.execute('CREATE TABLE songs (id TEXT, path TEXT, title TEXT, artists TEXT, lyrics TEXT, vector BLOB)')
    db.executemany('INSERT INTO songs VALUES (?, ?, ?, ?, ?, ?)', [
        (item, item + ending, title, json.dumps(artists), None if lines is None else json.dumps(lines),
         None if vector is None else vector.astype(np.float32).tobytes())
        for item, ending, title, artists, lines, vector in rows
    ])
    db.commit()
    db.close()
    return str(path)


def artist_of(student, split):
    return next(name for name in map('artist {}'.format, range(99)) if student.split_of(student.artist_key(name)) == split)


def test_the_songs_are_read_from_one_plain_table(student, tmp_path):
    vector, singer = np.full(student.DIM, 2.0), artist_of(student, 'train')
    source = songs_table(tmp_path / 'songs.sqlite3', [
        ('b', '.flac', 'One, Two', [singer, artist_of(student, 'test')], [[1.5, 'words']], vector),
        ('a', '.MP3', None, [], [], None), ('c', '.txt', 'x', [singer], None, vector), ('d', '.ogg', 'x', [singer], None, vector),
    ])
    songs, vectors = student.load_songs(source)
    assert [song['item_id'] for song in songs] == ['b', 'a', 'd']
    assert [song['lines'] for song in songs] == [[[1.5, 'words']], [], None]
    assert [song['has_lyrics'] for song in songs] == [True, False, True]
    assert [(song['split'], song['one_split']) for song in songs] == [('train', False), (None, False), ('train', True)]
    assert songs[0]['title'] == 'one two' and songs[1]['title'] == ''
    assert np.linalg.norm(vectors, axis=1).tolist() == pytest.approx([1, 0, 1])
    with pytest.raises(sqlite3.OperationalError):
        student.load_songs(str(tmp_path / 'missing.sqlite3'))
    assert not (tmp_path / 'missing.sqlite3').exists()


def test_the_plan_and_the_titles_need_only_that_table(student, tmp_path, monkeypatch):
    from lyrics import gte_onnx

    rng, sung = np.random.default_rng(0), [[2.0, 'some words that are sung in this window'], [5.0, 'and some more of them']]
    singer, kept_out = artist_of(student, 'train'), artist_of(student, 'test')
    made = rng.normal(size=(12, student.DIM))
    source = songs_table(tmp_path / 'songs.sqlite3', [
        *((f's{n}', '.flac', f'name {n}', [singer], sung, made[n]) for n in range(10)),
        ('quiet', '.flac', 'calm', [singer], [], None), ('unknown', '.flac', 'x', [singer], None, made[10]),
        ('copy', '.flac', 'other name', [singer], sung, made[11]), ('test', '.flac', 'Held (Live)', [kept_out], sung, made[11]),
        ('calm', '.flac', 'calm', [kept_out], [], None),
    ])
    (tmp_path / 'held.txt').write_text('test\n')
    monkeypatch.setattr(student, 'use_repo_models', lambda: None)
    monkeypatch.setattr(gte_onnx, 'embed_text', lambda text: np.full(student.DIM, float(len(text))))
    args = types.SimpleNamespace(source=source, held=str(tmp_path / 'held.txt'), cache=str(tmp_path / 'work'), more='',
                                 held_quiet=5, block=4, bank=8, seed=0)
    student.plan(args)
    names, count = student.block_names(args.cache, 99)
    planned = [song for name in names for song in student.read_block(args.cache, name)]
    assert (len(names), count) == (3, 10)
    assert sorted(song['item_id'] for song in planned) == sorted([f's{n}' for n in range(10)] + ['quiet'])
    assert planned[0]['path'].endswith('.flac') and 'some more' in planned[0]['texts'][0]
    assert [song['item_id'] for song in student.read_block(args.cache, 'held')] == ['test', 'calm']
    with np.load(tmp_path / 'work' / 'shared.npz') as shared:
        assert shared['bank'].shape == (8, student.DIM) and shared['queries'].shape[1] == student.DIM
        assert np.linalg.norm(shared['bank'], axis=1).tolist() == pytest.approx([1] * 8)
    student.titles(args)
    with np.load(tmp_path / 'work' / 'titles.npz') as stored:
        told = dict(zip(stored['item_id'].tolist(), stored['vectors'][:, 0].tolist()))
    assert len(told) == 13 and told['test'] == len('Held') and told['s3'] == len('name 3')


def test_only_songs_far_from_the_held_out_lyrics_are_kept(student, vectors):
    truth, bank = vectors
    close = student.unit(truth[:3] + 0.001)
    assert student.far_from(np.concatenate([bank[:20], close]), truth).tolist() == [True] * 20 + [False] * 3


def test_blocks_are_taken_in_order_until_the_songs_are_enough(student, tmp_path):
    (tmp_path / 'blocks').mkdir()
    for number in range(3):
        songs = [{'item_id': f'{number}{i}', 'texts': ['x'] if i < 4 else None} for i in range(5)]
        student.write_block(str(tmp_path), f'train_{number:04d}', songs)
    student.write_block(str(tmp_path), 'held', [])
    assert student.block_names(str(tmp_path), 6) == (['train_0000', 'train_0001'], 8)


def test_more_songs_never_share_an_artist_with_the_held_out_songs(student, tmp_path):
    def song(split, *artists, one_split=True):
        return {'split': split, 'artists': list(artists), 'one_split': one_split}

    taken = {'held'}
    assert student.may_train(song('train', 'a'), taken, False) and student.may_train(song('train', 'a'), taken, True)
    assert not student.may_train(song('test', 'b'), taken, False)
    assert student.may_train(song('test', 'b'), taken, True)
    assert student.may_train(song('train', 'a', 'b', one_split=False), taken, True)
    assert not student.may_train(song('test', 'held'), taken, True)
    assert not student.may_train(song('train', 'a', 'held', one_split=False), taken, True)
    assert not student.may_train(song(None), taken, True)
    (tmp_path / 'blocks').mkdir()
    student.write_block(str(tmp_path), 'held', [{'item_id': 'h'}])
    for number in range(2):
        student.write_block(str(tmp_path), f'train_{number:04d}', [{'item_id': f's{number}', 'texts': ['x']}])
    assert student.blocks_so_far(str(tmp_path)) == (2, {'s0', 's1'})


def test_only_the_needed_part_of_a_song_is_read(student):
    numbers = (44100 << 44) | (1 << 41) | (15 << 36) | (44100 * 400)
    head = b'fLaC' + b'\x00\x00\x00\x22' + bytes(10) + numbers.to_bytes(8, 'big') + bytes(16)
    head += b'\x86' + (1000).to_bytes(3, 'big') + bytes(1000)
    size = len(head) + 10_000_000
    assert abs(student.bytes_needed(head, size, 100) - len(head) - 2_875_000) <= 1
    assert student.bytes_needed(head, size, 400) == size
    assert student.bytes_needed(head[:600], size, 100) == student.bytes_needed(head, size, 100)
    assert student.bytes_needed(head[:44], size, 100) == size
    assert student.bytes_needed(b'ID3' + head, size, 100) == size


def test_stored_frames_come_back_almost_the_same(student):
    torch = pytest.importorskip('torch')
    frames = torch.randn(3, 20, student.DIM, generator=torch.Generator().manual_seed(0)) * 5
    packed, scale = student.pack(frames)
    assert packed.dtype == torch.uint8 and packed.shape == (3, 20, student.DIM // 2)
    assert ((student.unpack(packed, scale) - frames).abs() <= scale[:, None] * 0.501).all()


def test_likeness_is_zero_for_random_songs_and_full_for_the_right_ones(student, vectors):
    truth, bank = vectors
    noise = np.random.default_rng(3).normal(size=truth.shape)
    row = [student.judge(student.unit(truth + share * noise), truth, bank)['likeness'] for share in (0.0, 0.1, 100.0)]
    assert row[0] == pytest.approx(1.0) and 0.3 < row[1] < 1.0 and abs(row[2]) < 0.1


def test_a_whole_song_batch_takes_every_window_of_the_picked_songs(student):
    song = np.array([0, 0, 0, 1, 1, 2, 2, 3, -1, -1])
    goal = np.array([5, -1, 6, 7, 8, 9, -1, -1, -1, -1])
    chosen, picked = student.whole_songs(song, goal, 2, 3, np.random.default_rng(0), np.zeros(len(song), bool))
    assert len(set(picked)) == 2 and 3 not in picked
    taken = chosen[song[chosen] >= 0]
    assert sorted(taken) == [n for n in range(len(song)) if song[n] in picked]
    worded = goal[chosen] >= 0
    assert worded.any() and not worded[worded.sum():].any()
    assert (song[chosen] == -1).sum() == 3


def test_moved_windows_bring_their_own_lyrics_and_replace_the_usual_ones(student):
    torch = pytest.importorskip('torch')
    rng = np.random.default_rng(0)

    def words(*sung):
        told = np.zeros((3, student.MAX_WINDOWS, student.DIM), np.float16)
        for place in sung:
            told[place] = rng.normal(size=student.DIM)
        return told

    def block(told, unsure):
        return student.add_moved_cut({
            'row': np.array([0, 0, 0, 1, 1, 2, 2]), 'window': np.array([0, 1, 2, 0, 3, 0, 1]),
            'song': np.array([4, 4, 4, 5, 5, -1, -1]), 'place': np.array([0, 1, 2, 3, 4, -1, -1]),
            'told': {'vectors': told, 'unsure': unsure},
        })

    sure, unsure = np.zeros((3, student.MAX_WINDOWS), bool), np.zeros((3, student.MAX_WINDOWS), bool)
    unsure[0, 1] = True
    told = [words((0, 0), (0, 1)), words((0, 0))]
    blocks = [block(told[0], sure), block(told[1], unsure)]
    assert blocks[0]['left'].tolist() == [0, 1, 2, 3, 4, 5, 6, 0, 1, 5] and blocks[0]['right'][7:].tolist() == [1, 2, 6]
    assert blocks[1]['left'][7:].tolist() == [0, 5]
    owner, goal, song, window, left, right, extra = student.gather_blocks(blocks, 5)
    assert goal.tolist() == [0, 1, 2, 3, 4, -1, -1, 5, 6, -1, 0, 1, 2, 3, 4, -1, -1, 7, -1]
    aims, middle = student.centred(rng.normal(size=(5, student.DIM)).astype(np.float16), torch.device('cpu'))
    wanted = student.lyrics_of(np.array([6, 2, 7]), aims, extra, middle)
    right_ones = [torch.from_numpy(told[0][0, 1]).float() - middle, aims[2].float(), torch.from_numpy(told[1][0, 0]).float() - middle]
    assert torch.allclose(wanted, torch.nn.functional.normalize(torch.stack(right_ones), dim=1), atol=1e-3)
    usual, moved = np.arange(7), left != right
    seen = set()
    for _ in range(20):
        chosen, picked = student.whole_songs(song[:10], goal[:10], 2, 2, rng, moved[:10], 0.5)
        mine = [n for n in chosen if song[n] == 4]
        assert mine in ([0, 1, 2], [7, 8]) and set(picked) == {4, 5} and {3, 4} <= set(chosen)
        seen.add(tuple(mine))
    assert len(seen) == 2 and set(usual) >= set(student.whole_songs(song[:10], goal[:10], 2, 0, rng, moved[:10])[0][:5])


def test_a_moved_window_is_the_end_of_one_and_the_start_of_the_next(student):
    torch = pytest.importorskip('torch')
    frames = torch.randn(3, 20, student.DIM, generator=torch.Generator().manual_seed(0))
    packed, scale = student.pack(frames)
    block = {'frames': packed.numpy(), 'scale': scale.numpy(), 'used': np.array([20, 20, 6]),
             'title': np.arange(3, dtype=np.float16)[:, None]}
    owner, left, right = np.zeros(4, int), np.array([1, 0, 1, 2]), np.array([1, 1, 2, 2])
    heard, empty, title = student.collate_cuts([block], owner, left, right, torch.device('cpu'))
    plain = student.unpack(packed, scale)
    assert torch.equal(heard[0], plain[1]) and torch.equal(heard[3], plain[2]) and title[:, 0].tolist() == [1, 0, 1, 2]
    assert torch.equal(heard[1], torch.cat([plain[0, 10:], plain[1, :10]]))
    assert torch.equal(heard[2], torch.cat([plain[1, 10:], plain[2, :10]]))
    assert empty.sum(dim=1).tolist() == [0, 0, 4, 14] and empty[2, 16:].all()


def test_half_of_the_windows_get_a_small_random_noise(student):
    torch = pytest.importorskip('torch')
    torch.manual_seed(0)
    frames = torch.randn(200, 50, 2) * torch.tensor([1.0, 10.0])
    added = (student.roughen(frames, 0.4) - frames).std(dim=1) / frames.std(dim=1)
    noisy = added[added[:, 0] > 0]
    assert 80 < len(noisy) < 120 and noisy.min() > 0.02 and 0.3 < noisy.max() < 0.55
    assert 0.15 < noisy[:, 0].mean() < 0.3 and 0.15 < noisy[:, 1].mean() < 0.3


def test_a_window_with_a_few_words_is_marked_as_unsure(student):
    made = student.embed_windows([['x' * 60, 'few', ''], ()], lambda text: np.ones(student.DIM))
    assert made['unsure'].sum() == 1 and made['unsure'][0, 1]
    assert made['vectors'].any(axis=2).sum() == 1 and made['vectors'][0, 0].all()


def test_windows_of_a_song_are_joined_by_how_sure_the_singing_is(student):
    torch = pytest.importorskip('torch')
    vector = torch.eye(4)
    gate = torch.tensor([10.0, -10.0, 0.0, 10.0])
    joined = student.join_windows(vector, gate, torch.tensor([0, 0, 1, -1]), 2)
    assert joined[0, 0] > 0.999 and joined[0, 1] < 0.001
    assert joined[1].tolist() == pytest.approx([0, 0, 1, 0])


def test_mixed_windows_keep_the_share_of_their_lyrics(student):
    torch = pytest.importorskip('torch')
    torch.manual_seed(1)
    frames, empty = torch.randn(5, 6, 8), torch.zeros(5, 6, dtype=torch.bool)
    wanted = torch.nn.functional.normalize(torch.randn(4, 16), dim=1)
    same = student.mix_up(frames, empty, wanted, 1.0)
    assert torch.allclose(same[0], frames) and torch.allclose(same[2], wanted)
    mixed, silent, goal = student.mix_up(frames, empty, wanted, 0.9)
    assert mixed.shape == frames.shape and silent.equal(empty) and mixed[4].equal(frames[4])
    assert torch.allclose(goal.norm(dim=1), torch.ones(4)) and ((goal * wanted).sum(1) > 0.9).all()


def test_the_loss_prefers_the_right_lyrics_and_forgives_copies(student):
    torch = pytest.importorskip('torch')
    torch.manual_seed(0)
    pool = torch.nn.functional.normalize(torch.randn(200, 32), dim=1)
    wanted, heat = pool[:6].clone(), torch.tensor(1 / 0.07)
    right = student.lyrics_loss(wanted, wanted, pool, heat, 500, 0.5)
    wrong = student.lyrics_loss(wanted.roll(1, 0), wanted, pool, heat, 500, 0.5)
    copies = student.lyrics_loss(wanted, wanted, pool[:6], heat, 500, 0.5)
    assert right[0].item() == pytest.approx(1) and right[1] < 0.1 < 1 < wrong[1]
    assert copies[1] < 0.1


def test_the_neighbour_loss_wants_the_same_closest_songs(student):
    torch = pytest.importorskip('torch')
    torch.manual_seed(0)
    pool = torch.nn.functional.normalize(torch.randn(300, 16), dim=-1)
    wanted = pool[:8]
    tilted = torch.nn.functional.normalize(wanted + 0.2 * torch.randn(8, 16), dim=-1).requires_grad_()
    same, near, wrong = (student.neighbour_loss(vector, wanted, pool.half()) for vector in (wanted, tilted, wanted.roll(1, 0)))
    assert abs(same.item()) < 1e-4 < near.item() < wrong.item()
    near.backward()
    better = torch.nn.functional.normalize(tilted - 0.01 * tilted.grad, dim=-1)
    assert student.neighbour_loss(better, wanted, pool.half()) < near


def test_the_head_reads_frames_side_by_side_and_skips_the_empty_ones(student):
    torch = pytest.importorskip('torch')
    head = student.build_head(64, 1, 0.0, stack=2).eval()
    frames, empty = torch.randn(3, 20, student.DIM), torch.zeros(3, 20, dtype=torch.bool)
    empty[1, 10:] = True
    vector, gate, heard = head(frames, empty)
    assert vector.shape == (3, student.DIM) and gate.shape == (3,) and heard.shape == (3, student.QUESTIONS, 64)
    frames[1, 10:] = 5.0
    assert torch.allclose(head(frames, empty)[0], vector, atol=1e-5)


def test_the_joiner_starts_as_the_average_and_learns_the_order_of_the_windows(student):
    torch = pytest.importorskip('torch')
    torch.manual_seed(0)
    head = student.build_head(64, 0, 0.0, join=1).eval()
    vector, gate, heard = head(torch.randn(4, 20, student.DIM), torch.zeros(4, 20, dtype=torch.bool))
    member, window = torch.tensor([0, 0, 1, -1]), torch.tensor([0, 1, 5, 0])
    first = head.whole(vector, gate, heard, member, window, 3)
    assert torch.allclose(first, student.join_windows(vector, gate, member, 3), atol=1e-6)
    torch.nn.init.normal_(head.finish[1].weight)
    joined = head.whole(vector, gate, heard, member, window, 3)
    turned = head.whole(vector, gate, heard, member, window[[1, 0, 2, 3]], 3)
    assert not torch.allclose(joined[0], turned[0], atol=1e-3) and torch.allclose(joined[1], turned[1], atol=1e-6)


def test_the_frozen_reader_sees_the_sung_windows_in_order(student):
    torch = pytest.importorskip('torch')
    torch.manual_seed(0)
    seen = {}

    class Reader(torch.nn.Module):
        def forward(self, inputs_embeds, attention_mask, position_ids):
            seen.update(words=inputs_embeds, real=attention_mask, place=position_ids)
            return types.SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(dim=1).flip(1))

    head = student.build_head(64, 0, 0.0, stack=2, reader=(Reader(), torch.randn(2, student.DIM))).eval()
    vector, gate, heard = head(torch.randn(3, 64, student.DIM), torch.zeros(3, 64, dtype=torch.bool))
    assert heard.shape == (3, 4, 64) and not any('reader' in name for name in head.state_dict())
    joined = head.whole(vector, torch.tensor([3.0, -3.0, 3.0]), heard, torch.tensor([0, 0, 1]), torch.tensor([0, 1, 5]), 2)
    assert joined.shape == (2, student.DIM) and torch.allclose(joined.norm(dim=1), torch.ones(2))
    assert seen['real'].sum(dim=1).tolist() == [6, 6] and seen['words'].shape == (2, 34, student.DIM)
    assert seen['place'][1, 21:25].tolist() == [1, 2, 3, 4] and seen['place'][1, -1] == 5


def test_the_decoder_layers_fill_the_word_places_in_one_pass(student):
    torch = pytest.importorskip('torch')
    torch.manual_seed(0)

    class Layer(torch.nn.Linear):
        def forward(self, hidden, mask, frames, encoder_attention_mask, use_cache):
            assert mask is None and not use_cache and encoder_attention_mask.shape == (3, 1, 1, 20)
            heard = encoder_attention_mask[:, 0, 0, :, None]
            return super().forward(hidden + (frames * heard).sum(dim=1, keepdim=True) / heard.sum(dim=1, keepdim=True))

    parts = torch.nn.ModuleList([Layer(student.DIM, student.DIM) for _ in range(2)]), torch.nn.LayerNorm(student.DIM)
    head = student.build_head(student.DIM, 2, 0.0, words=(*parts, torch.randn(5, student.DIM)))
    frames, empty = torch.randn(3, 20, student.DIM), torch.zeros(3, 20, dtype=torch.bool)
    empty[1, 10:] = True
    vector = head.eval()(frames, empty)[0]
    frames[1, 10:] = 5.0
    assert torch.allclose(head(frames, empty)[0], vector, atol=1e-5)
    head.train()(frames, empty)[0].sum().backward()
    assert head.words[0].weight.grad.abs().sum() > 0 and head.slots.grad.abs().sum() > 0


def test_the_gateway_starts_as_the_frozen_student_and_weighs_each_number_of_the_other(student, tmp_path):
    torch = pytest.importorskip('torch')
    torch.manual_seed(0)
    first, second = student.build_head(64, 1, 0.5), student.build_head(64, 1, 0.5, join=1)
    kept = {'head': first.state_dict(), 'width': 64, 'layers': 1, 'stack': 1, 'join': 0}
    torch.save(kept, tmp_path / 'student_pieces.pt')
    torch.save({**kept, 'join': 1}, tmp_path / 'student_joined.pt')
    second.load_state_dict({**second.state_dict(), **first.state_dict()})
    pair = student.build_pair(student.frozen_student(str(tmp_path), 'pieces'), second)
    with pytest.raises(SystemExit):
        student.frozen_student(str(tmp_path), 'joined')
    frames, empty = torch.randn(4, 20, student.DIM), torch.zeros(4, 20, dtype=torch.bool)
    member, window = torch.tensor([0, 0, 1, -1]), torch.tensor([0, 1, 5, 0])
    alone = student.join_windows(*first.eval()(frames, empty)[:2], member, 2)
    assert torch.allclose(pair.eval().whole(*pair(frames, empty), member, window, 2), alone, atol=1e-5)
    pair.train()
    assert not pair.first.training and pair.second.training
    pair.whole(*pair(frames, empty), member, window, 2)[:, 0].sum().backward()
    assert all(value.grad is None for value in pair.first.parameters())
    assert pair.gateway.grad.abs().sum() > 0 and pair.second.leave[4].weight.grad.abs().sum() > 0
    with torch.no_grad():
        pair.eval().second.leave[4].weight.neg_()
        pair.gateway.copy_(torch.where(torch.arange(student.DIM) < 100, 50.0, -50.0))
    outputs = pair(frames, empty)
    mixed, other = pair.mixed(*outputs, member, window, 2)
    assert torch.equal(mixed, pair.whole(*outputs, member, window, 2))
    assert torch.equal(other, pair.second.whole(*outputs[:3], member, window, 2))
    for numbers, source in ((slice(0, 100), alone + other), (slice(100, None), alone)):
        assert torch.nn.functional.cosine_similarity(mixed[:, numbers], source[:, numbers]).min() > 0.999
    known, weights = student.trained_part(pair.state_dict())
    later = student.build_head(64, 1, 0.5, join=1)
    later.load_state_dict(known)
    again = student.build_pair(student.frozen_student(str(tmp_path), 'pieces'), later, weights).eval()
    assert torch.allclose(again.whole(*again(frames, empty), member, window, 2), mixed, atol=1e-6)
    assert student.trained_part(first.state_dict())[1] is None


def test_the_students_can_change_place_and_the_other_one_learns(student):
    torch = pytest.importorskip('torch')
    torch.manual_seed(0)
    parts = [student.build_head(64, 1, 0.0), student.build_head(64, 1, 0.0, title=True)]
    pair = student.build_pair(*parts, torch.randn(student.DIM)).train()
    state = pair.state_dict()
    assert not any('frozen' in name for name in state)
    frames, empty, name = torch.randn(4, 20, student.DIM), torch.zeros(4, 20, dtype=torch.bool), torch.randn(4, student.DIM)
    seats = torch.tensor([0, 0, 1, -1]), torch.tensor([0, 1, 5, 0]), 2, name
    before, other = pair.mixed(*pair(frames, empty, name), *seats)
    fresh = [student.build_head(64, 1, 0.0), student.build_head(64, 1, 0.0, title=True)]
    fresh[0].load_state_dict(student.part_of(state, 'first'))
    fresh[1].load_state_dict(student.trained_part(state)[0])
    turned = student.build_pair(*fresh, student.trained_part(state)[1], True).train()
    assert turned.first.training and not turned.second.training
    told = turned(frames, empty, name)
    after, alone = turned.mixed(*told, *seats)
    assert torch.allclose(after, before, atol=1e-6) and not torch.allclose(alone, other, atol=1e-3)
    assert torch.allclose(alone, student.join_windows(*told[3:], seats[0], 2))
    after[:, 0].sum().backward()
    assert all(value.grad is None for value in turned.second.parameters())
    assert turned.gateway.grad.abs().sum() > 0 and turned.first.leave[4].weight.grad.abs().sum() > 0
    with torch.no_grad():
        assert not turned(frames, empty, name)[3].requires_grad


def test_a_stopped_training_goes_on_as_if_it_never_stopped(student, tmp_path):
    torch = pytest.importorskip('torch')
    frames, goal, path = torch.randn(64, 8), torch.randn(64, 4), str(tmp_path / 'half.part')

    def fresh():
        torch.manual_seed(0)
        model, warmth = torch.nn.Linear(8, 4), torch.nn.Parameter(torch.tensor(1.0))
        optimiser = torch.optim.AdamW([*model.parameters(), warmth], lr=1e-2)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 1e-2, total_steps=20)
        return warmth, {'model': model, 'optimiser': optimiser, 'schedule': schedule}

    def steps(warmth, parts, count):
        for _ in range(count):
            parts['optimiser'].zero_grad()
            ((parts['model'](frames) * warmth - goal) ** 2).mean().backward()
            parts['optimiser'].step()
            parts['schedule'].step()

    warmth, straight = fresh()
    assert student.take_state(path, warmth, straight, {'lr': 1}) == (0, None)
    steps(warmth, straight, 12)
    student.keep_state(path, 12, (0.5, 10, {}), warmth, straight, {'lr': 1})
    steps(warmth, straight, 8)
    again, stopped = fresh()
    assert student.take_state(path, again, stopped, {'lr': 2}) == (0, None)
    assert student.take_state(path, again, stopped, {'lr': 1}) == (12, (0.5, 10, {}))
    steps(again, stopped, 8)
    assert torch.allclose(straight['model'].weight, stopped['model'].weight) and torch.allclose(warmth, again)


def test_help_needs_no_model_library():
    code = (
        "import sys, runpy; sys.modules.update({name: None for name in ('torch', 'onnxruntime')}); "
        f"sys.argv = ['x', 'train', '--help']; runpy.run_path({_SCRIPT!r}, run_name='__main__')"
    )
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert '--epochs' in done.stdout
