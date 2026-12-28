# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Train a small head that turns Whisper encoder frames into the GTE lyrics vector.

Research tool, not used by the app; run_training.sh has the runs and the options
of the released model. The student keeps the frozen Whisper encoder, drops the
decoder and predicts the lyrics vector straight from the audio, 30 seconds at a
time. A song is the average of its windows, weighted by how sure the head is that
somebody sings there.

Main Features:
* --source is an SQLite file with one table, songs: id, path (audio file), title,
  artists (JSON list, main one first), lyrics (JSON list of [second, words], empty
  for an instrumental, NULL when unknown) and vector (768 float32 of the whole
  lyrics, NULL without lyrics).
* plan: picks the songs, cuts their lyrics in windows and writes shared.npz, the
  songs and typed searches of the scores. words: embeds the words of each window
  with GTE. listen: runs the Whisper encoder once and keeps its frames, averaged
  and stored in half a byte. The last two continue where they stopped.
* train: fits the head. Blocks are read from disk, so the memory does not grow.
* train --decoder starts from the Whisper decoder layers, which read all the words
  of a window in one pass, so nothing is transcribed.
* Artists never cross between train, validation and test, training songs with the
  lyrics of a held-out song are dropped, validation songs choose the best step.
* Scores count what a listener sees, not the cosine: the place of the right
  lyrics among other songs, how many of the ten closest songs stay the same, how
  close its ten really are (0% random, 100% the right ten), and how well typed
  searches agree.
* train --tune NAME --whole 1 continues from a trained head and also compares the
  joined windows of a song with its whole vector (whole.npz). --join adds a few
  layers that read the windows in order instead of averaging them; --reader lets
  the frozen GTE model do it, from pseudo words the head writes. --neighbours
  teaches which other songs are close.
* --first keeps a trained head frozen, a gateway mixes it with the new one;
  --turn then freezes the new one instead.
* titles, train --titles: the head also knows the song title.
* --cuts moves the windows by 15 seconds, --noise blurs what the head hears.
* Every folder in compare/ holds the vectors of another method, one file a song;
  train scores it next to the student on the same songs.
"""

from __future__ import annotations

import argparse
import collections
import functools
import io
import json
import logging
import os
import re
import sqlite3
import sys
import threading
import time
import unicodedata
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, _REPO_ROOT)

DIM = 768
SAMPLE_RATE = 16000
WINDOW_SECONDS = 30
MOVED_SECONDS = 15
WINDOW_SAMPLES = WINDOW_SECONDS * SAMPLE_RATE
MAX_WINDOWS = 8
ENCODER_HOP = 320
LINE_SECONDS = 6
MIN_CHARS = 40
QUIET_WINDOWS = 3
QUESTIONS = 8
FRAMES_A_WORD = 8
HEAD_BYTES = 1 << 20
READABLE = ('.flac', '.mp3', '.ogg', '.opus', '.wav')
SAME_LYRICS = 0.98
NEAR_LYRICS = 0.95
NEAR_HEAT = 25.0
NEAR_POOL = 32768
GATEWAY_START = -3.0
GATEWAY_LR = 1e-2
TITLE_HIDDEN = 0.1
TITLE_EXTRA = (
    r'remaster|live|version|feat|ft\.|with |mix|edit|mono|stereo|demo|bonus|acoustic|instrumental|karaoke|explicit|deluxe'
    r'|single|album|take \d'
)
MODEL_PATHS = {
    'LYRICS_GTE_ONNX_PATH': 'gte-multilingual-base-int8.onnx',
    'LYRICS_GTE_TOKENIZER_DIR': 'gte-multilingual-base',
}
PRIVATE_SETTINGS = ('songs', 'cache', 'decoder', 'reader')


def use_repo_models() -> None:
    for name, leaf in MODEL_PATHS.items():
        os.environ.setdefault(name, os.path.join(_REPO_ROOT, 'model', leaf))
    logging.disable(logging.CRITICAL)


def unit(vectors):
    return vectors / (np.linalg.norm(vectors, axis=-1, keepdims=True) + 1e-9)


def split_of(artist_key: int) -> str:
    bucket = artist_key % 10
    if bucket < 2:
        return 'test'
    return 'validation' if bucket == 2 else 'train'


def artist_key(artist: str) -> int:
    return zlib.crc32(artist.strip().lower().encode('utf-8'))


def cut_windows(audio):
    pieces = [audio[i : i + WINDOW_SAMPLES] for i in range(0, len(audio), WINDOW_SAMPLES)][:MAX_WINDOWS]
    return [piece for number, piece in enumerate(pieces) if number == 0 or len(piece) >= 5 * SAMPLE_RATE]


def window_texts(lines, count: int = MAX_WINDOWS, offset: int = 0):
    texts = [[] for _ in range(count)]
    for number, (start, words) in enumerate(lines):
        after = lines[number + 1][0] if number + 1 < len(lines) else start + LINE_SECONDS
        place = int((start + min(after - start, LINE_SECONDS) / 2 - offset) // WINDOW_SECONDS)
        if words and 0 <= place < count:
            texts[place].append(words)
    return ['\n'.join(rows) for rows in texts]


def judge(vectors, truth, bank):
    truth_scores, scores = truth @ bank.T, vectors @ bank.T
    same = truth_scores > SAME_LYRICS
    own = (vectors * truth).sum(axis=1)
    truth_scores[same] = scores[same] = -2.0
    place = (scores > own[:, None]).sum(axis=1)
    wanted = np.argpartition(-truth_scores, 10, axis=1)[:, :10]
    found = np.argpartition(-scores, 10, axis=1)[:, :10]
    chance = np.where(same, 0, truth_scores).sum() / (~same).sum()
    best, reached = (np.take_along_axis(truth_scores, ten, axis=1).mean() for ten in (wanted, found))
    kept = [len(set(a) & set(b)) / 10 for a, b in zip(wanted.tolist(), found.tolist())]
    return {
        'songs': len(truth),
        'cosine': float(own.mean()),
        'median_place': float(np.median(place) + 1),
        'in_first_10': float((place < 10).mean()),
        'in_first_1_percent': float((place < len(bank) / 100).mean()),
        'same_top_10': float(np.mean(kept)),
        'likeness': float((reached - chance) / (best - chance)),
    }


def typed_search_agreement(vectors, truth, queries, share: float = 0.1) -> float:
    count = max(1, int(round(len(truth) * share)))
    wanted = np.argsort(-(queries @ truth.T), axis=1)[:, :count]
    found = np.argsort(-(queries @ vectors.T), axis=1)[:, :count]
    return float(np.mean([len(set(a) & set(b)) / count for a, b in zip(wanted.tolist(), found.tolist())]))


def open_source(path: str):
    return closing(sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True))


def plain(text) -> str:
    text = ''.join(c for c in unicodedata.normalize('NFKD', text or '') if not unicodedata.combining(c)).lower()
    return ' '.join(re.sub(r'[\W_]+', ' ', re.sub("['\u2019]", '', text)).split())


def bare_title(title) -> str:
    extra = re.compile(TITLE_EXTRA, re.IGNORECASE)
    title = re.sub(r'[(\[]([^)\]]*)[)\]]', lambda part: ' ' if extra.search(part[1]) else part[0], title or '')
    pieces = re.split(r'\s+-\s+', title)
    while len(pieces) > 1 and extra.search(pieces[-1]):
        pieces.pop()
    return ' '.join(' - '.join(pieces).split())


def titles(args) -> None:
    use_repo_models()
    from lyrics.gte_onnx import embed_text

    items = sorted({song['item_id'] for name in ['held', *block_names(args.cache, sys.maxsize)[0]]
                    for song in read_block(args.cache, name)})
    wanted = set(items)
    with open_source(args.source) as db:
        named = {item: bare_title(title) for item, title in db.execute('SELECT id, title FROM songs') if item in wanted}
    said = {title: embed_text(title) for title in sorted(set(named.values())) if title}
    items = [item for item in items if said.get(named.get(item)) is not None]
    save_whole(os.path.join(args.cache, 'titles.npz'), item_id=np.array(items),
               vectors=np.stack([said[named[item]] for item in items]).astype(np.float16))
    print(f'{len(items)} songs with a title', flush=True)


def load_songs(path: str):
    songs, vectors, silence = [], [], bytes(DIM * 4)
    with open_source(path) as db:
        for item_id, audio, title, artists, lyrics, vector in db.execute(
            'SELECT id, path, title, artists, lyrics, vector FROM songs ORDER BY rowid'
        ):
            if not audio.lower().endswith(READABLE):
                continue
            names = json.loads(artists)
            splits = [split_of(artist_key(name)) for name in names]
            songs.append(
                {
                    'item_id': item_id,
                    'path': audio,
                    'title': plain(title),
                    'artists': sorted({plain(name) for name in names}),
                    'split': splits[0] if splits else None,
                    'one_split': len(set(splits)) == 1,
                    'has_lyrics': vector is not None,
                    'lines': json.loads(lyrics) if lyrics else None,
                }
            )
            vectors.append(np.frombuffer(vector or silence, dtype=np.float32))
    return songs, unit(np.stack(vectors))


def far_from(vectors, held, batch: int = 4096):
    keep = [(vectors[i : i + batch] @ held.T).max(axis=1) < NEAR_LYRICS for i in range(0, len(vectors), batch)]
    return np.concatenate(keep)


def may_train(song, taken, more: bool) -> bool:
    if song['split'] == 'train' and song['one_split']:
        return True
    return more and bool(song['artists']) and not taken.intersection(song['artists'])


def blocks_so_far(cache: str):
    names = block_names(cache, sys.maxsize)[0]
    return len(names), {song['item_id'] for name in names for song in read_block(cache, name)}


def plan(args) -> None:
    use_repo_models()
    from lyrics.lyrics_transcriber import _sanitize_lyrics_text

    songs, vectors = load_songs(args.source)
    print(f'{len(songs)} songs have a readable file', flush=True)
    with open(args.held, encoding='utf-8') as handle:
        listed = set(handle.read().split())
    first, done = 0, set()
    if args.more:
        first, done = blocks_so_far(args.cache)
        done |= {song['item_id'] for song in read_block(args.cache, 'held')}
    held = [n for n, song in enumerate(songs) if song['item_id'] in listed and song['has_lyrics']]
    taken = {artist for n in held for artist in songs[n]['artists']}
    if any(songs[n]['split'] == 'train' for n in held):
        raise SystemExit('The held-out list contains training artists.')
    titles = {(songs[n]['title'], artist) for n in held for artist in songs[n]['artists']}
    free, order = far_from(vectors, vectors[held]), np.random.default_rng(args.seed).permutation(len(songs))
    sung, quiet, outcome = [], [], collections.Counter()
    for n in order:
        song, lines = songs[n], songs[n]['lines']
        if song['item_id'] in done:
            outcome['in the blocks already'] += 1
        elif lines is None:
            outcome['no timestamped lyrics'] += 1
        elif not may_train(song, taken, args.more):
            if not args.more and not lines and not song['has_lyrics'] and song['split'] in ('test', 'validation'):
                outcome['instrumental, held out'] += 1
                if outcome['instrumental, held out'] <= args.held_quiet:
                    held.append(n)
            else:
                outcome['artist held out'] += 1
        elif not lines:
            quiet.append(n)
        elif not song['has_lyrics'] or not free[n] or any((song['title'], a) in titles for a in song['artists']):
            outcome['same lyrics as a held-out song, or none stored'] += 1
        else:
            song['texts'] = [_sanitize_lyrics_text(text) for text in window_texts(lines)]
            song['moved'] = [_sanitize_lyrics_text(text) for text in window_texts(lines, MAX_WINDOWS - 1, MOVED_SECONDS)]
            if max(map(len, song['texts'])) >= MIN_CHARS:
                sung.append(n)
    quiet = quiet[: len(sung) // 10]
    print(f'{len(sung)} songs with words and {len(quiet)} instrumental ones to train on, {len(held)} held out, '
          f'left aside: {dict(outcome)}', flush=True)
    rows = [[n] + quiet[i // 10 : i // 10 + 1] * (i % 10 == 9) for i, n in enumerate(sung)]
    target = args.more or args.cache
    os.makedirs(os.path.join(target, 'blocks'), exist_ok=True)
    save_whole(os.path.join(target, 'whole.npz'), item_id=np.array([songs[n]['item_id'] for n in sung]),
               vectors=vectors[sung].astype(np.float16))
    if not args.more:
        np.save(os.path.join(args.cache, 'held_targets.npy'), vectors[held])
        write_block(args.cache, 'held', [songs[n] for n in held])
        write_shared(args.cache, vectors[[song['has_lyrics'] for song in songs]], args.bank, args.seed)
    for number, start in enumerate(range(0, len(rows), args.block), first):
        part = [songs[n] for pair in rows[start : start + args.block] for n in pair]
        write_block(target, f'train_{number:04d}', part)


def write_shared(cache: str, vectors, count: int, seed: int) -> None:
    from lyrics.gte_onnx import embed_text
    from lyrics.lyrics_transcriber import MUSIC_ANALYSIS_AXES

    path = os.path.join(cache, 'shared.npz')
    if os.path.exists(path):
        return
    typed = [text for axis in MUSIC_ANALYSIS_AXES.values() for text in axis['labels'].values()]
    bank = np.random.default_rng(seed).choice(vectors, min(count, len(vectors)), replace=False)
    save_whole(path, bank=bank, queries=np.stack([embed_text(text) for text in typed]))


def write_block(cache: str, name: str, songs) -> None:
    with open(os.path.join(cache, 'blocks', name + '.json'), 'w', encoding='utf-8') as handle:
        kept = ('item_id', 'path', 'split', 'has_lyrics', 'texts', 'moved')
        json.dump([{key: song.get(key) for key in kept} for song in songs], handle)


def read_block(cache: str, name: str):
    with open(os.path.join(cache, 'blocks', name + '.json'), encoding='utf-8') as handle:
        return json.load(handle)


def block_names(cache: str, songs: int):
    names = sorted(name[:-5] for name in os.listdir(os.path.join(cache, 'blocks')) if re.match(r'train_\d+\.json', name))
    chosen, count = [], 0
    for name in names:
        if count >= songs:
            break
        count += sum(bool(song['texts']) for song in read_block(cache, name))
        chosen.append(name)
    return chosen, count


def save_whole(path: str, **arrays) -> None:
    with open(path + '.part', 'wb') as handle:
        np.savez(handle, **arrays)
    os.replace(path + '.part', path)


def words(args) -> None:
    use_repo_models()
    from lyrics.gte_onnx import embed_text

    lane, lanes = (int(number) for number in args.lane.split('/'))
    names, started = block_names(args.cache, args.songs)[0], time.time()
    for name, key in ((name, key) for name in names[lane::lanes] for key in ('texts', 'moved')):
        path = os.path.join(args.cache, 'blocks', name + ('.words.npz' if key == 'texts' else '.moved.npz'))
        if os.path.exists(path):
            continue
        texts = [song.get(key) or () for song in read_block(args.cache, name)]
        save_whole(path, **embed_windows(texts, embed_text))
        print(f'words {name} {key} in {time.time() - started:.0f} s', flush=True)


def embed_windows(texts, embed_text):
    vectors = np.zeros((len(texts), MAX_WINDOWS, DIM), np.float16)
    unsure = np.zeros((len(texts), MAX_WINDOWS), bool)
    for number, song in enumerate(texts):
        for window, text in enumerate(song):
            unsure[number, window] = 0 < len(text) < MIN_CHARS
            if len(text) >= MIN_CHARS:
                vectors[number, window] = embed_text(text)
    return {'vectors': vectors, 'unsure': unsure}


def bytes_needed(start: bytes, size: int, seconds: int) -> int:
    if start[:4] != b'fLaC' or len(start) < 42:
        return size
    numbers = int.from_bytes(start[18:26], 'big')
    rate, frames, place, last = numbers >> 44, numbers & ((1 << 36) - 1), 4, False
    while not last and place + 4 <= len(start):
        last = bool(start[place] & 0x80)
        place += 4 + int.from_bytes(start[place + 1 : place + 4], 'big')
    if not last or not frames:
        return size
    return min(size, place + int((size - place) * min(1.0, 1.15 * seconds * rate / frames)) + 1)


def read_bytes(path: str, seconds: int) -> bytes:
    with open(path, 'rb') as source:
        data = source.read(HEAD_BYTES)
        return data + source.read(max(0, bytes_needed(data, os.path.getsize(path), seconds) - len(data)))


def read_clip(path: str, seconds: int, lock):
    import soundfile
    import soxr

    def decode(source):
        with soundfile.SoundFile(source) as opened:
            rate = opened.samplerate
            wanted = min(seconds * rate, opened.frames)
            return opened.read(seconds * rate, dtype='float32', always_2d=True), rate, wanted

    with lock:
        data = read_bytes(path, seconds)
    try:
        audio, rate, wanted = decode(io.BytesIO(data))
        whole = len(audio) >= wanted - rate
    except soundfile.LibsndfileError:
        whole = False
    if not whole:
        with lock:
            audio, rate, _ = decode(path)
    audio = audio @ np.full(audio.shape[1], 1 / audio.shape[1], np.float32)
    return audio if rate == SAMPLE_RATE else soxr.resample(audio, rate, SAMPLE_RATE, quality='HQ')


def wanted_windows(song, count: int, held: bool, locks):
    lock = locks[os.stat(song['path']).st_dev]
    pieces = list(enumerate(cut_windows(read_clip(song['path'], count * WINDOW_SECONDS, lock))))
    if held:
        return pieces
    if not song['texts']:
        return pieces[:QUIET_WINDOWS]
    return [(n, piece) for n, piece in pieces if not song['texts'][n] or len(song['texts'][n]) >= MIN_CHARS]


def in_order(work, items, workers: int):
    waiting, queue = collections.deque(), iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item in queue:
            waiting.append(pool.submit(work, item))
            if len(waiting) >= workers * 3:
                yield waiting.popleft()
        while waiting:
            yield waiting.popleft()


def pack(frames):
    import torch

    scale = frames.abs().amax(dim=1) / 7 + 1e-9
    steps = ((frames / scale[:, None]).round() + 8).to(torch.uint8)
    return steps[..., ::2] | (steps[..., 1::2] << 4), scale


def unpack(packed, scale):
    import torch

    return (torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).float() - 8) * scale[:, None]


def load_encoder(folder: str, pool: int, device):
    import torch
    from transformers import WhisperFeatureExtractor, WhisperModel

    whisper = WhisperModel.from_pretrained(folder, dtype=torch.float16, attn_implementation='sdpa')
    encoder = whisper.encoder.to(device).eval()
    filters = torch.from_numpy(np.asarray(WhisperFeatureExtractor().mel_filters, np.float32)).to(device).T
    hann = torch.hann_window(400, device=device)

    def encode(pieces):
        wave = np.stack([np.pad(piece, (0, WINDOW_SAMPLES - len(piece))) for piece in pieces]).astype(np.float32)
        with torch.inference_mode():
            power = torch.stft(torch.from_numpy(wave).to(device), 400, 160, window=hann, return_complex=True)
            mel = (filters @ (power[..., :-1].abs() ** 2)).clamp_min(1e-10).log10()
            mel = (torch.maximum(mel, mel.amax((1, 2), keepdim=True) - 8) + 4) / 4
            states = encoder(mel.half()).last_hidden_state.float()
            frames = states.reshape(len(pieces), -1, pool, DIM).mean(dim=2)
            packed, scale = pack(frames)
            return packed.cpu().numpy(), scale.cpu().numpy()

    return encode


def listen(args) -> None:
    import torch

    encode = load_encoder(args.encoder, args.pool, torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    for name in ['held'] + block_names(args.cache, args.songs)[0]:
        path = os.path.join(args.cache, 'blocks', name)
        if not os.path.exists(path + '.audio.npz'):
            listen_block(args, name, path, encode)


def listen_block(args, name: str, path: str, encode) -> None:
    held, locks = name == 'held', collections.defaultdict(threading.Lock)
    count = MAX_WINDOWS if held else args.windows
    songs, started, failed = read_block(args.cache, name), time.time(), collections.Counter()
    scales, rows, windows, used, waiting = [], [], [], [], []

    def flush(least: int) -> None:
        while len(waiting) >= least and waiting:
            batch = waiting[: args.batch]
            del waiting[: args.batch]
            made, scale = encode([piece for _, _, piece in batch])
            made.tofile(target)
            scales.append(scale)
            for row, window, piece in batch:
                rows.append(row)
                windows.append(window)
                used.append(int(np.ceil(len(piece) / ENCODER_HOP / args.pool)))

    with open(path + '.frames', 'wb') as target:
        for row, job in enumerate(in_order(lambda song: wanted_windows(song, count, held, locks), songs, args.workers)):
            try:
                waiting.extend((row, window, piece) for window, piece in job.result())
            except Exception as exc:
                failed[type(exc).__name__] += 1
            flush(args.batch)
        flush(1)
    if sum(failed.values()) > len(songs) // 5:
        raise SystemExit(f'{name}: too many files could not be read {dict(failed)}, is a disk missing?')
    save_whole(path + '.audio.npz', scale=np.concatenate(scales), row=rows, window=windows, used=used)
    print(f'listen {name}: {len(songs)} songs, {len(rows)} windows in {time.time() - started:.0f} s, '
          f'failed {dict(failed)}', flush=True)


def load_reader(folder: str, device):
    import torch
    from transformers import AutoModel

    reader = AutoModel.from_pretrained(
        folder, dtype=torch.bfloat16, attn_implementation='sdpa', use_kernels=False,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0
    ).to(device).requires_grad_(False)
    reader.gradient_checkpointing_enable({'use_reentrant': False})
    edges = reader.get_input_embeddings().weight[[0, 2]].float().clone()
    reader.set_input_embeddings(None)
    return reader, edges


def load_words(folder: str, layers: int, slots: int, dropout: float):
    import torch
    from transformers import WhisperModel

    decoder = WhisperModel.from_pretrained(
        folder, dtype=torch.float32, attn_implementation='sdpa', use_kernels=False, dropout=dropout
    ).decoder
    start = decoder.embed_positions.weight[:slots] + decoder.embed_tokens.weight.mean(dim=0)
    for layer in decoder.layers:
        layer.self_attn.is_causal = False
        layer.encoder_attn.k_proj.requires_grad_(False)
        layer.encoder_attn.v_proj.requires_grad_(False)
    return decoder.layers[:layers], decoder.layer_norm, start.detach().clone()


def build_head(width: int, layers: int, dropout: float, stack: int = 1, join: int = 0, reader=None, words=None,
               title: bool = False):
    import torch
    from torch import nn
    from torch.utils.checkpoint import checkpoint

    def transformer(depth: int):
        layer = nn.TransformerEncoderLayer(width, 8, width * 4, dropout, activation='gelu', batch_first=True, norm_first=True)
        return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)

    class LyricsHead(nn.Module):
        def __init__(self):
            super().__init__()
            if words:
                self.words, self.said, slots = words
                self.slots = nn.Parameter(slots)
            else:
                self.enter = nn.Sequential(nn.LayerNorm(DIM * stack), nn.Linear(DIM * stack, width), nn.Dropout(dropout))
                self.mix = transformer(layers) if layers else None
            self.questions = nn.Parameter(torch.randn(QUESTIONS, width) * 0.02)
            self.listen = nn.MultiheadAttention(width, 8, dropout=dropout, batch_first=True)
            self.leave = nn.Sequential(
                nn.LayerNorm(width * QUESTIONS), nn.Linear(width * QUESTIONS, 1536), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(1536, DIM)
            )
            self.gate = nn.Linear(width * QUESTIONS, 1)
            self.reader = (reader,)
            if title:
                self.register_buffer('usual', torch.zeros(DIM))
                self.hint = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, width))
                self.guess = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, 1536), nn.GELU(), nn.Dropout(dropout),
                                           nn.Linear(1536, DIM))
                for last in (self.hint[1], self.guess[4]):
                    nn.init.zeros_(last.weight)
                    nn.init.zeros_(last.bias)
            if reader:
                self.speak = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, DIM))
                self.trust = nn.Parameter(torch.tensor(0.3))
                self.register_buffer('middle', torch.zeros(DIM))
            elif join:
                self.note = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
                self.seat = nn.Parameter(torch.randn(1 + MAX_WINDOWS * QUESTIONS, width) * 0.02)
                self.story = transformer(join)
                self.finish = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, DIM))
                nn.init.zeros_(self.finish[1].weight)
                nn.init.zeros_(self.finish[1].bias)

        def known(self, name):
            return torch.where(name.abs().sum(dim=-1, keepdim=True) > 0, name.float() - self.usual, 0.0)

        def spoken(self, frames, empty, name):
            hidden, heard = self.slots.expand(frames.shape[0], -1, -1), (~empty)[:, None, None]
            if title:
                hidden = torch.cat([hidden, self.slots.mean(dim=0) + self.hint(self.known(name))[:, None]], dim=1)
            for layer in self.words:
                step = functools.partial(layer, encoder_attention_mask=heard, use_cache=False)
                hidden = checkpoint(step, hidden, None, frames, use_reentrant=False) if self.training else step(
                    hidden, None, frames)
            return self.said(hidden)

        def mixed(self, frames, empty, name):
            if stack > 1:
                frames, empty = frames.unflatten(1, (-1, stack)).flatten(2), empty.unflatten(1, (-1, stack)).all(dim=2)
            hidden = self.enter(frames)
            if title:
                hidden = torch.cat([hidden, self.hint(self.known(name))[:, None]], dim=1)
                empty = nn.functional.pad(empty, (0, 1))
            for layer in self.mix.layers if layers else ():
                hidden = checkpoint(layer, hidden, None, empty, use_reentrant=False) if self.training else layer(
                    hidden, src_key_padding_mask=empty)
            return hidden, empty

        def forward(self, frames, empty, name=None):
            hidden, empty = (self.spoken(frames, empty, name), None) if words else self.mixed(frames, empty, name)
            questions = self.questions.expand(hidden.shape[0], -1, -1)
            heard = self.listen(questions, hidden, hidden, key_padding_mask=empty, need_weights=False)[0]
            flat = heard.flatten(1)
            vector, gate = nn.functional.normalize(self.leave(flat).float(), dim=-1), self.gate(flat).float().squeeze(-1)
            if reader and words:
                heard = hidden
            elif reader:
                heard = hidden[:, : hidden.shape[1] // FRAMES_A_WORD * FRAMES_A_WORD]
                heard = heard.unflatten(1, (-1, FRAMES_A_WORD)).mean(dim=2)
            return vector, gate, heard

        def read(self, notes, missing):
            network, edges = self.reader[0]
            count = len(notes)
            said = torch.cat([edges[:1].expand(count, 1, -1), notes.float(), edges[1:].expand(count, 1, -1)], dim=1)
            real = nn.functional.pad(~missing, (1, 1), value=True).long()
            network.train(self.training)
            told = network(inputs_embeds=said, attention_mask=real, position_ids=(real.cumsum(dim=1) - 1).clamp_min(0))
            told = nn.functional.normalize(told.last_hidden_state[:, 0].float(), dim=-1) - self.middle
            return self.trust * nn.functional.normalize(told, dim=-1)

        def whole(self, vector, gate, heard, member, window, count: int, name=None):
            average, mine = join_windows(vector, gate, member, count), member >= 0
            if title:
                named = name.new_zeros(count, DIM).index_copy(0, member[mine], name[mine])
                average = nn.functional.normalize(average + self.guess(self.known(named)).float(), dim=-1)
            if not join and not reader:
                return average
            spot = member[mine] * MAX_WINDOWS + window[mine]
            told = self.speak(heard[mine]) if reader else self.note(heard[mine]) * torch.sigmoid(gate[mine])[:, None, None]
            notes = told.new_zeros(count * MAX_WINDOWS, *told.shape[1:]).index_copy(0, spot, told)
            missing = torch.ones(count * MAX_WINDOWS, dtype=torch.bool, device=spot.device).index_fill(0, spot, False)
            if reader:
                missing = missing.index_put((spot,), gate[mine] < 0)
            missing = missing.view(count, -1).repeat_interleave(told.shape[1], dim=1)
            notes = notes.view(count, -1, told.shape[2])
            if reader:
                return nn.functional.normalize(average + self.read(notes, missing), dim=-1)
            story = nn.functional.pad(notes, (0, 0, 1, 0)) + self.seat
            story = self.story(story, src_key_padding_mask=nn.functional.pad(missing, (1, 0)))
            return nn.functional.normalize(average + self.finish(story[:, 0]).float(), dim=-1)

    return LyricsHead()


def build_pair(first, second, weights=None, turn: bool = False):
    import torch
    from torch import nn

    class TwoStudents(nn.Module):
        def __init__(self):
            super().__init__()
            self.first, self.second = first, second
            self.frozen = (second if turn else first,)
            self.frozen[0].requires_grad_(False)
            self.gateway = nn.Parameter(torch.full((DIM,), GATEWAY_START) if weights is None else weights.clone())

        def train(self, mode: bool = True):
            super().train(mode)
            self.frozen[0].eval()
            return self

        def forward(self, frames, empty, name=None):
            with torch.set_grad_enabled(turn and torch.is_grad_enabled()):
                pieces, sings, _ = self.first(frames, empty)
            with torch.set_grad_enabled(not turn and torch.is_grad_enabled()):
                told = self.second(frames, empty, name)
            return *told, pieces, sings

        def mixed(self, vector, gate, heard, pieces, sings, member, window, count: int, name=None):
            one = join_windows(pieces, sings, member, count)
            two = self.second.whole(vector, gate, heard, member, window, count, name)
            return nn.functional.normalize(one + torch.sigmoid(self.gateway) * two, dim=-1), one if turn else two

        def whole(self, *parts):
            return self.mixed(*parts)[0]

    return TwoStudents()


def load_student(cache: str, name: str):
    import torch

    return torch.load(os.path.join(cache, f'student_{name}.pt'), map_location='cpu', weights_only=False)


def part_of(state, name: str):
    return {key[len(name) + 1:]: value for key, value in state.items() if key.startswith(name + '.')}


def trained_part(state):
    return (part_of(state, 'second'), state['gateway']) if 'gateway' in state else (state, None)


def frozen_student(cache: str, name: str, dropout: float = 0.0):
    kept = load_student(cache, name)
    if any(kept.get(part) for part in ('join', 'reader', 'slots', 'title')):
        raise SystemExit('--first takes a student of single windows, made without --join, --reader, --decoder and --titles.')
    student = build_head(kept['width'], kept['layers'], dropout, kept['stack'])
    student.load_state_dict(kept['head'])
    return student


def collate(blocks, owner, inside, device):
    import torch

    def take(block, key, where):
        value = block[key]
        if isinstance(value, np.ndarray):
            return torch.from_numpy(np.ascontiguousarray(value[where])).to(device)
        return value[torch.from_numpy(where).to(device)]

    order = np.argsort(owner, kind='stable')
    back = torch.from_numpy(np.argsort(order)).to(device)
    groups = [(blocks[b], inside[order][owner[order] == b]) for b in np.unique(owner)]
    frames, scale, used, name = (
        torch.cat([take(block, key, where) for block, where in groups])[back] for key in ('frames', 'scale', 'used', 'title')
    )
    return unpack(frames, scale), torch.arange(frames.shape[1], device=device)[None] >= used[:, None], name


def collate_cuts(blocks, owner, left, right, device):
    import torch

    frames, empty, name = collate(blocks, owner, left, device)
    moved = np.flatnonzero(left != right)
    if len(moved):
        later, silent, _ = collate(blocks, owner[moved], right[moved], device)
        start, rows = frames.shape[1] * MOVED_SECONDS // WINDOW_SECONDS, torch.from_numpy(moved).to(device)
        frames[rows] = torch.cat([frames[rows, start:], later[:, :start]], dim=1)
        empty[rows] = torch.cat([empty[rows, start:], silent[:, :start]], dim=1)
    return frames, empty, name


def roughen(frames, noise: float):
    import torch

    chance, share = torch.rand(2, len(frames), 1, 1, device=frames.device)
    strength = noise * (0.1 + 0.9 * share) * (chance < 0.5) * frames.std(dim=1, keepdim=True)
    return torch.addcmul(frames, strength, torch.randn_like(frames))


def add_moved_cut(block):
    row, window, every, told = block['row'], block['window'], np.arange(len(block['row'])), block.get('told')
    left, aims = every[:0], np.zeros((0, DIM), np.float16)
    if told is not None:
        left = np.flatnonzero((np.diff(row) == 0) & (np.diff(window) == 1))
        left = left[~told['unsure'][row[left], window[left]]]
        aims = told['vectors'][row[left], window[left]]
    sung = np.abs(aims).max(axis=1, initial=0) > 0
    return {
        **block, 'song': np.concatenate([block['song'], block['song'][left]]), 'window': np.concatenate([window, window[left]]),
        'place': np.concatenate([block['place'], np.where(sung, np.cumsum(sung) - 1, -1)]), 'aims': aims[sung],
        'left': np.concatenate([every, left]), 'right': np.concatenate([every, left + 1])
    }


def gather_blocks(blocks, known: int):
    owner = np.repeat(np.arange(len(blocks)), [len(block['place']) for block in blocks])
    place, song, window, left, right = (
        np.concatenate([block[key] for block in blocks]) for key in ('place', 'song', 'window', 'left', 'right')
    )
    first = np.cumsum([0] + [len(block['aims']) for block in blocks])[owner]
    goal = np.where((left != right) & (place >= 0), place + known + first, place)
    return owner, goal, song, window, left, right, np.concatenate([block['aims'] for block in blocks])


def lyrics_of(goal, aims, moved_aims, middle):
    import torch

    wanted = aims[torch.from_numpy(np.minimum(goal, len(aims) - 1)).to(aims.device)].float()
    moved = np.flatnonzero(goal >= len(aims))
    told = torch.from_numpy(moved_aims[goal[moved] - len(aims)]).to(aims.device).float() - middle
    wanted[torch.from_numpy(moved).to(aims.device)] = torch.nn.functional.normalize(told, dim=-1)
    return wanted


def load_titles(cache: str, names, on: bool):
    if not on:
        return {}, lambda name, rows: np.zeros((len(rows), DIM), np.float16)
    with np.load(os.path.join(cache, 'titles.npz')) as stored:
        vectors, place = stored['vectors'], {item: number for number, item in enumerate(stored['item_id'].tolist())}
    spots = {name: np.array([place.get(song['item_id'], -1) for song in read_block(cache, name)]) for name in names}

    def of_block(name, rows):
        mine = spots[name][rows]
        return np.where(mine[:, None] >= 0, vectors[mine], np.float16(0))

    return vectors, of_block


def hide_titles(name, song, rng):
    import torch

    hidden = rng.random(song.max() + 2) < TITLE_HIDDEN
    return name.masked_fill(torch.from_numpy(hidden[song]).to(name.device)[:, None], 0)


def load_audio(cache: str, name: str, mapped: bool = False, moved: bool = False):
    path = os.path.join(cache, 'blocks', name)
    with np.load(path + '.audio.npz') as extra:
        block = {key: extra[key] for key in extra.files}
    frames = np.memmap(path + '.frames', np.uint8, 'r') if mapped else np.fromfile(path + '.frames', np.uint8)
    block['frames'] = frames.reshape(len(block['row']), -1, DIM // 2)
    if moved:
        with np.load(path + '.moved.npz') as told:
            block['told'] = {key: told[key] for key in told.files}
    return block


def load_whole(cache: str, names):
    with np.load(os.path.join(cache, 'whole.npz')) as stored:
        vectors = stored['vectors']
        known = np.abs(vectors).max(axis=1) > 0
        place = {item: number for number, item in enumerate(stored['item_id'].tolist()) if known[number]}
    songs = {name: np.array([place.get(song['item_id'], -1) for song in read_block(cache, name)]) for name in names}
    return vectors, songs


def whole_songs(song, goal, count: int, others: int, rng, moved, share: float = 0.0):
    picked = rng.choice(np.unique(song[(goal >= 0) & (song >= 0) & ~moved]), count, replace=False)
    turned = np.intersect1d(picked[rng.random(count) < share], song[(goal >= 0) & moved])
    inside = np.flatnonzero(np.isin(song, picked) & (np.isin(song, turned) == moved))
    alone = np.flatnonzero((song < 0) & (goal < 0))
    chosen = np.concatenate([inside[goal[inside] >= 0], inside[goal[inside] < 0],
                             rng.choice(alone, others) if len(alone) else alone])
    return chosen, picked


def join_windows(vector, gate, member, count: int):
    import torch

    mine = member >= 0
    parts = vector[mine] * torch.sigmoid(gate[mine])[:, None]
    total = torch.zeros(count, vector.shape[1], device=vector.device).index_add(0, member[mine], parts)
    return torch.nn.functional.normalize(total, dim=-1)


def centred(vectors, device):
    import torch

    vectors = torch.from_numpy(vectors).to(device)
    middle = vectors.float().mean(dim=0)
    parts = [torch.nn.functional.normalize(part.float() - middle, dim=-1).half() for part in vectors.split(65536)]
    return torch.cat(parts), middle


def mix_up(frames, empty, wanted, share: float):
    import torch

    other = torch.randperm(len(wanted), device=frames.device)
    mixed = share * frames[: len(wanted)] + (1 - share) * frames[other]
    silent = empty[: len(wanted)] & empty[other]
    goal = torch.nn.functional.normalize(share * wanted + (1 - share) * wanted[other], dim=-1)
    return torch.cat([mixed, frames[len(wanted):]]), torch.cat([silent, empty[len(wanted):]]), goal


def lyrics_loss(vector, wanted, pool, heat, rivals: int, contrast: float):
    import torch

    others = torch.cat([wanted, pool[torch.randint(len(pool), (rivals,), device=pool.device)].float()])
    twin = wanted @ others.T > SAME_LYRICS
    twin.fill_diagonal_(False)
    scores = (vector @ others.T * heat).masked_fill(twin, -1e4)
    agreement = (vector * wanted).sum(-1).mean()
    right = torch.arange(len(wanted), device=vector.device)
    return agreement, 1 - agreement + contrast * torch.nn.functional.cross_entropy(scores, right)


def neighbour_loss(vector, wanted, pool):
    import torch

    pool = pool.float()
    right = wanted @ pool.T
    copies = right > SAME_LYRICS
    near = torch.softmax((right * NEAR_HEAT).masked_fill(copies, -1e4), dim=-1)
    scores = torch.log_softmax((vector @ pool.T * NEAR_HEAT).masked_fill(copies, -1e4), dim=-1)
    return torch.nn.functional.kl_div(scores, near, reduction='batchmean')


def predict(model, held, count: int, device, batch: int):
    import torch

    model.eval()
    parts, whole = [], []
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        for start in range(0, len(held['row']), batch):
            inside = np.arange(start, min(start + batch, len(held['row'])))
            parts.append(model(*collate([held], np.zeros_like(inside), inside, device)))
        vector, gate, *notes = (torch.cat(part) for part in zip(*parts))
        name = torch.from_numpy(held['title']).to(device)
        for start in range(0, count, MAX_WINDOWS):
            size = min(MAX_WINDOWS, count - start)
            mine = np.flatnonzero((held['row'] >= start) & (held['row'] < start + size))
            member, window = (torch.from_numpy(held[key][mine].astype(np.int64)).to(device) for key in ('row', 'window'))
            mine = torch.from_numpy(mine).to(device)
            notes_here = [note[mine] for note in notes]
            seats = (member - start, window, size, name[mine])
            whole.append(model.whole(vector[mine], gate[mine], *notes_here, *seats).cpu().numpy())
    singing = np.zeros(count, np.float32)
    np.maximum.at(singing, held['row'], torch.sigmoid(gate).cpu().numpy())
    return unit(np.concatenate(whole)), singing


def load_aims(cache: str, names):
    aims, places, count = [], {}, 0
    for name in names:
        path = os.path.join(cache, 'blocks', name)
        with np.load(path + '.audio.npz') as extra, np.load(path + '.words.npz') as told:
            vectors = told['vectors'][extra['row'], extra['window']]
        sung = np.abs(vectors).max(axis=1) > 0
        places[name] = np.where(sung, np.cumsum(sung) - 1 + count, -1)
        aims.append(vectors[sung])
        count += int(sung.sum())
    return np.concatenate(aims), places


def block_stream(cache: str, names, rng, moved: bool = False):
    def endless():
        while True:
            yield from (names[i] for i in rng.permutation(len(names)))

    for name, job in zip_jobs(lambda name: load_audio(cache, name, moved=moved), endless()):
        yield name, job.result()


def zip_jobs(work, names):
    waiting = collections.deque()
    with ThreadPoolExecutor(max_workers=1) as reader:
        for name in names:
            waiting.append((name, reader.submit(work, name)))
            if len(waiting) > 1:
                yield waiting.popleft()


def settings_of(args):
    return {key: value for key, value in vars(args).items() if key != 'run'}


def shown_settings(args):
    return {key: value for key, value in settings_of(args).items() if key not in PRIVATE_SETTINGS}


def result_path(args) -> str:
    return os.path.join(args.cache, f'student_{args.name}')


def keep_state(path: str, step: int, best, warmth, parts, settings) -> None:
    import torch

    states = {name: part.state_dict() for name, part in parts.items()}
    torch.save({'step': step, 'best': best, 'warmth': warmth.detach(), 'states': states, 'settings': settings}, path + '.new')
    os.replace(path + '.new', path)


def take_state(path: str, warmth, parts, settings):
    import torch

    if not os.path.exists(path):
        return 0, None
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved['settings'] != settings:
        return 0, None
    for name, part in parts.items():
        part.load_state_dict(saved['states'][name])
    with torch.no_grad():
        warmth.copy_(saved['warmth'])
    print(f"going on after step {saved['step']}", flush=True)
    return saved['step'], saved['best']


def fit_head(names, held, score_held, args, device):
    import torch
    from torch.nn import functional as F
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    aims, places = load_aims(args.cache, names)
    aims, aims_middle = centred(aims, device)
    whole, songs = load_whole(args.cache, names) if args.whole else (None, {})
    whole, middle = centred(whole, device) if args.whole else (None, None)
    all_titles, title_of = load_titles(args.cache, names, args.titles)
    steps = args.steps or int(args.epochs * len(aims) / (args.batch * 0.8))
    reader = load_reader(args.reader, device) if args.reader else None
    words = load_words(args.decoder, args.layers, args.slots, args.dropout) if args.decoder else None
    model = build_head(args.width, args.layers, args.dropout, args.stack, args.join, reader, words, args.titles).to(device)
    before = load_student(args.cache, args.tune)['head'] if args.tune else {}
    if args.tune:
        known, weights = trained_part(before)
        mine = model.state_dict()
        model.load_state_dict({**mine, **{key: value for key, value in known.items() if key in mine}})
    if reader:
        model.middle.copy_(middle)
    if args.titles:
        model.usual.copy_(torch.from_numpy(all_titles.astype(np.float32).mean(axis=0)))
    if args.first:
        small = frozen_student(args.cache, args.first, args.dropout if args.turn else 0.0)
        if args.turn:
            small.load_state_dict(part_of(before, 'first'))
        model = build_pair(small, model, weights if args.tune else None, args.turn).to(device)
    smooth = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.average)) if args.average else None
    warmth = torch.nn.Parameter(torch.tensor(-float(np.log(args.temperature)), device=device))
    trained = [value for value in model.parameters() if value.requires_grad] + ([warmth] if args.learn_temperature else [])
    pace = {id(value): args.lr * args.gentle for part in words[:2] for value in part.parameters()} if words else {}
    pace.update({id(model.gateway): GATEWAY_LR} if args.first else {})
    groups = collections.defaultdict(list)
    for value in trained:
        groups[pace.get(id(value), args.lr)].append(value)
    optimiser = torch.optim.AdamW([{'params': values, 'lr': rate} for rate, values in groups.items()], weight_decay=0.05,
                                  fused=device.type == 'cuda')
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, list(groups), total_steps=steps, pct_start=0.1)
    singers, others = args.batch * 4 // 5, args.batch // 5
    turn, room = max(1, len(aims) // len(names) // singers), min(args.blocks_in_memory, len(names))
    print(f'{sum(map(torch.numel, trained)) / 1e6:.1f} million numbers to train', flush=True)
    print(f'{len(aims)} windows with words and {sum((place < 0).sum() for place in places.values())} without, '
          f'{steps} steps', flush=True)
    parts = {'model': model, 'optimiser': optimiser, 'schedule': schedule, **({'smooth': smooth} if smooth else {})}
    half_way = result_path(args) + '.part'
    done, best = take_state(half_way, warmth, parts, settings_of(args))
    best = best or (-2.0, 0, None)
    rng = np.random.default_rng([args.seed, done]) if done else rng
    stream, blocks, fitted = block_stream(args.cache, names, rng, args.cuts > 0), collections.deque(maxlen=room), []
    check = max(1, steps // args.checks)
    for step in range(done + 1, steps + 1):
        if len(blocks) < room or step % turn == 0:
            while True:
                name, block = next(stream)
                song = songs[name][block['row']] if args.whole else block['row']
                extra = {'place': places[name], 'song': song, 'title': title_of(name, block['row'])}
                blocks.append(add_moved_cut({**block, **extra}))
                if len(blocks) == room:
                    break
            owner, goal, song, window, left, right, moved_aims = gather_blocks(blocks, len(aims))
            sung, quiet = np.flatnonzero(goal >= 0), np.flatnonzero(goal < 0)
        model.train()
        if args.whole:
            chosen, picked = whole_songs(song, goal, args.batch // MAX_WINDOWS, others // 2, rng, left != right, args.cuts)
        else:
            chosen = np.concatenate([rng.choice(sung, singers, replace=False),
                                     rng.choice(quiet, others, replace=len(quiet) < others)])
        worded = int((goal[chosen] >= 0).sum())
        wanted = lyrics_of(goal[chosen[:worded]], aims, moved_aims, aims_middle)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            frames, empty, title = collate_cuts(blocks, owner[chosen], left[chosen], right[chosen], device)
            frames = roughen(frames, args.noise) if args.noise else frames
            title = hide_titles(title, song[chosen], rng) if args.titles else title
            if args.mixup:
                frames, empty, wanted = mix_up(frames, empty, wanted, float(rng.beta(args.mixup, args.mixup)))
            vector, gate, *notes = model(frames, empty, title)
        learned, sure = notes[1:] if args.turn else (vector, gate)
        heat = warmth.clamp(0, np.log(100)).exp()
        agreement, loss = lyrics_loss(learned[:worded], wanted, aims, heat, args.rivals, args.contrast)
        loss = loss * args.pieces
        if args.neighbours and not args.whole:
            others_said = aims[torch.randint(len(aims), (NEAR_POOL,), device=device)]
            loss = loss + args.neighbours * neighbour_loss(learned[:worded], wanted, others_said)
        fitted.append(agreement.detach())
        labels = torch.arange(len(gate), device=device) < worded
        loss = loss + 0.2 * F.binary_cross_entropy_with_logits(sure.float(), labels.float())
        if args.whole:
            order = np.argsort(picked)
            member = np.where(np.isin(song[chosen], picked), np.searchsorted(picked[order], song[chosen]), -1)
            seats = [torch.from_numpy(part.astype(np.int64)).to(device) for part in (member, window[chosen])]
            with torch.autocast(device.type, dtype=torch.bfloat16):
                told = (vector, gate, *notes, *seats, len(picked), title)
                joined = model.mixed(*told) if args.first else (model.whole(*told),)
            target = whole[torch.from_numpy(picked[order]).to(device)].float()
            for said, weight in zip(joined, (1.0, args.alone)):
                if weight:
                    loss = loss + weight * args.whole * lyrics_loss(said, target, whole, heat, args.rivals, args.contrast)[1]
                    loss = loss + weight * args.neighbours * neighbour_loss(said, target, whole)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        optimiser.step()
        schedule.step()
        if smooth is not None:
            smooth.update_parameters(model)
        if step % check == 0 or step == steps:
            judged = model if smooth is None else smooth.module
            row = score_held(judged)
            print(f"  step {step}: agreement {torch.stack(fitted).mean():.3f} train windows; validation songs: "
                  f"first 10 {row['in_first_10']:.1%}, same top 10 {row['same_top_10']:.1%}, "
                  f"likeness {row['likeness']:.1%}, temperature {1 / heat.item():.3f}", flush=True)
            fitted.clear()
            score = row['in_first_10'] + row['same_top_10'] + row['likeness']
            if score > best[0]:
                best = (score, step, {name: value.detach().cpu().clone() for name, value in judged.state_dict().items()})
            keep_state(half_way, step, best, warmth, parts, settings_of(args))
    model.load_state_dict(best[2])
    return model, best[1]


def to_lyrics_space(vectors, bank):
    centre = bank.mean(axis=0)
    return unit(centre + np.linalg.norm(bank - centre, axis=1).mean() * vectors)


def gate_quality(scores, sung) -> float:
    positive, negative = scores[sung], scores[~sung]
    if not len(positive) or not len(negative):
        return float('nan')
    return float((positive[:, None] > negative[None]).mean() + 0.5 * (positive[:, None] == negative[None]).mean())


def print_table(rows, bank_size: int) -> None:
    print(f"\n{'':34s}{'songs':>6s}{'cosine':>8s}{'median place':>14s}{'first 10':>10s}{'first 1%':>10s}"
          f"{'same top 10':>13s}{'likeness':>10s}{'typed search':>14s}   (places out of {bank_size})")
    for name, row in rows.items():
        typed = f"{row['typed_search']:14.0%}" if 'typed_search' in row else f"{'-':>14s}"
        print(f"{name:34s}{row['songs']:6d}{row['cosine']:8.3f}{row['median_place']:14.0f}{row['in_first_10']:10.1%}"
              f"{row['in_first_1_percent']:10.1%}{row['same_top_10']:13.1%}{row['likeness']:10.1%}{typed}", flush=True)


def compared(cache: str):
    folder = os.path.join(cache, 'compare')
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
        files = os.listdir(os.path.join(folder, name))
        yield name, {file[:-4]: np.load(os.path.join(folder, name, file)) for file in files}


def train(args) -> None:
    import torch

    if args.cuts and not args.whole:
        raise SystemExit('--cuts needs --whole.')
    if args.turn and not (args.first and args.tune):
        raise SystemExit('--turn needs --first and --tune with a result of two students.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with np.load(os.path.join(args.cache, 'shared.npz')) as shared:
        bank, queries = unit(shared['bank']), unit(shared['queries'])
    songs, held = read_block(args.cache, 'held'), load_audio(args.cache, 'held', mapped=True)
    held['title'] = load_titles(args.cache, ['held'], args.titles)[1]('held', held['row'])
    truth = np.load(os.path.join(args.cache, 'held_targets.npy'))
    heard = np.isin(np.arange(len(songs)), held['row'])
    sings, split = np.array([song['has_lyrics'] for song in songs]), np.array([song['split'] for song in songs])
    validation = np.flatnonzero(heard & sings & (split == 'validation'))
    test = np.flatnonzero(heard & sings & (split == 'test'))
    names, count = block_names(args.cache, args.songs)
    names = [name for name in names if os.path.exists(os.path.join(args.cache, 'blocks', name + '.audio.npz'))
             and os.path.exists(os.path.join(args.cache, 'blocks', name + '.words.npz'))]
    count = min(count, sum(bool(song['texts']) for name in names for song in read_block(args.cache, name)))
    print(f'{count} songs to train on, {len(validation)} validation, {len(test)} test songs on {device}', flush=True)

    def guess(model):
        vectors, gates = predict(model, held, len(songs), device, args.batch)
        return to_lyrics_space(vectors, bank), gates

    def scored(vectors, picked):
        return {**judge(vectors, truth[picked], bank),
                'typed_search': typed_search_agreement(vectors, truth[picked], queries)}

    started = time.time()
    model, step = fit_head(
        names, held, lambda model: judge(guess(model)[0][validation], truth[validation], bank), args, device
    )
    vectors, gates = guess(model)
    rows = {'student': scored(vectors[test], test)}
    print(f'best step {step}, {time.time() - started:.0f} s', flush=True)
    place = {song['item_id']: number for number, song in enumerate(songs)}
    for name, others in compared(args.cache):
        picked = np.array([place[item] for item in sorted(others) if item in place and place[item] in set(test)], int)
        if len(picked) >= 10:
            rows[name] = scored(np.stack([others[songs[n]['item_id']] for n in picked]), picked)
            rows[f'student, songs of {name}'] = scored(vectors[picked], picked)
    print_table(rows, len(bank))
    quality = gate_quality(gates[heard & (split == 'test')], sings[heard & (split == 'test')])
    print(f"\nlyrics or no lyrics, area under the curve: {quality:.3f} on "
          f"{int((heard & ~sings & (split == 'test')).sum())} instrumental songs", flush=True)
    path = result_path(args)
    centre = bank.mean(axis=0)
    torch.save({'head': model.state_dict(), 'centre': centre, 'width': args.width, 'layers': args.layers,
                'stack': args.stack, 'join': args.join, 'reader': bool(args.reader), 'slots': args.slots if args.decoder else 0,
                'first': bool(args.first), 'title': args.titles,
                'reach': float(np.linalg.norm(bank - centre, axis=1).mean())}, path + '.pt')
    np.savez(path + '.npz', item_id=[songs[n]['item_id'] for n in test], vectors=vectors[test],
             validation_id=[songs[n]['item_id'] for n in validation], validation_vectors=vectors[validation])
    with open(path + '.json', 'w', encoding='utf-8', newline='\n') as handle:
        shown = {name: {key: value for key, value in row.items() if key != 'songs'} for name, row in rows.items()}
        json.dump({'rows': shown, 'gate_auc': quality, 'settings': shown_settings(args)}, handle, indent=1)
    os.remove(path + '.part')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    steps = parser.add_subparsers(dest='step', required=True)
    pick = steps.add_parser('plan', help='choose the songs and cut their lyrics in windows')
    pick.add_argument('--held', required=True, help='text file with the ids of the held-out songs')
    pick.add_argument('--held-quiet', type=int, default=500, help='instrumental songs added to the held-out ones')
    pick.add_argument('--bank', type=int, default=20000, help='songs the scores search in, at most')
    pick.add_argument('--more', default='', metavar='FOLDER',
                      help='write only new blocks there, also with artists of the test splits that have no held-out song')
    pick.add_argument('--block', type=int, default=100, help='songs with words in one block')
    pick.add_argument('--seed', type=int, default=0)
    pick.set_defaults(run=plan)
    embed = steps.add_parser('words', help='embed the words of each window with GTE')
    embed.add_argument('--lane', default='0/1', help='0/3, 1/3 and 2/3 share the work between three runs')
    embed.set_defaults(run=words)
    name = steps.add_parser('titles', help='embed the song titles with GTE, for train --titles')
    name.set_defaults(run=titles)
    hear = steps.add_parser('listen', help='run the Whisper encoder on the audio files')
    hear.add_argument('--encoder', required=True, help='folder of the openai/whisper-small weights')
    hear.add_argument('--pool', type=int, default=2, help='encoder frames of 20 ms averaged into one')
    hear.add_argument('--windows', type=int, default=MAX_WINDOWS, help='windows of 30 seconds per training song')
    hear.add_argument('--batch', type=int, default=16)
    hear.add_argument('--workers', type=int, default=8)
    hear.set_defaults(run=listen)
    fit = steps.add_parser('train', help='train the head and print the comparison table')
    fit.add_argument('--name', required=True, help='name of the result files')
    fit.add_argument('--steps', type=int, default=0, help='0 counts them from --epochs')
    fit.add_argument('--epochs', type=float, default=10)
    fit.add_argument('--checks', type=int, default=10, help='how many times to score the validation songs')
    fit.add_argument('--blocks-in-memory', type=int, default=10, help='songs are mixed from these, about 200 MB each')
    fit.add_argument('--batch', type=int, default=160)
    fit.add_argument('--lr', type=float, default=3e-4)
    fit.add_argument('--width', type=int, default=768)
    fit.add_argument('--layers', type=int, default=0, help='transformer layers before the pooling')
    fit.add_argument('--tune', default='', metavar='NAME', help='continue from the result files with this name')
    fit.add_argument('--whole', type=float, default=0.0,
                     help='weight of the whole song loss: batches of whole songs against the stored vectors in whole.npz')
    fit.add_argument('--titles', action='store_true', help='the student also knows the title of the song (titles.npz)')
    fit.add_argument('--first', default='', metavar='NAME',
                     help='keep this trained student of single windows frozen beside the one in training, with --whole; '
                          'a gateway learns one weight for each number of the vector: frozen + weight * new')
    fit.add_argument('--turn', action='store_true',
                     help='with --first and --tune: freeze the other student and let the first one learn beside it')
    fit.add_argument('--alone', type=float, default=0.0,
                     help='with --first: weight of the whole song loss on the student in training by itself, before the gateway')
    fit.add_argument('--pieces', type=float, default=1.0, help='weight of the loss on single windows')
    fit.add_argument('--neighbours', type=float, default=0.0,
                     help='weight of the loss that keeps the closest songs in their order, or the closest windows without --whole')
    fit.add_argument('--cuts', type=float, default=0.0,
                     help='share of the songs heard in windows that start 15 seconds later, with --whole')
    fit.add_argument('--noise', type=float, default=0.0,
                     help='noise on half of the windows, of random strength up to this share of the spread of the frames')
    fit.add_argument('--mixup', type=float, default=0.0, help='alpha of the mix of two windows and their lyrics, 0 is off')
    fit.add_argument('--average', type=float, default=0.0, help='score a running average of the weights, for example 0.999')
    fit.add_argument('--stack', type=int, default=1, help='frames put side by side before the layers, fewer steps to read')
    fit.add_argument('--join', type=int, default=0, help='transformer layers that join the windows, used with --whole')
    fit.add_argument('--decoder', default='', metavar='FOLDER',
                     help='openai/whisper-small weights: the first --layers decoder layers are the start of the head and '
                          'read all the words in one pass')
    fit.add_argument('--slots', type=int, default=64, help='places for words the decoder layers fill in one window')
    fit.add_argument('--gentle', type=float, default=0.3, help='learning rate of the decoder layers, as a share of --lr')
    fit.add_argument('--reader', default='', metavar='FOLDER',
                     help='gte-multilingual-base weights: the frozen GTE reads the whole song from pseudo words, with --whole')
    fit.add_argument('--dropout', type=float, default=0.3)
    fit.add_argument('--contrast', type=float, default=0.5, help='weight of the pick-the-right-lyrics loss')
    fit.add_argument('--rivals', type=int, default=4096)
    fit.add_argument('--temperature', type=float, default=0.07)
    fit.add_argument('--learn-temperature', action='store_true', help='let the training adjust the temperature')
    fit.add_argument('--seed', type=int, default=0)
    fit.set_defaults(run=train)
    for step in (pick, name):
        step.add_argument('--source', required=True, help='SQLite file with the songs table, opened read-only')
    for step in (pick, embed, name, hear, fit):
        step.add_argument('--cache', required=True, help='working folder')
    for step in (embed, hear, fit):
        step.add_argument('--songs', type=int, default=sys.maxsize,
                          help='use only the first blocks, up to this many songs with words')
    return parser


if __name__ == '__main__':
    arguments = build_parser().parse_args()
    arguments.run(arguments)
