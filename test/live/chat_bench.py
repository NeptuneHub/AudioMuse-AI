# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""The requests of the chat understanding bench, and the judge of a plan.

chat_requests.json holds requests with placeholders for the names and, for each,
the facts a right plan must have. This module fills the placeholders, sends the
request through the real chat pipeline and stops it before any song search:
the plan it had ready is the answer. test_chat_understanding runs and compares.

Main Features:
* library_names: artists, songs and albums of the connected library, always the
  same ones for the same salt, a different pair for every request; the library
  is only read, in read-only sessions
* a placeholder is {artist1} to {artist4}, {song1} to {song4} or {album1}; song1 is by
  artist1. No song has the name of album1, song3 is also the name of its album, and
  song4 starts with a word such as "by" or "from" that reads like the sentence.
  {artist1:typo} swaps two letters of a long name, {artist1:lower} is typed in lower
  case. "year-3" and "day+2" count from today
* chat: the pipeline with the search tools on, a fixed library summary and the
  executor replaced, so old and new planners are judged by the same facts
* facts_of: what a plan does (start, end, like, seeds = how many, mix, minus, sound,
  lyrics, knowledge, artist, album, the filter values, songs, minutes, per_artist,
  no_versions), whichever tool call carries it; refined = the texts that put the
  candidates in order instead of adding songs
* holds: the conditions is, not, any, has, same, between and range; names match
  with a typo in them, other words must start with the wanted text
* without_names: the form a model filled in, ready to be saved: every name is its
  placeholder again. A form in which any part of a name could be left is not saved
"""

import contextlib
import copy
import datetime
import hashlib
import json
import os
import re
import threading
import time
import unicodedata
from unittest import mock

from rapidfuzz import fuzz

HERE = os.path.dirname(os.path.abspath(__file__))
REQUESTS = os.path.join(HERE, 'chat_requests.json')
ANSWERS = os.path.join(HERE, 'chat_answers.json')
FORM_LINE = 'form: '
SHORT_WORD = 3
READ_ONLY = '-c default_transaction_read_only=on'
MIN_ARTIST_SONGS, MAX_ARTIST_SONGS = 30, 600
MIN_ALBUM_SONGS, MAX_ALBUM_SONGS = 7, 25
NAME_MATCH = 80
TYPO_LENGTH = 8
SENTENCE_WORDS = ('about', 'by', 'for', 'from', 'in', 'like', 'of', 'to', 'with')
NAME_FACTS = {'start', 'end', 'like', 'minus', 'artist', 'album', 'exclude_artists'}
LIST_FACTS = {'genres', 'voices', 'moods', 'exclude_artists', 'exclude_genres', 'artist'}
SENSITIVE_FACTS = (
    'min_rating', 'duration', 'added_within_days', 'key', 'scale', 'instrumental', 'album', 'artist', 'year',
    'exclude_artists', 'exclude_genres', 'no_versions', 'voices',
)
NOT_A_NAME_RE = re.compile(
    r'\b(various|unknown|untitled|feat|featuring|soundtrack|cast|karaoke|tribute|live|remix|mix|edit|version|demo|'
    r'acoustic|intro|outro|interlude|hits|best|collection|anthology|volume|vol|deluxe|edition|remaster(ed)?)\b',
    re.IGNORECASE,
)
PLAIN_NAME_RE = re.compile(r"[^\W\d_]+(?:[ '\-][^\W\d_]+)*")
PLACEHOLDER_RE = re.compile(r'\{(\w+?)(?::(typo|lower))?\}')
FROM_TODAY_RE = re.compile(r'(year|day)([+-]\d+)')

_seen = threading.local()


class _Planned(Exception):
    pass


def load_requests(sets=()):
    with open(REQUESTS, encoding='utf-8') as handle:
        requests = json.load(handle)
    for number, request in enumerate(requests):
        request['number'] = number
    return [r for r in requests if not sets or r['set'] in sets]


def _plain_name(name, words):
    name = (name or '').strip()
    return (
        PLAIN_NAME_RE.fullmatch(name) is not None
        and words[0] <= len(name.split()) <= words[1]
        and 4 <= len(name) <= 30
        and not NOT_A_NAME_RE.search(name)
        and all('LATIN' in unicodedata.name(c, '') for c in name if c.isalpha())
    )


def _shuffled(names, salt):
    return sorted(names, key=lambda name: hashlib.md5((salt + name).encode('utf-8')).hexdigest())


def library_names(database_url, count, salt=''):
    import psycopg2

    with contextlib.closing(psycopg2.connect(database_url, options=READ_ONLY)) as conn, conn.cursor() as cur:
        cur.execute(
            'SELECT author FROM score GROUP BY author HAVING count(*) BETWEEN %s AND %s',
            (MIN_ARTIST_SONGS, MAX_ARTIST_SONGS))
        artists = _shuffled({row[0] for row in cur if _plain_name(row[0], (1, 3))}, salt)[:count * 4]
        cur.execute('SELECT author, title FROM score WHERE author = ANY(%s)', (artists,))
        titles = {}
        for artist, title in cur:
            if _plain_name(title, (2, 4)) and _plain(artist).strip() not in _plain(title):
                titles.setdefault(artist, set()).add(title.strip())
        cur.execute(
            'SELECT title FROM score WHERE title = ANY(%s) GROUP BY title HAVING count(DISTINCT author) = 1',
            ([title for found in titles.values() for title in found],))
        unique = {row[0] for row in cur}
        songs, hidden = [], []
        for artist in artists:
            own = _shuffled(titles.get(artist, set()) & unique, salt)
            songs += [(artist, title) for title in own[:1]]
            hidden += [
                (artist, title) for title in own
                if title.split()[0].lower() in SENTENCE_WORDS and len(title.split()) > 2
            ][:1]
        cur.execute(
            'SELECT album, min(author), bool_or(LOWER(title) = LOWER(album)), '
            'bool_or(LEFT(LOWER(title), LENGTH(album)) = LOWER(album)) FROM score GROUP BY album '
            'HAVING count(DISTINCT author) = 1 AND count(*) BETWEEN %s AND %s',
            (MIN_ALBUM_SONGS, MAX_ALBUM_SONGS))
        found = [row for row in cur if _plain_name(row[0], (2, 4))]
        albums = _shuffled({album for album, _artist, _same, is_like in found if not is_like}, salt)
        artist_of = {
            album: artist for album, artist, same, _is_like in found
            if same and _plain_name(artist, (1, 3)) and _plain(artist).strip() not in _plain(album)
        }
        title_songs = _shuffled(artist_of, salt)
    if len(songs) < 2 or not albums or not title_songs or not hidden:
        raise ValueError('the library has too few plain names for the bench')
    names = []
    for number in range(count):
        (artist1, song1), (artist2, song2) = (songs[(2 * number + i) % len(songs)] for i in (0, 1))
        song3 = title_songs[number % len(title_songs)]
        artist4, song4 = hidden[number % len(hidden)]
        names.append({
            'artist1': artist1, 'song1': song1, 'artist2': artist2, 'song2': song2,
            'album1': albums[number % len(albums)], 'artist3': artist_of[song3], 'song3': song3,
            'artist4': artist4, 'song4': song4,
        })
    return names


def _typo(name):
    if len(name) < TYPO_LENGTH:
        return name
    word = max(name.split(), key=len)
    middle = next((i for i in range(len(word) // 2, len(word) - 1) if word[i] != word[i + 1]), None)
    if middle is None:
        return name
    swapped = word[:middle] + word[middle + 1] + word[middle] + word[middle + 2:]
    return name.replace(word, swapped, 1)


def fill(value, names):
    if isinstance(value, dict):
        return {key: fill(item, names) for key, item in value.items()}
    if isinstance(value, list):
        return [fill(item, names) for item in value]
    if not isinstance(value, str):
        return value
    from_today = FROM_TODAY_RE.fullmatch(value)
    if from_today:
        return getattr(datetime.date.today(), from_today.group(1)) + int(from_today.group(2))
    spelling = {'typo': _typo, 'lower': str.lower, None: str}
    return PLACEHOLDER_RE.sub(lambda m: spelling[m.group(2)](names[m.group(1)]), value)


def _plain(text):
    text = unicodedata.normalize('NFKD', str(text))
    text = ''.join(c for c in text if not unicodedata.combining(c)).lower()
    return f" {re.sub(r'[^a-z0-9]+', ' ', text).strip()} "


def _swap_texts(value, change):
    if isinstance(value, dict):
        return {key: _swap_texts(item, change) for key, item in value.items()}
    if isinstance(value, list):
        return [_swap_texts(item, change) for item in value]
    return change(value) if isinstance(value, str) else value


def public_words():
    from tasks.ai.prompts import build_request_form_prompt

    texts = [request['ask'] for request in load_requests()] + [build_request_form_prompt('', {})]
    return set(_plain(PLACEHOLDER_RE.sub(' ', ' '.join(texts))).split())


def without_names(form, ask, names, public_words):
    spelled = {}
    for key, name in names.items():
        if f'{{{key}' in ask:
            spelled.setdefault(name.lower(), f'{{{key}}}')
            spelled.setdefault(_typo(name).lower(), f'{{{key}:typo}}')
    longest_first = '|'.join(re.escape(name) for name in sorted(spelled, key=len, reverse=True))
    name_re = re.compile(rf'(?<!\w)(?:{longest_first})(?!\w)', re.IGNORECASE)
    saved = _swap_texts(
        form, lambda text: name_re.sub(lambda m: spelled[m.group().lower()], text)) if spelled else form
    name_words = set(_plain(' '.join(names.values())).split())
    own_words = set(_plain(PLACEHOLDER_RE.sub(' ', ask)).split())
    unsafe = []

    def look(text):
        for word in re.findall(r"[^\W_]+", PLACEHOLDER_RE.sub(' ', text)):
            plain = _plain(word).strip()
            if plain in own_words or word.lower() in ask.lower() or len(plain) <= SHORT_WORD and word.islower():
                continue
            if plain in name_words or (not word.islower() and not word.isdigit() and plain not in public_words):
                unsafe.append(word)
        return text

    _swap_texts(saved, look)
    return None if unsafe else saved


def _contains(fact, value, wanted):
    value, wanted = _plain(value), _plain(wanted).rstrip()
    if wanted in value:
        return True
    return fact in NAME_FACTS and len(wanted) > 4 and fuzz.partial_ratio(wanted.strip(), value) >= NAME_MATCH


def holds(condition, facts):
    kind, rest = condition[0], condition[1:]
    if kind == 'not':
        return not holds(rest[0], facts)
    if kind == 'any':
        return any(holds(item, facts) for item in rest)
    if kind == 'range':
        fact, low, high = rest
        return facts.get(f'{fact}_min') == low and facts.get(f'{fact}_max') == high
    fact, value = rest[0], facts.get(rest[0])
    if kind == 'is':
        return bool(value)
    if kind == 'has':
        values = value if isinstance(value, list) else [value] if value else []
        return any(_contains(fact, item, rest[1]) for item in values)
    if kind == 'same':
        return value == rest[1] or (isinstance(value, str) and value.lower() == str(rest[1]).lower())
    if kind == 'between':
        return isinstance(value, (int, float)) and rest[1] <= value <= rest[2]
    raise ValueError(f'unknown condition {kind!r}')


def _named_facts(condition):
    if condition[0] in ('not', 'any'):
        return {fact for item in condition[1:] for fact in _named_facts(item)}
    return {re.sub(r'_(min|max)$', '', condition[1])}


def judge(want, facts):
    missed = [condition for condition in want if not holds(condition, facts)]
    named = {fact for condition in want for fact in _named_facts(condition)}
    present = {re.sub(r'_(min|max)$', '', fact) for fact, value in facts.items() if value}
    return missed, [fact for fact in SENSITIVE_FACTS if fact in present and fact not in named]


def _seed_label(seed):
    return ' - '.join(part for part in (seed.get('title'), seed.get('artist') or seed.get('name')) if part)


def facts_of(primaries, refine, plan_filter, shape):
    facts = {'refined': [call['arguments']['query'] for call in refine]} if refine else {}

    def add(fact, values):
        values = values if isinstance(values, list) else [values]
        values = [value for value in values if value not in (None, '')]
        if values:
            facts.setdefault(fact, []).extend(values)

    filters = [plan_filter or {}]
    for call in (*primaries, *(call for call in refine if call not in primaries)):
        args = call.get('arguments') or {}
        if call.get('name') == 'seed_search':
            labels = [_seed_label(seed) for seed in args.get('seeds') or []]
            mode = args.get('blend_mode') or 'union'
            if mode == 'journey' and len(labels) > 1:
                facts['journey'] = True
                add('start', labels[0])
                add('end', labels[-1])
                continue
            add('like', labels)
            facts['seeds'] = len(labels)
            facts['mix'] = mode == 'alchemy' and len(labels) > 1
            if mode in ('alchemy', 'subtract'):
                add('minus', [_seed_label(seed) for seed in args.get('subtract') or []])
        elif call.get('name') == 'text_match':
            add('lyrics' if args.get('mode') == 'lyrics' else 'sound', args.get('query'))
        elif call.get('name') == 'knowledge_lookup':
            add('knowledge', args.get('user_request'))
            filters += [args.get('grounding_filter') or {}, args.get('gate_filter') or {}]
    for values in filters:
        for key, value in values.items():
            key = 'moods' if key == 'other_features' else key
            if key in LIST_FACTS:
                add(key, value)
            elif value not in (None, ''):
                facts[key] = value
    for fact, key in (('songs', 'song_count'), ('per_artist', 'max_per_artist'), ('no_versions', 'exclude_versions')):
        if shape.get(key):
            facts[fact] = shape[key]
    if shape.get('total_seconds'):
        facts['minutes'] = round(shape['total_seconds'] / 60)
    return facts


def _keep_plan(plan, ai_config, log_messages, **options):
    _seen.plan = copy.deepcopy((plan.primaries, plan.refine, plan.filter))
    yield
    return {
        'songs': [{'item_id': 'bench', 'title': '', 'artist': '', 'album': ''}],
        'song_sources': {}, 'tools_used_history': [], 'tool_execution_summary': [], 'detected_min_rating': None,
    }


def _keep_shape(result, shape, log_messages, plan):
    _seen.shape = dict(shape)
    raise _Planned()


def _library_summary(*args, **kwargs):
    return {
        'total_songs': 200000, 'unique_artists': 5000,
        'top_genres': ['rock', 'pop', 'alternative', 'indie', 'electronic', 'dance', 'jazz', 'metal', 'soul', 'folk'],
        'top_moods': ['danceable', 'relaxed', 'happy', 'party', 'aggressive', 'sad'],
        'year_min': 1950, 'year_max': datetime.date.today().year,
        'has_ratings': True, 'rated_songs_pct': 40.0, 'scales': ['major', 'minor'],
    }


@contextlib.contextmanager
def chat(database_url, ai_url):
    import config
    import database
    from tasks import clap_steering, mcp_helper
    from tasks.ai import planner

    settings = {
        'DATABASE_URL': database_url, 'OLLAMA_SERVER_URL': ai_url, 'OPENAI_SERVER_URL': ai_url,
        'CLAP_ENABLED': True, 'LYRICS_ENABLED': True,
    }
    with contextlib.ExitStack() as stack:
        for target, name, value in (
            *((config, name, value) for name, value in settings.items()),
            (database, '_CONNECT_OPTIONS', f'{database._CONNECT_OPTIONS} {READ_ONLY}'),
            (mcp_helper, 'get_library_context', _library_summary),
            (clap_steering, 'concept_terms', list),
            (planner, '_execute_plan', _keep_plan),
            (planner, '_shape_result', _keep_shape),
        ):
            stack.enter_context(mock.patch.object(target, name, value))
        yield


def ask(text, provider, model):
    import app_chat

    _seen.plan = _seen.shape = None
    log_messages = []
    started = time.monotonic()
    request = {'userInput': text, 'ai_provider': provider, 'ai_model': model}
    try:
        app_chat._drain_pipeline(app_chat._run_chat_pipeline(request, log_messages))
    except _Planned:
        pass
    filled = next((line.split(FORM_LINE, 1)[1] for line in log_messages if line.strip().startswith(FORM_LINE)), 'null')
    return {
        'form': json.loads(filled),
        'facts': facts_of(*_seen.plan, _seen.shape) if _seen.plan else {},
        'seconds': time.monotonic() - started,
        'answered': filled != 'null',
        'log': log_messages,
    }
