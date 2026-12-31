# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Grounded implementations of the AI playlist tools.

Backs the searches of ``tools`` with real queries against the ``score`` table
and the similarity/index managers: seed song/artist similarity, song
alchemy, CLAP audio and lyrics text search, metadata filtering, and the
brainstorm recipe runner. This is where every AI tool touches data.

Main Features:
* _find_artist, _resolve_song_row and _find_album turn a typed name into the library's spelling: equal without case, accents, punctuation, 'the' and extras like '(live)', else a longer name holding it as whole words, else a close spelling with the same numbers, else a known artist's title with a word too much. The search_database artist relaxation matches whole words only.
* Alchemy song seeds ('Title by Artist') resolve to real item_ids before blending; key filters normalize flat note names (Eb) to the sharp spellings (D#) the DB stores.
* search_database scores mood_vector/other_features tags via SUBSTRING regex and keeps the relevance order (no DISTINCT re-sort); exclude_artists/exclude_genres append hard NOT conditions (genre tag score >= 0.3 = excluded), and a male-only voices filter becomes an exclusion of the female vocal tags; brainstorm fuses audio/artist/lyrics/filter channels round-robin, gates each, and relaxes (year pad, then genre audio) when the pool is under floor. Failures (logged server-side) and item_ids never go into tool messages.
* The brainstorm accepts a planner-supplied grounding_filter merged into the recipe (grounding wins over the model's guess for ranges, unions for lists) and a gate_filter applied per channel, so a metadata constraint shapes the search inside the tool instead of filtering its output. The gate is asymmetric: exclusions are hard and never fall back, while a positive gate that empties a channel keeps that channel ungated so the request still returns songs.
* Artist-seed similarity scales its similar-artist fanout to the library size (total//10, min 5) and returns songs round-robin across the seed artist and its neighbors (seed first), so a prolific seed artist can never fill the whole LIMIT.
* With a server selected, search_database and the artist-seed songs keep only that server's songs in SQL before the LIMIT (registry.availability_sql), so a small secondary server still fills the playlist.
* search_database bounds track length and created_at, takes one artist or several, and keeps an album in file order; _journey_sync returns the path_manager song path.
"""

import json
import logging
import random
import re
import unicodedata
from typing import Dict, List, Optional, Union

from psycopg2.extras import DictCursor
from rapidfuzz import fuzz, process

from database import like_contains_pattern
from tasks import instrumental_manager as vocal_filter
from tasks.ai.calibration import energy_to_raw
from tasks.ai.vocab import TAG_EXCLUDE_SCORE, female_voice_exclusions, parse_tag_score_pairs
from tasks.index_availability import active_availability_scope
from tasks.mcp_helper import get_db_connection
from tasks.mediaserver import registry

logger = logging.getLogger(__name__)


def _server_availability_filter(alias='score'):
    server_id = active_availability_scope()
    if not server_id:
        return '', []
    default_id = str(registry.get_default_server_id() or '')
    if server_id == default_id and not registry.has_secondary_servers():
        return '', []
    return registry.availability_sql(alias), [server_id, server_id == default_id]


def _available_on_server(db_conn, item_ids):
    availability, availability_params = _server_availability_filter('s')
    if not availability or not item_ids:
        return None
    with db_conn.cursor() as cur:
        cur.execute(
            f"SELECT s.item_id FROM public.score s WHERE s.item_id = ANY(%s) AND {availability}",
            [list(item_ids)] + availability_params,
        )
        return {str(row[0]) for row in cur.fetchall()}


def _reroute_other_feature_labels(genres, moods, other_features):
    from config import OTHER_FEATURE_LABELS

    other_set = {m.lower() for m in OTHER_FEATURE_LABELS}
    canonical_by_lower = {m.lower(): m for m in OTHER_FEATURE_LABELS}

    new_genres = list(genres or [])
    new_moods = list(moods or [])
    new_other = list(other_features or [])

    rerouted_from_genres = [g for g in new_genres if isinstance(g, str) and g.lower() in other_set]
    rerouted_from_moods = [m for m in new_moods if isinstance(m, str) and m.lower() in other_set]

    if not rerouted_from_genres and not rerouted_from_moods:
        return genres, moods, other_features, None

    new_genres = [g for g in new_genres if not (isinstance(g, str) and g.lower() in other_set)]
    new_moods = [m for m in new_moods if not (isinstance(m, str) and m.lower() in other_set)]

    existing_other_lower = {o.lower() for o in new_other if isinstance(o, str)}
    for label in rerouted_from_genres + rerouted_from_moods:
        canonical = canonical_by_lower[label.lower()]
        if canonical.lower() not in existing_other_lower:
            new_other.append(canonical)
            existing_other_lower.add(canonical.lower())

    parts = []
    if rerouted_from_genres:
        parts.append(f"from genres: {', '.join(rerouted_from_genres)}")
    if rerouted_from_moods:
        parts.append(f"from moods: {', '.join(rerouted_from_moods)}")
    msg = "WARN: Rerouted to other_features (" + "; ".join(parts) + ")"
    return new_genres, new_moods, new_other, msg


_NAME_CUTOFF = 85
_TITLE_CUTOFF = 90
_SHORT_NAME, _LONG_NAME = 5, 8
_JOINING_WORDS = {'and', 'with', 'feat', 'ft', 'featuring', 'vs', 'x', 'e', 'y', 'und', 'et'}
_APOSTROPHE_RE = re.compile("['`\u00b4\u2018\u2019]")
_NAME_EXTRA_RE = re.compile(r'\s+-\s+|\s*[(\[]')

_MOOD_VECTOR_GE_SQL = (
    "COALESCE(CAST(NULLIF(SUBSTRING(mood_vector FROM %s), '') AS NUMERIC), 0) >= %s"
)
_MOOD_VECTOR_LT_SQL = (
    "COALESCE(CAST(NULLIF(SUBSTRING(mood_vector FROM %s), '') AS NUMERIC), 0) < %s"
)
_MOOD_VECTOR_SCORE_SQL = """\
COALESCE(
    CAST(
        NULLIF(
            SUBSTRING(mood_vector FROM %s),
            ''
        ) AS NUMERIC
    ),
    0
)"""
_INSTRUMENTAL_REGEX = r"(?i)(?:^|,)\s*instrumental:(\d+\.?\d*)"
_EXCLUDE_GENRE_SCORE = TAG_EXCLUDE_SCORE
_SIMILAR_ARTISTS_LIBRARY_DIVISOR = 10
_SIMILAR_ARTISTS_MIN = 5

_FLAT_TO_SHARP_KEY = {
    'DB': 'C#',
    'EB': 'D#',
    'FB': 'E',
    'GB': 'F#',
    'AB': 'G#',
    'BB': 'A#',
    'CB': 'B',
    'B#': 'C',
    'E#': 'F',
}


def _normalize_key_name(key: str) -> str:
    k = str(key).strip().replace('♯', '#').replace('♭', 'b').upper()
    return _FLAT_TO_SHARP_KEY.get(k, k)


def _fetch_pool_features(item_ids: List[str]) -> Dict[str, Dict]:
    if not item_ids:
        return {}
    db_conn = get_db_connection()
    try:
        with db_conn.cursor(cursor_factory=DictCursor) as cur:
            cur.execute(
                """
                SELECT item_id, mood_vector, other_features, tempo, energy,
                       year, scale, key, rating, author, album, duration, created_at
                FROM public.score
                WHERE item_id = ANY(%s)
                """,
                (list(item_ids),),
            )
            rows = cur.fetchall()
        out: Dict[str, Dict] = {}
        for r in rows:
            out[r['item_id']] = {
                'mood_vector': r.get('mood_vector'),
                'other_features': r.get('other_features'),
                'tempo': r.get('tempo'),
                'energy': r.get('energy'),
                'year': r.get('year'),
                'scale': r.get('scale'),
                'key': r.get('key'),
                'rating': r.get('rating'),
                'author': r.get('author'),
                'album': r.get('album'),
                'duration': r.get('duration'),
                'created_at': r.get('created_at'),
            }
        return out
    finally:
        db_conn.close()


def _artist_word_regex(artist) -> str:
    return r'\m' + re.escape(str(artist).strip()) + r'\M'


def _normalize_for_match(s: Optional[str]) -> str:
    if not s:
        return ""
    return (
        s.replace(' ', '')
        .replace('-', '')
        .replace('‐', '')  # noqa: RUF001 - non-breaking hyphen present in real titles/authors
        .replace('/', '')
        .replace("'", '')
        .lower()
    )


def _name_words(name: Optional[str]) -> List[str]:
    text = unicodedata.normalize('NFKD', _APOSTROPHE_RE.sub('', str(name or '')).replace('&', ' and '))
    words = re.findall(r'\w+', ''.join(c for c in text if not unicodedata.combining(c)).lower())
    return [word for word in words if word != 'the'] or words


def _name_key(name: Optional[str]) -> str:
    return ''.join(_name_words(name))


def _without_extra(name: str) -> str:
    return _NAME_EXTRA_RE.split(name.strip(), maxsplit=1)[0] or name


def _is_longer_name(words: List[str], longer: List[str], by_surname: bool) -> bool:
    size, key = len(words), ''.join(words)
    if size > 1 and len(key) >= _LONG_NAME and key in ''.join(longer):
        return True
    after = [longer[i + size:] for i in range(len(longer) - size + 1) if longer[i:i + size] == words]
    if size > 1 or not by_surname:
        return size > 1 and bool(after)
    return any(not rest or rest[0] in _JOINING_WORDS for rest in after)


def _closest_name(
    wanted: str, names: Dict[str, float], *, by_surname: bool = False, cutoff: int = _NAME_CUTOFF
) -> Optional[str]:
    words = _name_words(wanted)
    key = ''.join(words)
    if not key:
        return None
    by_surname = by_surname and not wanted.lower().startswith('the ')
    same = {key, _name_key(_without_extra(wanted))} - {''}
    keys, found = {}, []
    for name, weight in names.items():
        other = _name_words(name)
        keys[name] = ''.join(other)
        if keys[name] == key:
            fit = 4
        elif same & {keys[name], _name_key(_without_extra(name))}:
            fit = 3
        elif _is_longer_name(words, other, by_surname):
            fit = 2
        elif by_surname and other and other == words[:len(other)] and words[len(other)] in _JOINING_WORDS:
            fit = 1
        else:
            continue
        found.append((fit, weight, name))
    if found:
        return max(found)[2]
    if len(key) < _SHORT_NAME:
        return None
    numbers = re.findall(r'\d+', key)
    close = process.extract(key, keys, scorer=fuzz.ratio, score_cutoff=cutoff, limit=5)
    close = [(score, names[name], name) for other, score, name in close if re.findall(r'\d+', other) == numbers]
    return max(close)[2] if close else None


def _find_artist(db_conn, artist: str, log_messages: List[str]) -> Optional[str]:
    with db_conn.cursor(cursor_factory=DictCursor) as cur:
        cur.execute(
            "SELECT author FROM public.score WHERE LOWER(author) IN (LOWER(%s), LOWER(%s)) "
            "ORDER BY LOWER(author) = LOWER(%s) DESC LIMIT 1",
            (artist, re.sub(r'^the\s+', '', artist, flags=re.IGNORECASE), artist),
        )
        row = cur.fetchone()
        if row:
            return row['author']
        cur.execute(
            "SELECT author, count(*) AS songs FROM public.score WHERE author <> '' GROUP BY author"
        )
        found = _closest_name(artist, {row['author']: row['songs'] for row in cur.fetchall()}, by_surname=True)
    log_messages.append(
        f"Artist '{artist}' read as '{found}'" if found else f"Artist '{artist}' is not in the library"
    )
    return found


_SONG_ROWS_SQL = "SELECT item_id, title, author, album FROM public.score WHERE "


def _closest_song(title: str, rows: List[Dict], cutoff: int = _NAME_CUTOFF) -> Optional[Dict]:
    by_title = {row['title']: row for row in reversed(rows) if row['title']}
    return by_title.get(_closest_name(title, {name: -len(name) for name in by_title}, cutoff=cutoff))


def _song_named_in(text: str, rows: List[Dict]) -> Optional[Dict]:
    words = _name_words(text)

    def is_most_of_it(row):
        title = _name_words(row['title'])
        at_an_edge = title in (words[:len(title)], words[len(words) - len(title):])
        return at_an_edge and 2 * len(''.join(title)) >= len(''.join(words)) > 0

    return max(filter(is_most_of_it, rows), key=lambda row: len(row['title']), default=None)


def _song_by_title(db_conn, title: str, *, one_artist_only: bool) -> Optional[Dict]:
    key = _name_key(title)
    with db_conn.cursor(cursor_factory=DictCursor) as cur:
        cur.execute(_SONG_ROWS_SQL + "LEFT(LOWER(title), LENGTH(%s)) = LOWER(%s)", (title, title))
        rows = [
            row for row in cur.fetchall()
            if key and key in (_name_key(row['title']), _name_key(_without_extra(row['title'])))
        ]
        authors = list({row['author'] for row in rows})
        if one_artist_only or len(authors) == 1:
            return min(rows, key=lambda row: len(row['title'])) if len(authors) == 1 else None
        if authors:
            cur.execute(
                "SELECT author, count(*) AS songs FROM public.score WHERE author = ANY(%s) GROUP BY author",
                (authors,),
            )
            songs = {row['author']: row['songs'] for row in cur.fetchall()}
            return max(rows, key=lambda row: (songs.get(row['author'], 0), -len(row['title'])))
        if len(key) < _LONG_NAME:
            return None
        cur.execute(
            _SONG_ROWS_SQL + "LEFT(LOWER(title), 1) = LOWER(%s) AND LENGTH(title) BETWEEN %s AND %s",
            (title[0], len(title) - 2, len(title) + 2),
        )
        return _closest_song(title, cur.fetchall(), _TITLE_CUTOFF)


def _resolve_song_row(
    db_conn, song_title: str, song_artist: str, log_messages: List[str]
) -> Optional[Dict]:
    artist, row = None, None
    if song_artist:
        with db_conn.cursor(cursor_factory=DictCursor) as cur:
            cur.execute(
                _SONG_ROWS_SQL + "LOWER(title) = LOWER(%s) AND LOWER(author) = LOWER(%s) LIMIT 1",
                (song_title, song_artist),
            )
            row = cur.fetchone()
            if row:
                return row
            artist = _find_artist(db_conn, song_artist, log_messages)
            if artist:
                cur.execute(
                    _SONG_ROWS_SQL + "LOWER(author) = LOWER(%s) OR author ~* %s "
                    "ORDER BY LOWER(author) = LOWER(%s) DESC, item_id",
                    (artist, _artist_word_regex(artist), artist),
                )
                rows = cur.fetchall()
                row = _closest_song(song_title, rows) or _song_named_in(song_title, rows)
    if not artist:
        row = _song_by_title(db_conn, song_title, one_artist_only=bool(song_artist))
    asked = f"'{song_title}'" + (f" by '{song_artist}'" if song_artist else '')
    log_messages.append(
        f"Song {asked} read as '{row['title']}' by '{row['author']}'" if row
        else f"Song {asked} is not in the library"
    )
    return row


def _find_album(db_conn, title: str, artist: Optional[str], log_messages: List[str]) -> Optional[Dict]:
    def plays(author):
        return set(_name_words(artist)) <= set(_name_words(author))

    with db_conn.cursor(cursor_factory=DictCursor) as cur:
        cur.execute(
            "SELECT album, author, count(*) AS songs FROM public.score WHERE album <> '' GROUP BY album, author"
        )
        rows = [row for row in cur.fetchall() if plays(row['author'])]
        songs: Dict[str, int] = {}
        for row in rows:
            songs[row['album']] = songs.get(row['album'], 0) + row['songs']
        found = _closest_name(title, songs)
        if not found:
            log_messages.append(f"Album '{title}' is not in the library")
            return None
        name = found if _name_key(found) == _name_key(title) else _without_extra(found)
        authors = {row['author'] for row in rows if row['album'] == found}
        artist = artist or (authors.pop() if len(authors) == 1 else '')
        cur.execute(
            "SELECT DISTINCT author FROM public.score WHERE LOWER(album) LIKE LOWER(%s)",
            (like_contains_pattern(name),),
        )
        shared = not all(plays(row['author']) for row in cur.fetchall())
    if name.lower() != title.lower():
        log_messages.append(f"Album '{title}' read as '{name}'" + (f" by '{artist}'" if artist else ''))
    return {'album': name, 'artist': artist, 'shared': shared}


def _artists_named(db_conn, names: List[str]) -> List[tuple]:
    typed = {_name_key(name): name for name in names}
    typed.pop('', None)
    with db_conn.cursor(cursor_factory=DictCursor) as cur:
        cur.execute("SELECT author, count(*) AS songs FROM public.score WHERE author <> '' GROUP BY author")
        rows = [(typed.get(_name_key(row['author'])), row['author'], row['songs']) for row in cur.fetchall()]
    named = sorted((row for row in rows if row[0]), key=lambda row: (len(row[0]), row[2]), reverse=True)
    return [(name, author) for name, author, _songs in named]


def _artist_titles(db_conn, artist: str) -> List[str]:
    with db_conn.cursor(cursor_factory=DictCursor) as cur:
        cur.execute("SELECT DISTINCT title FROM public.score WHERE LOWER(author) = LOWER(%s)", (artist,))
        return [_without_extra(row['title']) for row in cur.fetchall() if row['title']]


def _album_songs(db_conn, album: str, artist: str, count: int) -> List[Dict]:
    with db_conn.cursor(cursor_factory=DictCursor) as cur:
        cur.execute(
            _SONG_ROWS_SQL + "LOWER(album) LIKE LOWER(%s) ORDER BY album, file_path, title",
            (like_contains_pattern(album),),
        )
        rows = cur.fetchall()
    own = set(_name_words(artist))
    rows = [row for row in rows if own <= set(_name_words(row['author']))] or rows
    step = max(1, len(rows) // count)
    return rows[::step][:count]


def _artist_similarity_api_sync(artist: str, count: int, get_songs: int) -> Dict:
    from tasks.artist_gmm_manager import (
        find_similar_artists,
        get_artist_tracks,
        reverse_artist_map,
    )

    db_conn = get_db_connection()
    log_messages = []

    try:
        log_messages.append(f"Looking up artist in database: '{artist}'")
        found = _find_artist(db_conn, artist, log_messages)
        if found:
            log_messages.append(f"Found in database: '{found}'")
            artist = found
        else:
            log_messages.append(f"Artist not found in database, using original: '{artist}'")

        log_messages.append(f"Calling similarity API for: '{artist}'")
        similar_artists = find_similar_artists(artist, n=25)

        if not similar_artists:
            log_messages.append("Similarity API returned no results, trying fallback strategies")

            best_match = _closest_name(
                artist, {name: -len(name) for name in reverse_artist_map or {}}, by_surname=True
            )
            if best_match:
                log_messages.append(
                    f"Found fuzzy match in GMM index: '{best_match}' (from '{artist}')"
                )
                similar_artists = find_similar_artists(best_match, n=25)

            if not similar_artists:
                clean_artist = re.sub(r'[^\w\s]', '', artist).strip()
                if clean_artist != artist:
                    log_messages.append(f"Trying without special chars: '{clean_artist}'")
                    similar_artists = find_similar_artists(clean_artist, n=25)

        if not similar_artists:
            return {
                "songs": [],
                "message": "\n".join(log_messages) + f"\nNo similar artists found for '{artist}'",
            }

        total_indexed = len(reverse_artist_map or {})
        if total_indexed:
            scaled = max(_SIMILAR_ARTISTS_MIN, total_indexed // _SIMILAR_ARTISTS_LIBRARY_DIVISOR)
            if scaled < count:
                log_messages.append(
                    f"Similar-artist fanout scaled to library size: {count} -> {scaled} "
                    f"({total_indexed} artists indexed)"
                )
                count = scaled

        artist_names = [a['artist'] for a in similar_artists[:count]]
        log_messages.append(f"Found {len(artist_names)} similar artists")

        all_artist_names = [artist] + artist_names
        log_messages.append(
            f"Searching songs from {len(all_artist_names)} artists (original + similar)"
        )

        tracks_by_artist = [
            (name, vocal_filter.filter_rows(get_artist_tracks(name) or []))
            for name in all_artist_names
        ]
        available = _available_on_server(
            db_conn, [t.get('item_id') for _name, tracks in tracks_by_artist for t in tracks if t.get('item_id')]
        )
        per_artist = []
        for name, tracks in tracks_by_artist:
            tracks = [
                t for t in tracks
                if t.get('item_id') and (available is None or str(t.get('item_id')) in available)
            ]
            if tracks:
                random.shuffle(tracks)
                per_artist.append(
                    [
                        {
                            "item_id": t.get('item_id'),
                            "title": t.get('title', ''),
                            "artist": t.get('author', name),
                            "album": t.get('album', ''),
                        }
                        for t in tracks
                    ]
                )

        songs = []
        seen_ids = set()
        for round_index in range(max((len(t) for t in per_artist), default=0)):
            if len(songs) >= get_songs:
                break
            for tracks in per_artist:
                if round_index >= len(tracks):
                    continue
                s = tracks[round_index]
                if s['item_id'] in seen_ids:
                    continue
                songs.append(s)
                seen_ids.add(s['item_id'])
                if len(songs) >= get_songs:
                    break

        log_messages.append(
            f"Retrieved {len(songs)} songs interleaved across {len(per_artist)} artist(s) "
            "(one per artist per round, seed artist first)"
        )

        component_matches = []
        for artist_name in all_artist_names:
            artist_songs = [s for s in songs if s['artist'] == artist_name]
            if artist_songs:
                component_matches.append(
                    {
                        "artist": artist_name,
                        "is_original": artist_name == artist,
                        "song_count": len(artist_songs),
                        "songs": artist_songs,
                    }
                )

        return {
            "songs": songs,
            "similar_artists": artist_names,
            "component_matches": component_matches,
            "message": "\n".join(log_messages),
        }
    finally:
        db_conn.close()


def _text_search_sync(
    description: str,
    tempo_filter: Optional[str],
    energy_filter: Optional[str],
    get_songs: int,
    steering: Optional[List[Dict]] = None,
) -> Dict:
    from tasks.clap_text_search import search_by_text
    from config import CLAP_ENABLED

    log_messages = []
    try:
        if not CLAP_ENABLED:
            log_messages.append("CLAP text search is disabled")
            return {
                "songs": [],
                "message": "CLAP text search is not enabled. Please enable CLAP_ENABLED in config.",
            }

        if not description:
            return {"songs": [], "message": "No description provided for text search"}

        limit = int(get_songs) if get_songs else 200
        steered = ', '.join(f"{t['term']} x{t['weight']:g}" for t in steering or [])
        log_messages.append(
            f"CLAP text search: '{description}' (pool up to {limit})"
            + (f", steered toward {steered} with the DCLAP concept model" if steered else "")
        )

        clap_results = search_by_text(description, limit=limit, steering=steering or None)
        if not clap_results:
            log_messages.append("No results from CLAP text search")
            return {"songs": [], "message": "\n".join(log_messages)}

        songs = [
            {
                "item_id": r['item_id'],
                "title": r['title'],
                "artist": r['author'],
                "album": r.get('album', ''),
            }
            for r in clap_results
        ]
        log_messages.append(
            f"CLAP returned {len(songs)} songs (similarity order; any tempo/energy/genre "
            f"filter is applied downstream as a soft re-rank, not a cut)"
        )
        return {"songs": songs, "message": "\n".join(log_messages)}
    except Exception:
        logger.exception("Error in CLAP text search")
        log_messages.append("Error in text search: check container logs")
        return {"songs": [], "message": "\n".join(log_messages)}


def _seed_profile(seeds: List[Dict]) -> Optional[Dict]:
    artists = [
        (s.get('name') or s.get('artist') or '').strip()
        for s in seeds if (s.get('type') or '').lower() == 'artist'
    ]
    songs = [
        ((s.get('title') or '').strip(), (s.get('artist') or '').strip())
        for s in seeds if (s.get('type') or '').lower() == 'song'
    ]
    conditions, params = [], []
    for name in artists:
        if name:
            conditions.append("LOWER(author) = LOWER(%s)")
            params.append(name)
    for title, artist in songs:
        if title and artist:
            conditions.append("(LOWER(title) = LOWER(%s) AND LOWER(author) = LOWER(%s))")
            params.extend([title, artist])
    if not conditions:
        return None
    db_conn = get_db_connection()
    try:
        with db_conn.cursor() as cur:
            cur.execute(
                "SELECT avg(energy), avg(tempo), count(*) FROM public.score WHERE "
                + " OR ".join(conditions),
                params,
            )
            energy, tempo, count = cur.fetchone()
    finally:
        db_conn.close()
    if not count or energy is None:
        return None
    return {'energy': float(energy), 'tempo': float(tempo) if tempo is not None else None}


def _journey_end_row(db_conn, seed: Dict, log_messages: List[str]):
    if (seed.get('type') or '').lower() == 'song':
        return _resolve_song_row(
            db_conn, (seed.get('title') or '').strip(), (seed.get('artist') or '').strip(), log_messages
        )
    name = (seed.get('name') or seed.get('artist') or '').strip()
    if not name:
        return None
    availability, availability_params = _server_availability_filter()
    where = f" AND {availability}" if availability else ''
    with db_conn.cursor(cursor_factory=DictCursor) as cur:
        cur.execute(
            "SELECT item_id, title, author, album FROM public.score "
            "WHERE LOWER(author) = LOWER(%s) AND COALESCE(duration, 200) >= 90 "
            r"AND title !~* '\m(intro|outro|skit|interlude)\M'" + where
            + " ORDER BY md5(item_id) LIMIT 1",
            [name] + availability_params,
        )
        return cur.fetchone()


def _journey_sync(start_seed: Dict, end_seed: Dict, length: int) -> Dict:
    from tasks.path_manager import find_path_between_songs

    log_messages: List[str] = []
    db_conn = get_db_connection()
    try:
        ends = []
        for seed in (start_seed, end_seed):
            row = _journey_end_row(db_conn, seed, log_messages)
            if not row:
                label = seed.get('title') or seed.get('name') or '?'
                log_messages.append(f"journey: '{label}' was not found in the library")
                return {"songs": [], "message": "\n".join(log_messages)}
            ends.append(row)
    finally:
        db_conn.close()

    path, _distance = find_path_between_songs(ends[0]['item_id'], ends[1]['item_id'], max(2, int(length)))
    songs = [
        {
            "item_id": s['item_id'],
            "title": s.get('title', ''),
            "artist": s.get('author', ''),
            "album": s.get('album', ''),
        }
        for s in path or []
    ]
    log_messages.append(
        f"journey: {len(songs)} songs from '{ends[0]['title']}' to '{ends[1]['title']}' "
        "(song path, order kept)"
    )
    return {"songs": songs, "message": "\n".join(log_messages)}


def _song_similarity_api_sync(song_title: str, song_artist: str, get_songs: int) -> Dict:
    from tasks.ivf_manager import find_nearest_neighbors_by_id

    get_songs = int(get_songs) if get_songs is not None else 100

    db_conn = get_db_connection()
    log_messages = []

    try:
        if not song_title or not song_title.strip():
            return {
                "songs": [],
                "message": "ERROR: song_similarity requires a valid song title! If you don't have a specific title, use ai_brainstorm instead.",
            }
        if not song_artist or not song_artist.strip():
            return {
                "songs": [],
                "message": "ERROR: song_similarity requires an artist name! Both title and artist are required.",
            }

        log_messages.append(f"Looking up song in database: '{song_title}' by '{song_artist}'")

        seed = _resolve_song_row(db_conn, song_title, song_artist, log_messages)

        if not seed:
            return {
                "songs": [],
                "message": "\n".join(log_messages)
                + f"\nSong '{song_title}' by '{song_artist}' not found in database",
            }

        seed_id = seed['item_id']
        actual_title = seed['title']
        actual_artist = seed['author']
        log_messages.append(f"Found: '{actual_title}' by '{actual_artist}'")

        similar_results = find_nearest_neighbors_by_id(
            seed_id, n=get_songs + 1, eliminate_duplicates=False, radius_similarity=False
        )

        similar_ids = [r['item_id'] for r in similar_results if r['item_id'] != seed_id][:get_songs]

        if not similar_ids:
            songs = []
        else:
            id_to_order = {item_id: i for i, item_id in enumerate(similar_ids)}

            with db_conn.cursor(cursor_factory=DictCursor) as cur:
                placeholders = ','.join(['%s'] * len(similar_ids))
                cur.execute(
                    f"""
                    SELECT item_id, title, author, album
                    FROM public.score
                    WHERE item_id IN ({placeholders})
                """,
                    similar_ids,
                )
                results = cur.fetchall()

            sorted_results = sorted(results, key=lambda r: id_to_order.get(r['item_id'], 999999))
            songs = [
                {
                    "item_id": r['item_id'],
                    "title": r['title'],
                    "artist": r['author'],
                    "album": r.get('album', ''),
                }
                for r in sorted_results
            ]

        log_messages.append(f"Retrieved {len(songs)} similar songs")

        return {"songs": songs, "message": "\n".join(log_messages)}
    finally:
        db_conn.close()


def _alchemy_collect_seed_ids(cur, add_items):
    seed_ids = []
    for item in add_items:
        item_type = item.get('type', 'artist')
        item_id_val = item.get('id', '')
        if item_type == 'artist':
            cur.execute(
                "SELECT item_id FROM public.score WHERE LOWER(author) = LOWER(%s) LIMIT 10",
                (item_id_val,),
            )
            seed_ids.extend([r['item_id'] for r in cur.fetchall()])
        elif item_type == 'song' and ' by ' in item_id_val:
            parts = item_id_val.rsplit(' by ', 1)
            cur.execute(
                "SELECT item_id FROM public.score WHERE LOWER(title) = LOWER(%s) AND LOWER(author) = LOWER(%s) LIMIT 1",
                (parts[0].strip(), parts[1].strip()),
            )
            row = cur.fetchone()
            if row:
                seed_ids.append(row['item_id'])
        elif item_type == 'song' and item_id_val:
            seed_ids.append(item_id_val)
    return seed_ids


def _is_alchemy_song_ref(item: Dict) -> bool:
    return item.get('type') == 'song' and ' by ' in str(item.get('id') or '')


def _resolve_alchemy_song(db_conn, item_id_val: str, log_messages: List[str]) -> Optional[Dict]:
    title, _, artist = item_id_val.rpartition(' by ')
    row = _resolve_song_row(db_conn, title.strip(), artist.strip(), log_messages)
    if row:
        log_messages.append(f"alchemy: resolved '{item_id_val}' -> '{row['title']}' by '{row['author']}'")
        return {'type': 'song', 'id': row['item_id']}
    log_messages.append(f"alchemy: song '{item_id_val}' not found in library, seed skipped")
    return None


def _resolve_alchemy_items(items, log_messages: List[str]) -> List[Dict]:
    dict_items = [i for i in (items or []) if isinstance(i, dict)]
    db_conn = get_db_connection() if any(_is_alchemy_song_ref(i) for i in dict_items) else None
    try:
        out: List[Dict] = []
        for item in dict_items:
            if _is_alchemy_song_ref(item):
                resolved = _resolve_alchemy_song(db_conn, str(item.get('id') or ''), log_messages)
                if resolved is not None:
                    out.append(resolved)
            else:
                out.append(item)
        return out
    finally:
        if db_conn is not None:
            db_conn.close()


def _alchemy_top_seed_genres(cur, seed_ids):
    if not seed_ids:
        return []
    ph = ','.join(['%s'] * len(seed_ids))
    cur.execute(
        f"""
        SELECT unnest(string_to_array(mood_vector, ',')) AS tag
        FROM public.score
        WHERE item_id IN ({ph})
        AND mood_vector IS NOT NULL AND mood_vector != ''
    """,
        seed_ids,
    )
    seed_genre_scores = {}
    for r in cur:
        tag = r['tag'].strip()
        if ':' not in tag:
            continue
        name, score_str = tag.split(':', 1)
        name = name.strip()
        try:
            seed_genre_scores[name] = seed_genre_scores.get(name, 0) + float(score_str)
        except ValueError:
            pass
    return sorted(seed_genre_scores, key=seed_genre_scores.get, reverse=True)[:3]


def _alchemy_result_genres(cur, result_ids):
    if not result_ids:
        return {}
    ph2 = ','.join(['%s'] * len(result_ids))
    cur.execute(
        f"""
        SELECT item_id, mood_vector
        FROM public.score
        WHERE item_id IN ({ph2})
    """,
        result_ids,
    )
    return {r['item_id']: parse_tag_score_pairs(r['mood_vector'] or '') for r in cur}


def _alchemy_apply_genre_filter(cur, songs, add_items, log_messages):
    seed_ids = _alchemy_collect_seed_ids(cur, add_items)
    top_seed_genres = _alchemy_top_seed_genres(cur, seed_ids)
    if not top_seed_genres:
        return songs

    result_genres = _alchemy_result_genres(cur, [s['item_id'] for s in songs])

    filtered = []
    for s in songs:
        g = result_genres.get(s['item_id'], {})
        if not g or any(g.get(tg, 0) >= 0.2 for tg in top_seed_genres):
            filtered.append(s)

    if len(filtered) < len(songs) * 0.4:
        return songs

    removed = len(songs) - len(filtered)
    if removed > 0:
        log_messages.append(
            f"Genre filter: removed {removed} off-genre songs (seed genres: {', '.join(top_seed_genres[:3])})"
        )
    return filtered


def _alchemy_genre_filter(songs, add_items, log_messages):
    if not songs or not add_items:
        return songs
    try:
        db_conn_gc = get_db_connection()
        try:
            with db_conn_gc.cursor(cursor_factory=DictCursor) as cur:
                return _alchemy_apply_genre_filter(cur, songs, add_items, log_messages)
        finally:
            db_conn_gc.close()
    except Exception as e:
        logger.warning(f"Alchemy genre filter failed (non-fatal): {e}")
        return songs


def _alchemy_log_items(log_messages, add_items, subtract_items):
    log_messages.append(
        f"Song Alchemy: ADD {len(add_items)} items"
        + (f", SUBTRACT {len(subtract_items)} items" if subtract_items else "")
    )
    for item in add_items:
        log_messages.append(f"  + ADD {item.get('type', 'unknown')}: {item.get('id', 'unknown')}")
    for item in subtract_items or []:
        log_messages.append(
            f"  - SUBTRACT {item.get('type', 'unknown')}: {item.get('id', 'unknown')}"
        )


def _song_alchemy_sync(
    add_items: List[Dict], subtract_items: Optional[List[Dict]] = None, get_songs: int = 100
) -> Dict:
    from tasks.song_alchemy import song_alchemy

    log_messages = []

    try:
        _alchemy_log_items(log_messages, add_items, subtract_items)

        add_items = _resolve_alchemy_items(add_items, log_messages)
        if subtract_items:
            subtract_items = _resolve_alchemy_items(subtract_items, log_messages)

        result = song_alchemy(
            add_items=add_items, subtract_items=subtract_items, n_results=get_songs
        )

        raw_songs = result.get('results', [])
        songs = [
            {
                "item_id": s['item_id'],
                "title": s['title'],
                "artist": s.get('author', s.get('artist', '')),
                "album": s.get('album', ''),
            }
            for s in raw_songs
        ]
        log_messages.append(f"Retrieved {len(songs)} songs from alchemy")

        songs = _alchemy_genre_filter(songs, add_items, log_messages)

        return {"songs": songs, "message": "\n".join(log_messages)}

    except Exception:
        logger.exception("Error in song alchemy")
        log_messages.append("Error: song alchemy failed. Check the container logs.")
        return {"songs": [], "message": "\n".join(log_messages)}


def _database_genre_query_sync(
    genres: Optional[List[str]] = None,
    get_songs: int = 100,
    moods: Optional[List[str]] = None,
    tempo_min: Optional[float] = None,
    tempo_max: Optional[float] = None,
    energy_min: Optional[float] = None,
    energy_max: Optional[float] = None,
    key: Optional[str] = None,
    scale: Optional[str] = None,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
    min_rating: Optional[int] = None,
    album: Optional[str] = None,
    artist: Union[str, List[str], None] = None,
    other_features: Optional[List[str]] = None,
    candidate_item_ids: Optional[List[str]] = None,
    voices: Optional[List[str]] = None,
    score_threshold: Optional[float] = None,
    instrumental: Optional[bool] = None,
    fuzzy_match: bool = False,
    exclude_artists: Optional[List[str]] = None,
    exclude_genres: Optional[List[str]] = None,
    duration_min: Optional[float] = None,
    duration_max: Optional[float] = None,
    added_within_days: Optional[int] = None,
) -> Dict:
    get_songs = int(get_songs) if get_songs is not None else 100

    db_conn = get_db_connection()
    log_messages = []

    genres, moods, other_features, reroute_msg = _reroute_other_feature_labels(
        genres, moods, other_features
    )
    if reroute_msg:
        log_messages.append(reroute_msg)

    if moods:
        merged_other = list(other_features or [])
        for mood in moods:
            if mood not in merged_other:
                merged_other.append(mood)
        other_features = merged_other
        log_messages.append(
            f"moods {moods} matched against other_features only (never mood_vector)"
        )
        moods = None

    pool_order_index = None
    if candidate_item_ids:
        pool_order_index = {iid: i for i, iid in enumerate(candidate_item_ids)}

    try:
        with db_conn.cursor(cursor_factory=DictCursor) as cur:
            conditions = []
            params = []

            matching = vocal_filter.current().matching_ids
            if matching is not None:
                conditions.append("item_id = ANY(%s)")
                params.append(list(matching))
            availability, availability_params = _server_availability_filter()
            if availability:
                conditions.append(availability)
                params.extend(availability_params)
                log_messages.append("Searching only the songs on the selected server")

            if candidate_item_ids:
                conditions.append("item_id = ANY(%s)")
                params.append(list(candidate_item_ids))

            effective_threshold = float(score_threshold) if score_threshold is not None else 0.5
            mood_vector_threshold = effective_threshold
            other_features_threshold = effective_threshold

            has_genre_filter = False
            if genres:
                genre_conditions = []
                for genre in genres:
                    genre_conditions.append(_MOOD_VECTOR_GE_SQL)
                    params.append(f"(?i)(?:^|,)\\s*{re.escape(genre)}:(\\d+\\.?\\d*)")
                    params.append(mood_vector_threshold)
                conditions.append("(" + " OR ".join(genre_conditions) + ")")
                has_genre_filter = True

            has_voice_filter = False
            female_exclusions = female_voice_exclusions(voices)
            if female_exclusions:
                for female in female_exclusions:
                    conditions.append(_MOOD_VECTOR_LT_SQL)
                    params.append(f"(?i)(?:^|,)\\s*{re.escape(female)}:(\\d+\\.?\\d*)")
                    params.append(_EXCLUDE_GENRE_SCORE)
                log_messages.append(
                    f"voices {voices} applied as exclude {female_exclusions} "
                    f"(tag score < {_EXCLUDE_GENRE_SCORE})"
                )
            elif voices:
                voice_conditions = []
                for voice in voices:
                    voice_conditions.append(_MOOD_VECTOR_GE_SQL)
                    params.append(f"(?i)(?:^|,)\\s*{re.escape(voice)}:(\\d+\\.?\\d*)")
                    params.append(mood_vector_threshold)
                if len(voice_conditions) == 1:
                    conditions.append(voice_conditions[0])
                else:
                    conditions.append("(" + " OR ".join(voice_conditions) + ")")
                has_voice_filter = True

            has_instrumental_filter = False
            if instrumental is not None:
                if isinstance(instrumental, str):
                    instrumental = instrumental.strip().lower() in ('true', '1', 'yes')
                instrumental = bool(instrumental)
                if instrumental:
                    conditions.append(_MOOD_VECTOR_GE_SQL)
                    params.append(_INSTRUMENTAL_REGEX)
                    params.append(mood_vector_threshold)
                    has_instrumental_filter = True
                else:
                    conditions.append(_MOOD_VECTOR_LT_SQL)
                    params.append(_INSTRUMENTAL_REGEX)
                    params.append(mood_vector_threshold)

            has_other_filter = False
            other_confidence_threshold = other_features_threshold
            if other_features:
                other_conditions = []
                for of in other_features:
                    other_conditions.append(
                        "COALESCE(CAST(NULLIF(SUBSTRING(other_features FROM %s), '') AS NUMERIC), 0) >= %s"
                    )
                    params.append(f"(?i)(?:^|,)\\s*{re.escape(of)}:(\\d+\\.?\\d*)")
                    params.append(other_confidence_threshold)
                if len(other_conditions) == 1:
                    conditions.append(other_conditions[0])
                else:
                    conditions.append("(" + " OR ".join(other_conditions) + ")")
                has_other_filter = True

            if tempo_min is not None:
                conditions.append("tempo >= %s")
                params.append(tempo_min)
            if tempo_max is not None:
                conditions.append("tempo <= %s")
                params.append(tempo_max)
            if energy_min is not None:
                conditions.append("energy >= %s")
                params.append(energy_min)
            if energy_max is not None:
                conditions.append("energy <= %s")
                params.append(energy_max)

            if key:
                conditions.append("key = %s")
                params.append(_normalize_key_name(key))

            if scale:
                conditions.append("LOWER(scale) = LOWER(%s)")
                params.append(scale)

            if year_min is not None:
                conditions.append("year >= %s")
                params.append(int(year_min))
            if year_max is not None:
                conditions.append("year <= %s")
                params.append(int(year_max))

            if min_rating is not None:
                conditions.append("rating >= %s")
                params.append(int(min_rating))

            if duration_min is not None:
                conditions.append("duration >= %s")
                params.append(float(duration_min))
            if duration_max is not None:
                conditions.append("duration <= %s")
                params.append(float(duration_max))

            if added_within_days:
                conditions.append("created_at >= NOW() - (%s * INTERVAL '1 day')")
                params.append(int(added_within_days))

            if album:
                conditions.append("LOWER(album) LIKE LOWER(%s)")
                params.append(like_contains_pattern(album))

            artists = [artist] if isinstance(artist, str) and artist else list(artist or [])
            if artists:
                if fuzzy_match:
                    by_one_of_them = "author ~* %s"
                    params.extend(_artist_word_regex(name) for name in artists)
                else:
                    by_one_of_them = """
                        LOWER(REPLACE(REPLACE(REPLACE(REPLACE(author, '-', ''), '\u2010', ''), '/', ''), '''', ''))
                        =
                        LOWER(REPLACE(REPLACE(REPLACE(REPLACE(%s, '-', ''), '\u2010', ''), '/', ''), '''', ''))
                    """
                    params.extend(artists)
                conditions.append("(" + " OR ".join([by_one_of_them] * len(artists)) + ")")

            for ex_artist in exclude_artists or []:
                if not isinstance(ex_artist, str) or not ex_artist.strip():
                    continue
                conditions.append("""
                    LOWER(REPLACE(REPLACE(REPLACE(REPLACE(author, '-', ''), '\u2010', ''), '/', ''), '''', ''))
                    <>
                    LOWER(REPLACE(REPLACE(REPLACE(REPLACE(%s, '-', ''), '\u2010', ''), '/', ''), '''', ''))
                """)
                params.append(ex_artist.strip())

            for ex_genre in exclude_genres or []:
                if not isinstance(ex_genre, str) or not ex_genre.strip():
                    continue
                conditions.append(_MOOD_VECTOR_LT_SQL)
                params.append(f"(?i)(?:^|,)\\s*{re.escape(ex_genre.strip())}:(\\d+\\.?\\d*)")
                params.append(_EXCLUDE_GENRE_SCORE)

            where_clause = " AND ".join(conditions) if conditions else "1=1"
            params.append(get_songs)

            if pool_order_index is not None:
                order_clause = ""
            elif album:
                order_clause = "ORDER BY album, file_path, title"
            else:
                order_clause = "ORDER BY RANDOM()"

            if has_genre_filter or has_voice_filter or has_other_filter or has_instrumental_filter:
                score_parts = []
                score_params = []
                if has_genre_filter:
                    for genre in genres:
                        score_parts.append(_MOOD_VECTOR_SCORE_SQL)
                        score_params.append(f"(?i)(?:^|,)\\s*{re.escape(genre)}:(\\d+\\.?\\d*)")
                if has_voice_filter:
                    for voice in voices:
                        score_parts.append(_MOOD_VECTOR_SCORE_SQL)
                        score_params.append(f"(?i)(?:^|,)\\s*{re.escape(voice)}:(\\d+\\.?\\d*)")
                if has_instrumental_filter:
                    score_parts.append(_MOOD_VECTOR_SCORE_SQL)
                    score_params.append(_INSTRUMENTAL_REGEX)
                if has_other_filter:
                    for of in other_features:
                        score_parts.append("""
                            COALESCE(
                                CAST(
                                    NULLIF(
                                        SUBSTRING(other_features FROM %s),
                                        ''
                                    ) AS NUMERIC
                                ),
                                0
                            )
                        """)
                        score_params.append(f"(?i)(?:^|,)\\s*{re.escape(of)}:(\\d+\\.?\\d*)")

                relevance_expr = " + ".join(score_parts)
                all_params = score_params + params

                inner_order = (
                    "ORDER BY relevance_score DESC, RANDOM()"
                    if pool_order_index is None
                    else "ORDER BY relevance_score DESC"
                )
                query = f"""
                    SELECT item_id, title, author, album,
                           ({relevance_expr}) AS relevance_score
                    FROM public.score
                    WHERE {where_clause}
                    {inner_order}
                    LIMIT %s
                """
                cur.execute(query, all_params)
            else:
                query = f"""
                    SELECT item_id, title, author, album
                    FROM public.score
                    WHERE {where_clause}
                    {order_clause}
                    LIMIT %s
                """
                cur.execute(query, params)

            results = cur.fetchall()

        songs = [
            {
                "item_id": r['item_id'],
                "title": r['title'],
                "artist": r['author'],
                "album": r.get('album', ''),
            }
            for r in results
        ]

        if pool_order_index is not None:
            songs.sort(key=lambda s: pool_order_index.get(s['item_id'], 10**9))

        filters = []
        if candidate_item_ids:
            filters.append(f"pool_size: {len(candidate_item_ids)}")
        if genres:
            filters.append(f"genres: {', '.join(genres)}")
        if voices:
            filters.append(f"voices: {', '.join(voices)}")
        if other_features:
            filters.append(f"moods: {', '.join(other_features)}")
        if tempo_min or tempo_max:
            filters.append(f"tempo: {tempo_min or 'any'}-{tempo_max or 'any'}")
        if energy_min or energy_max:
            filters.append(f"energy: {energy_min or 'any'}-{energy_max or 'any'}")
        if key:
            filters.append(f"key: {key}")
        if scale:
            filters.append(f"scale: {scale}")
        if year_min or year_max:
            filters.append(f"year: {year_min or 'any'}-{year_max or 'any'}")
        if min_rating:
            filters.append(f"min_rating: {min_rating}")
        if duration_min is not None or duration_max is not None:
            filters.append(
                f"duration: {duration_min if duration_min is not None else 'any'}-"
                f"{duration_max if duration_max is not None else 'any'}s"
            )
        if added_within_days:
            filters.append(f"added in the last {added_within_days} days")
        if album:
            filters.append(f"album: {album}")
        if artists:
            filters.append(f"artist: {' or '.join(artists)}")
        if instrumental is not None:
            filters.append(f"instrumental: {instrumental}")
        if exclude_artists:
            filters.append(f"exclude_artists: {', '.join(exclude_artists)}")
        if exclude_genres:
            filters.append(f"exclude_genres: {', '.join(exclude_genres)}")

        log_messages.append(
            f"Found {len(songs)} songs matching {', '.join(filters) if filters else 'all criteria'}"
        )

        return {"songs": songs, "message": "\n".join(log_messages)}
    finally:
        db_conn.close()


def _lyrics_search_sync(query: str, get_songs: int) -> Dict:
    from config import LYRICS_ENABLED

    log_messages = []

    if not LYRICS_ENABLED:
        return {
            "songs": [],
            "message": "lyrics_search is disabled (set LYRICS_ENABLED=true in config to enable)",
        }

    text = (query or '').strip()
    if not text:
        return {"songs": [], "message": "lyrics_search requires a non-empty query"}

    try:
        from tasks.lyrics_manager import search_by_text

        log_messages.append(f"Lyrics search: '{text}'")
        results = search_by_text(text, limit=int(get_songs) if get_songs else 200, artist_cap=0)
        if not results:
            log_messages.append("No lyrics matched (index empty, not loaded, or no semantic match)")
            return {"songs": [], "message": "\n".join(log_messages)}

        songs = [
            {
                "item_id": r['item_id'],
                "title": r.get('title', ''),
                "artist": r.get('author', ''),
                "album": r.get('album', ''),
            }
            for r in results
        ]
        log_messages.append(f"Lyrics search returned {len(songs)} songs")
        return {"songs": songs, "message": "\n".join(log_messages)}
    except Exception:
        logger.exception("lyrics_search failed")
        return {"songs": [], "message": "lyrics_search error. Check the container logs."}


def _extract_json_object(raw: str) -> Optional[Dict]:
    if not raw:
        return None
    text = raw.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1]
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0]
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0]
    text = text.strip()
    try:
        whole = json.loads(text)
        return whole if isinstance(whole, dict) else None
    except (ValueError, TypeError):
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _clamp_recipe(recipe: Dict, grounding_filter: Optional[Dict] = None) -> Dict:
    import config
    from tasks.ai.vocab import GENRE_VOCAB

    def _norm(s):
        return re.sub(r"[^a-z0-9]", "", str(s).lower())

    def _clamp_to_vocab(values, vocab):
        canon = {_norm(v): v for v in vocab}
        out, seen = [], set()
        for v in values or []:
            key = _norm(v)
            if key and key in canon and key not in seen:
                out.append(canon[key])
                seen.add(key)
        return out

    def _as_list(v):
        if isinstance(v, list):
            return v
        if v in (None, ""):
            return []
        return [v]

    def _num(v, lo, hi):
        try:
            n = float(v)
        except (TypeError, ValueError):
            return None
        return max(lo, min(hi, n))

    def _clean_strings(values, cap):
        out, seen = [], set()
        for v in values or []:
            s = str(v).strip()
            key = s.lower()
            if s and key not in seen:
                out.append(s)
                seen.add(key)
            if len(out) >= cap:
                break
        return out

    raw_filters = recipe.get("filters") if isinstance(recipe.get("filters"), dict) else {}
    ground = grounding_filter if isinstance(grounding_filter, dict) else {}

    def _ground_first(key):
        merged = list(_as_list(ground.get(key))) + list(_as_list(raw_filters.get(key)))
        return merged

    def _ground_wins(key):
        v = ground.get(key)
        return v if v is not None and v != '' else raw_filters.get(key)

    year_min = _num(_ground_wins("year_min"), 1900, 2100)
    year_max = _num(_ground_wins("year_max"), 1900, 2100)
    year_min = int(year_min) if year_min is not None else None
    year_max = int(year_max) if year_max is not None else None
    if year_min is not None and year_max is not None and year_min > year_max:
        year_min, year_max = year_max, year_min

    energy_min = _num(_ground_wins("energy_min"), 0.0, 1.0)
    energy_max = _num(_ground_wins("energy_max"), 0.0, 1.0)
    if energy_min is not None and energy_max is not None and energy_min > energy_max:
        energy_min, energy_max = energy_max, energy_min

    tempo_min = _num(_ground_wins("tempo_min"), config.TEMPO_MIN_BPM, config.TEMPO_MAX_BPM)
    tempo_max = _num(_ground_wins("tempo_max"), config.TEMPO_MIN_BPM, config.TEMPO_MAX_BPM)
    if tempo_min is not None and tempo_max is not None and tempo_min > tempo_max:
        tempo_min, tempo_max = tempo_max, tempo_min

    seed_artists = (
        _clean_strings(_as_list(recipe.get("seed_artists")), config.AI_BRAINSTORM_SEED_ARTISTS_MAX)
        if config.AI_BRAINSTORM_USE_ARTIST_SEEDS
        else []
    )

    return {
        "filters": {
            "genres": _clamp_to_vocab(_ground_first("genres"), GENRE_VOCAB),
            "moods": _clamp_to_vocab(_ground_first("moods"), config.OTHER_FEATURE_LABELS),
            "voices": _clamp_to_vocab(_ground_first("voices"), config.VOICE_VOCAB),
            "year_min": year_min,
            "year_max": year_max,
            "energy_min": energy_min,
            "energy_max": energy_max,
            "tempo_min": tempo_min,
            "tempo_max": tempo_max,
        },
        "sound_descriptions": _clean_strings(
            _as_list(recipe.get("sound_descriptions")), config.AI_BRAINSTORM_SOUND_DESCRIPTIONS_MAX
        ),
        "seed_artists": seed_artists,
        "lyric_themes": _clean_strings(
            _as_list(recipe.get("lyric_themes")), config.AI_BRAINSTORM_LYRIC_THEMES_MAX
        ),
    }


def _ai_brainstorm_sync(
    user_request: str,
    ai_config: Dict,
    get_songs: int,
    grounding_filter: Optional[Dict] = None,
    gate_filter: Optional[Dict] = None,
) -> Dict:
    import config
    from tasks.ai.api import generate_text as _ai_generate_text
    from tasks.ai.prompts import build_ai_brainstorm_prompt

    get_songs = int(get_songs) if get_songs is not None else 200
    log_messages = [f"Brainstorming a grounded search recipe for: {user_request}"]
    gate = gate_filter if isinstance(gate_filter, dict) else {}
    if grounding_filter:
        log_messages.append(f"   grounding: recipe constrained by {grounding_filter}")
    if gate:
        log_messages.append(f"   gate: every channel constrained by {gate}")

    prompt = build_ai_brainstorm_prompt(user_request)
    raw_response = _ai_generate_text(prompt, ai_config, skip_delay=True, max_tokens=1500)

    if raw_response.startswith("Error:"):
        logger.warning("Brainstorm AI call failed: %s", raw_response)
        return {"songs": [], "message": "AI brainstorm failed; check the container logs."}

    parsed = _extract_json_object(raw_response)
    if parsed is None:
        logger.warning(
            "Brainstorm recipe parse failed. Raw response (first 2000 chars): %s",
            raw_response[:2000],
        )
        return {
            "songs": [],
            "message": "AI brainstorm could not produce a recipe; check the container logs.",
        }

    recipe = _clamp_recipe(parsed, grounding_filter)
    filt = recipe["filters"]

    log_messages.append(
        "Recipe: genres={g} moods={m} voices={v} year={y0}-{y1} energy={e0}-{e1} | "
        "descriptions={nd} artists={na} lyric_themes={nl}".format(
            g=filt["genres"] or "-",
            m=filt["moods"] or "-",
            v=filt["voices"] or "-",
            y0=filt["year_min"] if filt["year_min"] is not None else "any",
            y1=filt["year_max"] if filt["year_max"] is not None else "any",
            e0=filt["energy_min"] if filt["energy_min"] is not None else "any",
            e1=filt["energy_max"] if filt["energy_max"] is not None else "any",
            nd=len(recipe["sound_descriptions"]),
            na=len(recipe["seed_artists"]),
            nl=len(recipe["lyric_themes"]),
        )
    )

    found_songs: List[Dict] = []
    seen_ids: set = set()
    seen_keys: set = set()

    def _add_one(s):
        iid = s.get("item_id")
        if not iid or iid in seen_ids:
            return False
        key = (s.get("title", "").strip().lower(), s.get("artist", "").strip().lower())
        if key in seen_keys:
            return False
        found_songs.append(
            {
                "item_id": iid,
                "title": s.get("title", ""),
                "artist": s.get("artist", ""),
                "album": s.get("album", ""),
            }
        )
        seen_ids.add(iid)
        seen_keys.add(key)
        return True

    def _add_batch(songs, channel):
        added = 0
        for s in songs or []:
            if len(found_songs) >= get_songs:
                break
            if _add_one(s):
                added += 1
        if added:
            log_messages.append(f"   {channel}: +{added} (pool {len(found_songs)})")
        return added

    def _energy_to_raw(value):
        return energy_to_raw(value)

    _POSITIVE_GATE_KEYS = (
        'key', 'scale', 'min_rating', 'instrumental', 'album', 'duration_min', 'duration_max',
        'added_within_days',
    )
    _EXCLUDE_GATE_KEYS = ('exclude_artists', 'exclude_genres')

    def _gate_subset(keys):
        return {k: gate[k] for k in keys if gate.get(k) not in (None, '', [], {})}

    def _requery(songs, **kwargs):
        ids = [s.get("item_id") for s in (songs or []) if s.get("item_id")]
        if not ids:
            return []
        return (
            _database_genre_query_sync(
                get_songs=len(ids), candidate_item_ids=ids, **kwargs
            ).get("songs")
            or []
        )

    def _channel_gate(songs, year_min, year_max, label="channel"):
        songs = songs or []
        excludes = _gate_subset(_EXCLUDE_GATE_KEYS)
        if excludes:
            songs = _requery(songs, **excludes)
            if not songs:
                return []

        positive = _gate_subset(_POSITIVE_GATE_KEYS)
        if year_min is not None:
            positive['year_min'] = year_min
        if year_max is not None:
            positive['year_max'] = year_max
        if not positive:
            return songs

        gated = _requery(songs, **positive)
        if not gated and songs:
            log_messages.append(
                f"   gate: {label} emptied by the grounding filter; kept it ungated"
            )
            return songs
        return gated

    def _run_filter(year_min, year_max, use_scored):
        return (
            _database_genre_query_sync(
                genres=filt["genres"] or None,
                get_songs=get_songs,
                moods=(filt["moods"] or None) if use_scored else None,
                tempo_min=filt["tempo_min"] if use_scored else None,
                tempo_max=filt["tempo_max"] if use_scored else None,
                energy_min=_energy_to_raw(filt["energy_min"])
                if (use_scored and filt["energy_min"] is not None)
                else None,
                energy_max=_energy_to_raw(filt["energy_max"])
                if (use_scored and filt["energy_max"] is not None)
                else None,
                year_min=year_min,
                year_max=year_max,
                voices=filt["voices"] or None,
                score_threshold=config.AI_BRAINSTORM_GENRE_SCORE_THRESHOLD,
                exclude_artists=gate.get("exclude_artists") or None,
                exclude_genres=gate.get("exclude_genres") or None,
            ).get("songs")
            or []
        )

    has_filter = bool(
        filt["genres"]
        or filt["moods"]
        or filt["voices"]
        or filt["year_min"] is not None
        or filt["year_max"] is not None
        or filt["energy_min"] is not None
        or filt["energy_max"] is not None
        or filt["tempo_min"] is not None
        or filt["tempo_max"] is not None
    )
    relax_anchor = bool(
        filt["genres"] or filt["year_min"] is not None or filt["year_max"] is not None
    )
    ymin, ymax = filt["year_min"], filt["year_max"]

    try:
        channels = []
        for i, desc in enumerate(recipe["sound_descriptions"]):
            label = f"audio#{i + 1}"
            songs = _channel_gate(
                _text_search_sync(desc, None, None, get_songs).get("songs"),
                ymin, ymax, label,
            )
            if songs:
                channels.append((label, songs))
        for art in recipe["seed_artists"]:
            raw = _artist_similarity_api_sync(
                art, config.AI_BRAINSTORM_SIMILAR_ARTISTS_PER_SEED, get_songs
            )
            label = f"artist:{art}"
            if not raw.get("songs"):
                log_messages.append(f"   seed artist '{art}' not in library, skipped")
            songs = _channel_gate(raw.get("songs"), ymin, ymax, label)
            if songs:
                channels.append((label, songs))
        for i, theme in enumerate(recipe["lyric_themes"]):
            label = f"lyrics#{i + 1}"
            songs = _channel_gate(
                _lyrics_search_sync(theme, get_songs).get("songs"), ymin, ymax, label
            )
            if songs:
                channels.append((label, songs))
        if has_filter:
            fsongs = _run_filter(ymin, ymax, use_scored=True)
            if fsongs:
                channels.append(("filter", fsongs))

        cursors = [0] * len(channels)
        added_per = [0] * len(channels)
        progressing = True
        while len(found_songs) < get_songs and progressing:
            progressing = False
            for ci, (_label, songs) in enumerate(channels):
                while cursors[ci] < len(songs):
                    s = songs[cursors[ci]]
                    cursors[ci] += 1
                    if _add_one(s):
                        added_per[ci] += 1
                        progressing = True
                        break
                if len(found_songs) >= get_songs:
                    break
        for ci, (label, _songs) in enumerate(channels):
            if added_per[ci]:
                log_messages.append(f"   {label}: +{added_per[ci]}")

        floor = min(get_songs, config.AI_BRAINSTORM_POOL_FLOOR)
        if len(found_songs) < floor and relax_anchor:
            log_messages.append(f"   pool under floor ({len(found_songs)} < {floor}); relaxing")
            pad = config.AI_BRAINSTORM_RELAX_YEAR_PAD
            rmin = (ymin - pad) if ymin is not None else None
            rmax = (ymax + pad) if ymax is not None else None
            _add_batch(_run_filter(rmin, rmax, use_scored=False), "relax:filter")
            if len(found_songs) < floor and filt["genres"]:
                relaxed = _text_search_sync(
                    ", ".join(filt["genres"]) + " music", None, None, get_songs
                ).get("songs")
                _add_batch(_channel_gate(relaxed, rmin, rmax, "relax:audio"), "relax:audio")
    except Exception:
        logger.exception("Brainstorm channel execution failed")

    found_songs = found_songs[:get_songs]
    log_messages.append(f"Brainstorm fused {len(found_songs)} library songs")
    return {"songs": found_songs, "message": "\n".join(log_messages)}
