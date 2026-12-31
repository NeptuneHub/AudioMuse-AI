# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Turns a chat request into songs: reads it, plans the search, runs it.

One AI call fills in the form of ``request_form``. This module checks the form,
finds its names in the library and decides which searches of ``tools`` to run:
the AI never sees or picks a tool.

Main Features:
* read_request: the AI call and the wishes, one dict with every filter value and the playlist shape. The word rules (extract_hints) read only the model's English sentence, without the names, and only fill boxes the form left empty.
* run_request: names get the library's own spelling once; one that is missing is replaced or reported, never guessed. A song wins over its album of the same name unless the request says album; a title right beside its artist is that song. A title and an artist given apart are one song only when the library has it, and a title that only repeats the topic is the topic. A journey is a song path, "similar" a union, "blend" an alchemy, "unlike" is subtracted, "play" a filter on the artist or album, "skip" a hard cut; a country, a scene or fame go to knowledge_lookup.
* Wishes are combined, never added up: the named music gives the candidates and each sound or lyrics text (plan.refine) only puts them in order. Two texts without a name both search, then both order.
* The sound text is the style (or the mood), the sound and the voice as one phrase. Lower, higher, slower and faster are relative to the named music.
* Soft categorical-priority re-rank (rerank.py); exclude_artists/exclude_genres are the one HARD cut (reverted only if they empty the pool); excluded versions and refused titles go by title; a journey runs alone, in order.
* Named instruments (DCLAP SAE concepts) are checked in each candidate. Without named music they steer the sound search x3, and an x10 search tops up a pool short of them. A genre-filtered pool short of full matches is backfilled; filter-only genre results lead with songs whose main style is that genre.
* knowledge_lookup output is never post-filtered: the filter goes INTO the search (grounded recipe, gated channels).
* No answer from the AI, or no song found, still gives a playlist: first the named artist or album alone, then a direct match of the user's words. A short filter pool relaxes score_threshold, then re-runs without its soft dims and re-ranks by them.
"""

import contextlib
import datetime
import json
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import config

from tasks.ai.vocab import (
    ACTIVITY_TEMPO,
    ALIAS_ENERGY,
    ALIAS_GENRE,
    ALIAS_TEMPO,
    GENRE_VOCAB,
    INSTRUMENT_WORDS,
    MOOD_WORDS,
    normalize_genre_list,
    normalize_mood_list,
    normalize_scale,
    normalize_voices_list,
)

from .prompts import build_request_form_prompt
from .request_form import (
    FORM,
    REFUSED_ROLES,
    WANTED_ROLES,
    blank_form,
    check_form,
    form_lines,
    full_label,
    label,
    read_form,
    wish_lines,
)
from .rerank import (
    EXACT_TEMPO_KEY,
    INSTRUMENT_HIT,
    _NON_SONG_TITLE_RE,
    _parse_tag_scores,
    _short_track_floor,
    count_full_matches,
    genre_style_rank,
    rerank,
)

logger = logging.getLogger(__name__)


RELAX_THRESHOLD_STEPS = (0.5, 0.4, 0.3, 0.2)
SCORED_FILTER_KEYS = ('genres', 'voices', 'moods', 'other_features')

COMPOSITION_POOL_TARGET = 10000
REFINE_SIMILAR_ARTISTS = 25


FILTER_LIST_KEYS = (
    'genres',
    'voices',
    'moods',
    'other_features',
    'exclude_artists',
    'exclude_genres',
    'instruments',
)
FILTER_MIN_KEYS = ('tempo_min', 'energy_min', 'year_min', 'min_rating', 'duration_min')
FILTER_MAX_KEYS = ('tempo_max', 'energy_max', 'year_max', 'duration_max', 'added_within_days')
FILTER_SCALAR_KEYS = ('key', 'scale', 'album', 'artist', 'instrumental')
FILTER_ALL_KEYS = FILTER_LIST_KEYS + FILTER_MIN_KEYS + FILTER_MAX_KEYS + FILTER_SCALAR_KEYS


def _song_is_excluded(s: Dict, feats: Dict, ex_artist_norms: set, ex_genre_lows: List[str]) -> bool:
    from tasks.ai.tool_impl import _EXCLUDE_GENRE_SCORE, _normalize_for_match

    f = feats.get(s.get('item_id'), {})
    author = f.get('author') or s.get('artist') or ''
    if _normalize_for_match(author) in ex_artist_norms:
        return True
    if ex_genre_lows:
        mv = _parse_tag_scores(f.get('mood_vector') or '')
        return any(mv.get(g, 0.0) >= _EXCLUDE_GENRE_SCORE for g in ex_genre_lows)
    return False


def _apply_exclusions(
    pool_songs: List[Dict],
    filt: Dict,
    feats: Dict,
    log_messages: List[str],
    notes: Optional[List[str]] = None,
):
    ex_artists = [a for a in (filt.get('exclude_artists') or []) if isinstance(a, str) and a.strip()]
    ex_genres = [g for g in (filt.get('exclude_genres') or []) if isinstance(g, str) and g.strip()]
    if not ex_artists and not ex_genres:
        return pool_songs

    from tasks.ai.tool_impl import _normalize_for_match

    ex_artist_norms = {_normalize_for_match(a) for a in ex_artists}
    ex_genre_lows = [g.strip().lower() for g in ex_genres]

    kept = [s for s in pool_songs if not _song_is_excluded(s, feats, ex_artist_norms, ex_genre_lows)]
    removed = len(pool_songs) - len(kept)

    if pool_songs and not kept:
        log_messages.append(
            f"   exclusions removed every one of the {len(pool_songs)} candidates; "
            "kept the pool and recorded the conflict instead"
        )
        if notes is not None:
            notes.append(
                f"exclusions (exclude_artists={ex_artists or '-'}, "
                f"exclude_genres={ex_genres or '-'}) matched the whole pool and were "
                "not applied; they most likely did not mean what the request said"
            )
        return pool_songs

    if removed:
        log_messages.append(
            f"   exclusions (hard cut): removed {removed}/{len(pool_songs)} songs "
            f"(exclude_artists={ex_artists or '-'}, exclude_genres={ex_genres or '-'})"
        )
    return kept


@dataclass
class ToolPlan:
    primaries: List[Dict] = field(default_factory=list)
    refine: List[Dict] = field(default_factory=list)
    filter: Optional[Dict] = None
    notes: List[str] = field(default_factory=list)


_DECADE_NUM = r"((?:19|20)?(?:[3-9]0|00|10|20))"
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_DECADE_RE = re.compile(rf"\b{_DECADE_NUM}'?s\b", re.IGNORECASE)
_DECADE_MOD_RE = re.compile(rf"\b(early|mid|late)[\s-]*{_DECADE_NUM}'?s\b", re.IGNORECASE)
_DECADE_MOD_SPAN = {'early': (0, 4), 'mid': (3, 6), 'late': (5, 9)}
_DECADE_WORDS = {
    'thirties': 1930, 'forties': 1940, 'fifties': 1950, 'sixties': 1960,
    'seventies': 1970, 'eighties': 1980, 'nineties': 1990, 'noughties': 2000,
}
_DECADE_WORD_RE = re.compile(r"\b(" + "|".join(_DECADE_WORDS) + r")\b", re.IGNORECASE)
_DECADE_FOREIGN_RE = re.compile(
    r"\b(?:anni|a[\u00f1n]os|ann[\u00e9e]es|jaren|d[\u00e9e]cada)\s+(?:de\s+|dos\s+|'|\u2019)?"
    + _DECADE_NUM + r"\b|\b" + _DECADE_NUM + r"er(?:\s+jahre)?\b",
    re.IGNORECASE,
)
_LAST_N_YEARS_RE = re.compile(
    r"\b(?:last|past|previous)\s+(\d{1,2}|two|three|four|five|six|seven|eight|nine|ten|"
    r"fifteen|twenty|few|couple\s+of)\s+years\b",
    re.IGNORECASE,
)
_THIS_YEAR_RE = re.compile(r"\bthis\s+year(?:'s)?\b", re.IGNORECASE)
_LAST_YEAR_RE = re.compile(r"\blast\s+year(?:'s)?\b", re.IGNORECASE)
_RECENT_RE = re.compile(
    r"\b(?:recent|latest|newest|brand[\s-]new)\s+(?:songs?|tracks?|music|releases?|hits?|"
    r"stuff|albums?)\b|\bnew\s+releases?\b|\breleased\s+recently\b",
    re.IGNORECASE,
)
_WORD_NUMBERS = {
    'one': 1, 'a': 1, 'an': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6,
    'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'fifteen': 15, 'twenty': 20,
    'few': 3, 'couple of': 2, 'half an': 0.5, 'half a': 0.5,
}
_BPM_RANGE_RE = re.compile(
    r"\b(\d{2,3})\s*(?:-|to|and|\u2013)\s*(\d{2,3})\s*bpm\b", re.IGNORECASE
)
_BPM_MIN_RE = re.compile(
    r"(?:\b(?:over|above|faster\s+than|at\s+least|more\s+than|min(?:imum)?)\s*|>=?\s*)"
    r"(\d{2,3})\s*\+?\s*bpm\b|\b(\d{2,3})\s*\+\s*bpm\b|"
    r"\b(\d{2,3})\s*bpm\s+(?:or\s+(?:more|faster|higher|above)|and\s+(?:up|above|faster))\b",
    re.IGNORECASE,
)
_BPM_MAX_RE = re.compile(
    r"(?:\b(?:under|below|slower\s+than|at\s+most|less\s+than|max(?:imum)?)\s*|<=?\s*)"
    r"(\d{2,3})\s*bpm\b|\b(\d{2,3})\s*bpm\s+or\s+(?:less|slower|lower|below)\b",
    re.IGNORECASE,
)
_BPM_RE = re.compile(r"\b(\d{2,3})\s*bpm\b", re.IGNORECASE)
_ENERGY_NUM_RE = re.compile(
    r"\benergy\s*(?:above|>=?|over|min(?:imum)?)\s*([0-9]*\.[0-9]+|[0-9]+)\b", re.IGNORECASE
)
_ACCIDENTAL = r"(#|b|\u266f|\u266d|\s+sharp|\s+flat)?"
_KEY_SCALE_RE = re.compile(r"\b([A-G])" + _ACCIDENTAL + r"\s*(?i:(major|minor|maj|min))\b")
_KEY_OF_RE = re.compile(
    r"\bkey\s+of\s+([A-Ga-g])" + _ACCIDENTAL + r"(?:\s+(major|minor))?(?!\w)", re.IGNORECASE
)
_SCALE_WORD_RE = re.compile(
    r"\b(major|minor)[\s-]+(?:keys?|scales?|mode|tonality)\b|\bin\s+(?:a\s+)?(major|minor)\b",
    re.IGNORECASE,
)
_NO_VOCALS_RE = re.compile(
    r"\b(?:no|without|zero|sans|senza|sin|ohne|sem)\s+(?:vocals?|lyrics|singing|voices?|words|"
    r"voce|voci|voz|voces|voix|stimme|gesang|testo|paroles?|letras?)\b|"
    r"\bvocal[\s-]?free\b|\blyric[\s-]?less\b|\bwordless\b",
    re.IGNORECASE,
)
_INSTRUMENTAL_WORD_RE = re.compile(
    r"\b(?:instrumentals?|instrumentale[ns]?|instrumentales|strumental[ei]|instrumentalmusik)\b"
    r"(?!\s+(?:passages?|sections?|parts?|breaks?|bits?|solos?|interludes?|intros?|outros?|"
    r"moments?|jams?|stretches?|versions?)\b)",
    re.IGNORECASE,
)
_DURATION_UNIT = r"(\d{1,3}(?:[.,]\d+)?)\s*(minutes?|mins?|seconds?|secs?)\b"
_DURATION_MAX_RE = re.compile(
    r"\b(?:under|below|shorter\s+than|less\s+than|at\s+most|max(?:imum)?|up\s+to|"
    r"no\s+longer\s+than)\s+" + _DURATION_UNIT,
    re.IGNORECASE,
)
_DURATION_MIN_RE = re.compile(
    r"\b(?:over|above|longer\s+than|more\s+than|at\s+least|min(?:imum)?)\s+" + _DURATION_UNIT,
    re.IGNORECASE,
)
_SHORT_TRACKS_RE = re.compile(
    r"\b(?:short|quick|brief)\s+(?:songs?|tracks?|tunes?|ones)\b|\bshort\s+and\s+sweet\b",
    re.IGNORECASE,
)
_LONG_TRACKS_RE = re.compile(
    r"\b(?:long|lengthy|extended|longer)\s+(?:[a-z]+\s+)?(?:songs?|tracks?|tunes?|jams?|pieces?|ones)\b|"
    r"\blong[\s-]form\b",
    re.IGNORECASE,
)
_TOTAL_LENGTH_RE = re.compile(
    r"\b(\d{1,3}(?:[.,]\d+)?|an?|one|two|three|four|five|half\s+an?)[\s-]*"
    r"(hours?|hrs?|minutes?|mins?)(?:\s+(?:of|long|worth)\b|"
    r"(?:[\s-]+[a-z]+)?\s+(?:playlist|mix|set|session)\b)",
    re.IGNORECASE,
)
_MAX_PER_ARTIST_RE = re.compile(
    r"\b(?:(?:max(?:imum)?|at\s+most|up\s+to|no\s+more\s+than|only|just)\s+)?"
    r"(\d|one|a\s+single|two|three|four|five)\s+(?:(?:songs?|tracks?)\s+)?"
    r"(?:per|from\s+each|by\s+each|for\s+each|of\s+each|each)\s+(?:artists?|bands?|singers?)\b",
    re.IGNORECASE,
)
_DISTINCT_ARTISTS_RE = re.compile(
    r"\b(?:all\s+|only\s+)?different\s+artists\b|\bno\s+(?:repeated|repeat|duplicate)\s+artists?\b|"
    r"\bevery\s+(?:song|track)\s+(?:by|from)\s+a\s+different\s+artist\b|"
    r"\bone[\s-]hit[\s-]wonders?\b",
    re.IGNORECASE,
)
_SONG_COUNT_RE = re.compile(
    r"\b(\d{1,3})\s+(?:(?!(?:hours?|hrs?|minutes?|mins?|seconds?|years?|per|from|by|of|bpm)\b)"
    r"[a-z-]+\s+){0,3}(?:songs?|tracks?|tunes)\b"
    r"(?!\s+(?:per|from\s+each|by\s+each|for\s+each|each)\b)|"
    r"\b(\d{1,3})[\s-](?:song|track)\s+(?:playlist|mix|list)\b",
    re.IGNORECASE,
)
_VERSION_PATTERNS = {
    'live': r"[\(\[\-\u2013]\s*live\b|\blive\s+(?:at|in|from|version|recording|session)\b",
    'remix': r"\bre-?mix(?:ed|es)?\b|\b(?:club|extended|dub|radio)\s+mix\b",
    'cover': r"\bcover(?:ed)?\b",
    'demo': r"\bdemo\b",
    'acoustic': r"[\(\[\-\u2013]\s*acoustic\b|\bacoustic\s+version\b",
    'karaoke': r"\bkaraoke\b",
    'remaster': r"\bremaster(?:ed)?\b",
    'edit': r"\b(?:radio|single)\s+edit\b",
    'instrumental version': r"[\(\[\-\u2013]\s*instrumental\b|\binstrumental\s+version\b",
}
_VERSION_WORDS = {
    'live': 'live', 'remix': 'remix', 'remixes': 'remix', 'cover': 'cover', 'covers': 'cover',
    'demo': 'demo', 'demos': 'demo', 'acoustic version': 'acoustic',
    'acoustic versions': 'acoustic', 'karaoke': 'karaoke', 'remaster': 'remaster',
    'remasters': 'remaster', 'remastered': 'remaster', 'edits': 'edit', 'radio edits': 'edit',
    'instrumental versions': 'instrumental version',
}
_VERSION_EXCLUDE_RE = re.compile(
    r"\b(?:no|without|exclude|excluding|skip|avoid|not)\s+(?:any\s+|the\s+)?"
    r"(" + "|".join(sorted((re.escape(w) for w in _VERSION_WORDS), key=len, reverse=True)) + r")"
    r"(?:\s+(?:versions?|tracks?|songs?|recordings?))?\b|"
    r"\b(studio|original)\s+(?:versions?|recordings?)\s+only\b|\bonly\s+(studio|original)\s+"
    r"(?:versions?|recordings?)\b",
    re.IGNORECASE,
)
_ADDED_RE = re.compile(
    r"\b(?:recently|newly|just|latest|last)\s+added\b|\badded\s+(?:recently|lately)\b|"
    r"\bnew(?:est)?\s+(?:additions?|arrivals?)\b|\badded\s+(?:to\s+(?:my|the)\s+library\s+)?"
    r"(?:this|last|in\s+the\s+(?:last|past))\s+(\d{1,3}\s+days?|week|month|year)\b",
    re.IGNORECASE,
)
_ADDED_PERIOD_DAYS = {'week': 7, 'month': 31, 'year': 365}
_MORE_ENERGY_RE = re.compile(
    r"\b(?:m[or]{2}e|mo[e]r|much\s+more|a\s+bit\s+more|even\s+more)\s+(?:upbeat|energetic|intense|aggressive|"
    r"lively|danceable|powerful|hype|punchy)\b|\b(?:harder|heavier|louder|livelier)\b|"
    r"\bless\s+(?:chill|calm|mellow|relaxed|soft|quiet)\b",
    re.IGNORECASE,
)
_LESS_ENERGY_RE = re.compile(
    r"\b(?:m[or]{2}e|mo[e]r|much\s+more|a\s+bit\s+more|even\s+more)\s+(?:chill|calm|mellow|relaxed|relaxing|"
    r"laid[\s-]back|quiet|soft|gentle|peaceful)\b|\b(?:calmer|softer|quieter|mellower|chiller|gentler)\b|"
    r"\bless\s+(?:intense|energetic|aggressive|upbeat|loud|heavy)\b",
    re.IGNORECASE,
)
_FASTER_RE = re.compile(r"\b(?:faster|quicker|more\s+uptempo|higher\s+tempo)\b", re.IGNORECASE)
_SLOWER_RE = re.compile(r"\b(?:slower|lower\s+tempo|less\s+fast)\b", re.IGNORECASE)
RELATIVE_ENERGY_STEP = 0.15
RELATIVE_TEMPO_STEP = 10.0
RECENTLY_ADDED_DAYS = 30
_NEGATION_WORDS = (
    r"no|not|none|without|except|excluding|exclude|avoid|nothing|never|zero|skip|hates?|dislikes?|"
    r"niente|nessun[oa]?|senza|non(?!-)|tranne|evita(?:re)?|sin|nada|ning[u\u00fa]n[oa]?|"
    r"excepto|sans|aucune?|ohne|keine?[nrs]?|nicht|au(?:ss|\u00df)er|sem|nenhuma?|geen|zonder"
)
_NEGATION_TAIL_RE = re.compile(
    rf"(?:\b(?:{_NEGATION_WORDS})\b|\bpas\s+de\b)[^,.;!?]*$",
    re.IGNORECASE,
)
_NEGATION_NEAR_RE = re.compile(rf"(?:\b(?:{_NEGATION_WORDS})\b|\bpas\s+de\b)\W*(?:\w+\W+)?$", re.IGNORECASE)
_REFUSED_CLAUSE_RE = re.compile(rf"(?:\b(?:{_NEGATION_WORDS})\b|\bpas\s+de\b)[^,.;!?]*", re.IGNORECASE)
NEAR_LENGTH = 25
_NOT_BEYOND_RE = re.compile(rf"\b(?:{_NEGATION_WORDS})\s+(?:(?:songs?|tracks?|tunes?|ones?)\s+)?$", re.IGNORECASE)
_YEAR_SIDE_RE = re.compile(
    r"\b(?:(before|earlier\s+than|older\s+than|prior\s+to|pre)|(until|till|up\s+to)|"
    r"(after|later\s+than|newer\s+than)|(since|starting\s+(?:from|in)))[\s-]+(?:the\s+)?(?:year\s+)?"
    r"(?=(?:early|mid|late)?[\s-]*'?(?:\d{2}|" + "|".join(_DECADE_WORDS) + r"))",
    re.IGNORECASE,
)
_GENRE_HINT_SKIP = {'house', 'dance'}
_MUSIC_NOUN_SUFFIX = r"(?:musik|\s+(?:music|songs?|tracks?|hits?|pop|party|anthems?|floor|beats?|mix))?"


def _genre_hint_tokens() -> List[str]:
    tokens = {g.lower() for g in GENRE_VOCAB} | set(ALIAS_GENRE.keys())
    tokens -= _GENRE_HINT_SKIP
    return sorted(tokens, key=len, reverse=True)


def _is_compound_part(text: str, start: int, end: int, token: str) -> bool:
    if '-' in token:
        return False
    before = text[start - 1] if start > 0 else ''
    after = text[end] if end < len(text) else ''
    return before == '-' or after == '-'


def _extract_genre_hints(text: str) -> Dict[str, List[str]]:
    masked = text.lower()
    positive_raw: List[str] = []
    negative_raw: List[str] = []
    for token in _genre_hint_tokens():
        suffix = _MUSIC_NOUN_SUFFIX if ' ' not in token else ''
        pattern = re.compile(rf"\b{re.escape(token)}{suffix}\b")
        pos = 0
        while True:
            m = pattern.search(masked, pos)
            if not m:
                break
            window = masked[max(0, m.start() - 40):m.start()]
            if _is_compound_part(masked, m.start(), m.end(), token):
                pass
            elif _NEGATION_TAIL_RE.search(window):
                negative_raw.append(token)
            else:
                positive_raw.append(token)
            masked = masked[:m.start()] + '\x00' * (m.end() - m.start()) + masked[m.end():]
            pos = m.end()
    positive = normalize_genre_list(positive_raw)['genres']
    negative = normalize_genre_list(negative_raw)['genres']
    positive = [g for g in positive if g not in negative]
    return {'genres': positive, 'exclude_genres': negative}


def _normalize_decade(prefix: str) -> int:
    p = int(prefix)
    if p >= 1000:
        return p
    if p >= 30:
        return 1900 + p
    return 2000 + p


def _word_number(raw: str) -> Optional[float]:
    raw = re.sub(r"\s+", " ", (raw or '').strip().lower().replace(',', '.'))
    if raw in _WORD_NUMBERS:
        return float(_WORD_NUMBERS[raw])
    try:
        return float(raw)
    except ValueError:
        return None


def _is_refused(text: str, start: int) -> bool:
    return _NEGATION_NEAR_RE.search(text[max(0, start - NEAR_LENGTH):start]) is not None


def _asks_for(pattern, text: str) -> bool:
    return any(not _is_refused(text, m.start()) for m in re.finditer(pattern, text))


def _decade_ranges(text: str) -> List[tuple]:
    ranges: List[tuple] = []
    masked = text
    for m in _DECADE_MOD_RE.finditer(text):
        start = _normalize_decade(m.group(2))
        lo, hi = _DECADE_MOD_SPAN[m.group(1).lower()]
        ranges.append((start + lo, start + hi))
        masked = masked[:m.start()] + ' ' * (m.end() - m.start()) + masked[m.end():]
    for d in _DECADE_RE.findall(masked):
        start = _normalize_decade(d)
        ranges.append((start, start + 9))
    for w in _DECADE_WORD_RE.findall(masked):
        start = _DECADE_WORDS[w.lower()]
        ranges.append((start, start + 9))
    for a, b in _DECADE_FOREIGN_RE.findall(masked):
        start = _normalize_decade(a or b)
        ranges.append((start, start + 9))
    return ranges


def _relative_year_range(text: str, today_year: int, library_year_max: Optional[int]) -> Optional[tuple]:
    m = _LAST_N_YEARS_RE.search(text)
    if m:
        n = _word_number(m.group(1))
        if n and n >= 1:
            return today_year - int(n) + 1, today_year
    if _THIS_YEAR_RE.search(text):
        return today_year, today_year
    if _LAST_YEAR_RE.search(text):
        return today_year - 1, today_year - 1
    if _RECENT_RE.search(text):
        ref = min(today_year, library_year_max) if library_year_max else today_year
        return ref - 2, ref
    return None


def _year_hints(text: str, hints: Dict, library_year_max: Optional[int]) -> None:
    periods = [(int(year), int(year)) for year in _YEAR_RE.findall(text)] + _decade_ranges(text)
    if not periods:
        relative = _relative_year_range(text, datetime.date.today().year, library_year_max)
        if not relative:
            return
        periods = [relative]
    low, high = min(lo for lo, _hi in periods), max(hi for _lo, hi in periods)
    side = _YEAR_SIDE_RE.search(text) if len(periods) == 1 else None
    if side:
        before, until, after, _since = side.groups()
        if before or until:
            low, high = None, high if until else low - 1
        else:
            low, high = high + 1 if after else low, None
    hints.update({key: year for key, year in (('year_min', low), ('year_max', high)) if year})


_SOFT_TEMPO_PHRASES = {'upbeat', 'uptempo'}


def _bounds(text: str, lowest, highest, read) -> Dict:
    found: Dict = {}
    for side, match in enumerate((lowest.search(text), highest.search(text))):
        value = match and read(match)
        if value:
            found[side ^ bool(_NOT_BEYOND_RE.search(text[:match.start()]))] = value
    return found


def _tempo_hints(text: str, hints: Dict) -> None:
    m = _BPM_RANGE_RE.search(text)
    if m:
        lo, hi = sorted((int(m.group(1)), int(m.group(2))))
        hints['tempo_min'], hints['tempo_max'] = float(lo), float(hi)
        hints['tempo_explicit'] = True
        return
    bounds = _bounds(text, _BPM_MIN_RE, _BPM_MAX_RE, lambda found: float(next(g for g in found.groups() if g)))
    if bounds:
        hints.update({('tempo_min', 'tempo_max')[side]: bpm for side, bpm in bounds.items()})
        hints['tempo_explicit'] = True
        return
    bpm_match = _BPM_RE.search(text)
    if bpm_match:
        hints['bpm'] = int(bpm_match.group(1))
        hints['tempo_explicit'] = True
        return

    low = text.lower()
    for table in (ACTIVITY_TEMPO, ALIAS_TEMPO):
        for phrase, (tmin, tmax) in table.items():
            if _asks_for(rf"\b{re.escape(phrase)}\b", low):
                hints['tempo_min'], hints['tempo_max'] = tmin, tmax
                if table is ALIAS_TEMPO and phrase not in _SOFT_TEMPO_PHRASES:
                    hints['tempo_explicit'] = True
                return


def _key_hints(text: str, hints: Dict) -> None:
    for m in _KEY_SCALE_RE.finditer(text):
        note, accidental, mode = m.group(1), (m.group(2) or '').strip().lower(), m.group(3).lower()
        preceding = text[max(0, m.start() - 40):m.start()].rstrip().lower()
        if note == 'A' and not accidental and not re.search(r"\b(?:in|of)$", preceding):
            continue
        accidental = {'sharp': '#', '\u266f': '#', 'flat': 'b', '\u266d': 'b'}.get(accidental, accidental)
        hints['key'] = note + accidental
        hints['scale'] = 'major' if mode.startswith('maj') else 'minor'
        return
    m = _KEY_OF_RE.search(text)
    if m:
        accidental = (m.group(2) or '').strip().lower()
        accidental = {'sharp': '#', '\u266f': '#', 'flat': 'b', '\u266d': 'b'}.get(accidental, accidental)
        hints['key'] = m.group(1).upper() + accidental
        if m.group(3):
            hints['scale'] = m.group(3).lower()
        return
    m = _SCALE_WORD_RE.search(text)
    if m:
        hints['scale'] = (m.group(1) or m.group(2)).lower()


def _instrumental_hint(text: str, hints: Dict) -> None:
    if _NO_VOCALS_RE.search(text):
        hints['instrumental'] = True
        return
    m = _INSTRUMENTAL_WORD_RE.search(text)
    if m:
        hints['instrumental'] = not _is_refused(text, m.start())


def _minutes_to_seconds(value: str, unit: str) -> Optional[float]:
    number = _word_number(value)
    if number is None:
        return None
    return number if unit.lower().startswith('s') else number * 60.0


_TOTAL_LENGTH_GUARD_RE = re.compile(
    r"\b(?:under|below|over|above|less\s+than|more\s+than|at\s+least|at\s+most|shorter\s+than|"
    r"longer\s+than|max(?:imum)?|min(?:imum)?|up\s+to)\s*$",
    re.IGNORECASE,
)
TRACK_DURATION_LIMIT_SECONDS = 15 * 60
SHORT_TRACK_SECONDS = 180.0
LONG_TRACK_SECONDS = 360.0


def _duration_hints(text: str, hints: Dict) -> None:
    bounds = _bounds(text, _DURATION_MIN_RE, _DURATION_MAX_RE, lambda found: _minutes_to_seconds(*found.groups()))
    for side, seconds in bounds.items():
        if seconds < TRACK_DURATION_LIMIT_SECONDS:
            hints[('duration_min', 'duration_max')[side]] = seconds
    if hints.get('duration_max') is None and hints.get('duration_min') is None:
        if _asks_for(_SHORT_TRACKS_RE, text):
            hints['duration_max'] = SHORT_TRACK_SECONDS
        elif _asks_for(_LONG_TRACKS_RE, text):
            hints['duration_min'] = LONG_TRACK_SECONDS

    for m in _TOTAL_LENGTH_RE.finditer(text):
        if _TOTAL_LENGTH_GUARD_RE.search(text[max(0, m.start() - 40):m.start()]):
            continue
        number = _word_number(m.group(1))
        if number is None:
            continue
        seconds = number * (3600.0 if m.group(2).lower().startswith('h') else 60.0)
        if seconds >= 10 * 60:
            hints['total_seconds'] = seconds
            return


def _playlist_shape_hints(text: str, hints: Dict) -> None:
    m = _MAX_PER_ARTIST_RE.search(text)
    if m:
        n = _word_number(m.group(1).replace('a single', 'one'))
        if n and n >= 1:
            hints['max_per_artist'] = int(n)
    elif _DISTINCT_ARTISTS_RE.search(text):
        hints['max_per_artist'] = 1

    for m in _SONG_COUNT_RE.finditer(text):
        n = int(m.group(1) or m.group(2))
        if 1 <= n <= config.INSTANT_PLAYLIST_MAX_N_RESULTS:
            hints['song_count'] = n
            break

    added = _ADDED_RE.search(text)
    if added:
        period = (added.group(1) or '').lower()
        digits = re.match(r"(\d+)", period)
        hints['added_within_days'] = (
            int(digits.group(1)) if digits else _ADDED_PERIOD_DAYS.get(period, RECENTLY_ADDED_DAYS)
        )

    versions: List[str] = []
    for m in _VERSION_EXCLUDE_RE.finditer(text):
        if m.group(1):
            versions.append(_VERSION_WORDS[m.group(1).lower()])
        elif (m.group(2) or m.group(3) or '').lower() == 'studio':
            versions.extend(['live', 'demo'])
        else:
            versions.extend(['cover', 'remix', 'live', 'karaoke'])
    if versions:
        hints['exclude_versions'] = list(dict.fromkeys(versions))


def _fold_accents(text: str) -> str:
    return unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')


def _instruments_in(text: str) -> List[str]:
    masked = ' ' + re.sub(r"[^a-z0-9 ]+", ' ', _fold_accents(text).lower()) + ' '
    found: List[str] = []
    for word in sorted(INSTRUMENT_WORDS, key=len, reverse=True):
        m = re.search(rf"(?<=\s){re.escape(word)}(?=\s)", masked)
        if not m:
            continue
        if INSTRUMENT_WORDS[word] and not _is_refused(masked, m.start()):
            found.append(INSTRUMENT_WORDS[word])
        masked = masked[:m.start()] + ' ' * (m.end() - m.start()) + masked[m.end():]
    return list(dict.fromkeys(found))


def _mood_hints(text: str) -> List[str]:
    folded = _fold_accents(text).lower()
    moods: List[str] = []
    for mood, words in MOOD_WORDS.items():
        for word in words:
            if _asks_for(rf"(?<![\w-]){re.escape(word)}(?![\w-])", folded):
                moods.append(mood)
                break
    return moods


def extract_hints(text: str, library_year_max: Optional[int] = None) -> Dict:
    if not text or not isinstance(text, str):
        return {}

    hints: Dict = {}

    _year_hints(text, hints, library_year_max)
    _tempo_hints(text, hints)

    low = text.lower()
    for phrase, (emin, emax) in ALIAS_ENERGY.items():
        if _asks_for(rf"\b{re.escape(phrase)}\b", low):
            hints['energy_min'] = (
                emin if hints.get('energy_min') is None else min(hints['energy_min'], emin)
            )
            hints['energy_max'] = (
                emax if hints.get('energy_max') is None else max(hints['energy_max'], emax)
            )
            break

    energy_num = _ENERGY_NUM_RE.search(text)
    if energy_num:
        try:
            v = float(energy_num.group(1))
            if 0.0 <= v <= 1.0:
                hints['energy_min'] = (
                    v if hints.get('energy_min') is None else min(hints['energy_min'], v)
                )
        except ValueError:
            pass

    _instrumental_hint(text, hints)
    _key_hints(text, hints)
    _duration_hints(text, hints)
    _playlist_shape_hints(text, hints)

    genre_text = _NO_VOCALS_RE.sub(',', _VERSION_EXCLUDE_RE.sub(',', text))
    genre_hints = _extract_genre_hints(genre_text)
    if genre_hints['genres']:
        hints['genres'] = genre_hints['genres']
    if genre_hints['exclude_genres']:
        hints['exclude_genres'] = genre_hints['exclude_genres']

    moods = _mood_hints(genre_text)
    if moods:
        hints['moods'] = moods

    if _is_holiday(_REFUSED_CLAUSE_RE.sub(' ', text)):
        hints['holiday'] = True

    return hints


_BPM_HINT_HALF_WINDOW = 10.0
_MINUTES_HALF_WINDOW = 0.5
MOST_STARS = 5

_LEVELS = {
    'energy': {
        'low': {'energy_max': 0.35},
        'medium': {'energy_min': 0.35, 'energy_max': 0.6},
        'high': {'energy_min': 0.6},
    },
    'pace': {
        'slow': {'tempo_max': 90.0, 'tempo_explicit': True},
        'medium': {'tempo_min': 90.0, 'tempo_max': 120.0, 'tempo_explicit': True},
        'fast': {'tempo_min': 120.0, 'tempo_explicit': True},
    },
}
_LEVEL_OF_CHANGE = {'lower': 'low', 'higher': 'high', 'slower': 'slow', 'faster': 'fast'}
_SINGING = {'nobody': True, 'somebody': False}
_VOICE_SOUNDS = {'female': 'female vocals', 'male': 'male vocals', 'nobody': 'instrumental', 'somebody': 'vocals'}

_WISH_BOXES = (
    ('year_min', 'year_max'),
    ('tempo_min', 'tempo_max', 'tempo_explicit', 'pace_change'),
    ('energy_min', 'energy_max', 'energy_change'),
    ('duration_min', 'duration_max'),
    ('key', 'scale'),
    ('genres',),
    ('exclude_genres',),
    ('moods',),
    ('instrumental',),
    ('added_within_days',),
    ('song_count',),
    ('total_seconds',),
    ('max_per_artist',),
    ('exclude_versions',),
)

_LIBRARY_STYLES = {**{genre.lower(): genre for genre in GENRE_VOCAB}, **ALIAS_GENRE}


def _library_style(style: str) -> Optional[str]:
    inside = [
        name for name in _LIBRARY_STYLES
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", style.lower())
    ]
    return _LIBRARY_STYLES[max(inside, key=len)] if inside else None


def _refused_genre(style: str, wanted: List[str]) -> Optional[str]:
    genre = _library_style(style)
    if genre and style.lower() not in _LIBRARY_STYLES and any(genre.lower() in w.lower() for w in wanted):
        return None
    return genre


def _wishes_of_limit(limit: Dict) -> Dict:
    kind, value = limit['field'], limit.get('value')
    low, high = limit.get('from'), limit.get('to')
    if kind in _LEVELS:
        return _LEVELS[kind].get(value) or {f'{kind}_change': value}
    if kind == 'bpm':
        if low == high:
            low, high = low - _BPM_HINT_HALF_WINDOW, high + _BPM_HINT_HALF_WINDOW
        return {
            'tempo_min': float(low) or None, 'tempo_max': float(high) or None,
            'tempo_explicit': True, 'pace_change': None,
        }
    if kind == 'minutes':
        if low == high:
            low, high = max(0, low - _MINUTES_HALF_WINDOW), high + _MINUTES_HALF_WINDOW
        return {'duration_min': low * 60.0 or None, 'duration_max': high * 60.0 or None}
    if kind == 'key':
        found: Dict = {}
        _key_hints(f"in {value}, key of {value}, {limit['words']}", found)
        return found
    return {
        'added_days': {'added_within_days': value},
        'stars': {'min_rating': min(value, MOST_STARS)},
        'songs': {'song_count': min(value, config.INSTANT_PLAYLIST_MAX_N_RESULTS)},
        'total_minutes': {'total_seconds': value * 60.0},
        'per_artist': {'max_per_artist': value or None},
    }[kind]


def _wishes_of_words(text: str, library_year_max: Optional[int]) -> Dict:
    wishes = extract_hints(text, library_year_max)
    if wishes.get('bpm'):
        wishes['tempo_min'] = float(wishes['bpm']) - _BPM_HINT_HALF_WINDOW
        wishes['tempo_max'] = float(wishes['bpm']) + _BPM_HINT_HALF_WINDOW
    for side, everything in (('energy_min', 0.0), ('energy_max', 1.0)):
        if wishes.get(side) == everything:
            wishes.pop(side)
    return wishes


def _without_names(form: Dict) -> str:
    text, said = form['english'], set()
    for name in (*form['names'], *form['journey']):
        is_told = name['kind'] == 'artist' and name['artist'].lower() in text.lower()
        said.update((name['title'], name['artist'], '' if is_told else name['words']))
    for part in sorted(filter(None, said), key=len, reverse=True):
        text = re.sub(re.escape(part), ' , ', text, flags=re.IGNORECASE)
    return text


def _one_of_two(text: str, first, second, names: tuple) -> Optional[str]:
    is_first, is_second = bool(first.search(text)), bool(second.search(text))
    return names[is_second] if is_first != is_second else None


def _said_in_english(form: Dict, wishes: Dict, library_year_max: Optional[int]) -> Dict:
    text = _without_names(form)
    said = _wishes_of_words(text, library_year_max)
    if not said.get('tempo_explicit'):
        said.pop('tempo_min', None)
        said.pop('tempo_max', None)
    if any(name['role'] in WANTED_ROLES for name in form['names']):
        said['energy_change'] = _one_of_two(text, _LESS_ENERGY_RE, _MORE_ENERGY_RE, ('lower', 'higher'))
        said['pace_change'] = _one_of_two(text, _SLOWER_RE, _FASTER_RE, ('slower', 'faster'))
    limits = (str(limit.get('value')) for limit in form['limits'])
    told = ' '.join((*form['styles'], *form['no_styles'], *limits)).lower()
    said['genres'] = [genre for genre in said.get('genres') or [] if genre.lower() not in told]
    if form['no_styles']:
        said.pop('exclude_genres', None)
    said['exclude_genres'] = [
        genre for genre in said.get('exclude_genres') or [] if genre not in wishes['genres']
    ]
    return said


def _wishes_of_form(form: Dict, library_year_max: Optional[int]) -> Dict:
    wishes: Dict = {
        key: form['years'][side] for side, key in (('from', 'year_min'), ('to', 'year_max')) if side in form['years']
    }
    for limit in sorted(form['limits'], key=lambda limit: limit['field'] == 'bpm'):
        wishes.update(_wishes_of_limit(limit))
    genres = [genre for genre in map(_library_style, form['styles']) if genre]
    refused = {style: _refused_genre(style, genres) for style in form['no_styles']}
    excluded = {genre for genre in refused.values() if genre}
    wishes.update({
        'genres': [genre for genre in dict.fromkeys(genres) if genre not in excluded],
        'exclude_genres': sorted(excluded),
        'unknown_refusals': [style for style, genre in refused.items() if not genre],
        'moods': form['moods'],
        'voices': [form['singer']] if form['singer'] in ('female', 'male') else [],
        'instrumental': _SINGING.get(form['singer']),
        'exclude_versions': form['no_versions'],
    })
    said = _said_in_english(form, wishes, library_year_max)
    if not wishes.get('max_per_artist') and wishes.get('song_count') == said.get('max_per_artist'):
        wishes.pop('song_count', None)
    filled = {
        key: said[key] for box in _WISH_BOXES if all(wishes.get(key) in (None, []) for key in box)
        for key in box if said.get(key) not in (None, [])
    }
    wishes.update(filled, filled=filled)
    wanted = (name['title'] for name in (*form['names'], *form['journey']) if name['role'] in WANTED_ROLES)
    wishes['holiday'] = said.get('holiday') or _is_holiday(*form['styles'], form['sound'], form['lyrics'], *wanted)
    return wishes


def read_request(
    request: str, ai_config: Dict, log_messages: List[str], library_context: Optional[Dict] = None
) -> Dict:
    from tasks.ai.api import fill_form

    log_messages.append("\n--- AI Decision ---")
    library_year_max = (library_context or {}).get('year_max')
    reply = fill_form(build_request_form_prompt(request, blank_form()), FORM, ai_config, log_messages)
    form = read_form(reply.get('answer') or '')
    if form is None:
        problem = reply.get('error') or "Its answer was not a filled in form."
        log_messages.append(
            f"AI reasoning: The AI could not read your request, so your words are matched directly. {problem}"
        )
        wishes = _wishes_of_words(request, library_year_max)
    else:
        empty = blank_form()
        filled = {box: value for box, value in form.items() if value != empty[box]}
        log_messages.append(f"   form: {json.dumps(filled, ensure_ascii=False)}")
        form = check_form(form, request)
        if form['english']:
            log_messages.append(f"AI reasoning: {form['english']}")
        wishes = _wishes_of_form(form, library_year_max)
    return {'request': request, 'form': form, 'wishes': wishes}


def _filter_of(wishes: Dict, notes: List[str]) -> Dict:
    filt = {
        key: wishes[key] for key in FILTER_ALL_KEYS
        if key != 'instruments' and wishes.get(key) not in (None, '', [])
    }
    if wishes.get('tempo_explicit') and not {'tempo_min', 'tempo_max'}.isdisjoint(filt):
        filt[EXACT_TEMPO_KEY] = True
    return _normalize_filter_inplace(filt, notes)


ALBUM_SEED_SONGS = 5
JOINING_WORD_LENGTH = 4
_ABOUT_RE = re.compile(r'\babout\s+(?!\d)([^,.;:!?]+)', re.IGNORECASE)


def _look_up(db_conn, kind: str, title: str, artist: str, lines: List[str]) -> Optional[Dict]:
    from tasks.ai.tool_impl import _find_album, _find_artist, _resolve_song_row

    if kind == 'song':
        row = _resolve_song_row(db_conn, title, artist, lines)
        return {'kind': kind, 'title': row['title'], 'artist': row['author']} if row else None
    name = _find_artist(db_conn, artist, lines) if artist else None
    if kind == 'artist':
        return {'kind': kind, 'title': '', 'artist': name} if name else None
    found = _find_album(db_conn, title, name, lines)
    if not found or (artist and not name and not found['artist']):
        return None
    return {'kind': kind, 'title': found['album'], 'artist': found['artist'], 'shared': found['shared']}


def _title_and_artist(db_conn, text: str, lines: List[str]) -> Optional[Dict]:
    from tasks.ai.tool_impl import _artists_named, _find_artist

    words = text.split()
    halves = [(' '.join(words[:place]), ' '.join(words[place:])) for place in range(1, len(words))]
    halves += [(title, artist) for artist, title in halves]
    named = dict(halves)
    tries = [(named[typed], artist) for typed, artist in _artists_named(db_conn, list(named))]
    tries += [
        (' '.join(words[:place]), ' '.join(words[place + 1:])) for place in range(1, len(words) - 1)
        if len(words[place]) <= JOINING_WORD_LENGTH
    ]
    for title, typed in tries:
        said: List[str] = []
        artist = _find_artist(db_conn, typed, [])
        found = _look_up(db_conn, 'song', title, artist, said) if artist else None
        if found and found['artist'] == artist:
            lines.extend(said)
            return found
    return None


def _title_song(db_conn, album: Dict) -> Optional[Dict]:
    from tasks.ai.tool_impl import _name_key, _without_extra

    song = _look_up(db_conn, 'song', album['title'], album['artist'], [])
    title, name = (_name_key(_without_extra(found['title'])) if found else '' for found in (song, album))
    return song if title == name else None


def _in_library(db_conn, name: Dict, lines: List[str]) -> Dict:
    from tasks.ai.tool_impl import _album_songs, _name_key

    wanted, title, artist = label(name), name['title'], name['artist']
    said: List[str] = []
    tried: List[str] = []
    found = _look_up(db_conn, name['kind'], title, artist, said)
    if not found and name.get('guess'):
        by_title = _in_library(db_conn, {**name, 'artist': '', 'guess': False}, tried)
        if by_title['found']:
            lines.extend(tried)
            return by_title
    for kind in ('artist', 'album', 'song'):
        if found or kind == name['kind'] or (kind == 'artist' and title and artist):
            continue
        tried = []
        other = ('', wanted) if kind == 'artist' else (wanted, artist if title else '')
        other = _look_up(db_conn, kind, *other, tried)
        if other and _name_key(label(other)) == _name_key(wanted):
            found, said = other, tried
    if found and found['kind'] == 'album' and not name.get('says_album'):
        found = _title_song(db_conn, found) or found
    if not found and title and artist and name['role'] in WANTED_ROLES:
        found = _look_up(db_conn, 'artist', '', artist, [])
        if found:
            said.append(f"{found['artist']} is used instead of it")
    if not found and not (title and artist):
        tried = []
        found = _title_and_artist(db_conn, wanted, tried)
        said = tried if found else said
    lines.extend(said)
    if not found:
        return {**name, 'found': False}
    name = {**name, **found, 'found': True}
    if name['kind'] == 'song' and name['role'] == 'play':
        name['role'] = 'similar'
    if name['kind'] == 'album' and name['role'] != 'skip':
        songs = _album_songs(db_conn, name['title'], name['artist'], ALBUM_SEED_SONGS)
        name['songs'] = [{'title': song['title'], 'artist': song['author']} for song in songs]
    return name


def _told_words(form: Dict) -> set:
    from tasks.ai.tool_impl import _name_words

    told = (
        *form['styles'], *form['no_styles'], *form['moods'], *form['no_versions'], form['sound'], form['lyrics'],
        form['origin'], *(str(value) for limit in form['limits'] for box, value in limit.items() if box != 'words'),
    )
    return {word for text in told if text for word in _name_words(text)}


def _title_beside(db_conn, name: Dict, artist: str, form: Dict, request: str) -> Optional[str]:
    from tasks.ai.tool_impl import _artist_titles, _name_words

    text = ' '.join(_name_words(request))
    for typed in (artist, name['artist'], name['words']):
        sides = re.split(rf"(?<!\S){re.escape(' '.join(_name_words(typed)))}(?!\S)", text, maxsplit=1)
        if len(sides) == 2:
            break
    else:
        return None
    before, after = f' {sides[0].strip()}', f'{sides[1].strip()} '
    told = _told_words(form)
    wanted = [
        set(_name_words(label(other))) for other in (*form['journey'], *form['names'])
        if other is not name and other['role'] in WANTED_ROLES
    ]
    beside = []
    for title in _artist_titles(db_conn, artist):
        words = _name_words(title)
        said, is_long = ' '.join(words), len(title.split()) > 2
        if len(words) < 2 or not (after.startswith(f'{said} ') or before.endswith(f' {said}')):
            continue
        if (is_long or len(set(words) - told) > 1) and not any(set(words) <= other for other in wanted):
            beside.append((len(words), title))
    return max(beside)[1] if beside else None


def _with_titles(form: Dict, journey: List[Dict], names: List[Dict], request: str) -> Dict:
    from tasks.ai.tool_impl import _name_words

    found = {'journey': journey, 'names': names}
    titles = [
        _name_words(name['title']) for name in (*journey, *names)
        if name['kind'] == 'song' and _name_words(name['title']) != _name_words(name['typed']['title'])
    ]
    rest = Counter(_name_words(request))
    for words in (*titles, *(_name_words(name['typed']['artist']) for name in (*journey, *names))):
        rest -= Counter(words)

    def is_free(text):
        words = set(_name_words(text))
        return not titles or words <= rest.keys() or (
            len(rest) > 1 and not any(words <= set(title) for title in titles)
        )

    about = _ABOUT_RE.search(form['english'])
    is_translated = len(rest.keys() - set(_name_words(form['english']))) > 1
    says_topic = is_translated and about and set(_name_words(form['lyrics'])) <= set(_name_words(about[0]))
    return {
        **form,
        **{box: [
            {**name['typed'], 'title': name['typed']['title'] or name['title']} for name in names_of
        ] for box, names_of in found.items()},
        **{box: form[box] if is_free(form[box]) else '' for box in ('sound', 'origin')},
        'lyrics': form['lyrics'] if says_topic or is_free(form['lyrics']) else '',
        **{box: [value for value in form[box] if is_free(value)] for box in ('styles', 'no_styles', 'moods')},
        'limits': [limit for limit in form['limits'] if is_free(limit['words'])],
    }


def _refused_as_artists(db_conn, styles: List[str], lines: List[str]) -> List[Dict]:
    from tasks.ai.tool_impl import _find_artist, _name_key

    names = []
    for style in styles:
        artist = _find_artist(db_conn, style, [])
        if artist and _name_key(artist) == _name_key(style):
            names.append({'words': style, 'kind': 'artist', 'title': '', 'artist': artist, 'role': 'skip', 'found': True})
        else:
            lines.append(f"your library has no style '{style}', so nothing was left out for it")
    return names


def _is_description(name: Dict, form: Dict, request: str) -> bool:
    from tasks.ai.tool_impl import _name_key, _name_words

    typed = name['typed']
    if name['found']:
        about = None if typed['artist'] or name['role'] not in WANTED_ROLES else _ABOUT_RE.search(typed['title'])
        return bool(about) and name['kind'] == 'song' and set(_name_words(about[1])) <= set(_name_words(form['lyrics']))
    if (form['sound'] or form['lyrics']) and _name_key(label(typed)) == _name_key(request):
        return True
    keys = (limit['value'] for limit in form['limits'] if limit['field'] == 'key')
    told = (form['sound'], form['lyrics'], *form['styles'], *keys)
    return any(re.search(rf"(?<!\w){re.escape(part)}(?!\w)", label(typed), re.IGNORECASE) for part in told if part)


def _read_name(db_conn, name: Dict, form: Dict, request: str) -> List[Dict]:
    said: List[str] = []
    found = {**_in_library(db_conn, name, said), 'typed': name, 'said': said, 'beside': False}
    is_artist = found['found'] and found['kind'] == 'artist'
    if name.get('apart'):
        is_theirs = found['found'] and not is_artist and _look_up(db_conn, 'artist', '', name['artist'], [])
        if not is_theirs:
            parts = ({**name, 'artist': '', 'apart': None}, name['apart'])
            return [one for part in parts for one in _read_name(db_conn, part, form, request)]
    title = _title_beside(db_conn, name, found['artist'], form, request) if is_artist else None
    if not title:
        return [found]
    role = 'similar' if found['role'] == 'play' else found['role']
    said = [f"'{title}' beside {found['artist']} is one of their songs, so the song is used"]
    return [{**found, 'kind': 'song', 'title': title, 'role': role, 'said': said, 'beside': True}]


def _is_a_piece(name: Dict, titles: List[str], request: str) -> bool:
    from tasks.ai.tool_impl import _name_words

    typed, rest = set(_name_words(label(name))), Counter(_name_words(request))
    for title in titles:
        rest -= Counter(_name_words(title))
    return any(typed < set(_name_words(title)) for title in titles) and not typed <= rest.keys()


def _topic_in(form: Dict, names: List[Dict]) -> tuple:
    from tasks.ai.tool_impl import _name_words

    known = [{**name, 'words': ''} for name in names if name['found']]
    about = None if form['lyrics'] or not known else _ABOUT_RE.search(_without_names({**form, 'names': known}))
    if not about:
        return form['lyrics'], names
    told = {word for text in (about.group(), *(name['title'] for name in known)) for word in _name_words(text)}
    topics = [
        name for name in names
        if not name['found'] and name['role'] in WANTED_ROLES and set(_name_words(label(name))) <= told
    ]
    typed = label(topics[0]) if topics else ''
    after = _ABOUT_RE.search(typed)
    topic = after[1] if after else typed
    in_english = re.search(re.escape(topic), form['english'], re.IGNORECASE)
    return in_english[0] if in_english else topic, [name for name in names if name not in topics]


def _once_each(names: List[Dict]) -> List[Dict]:
    roles = (*WANTED_ROLES, *REFUSED_ROLES)
    kept: Dict = {}
    for name in sorted(names, key=lambda name: roles.index(name['role'])):
        key = (name['kind'], name['title'], name['artist'], name['role'] in WANTED_ROLES)
        kept.setdefault(key if name['found'] else id(name), name)
    return [name for name in names if any(name is one for one in kept.values())]


def _in_one_role(names: List[Dict]) -> List[Dict]:
    roles = [name['role'] for name in names if name['role'] in WANTED_ROLES]
    role = 'play' if set(roles) == {'play'} else 'blend' if 'blend' in roles and len(roles) > 1 else 'similar'
    return [{**name, 'role': role} if name['role'] in WANTED_ROLES else name for name in names]


def _look_up_names(
    form: Dict, wishes: Dict, request: str, lines: List[str], library_year_max: Optional[int] = None
) -> Dict:
    from tasks.mcp_helper import get_db_connection

    refusals = wishes.get('unknown_refusals') or []
    if not (form['journey'] or form['names'] or refusals):
        return form
    try:
        with contextlib.closing(get_db_connection()) as db_conn:
            journey, names = (
                [found for name in form[box] for found in _read_name(db_conn, name, form, request)]
                for box in ('journey', 'names')
            )
            also_refused = _refused_as_artists(db_conn, refusals, lines)
        titles = [name['title'] for name in (*journey, *names) if name['beside']]
        names = [
            name for name in names if name['beside'] or not (
                _is_a_piece(name['typed'], titles, request) or _is_description(name, form, request)
            )
        ]
        form = _with_titles(form, journey, names, request)
        topic, names = _topic_in(form, names)
        form = {**form, 'lyrics': topic}
        fresh = _wishes_of_form(form, library_year_max)
        wishes.clear()
        wishes.update(fresh)
        lines.extend(dict.fromkeys(line for name in (*journey, *names) for line in name['said']))
        artists = [name['words'] for name in also_refused]
        looked_up = {
            'journey': journey, 'names': _in_one_role(_once_each(names)) + also_refused,
            'no_styles': [style for style in form['no_styles'] if style not in artists],
        }
    except Exception:
        logger.exception("Looking up the names of a chat request failed")
        looked_up = {box: [{**name, 'found': True} for name in form[box]] for box in ('journey', 'names')}
    return {**form, **looked_up}


def _seeds_of(name: Dict) -> List[Dict]:
    if name['kind'] == 'artist':
        return [{'type': 'artist', 'name': name['artist']}]
    if name['kind'] == 'album':
        return [{'type': 'song', **song, 'album': full_label(name)} for song in name.get('songs') or []]
    return [{'type': 'song', 'title': name['title'], 'artist': name['artist']}]


def _seed_search(wanted: List[Dict], refused: List[Dict], is_journey: bool) -> Dict:
    if is_journey:
        args = {'seeds': [_seeds_of(name)[0] for name in wanted], 'blend_mode': 'journey'}
        return {'name': 'seed_search', 'arguments': args}
    unlike = [name for name in refused if name['role'] == 'unlike' and name['found']]
    minus = [seed for name in unlike for seed in _seeds_of(name)]
    is_mix = len(wanted) > 1 and any(name['role'] == 'blend' for name in wanted)
    seeds = [_seeds_of(name) for name in wanted]
    if len(wanted) > 1 and (is_mix or minus):
        seeds = [[of_name[len(of_name) // 2]] for of_name in seeds]
    args = {
        'seeds': [seed for of_name in seeds for seed in of_name],
        'blend_mode': 'alchemy' if is_mix else 'subtract' if minus else 'union',
    }
    if minus:
        args['subtract'] = minus
    return {'name': 'seed_search', 'arguments': args}


def _own_music(names: List[Dict], notes: List[str]) -> Dict:
    album = next((name for name in names if name['kind'] == 'album'), None)
    if album is None:
        artists = list(dict.fromkeys(name['artist'] for name in names))
        return {'artist': artists[0] if len(artists) == 1 else artists}
    if any(name is not album and name['artist'] != album['artist'] for name in names):
        notes.append(f"an album is played on its own, so this is only {full_label(album)}")
    return {'album': album['title'], **({'artist': album['artist']} if album.get('shared') else {})}


def _text_searches(form: Dict, with_origin: bool) -> List[Dict]:
    asked = (form['sound'], form['origin'] if with_origin else '')
    sound = ''
    if any(asked) or any(style.lower() not in _LIBRARY_STYLES for style in form['styles']):
        parts = (*(form['styles'] or form['moods']), *asked, _VOICE_SOUNDS.get(form['singer']))
        sound = ', '.join(dict.fromkeys(filter(None, parts)))
    queries = (('audio', sound), ('lyrics', form['lyrics']))
    return [
        {'name': 'text_match', 'arguments': {'query': query, 'mode': mode}} for mode, query in queries if query
    ]


def _tell(lines: List[str], log_messages: List[str]) -> None:
    log_messages.extend(f"   pre-extract: {line}" for line in lines)


def _plan_from_form(form: Dict, wishes: Dict, request: str, log_messages: List[str]) -> 'ToolPlan':
    plan, notes = ToolPlan(), []
    wanted = form['journey'] or [name for name in form['names'] if name['role'] in WANTED_ROLES]
    refused = [name for name in form['names'] if name['role'] in REFUSED_ROLES]
    usable = {
        (name['kind'], name['title'], name['artist']): name for name in wanted if name['found'] and _seeds_of(name)
    }
    found = list(usable.values())
    is_journey = bool(form['journey']) and len(found) == 2
    is_own = bool(found) and all(name['role'] == 'play' for name in wanted)
    if wanted and not found:
        notes.append("the AI describes music that fits the request, and your library is searched for it")
    elif not all(name['found'] for name in wanted):
        notes.append(f"only {' and '.join(full_label(name) for name in found)} could be used")

    others = found if form['only_others'] else []
    left_out = (name['artist'] for name in (*refused, *others) if name in others or name['kind'] == 'artist')
    wishes['exclude_artists'] = list(dict.fromkeys(filter(None, left_out)))
    wishes['refused_titles'] = [name for name in refused if name['kind'] != 'artist']
    filt = _filter_of(wishes, plan.notes)
    if is_own:
        filt.update(_own_music(found, notes))
    elif found:
        plan.primaries.append(_seed_search(found, refused, is_journey))
    if found and form['famous'] and not is_journey:
        notes.append("your library does not say which songs are famous, so all of them count the same")

    ask_ai = not found and bool(wanted or form['origin'] or form['famous'])
    texts = [] if is_journey or ask_ai else _text_searches(form, bool(found) and not is_own)
    is_on = {'audio': config.CLAP_ENABLED, 'lyrics': config.LYRICS_ENABLED}
    usable_texts = [call for call in texts if is_on[call['arguments']['mode']]]
    notes += [
        f"the search for '{call['arguments']['query']}' is switched off in the settings"
        for call in texts if call not in usable_texts
    ]
    if not found:
        plan.primaries += usable_texts
    if found or len(usable_texts) > 1:
        plan.refine += usable_texts
    if plan.refine and found and not is_own:
        plan.primaries[0]['arguments']['similar_artists'] = REFINE_SIMILAR_ARTISTS
    if ask_ai or not (plan.primaries or is_own or (filt and not texts)):
        plan.primaries.append({'name': 'knowledge_lookup', 'arguments': {'user_request': request}})

    plan.filter = filt or None
    _apply_changes(plan, wishes, found, log_messages)
    log_messages.extend(f"   plan: {note}" for note in plan.notes)
    _tell(notes, log_messages)
    plan.notes += notes
    return plan


INSTRUMENT_STEER_WEIGHT = 3.0
INSTRUMENT_BACKFILL_WEIGHT = 10.0
INSTRUMENT_BACKFILL_SONGS = 2000


def _apply_instruments(plan: 'ToolPlan', log_messages: List[str]) -> None:
    calls = [call['arguments'] for call in (*plan.primaries, *plan.refine) if call['name'] == 'text_match']
    wanted = _instruments_in(' '.join(args['query'] for args in calls if args['mode'] == 'audio'))
    if not wanted or not config.CLAP_ENABLED:
        return
    from tasks.clap_steering import concept_terms

    known = set(concept_terms())
    terms = [t for t in wanted if t in known]
    if not terms:
        return
    plan.filter = _merge_filter(plan.filter, {'instruments': terms})
    log_messages.append(
        f"   instrument(s) {terms}: each candidate is checked with the DCLAP concept model and "
        "songs where it clearly plays rank first"
    )


def _steering_for(filt: Optional[Dict], weight: float) -> List[Dict]:
    return [
        {'term': t, 'weight': weight, 'direction': 'more'}
        for t in (filt or {}).get('instruments') or []
    ]


def _changed_values(wishes: Dict, profile: Optional[Dict]) -> Dict:
    from tasks.ai.calibration import energy_to_norm

    change: Dict = {}
    energy, pace = wishes.get('energy_change'), wishes.get('pace_change')
    if energy and profile:
        percentile = energy_to_norm(profile['energy'])
        if energy == 'higher':
            change['energy_min'] = round(min(0.95, percentile + RELATIVE_ENERGY_STEP), 2)
        else:
            change['energy_max'] = round(max(0.05, percentile - RELATIVE_ENERGY_STEP), 2)
    elif energy:
        change.update(_LEVELS['energy'][_LEVEL_OF_CHANGE[energy]])
    if pace and profile and profile.get('tempo'):
        if pace == 'faster':
            change['tempo_min'] = round(profile['tempo'] + RELATIVE_TEMPO_STEP)
        else:
            change['tempo_max'] = round(profile['tempo'] - RELATIVE_TEMPO_STEP)
    elif pace:
        change.update(_LEVELS['pace'][_LEVEL_OF_CHANGE[pace]])
        change.pop('tempo_explicit')
    return change


def _apply_changes(plan: 'ToolPlan', wishes: Dict, named: List[Dict], log_messages: List[str]) -> None:
    if not wishes.get('energy_change') and not wishes.get('pace_change'):
        return
    profile = None
    if named:
        from tasks.ai.tool_impl import _seed_profile

        try:
            profile = _seed_profile([seed for name in named for seed in _seeds_of(name)])
        except Exception:
            logger.exception("Reading the energy and tempo of the named music failed")
    change = _changed_values(wishes, profile)
    filt = plan.filter or {}
    changed = {key.split('_')[0] for key in change}
    for prefix in changed:
        filt.pop(f'{prefix}_min', None)
        filt.pop(f'{prefix}_max', None)
    filt.update(change)
    if 'tempo' in changed:
        filt.pop(EXACT_TEMPO_KEY, None)
    plan.filter = filt
    if profile:
        log_messages.append(
            f"   compared with the named music (energy {profile['energy']:.3f}, tempo "
            f"{(profile.get('tempo') or 0):.0f}): {change}"
        )


def _strip_unrated_filter(
    plan: 'ToolPlan', library_context: Optional[Dict], log_messages: List[str]
) -> None:
    if plan.filter is None or not plan.filter.get('min_rating'):
        return
    if not library_context or library_context.get('has_ratings', True):
        return
    log_messages.append(
        f"   strip min_rating={plan.filter['min_rating']} (no song in the library has a rating)"
    )
    plan.filter.pop('min_rating', None)
    plan.notes.append("your library has no song ratings yet, so the rating filter was skipped")
    if not _has_filter_content(plan.filter):
        plan.filter = None


def _drop_versions(songs: List[Dict], versions: List[str], log_messages: List[str]) -> List[Dict]:
    patterns = [_VERSION_PATTERNS[v] for v in versions if v in _VERSION_PATTERNS]
    if not patterns or not songs:
        return songs
    version_re = re.compile('|'.join(patterns), re.IGNORECASE)

    def _is_version(s):
        text = f"{s.get('title') or ''} | {s.get('album') or ''}" if 'live' in versions else s.get('title') or ''
        return bool(version_re.search(text))

    kept = [s for s in songs if not _is_version(s)]
    if kept and len(kept) < len(songs):
        log_messages.append(
            f"   versions excluded {versions}: removed {len(songs) - len(kept)} of {len(songs)} songs"
        )
        return kept
    return songs


def _drop_refused_titles(songs: List[Dict], refused: List[Dict], log_messages: List[str]) -> List[Dict]:
    from tasks.ai.tool_impl import _name_key, _without_extra

    titles = {(name['kind'], _name_key(_without_extra(name['title'])), _name_key(name['artist'])) for name in refused}

    def _is_refused(song):
        artist = _name_key(song.get('artist'))
        for kind, value in (('song', song.get('title')), ('album', song.get('album'))):
            title = _name_key(_without_extra(value or ''))
            if (kind, title, artist) in titles or (kind, title, '') in titles:
                return True
        return False

    kept = [song for song in songs if not _is_refused(song)]
    if len(kept) < len(songs):
        log_messages.append(f"   refused titles: removed {len(songs) - len(kept)} of {len(songs)} songs")
    return kept


def _is_holiday(*texts) -> bool:
    from tasks.album_creation_manager import is_holiday_text

    return bool(is_holiday_text(*texts))


def _demote_holidays(songs: List[Dict], log_messages: List[str]) -> List[Dict]:
    seasonal = [s for s in songs if _is_holiday(s.get('title'), s.get('album'))]
    if not seasonal or len(seasonal) == len(songs):
        return songs
    moved = {id(s) for s in seasonal}
    log_messages.append(
        f"   holiday songs: {len(seasonal)} moved to the end (the request does not ask for them)"
    )
    return [s for s in songs if id(s) not in moved] + seasonal


def _shape_result(result: Dict, wishes: Dict, log_messages: List[str], plan: 'ToolPlan') -> Dict:
    if wishes.get('exclude_versions') and result.get('songs'):
        result['songs'] = _drop_versions(result['songs'], wishes['exclude_versions'], log_messages)
    if wishes.get('refused_titles') and result.get('songs'):
        result['songs'] = _drop_refused_titles(result['songs'], wishes['refused_titles'], log_messages)
    if not wishes.get('holiday') and result.get('songs') and _journey_call(plan) is None:
        result['songs'] = _demote_holidays(result['songs'], log_messages)
    result['max_per_artist'] = wishes.get('max_per_artist')
    result['keep_order'] = _journey_call(plan) is not None
    return result


def _synthesize_rescue_plan(
    raw_request: str,
    wishes: Dict,
    log_messages: List[str],
) -> 'ToolPlan':
    from tasks.ai.tools import _YEAR_ONLY_RE

    plan = ToolPlan()
    plan.filter = _filter_of(wishes, plan.notes) or None

    query = (raw_request or '').strip()
    year_only = bool(query) and bool(_YEAR_ONLY_RE.match(query))

    if query and not year_only:
        if config.CLAP_ENABLED:
            plan.primaries.append(
                {'name': 'text_match', 'arguments': {'query': query, 'mode': 'audio'}}
            )
        elif config.LYRICS_ENABLED:
            plan.primaries.append(
                {'name': 'text_match', 'arguments': {'query': query, 'mode': 'lyrics'}}
            )
        else:
            plan.primaries.append(
                {'name': 'knowledge_lookup', 'arguments': {'user_request': query}}
            )

    if plan.primaries or plan.filter is not None:
        kinds = ', '.join(p.get('name', '') for p in plan.primaries) or 'filter only'
        log_messages.append(f"   rescue: matching your words directly ({kinds})")
    return plan


def _has_filter_content(args: Dict) -> bool:
    if not isinstance(args, dict):
        return False
    for k in FILTER_ALL_KEYS:
        v = args.get(k)
        if k in FILTER_LIST_KEYS:
            if v:
                return True
        elif v is not None and v != '':
            return True
    return False


def _merge_filter(base: Optional[Dict], incoming: Dict) -> Dict:
    if base is None:
        base = {}
    for k in FILTER_LIST_KEYS:
        if incoming.get(k):
            existing = list(base.get(k) or [])
            for v in incoming[k]:
                if v not in existing:
                    existing.append(v)
            base[k] = existing
    for k in FILTER_MIN_KEYS:
        v = incoming.get(k)
        if v is not None and v != '':
            base[k] = v if base.get(k) is None else min(base[k], v)
    for k in FILTER_MAX_KEYS:
        v = incoming.get(k)
        if v is not None and v != '':
            base[k] = v if base.get(k) is None else max(base[k], v)
    for k in FILTER_SCALAR_KEYS:
        v = incoming.get(k)
        if v is not None and v != '' and k not in base:
            base[k] = v
    return base


def _drop_broader_genres(filt: Dict, notes: List[str]) -> None:
    genres = filt.get('genres') or []
    if len(genres) < 2:
        return
    broader = [
        g for g in genres
        if any(h != g and re.search(rf"\b{re.escape(g.lower())}\b", h.lower()) for h in genres)
    ]
    if broader:
        filt['genres'] = [g for g in genres if g not in broader]
        notes.append(f"dropped broader genre(s) {broader}: a more specific one was requested")


def _normalize_filter_inplace(filt: Dict, notes: List[str]) -> Dict:
    if 'genres' in filt and filt['genres']:
        g = normalize_genre_list(filt['genres'])
        filt['genres'] = g['genres']
        for n in g.get('notes') or []:
            notes.append(n)
        if not filt['genres']:
            filt.pop('genres', None)

    _drop_broader_genres(filt, notes)

    if 'exclude_genres' in filt and filt['exclude_genres']:
        eg = normalize_genre_list(filt['exclude_genres'])
        filt['exclude_genres'] = eg['genres']
        for n in eg.get('notes') or []:
            notes.append(n)
        if not filt['exclude_genres']:
            filt.pop('exclude_genres', None)

    if 'exclude_artists' in filt:
        cleaned_ex = []
        for a in filt.get('exclude_artists') or []:
            if isinstance(a, str) and a.strip() and a.strip() not in cleaned_ex:
                cleaned_ex.append(a.strip())
        if cleaned_ex:
            filt['exclude_artists'] = cleaned_ex
        else:
            filt.pop('exclude_artists', None)

    if filt.get('exclude_genres') and filt.get('genres'):
        overlap = [g for g in filt['genres'] if g in filt['exclude_genres']]
        if overlap:
            notes.append(f"genres {overlap} were both requested and excluded; exclusion wins")
            filt['genres'] = [g for g in filt['genres'] if g not in filt['exclude_genres']]
            if not filt['genres']:
                filt.pop('genres', None)

    if 'voices' in filt and filt['voices']:
        v = normalize_voices_list(filt['voices'])
        if v['voices']:
            filt['voices'] = v['voices']
        else:
            filt.pop('voices', None)
        for n in v.get('notes') or []:
            notes.append(n)

    if 'moods' in filt and filt['moods']:
        m = normalize_mood_list(filt['moods'])
        if m.get('voices'):
            existing_v = list(filt.get('voices') or [])
            for vv in m['voices']:
                if vv not in existing_v:
                    existing_v.append(vv)
            filt['voices'] = existing_v
        if m['mood_vector']:
            ignored = [t for t in m['mood_vector'] if t not in m['other_features']]
            if ignored:
                notes.append(
                    f"vocab_normalizer ignored unsupported mood tag(s) {ignored} "
                    f"(moods must be one of: {', '.join(config.OTHER_FEATURE_LABELS)}; "
                    "use 'genres', 'voices' or 'year' for the rest)"
                )
        if m['other_features']:
            existing_of = list(filt.get('moods') or [])
            for o in m['other_features']:
                if o not in existing_of:
                    existing_of.append(o)
            filt['moods'] = existing_of
        else:
            filt.pop('moods', None)
        if m['energy_min'] is not None:
            filt['energy_min'] = (
                m['energy_min']
                if filt.get('energy_min') is None
                else min(filt['energy_min'], m['energy_min'])
            )
        if m['energy_max'] is not None:
            filt['energy_max'] = (
                m['energy_max']
                if filt.get('energy_max') is None
                else max(filt['energy_max'], m['energy_max'])
            )
        if m['tempo_min'] is not None:
            filt['tempo_min'] = (
                m['tempo_min']
                if filt.get('tempo_min') is None
                else min(filt['tempo_min'], m['tempo_min'])
            )
        if m['tempo_max'] is not None:
            filt['tempo_max'] = (
                m['tempo_max']
                if filt.get('tempo_max') is None
                else max(filt['tempo_max'], m['tempo_max'])
            )
        for n in m.get('notes') or []:
            notes.append(n)

    if 'scale' in filt and filt['scale']:
        s = normalize_scale(filt['scale'])
        if s:
            filt['scale'] = s
        else:
            notes.append(f"vocab_normalizer dropped unknown scale: {filt['scale']}")
            filt.pop('scale', None)

    _widen_narrow_range(filt, 'tempo_min', 'tempo_max', _BPM_HINT_HALF_WINDOW, 'BPM', notes)
    _widen_narrow_range(filt, 'energy_min', 'energy_max', _ENERGY_HALF_WINDOW, 'energy', notes)
    _sanitize_duration(filt, notes)
    return filt


_ENERGY_HALF_WINDOW = 0.1
_POINT_RANGE_FRACTION = 0.2


def _widen_narrow_range(filt: Dict, lo_key: str, hi_key: str, half: float, unit: str, notes: List[str]) -> None:
    lo, hi = filt.get(lo_key), filt.get(hi_key)
    if lo is None or hi is None:
        return
    try:
        lo, hi = sorted((float(lo), float(hi)))
    except (TypeError, ValueError):
        return
    filt[lo_key], filt[hi_key] = lo, hi
    if hi - lo >= 2 * half * _POINT_RANGE_FRACTION:
        return
    center = (lo + hi) / 2.0
    filt[lo_key], filt[hi_key] = round(center - half, 3), round(center + half, 3)
    notes.append(
        f"{unit} {lo:g}-{hi:g} widened to {filt[lo_key]:g}-{filt[hi_key]:g} "
        "(an exact point matches almost nothing)"
    )


def _sanitize_duration(filt: Dict, notes: List[str]) -> None:
    for key in ('duration_min', 'duration_max'):
        v = filt.get(key)
        if v is None:
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = 0.0
        if v <= 0:
            notes.append(f"dropped nonsensical {key}={filt[key]}")
            filt.pop(key, None)
        else:
            filt[key] = v
    lo, hi = filt.get('duration_min'), filt.get('duration_max')
    if lo is not None and hi is not None and lo > hi:
        filt['duration_min'], filt['duration_max'] = hi, lo


def _journey_call(plan: 'ToolPlan') -> Optional[Dict]:
    for p in plan.primaries:
        if (
            isinstance(p, dict)
            and p.get('name') == 'seed_search'
            and (p.get('arguments') or {}).get('blend_mode') == 'journey'
        ):
            return p
    return None


def _prepare_journey(plan: 'ToolPlan', target_song_count: Optional[int], log_messages: List[str]) -> None:
    journey = _journey_call(plan)
    if journey is None:
        return
    journey['arguments']['journey_length'] = (
        target_song_count or config.INSTANT_PLAYLIST_DEFAULT_N_RESULTS
    )
    dropped = [p.get('name') for p in plan.primaries if p is not journey]
    if dropped or plan.filter:
        log_messages.append(
            f"   journey: kept the song path alone (dropped {dropped or '-'} and the filter "
            f"{plan.filter or '-'}) so its order stays intact"
        )
        plan.notes.append("a journey keeps its path order, so the other constraints were not applied")
    plan.primaries = [journey]
    plan.filter = None


SOFT_SQL_KEYS = (
    'tempo_min',
    'tempo_max',
    'energy_min',
    'energy_max',
    'moods',
    'key',
    'scale',
    'min_rating',
    'duration_min',
    'duration_max',
    'added_within_days',
)


def _broaden_underfilled(
    filter_args: Dict,
    strict_result: Dict,
    ai_config: Dict,
    target_count: int,
    pool_target: int,
    log_messages: List[str],
) -> Dict:
    from tasks.ai.tools import execute_mcp_tool
    from tasks.ai.tool_impl import _fetch_pool_features

    strict_songs = strict_result.get('songs', []) or []
    if len(strict_songs) >= target_count:
        return strict_result
    dropped = [k for k in SOFT_SQL_KEYS if filter_args.get(k) not in (None, '', [])]
    if not dropped:
        return strict_result

    broad_args = {k: v for k, v in filter_args.items() if k not in SOFT_SQL_KEYS}
    broad_args['get_songs'] = pool_target
    if any(broad_args.get(k) for k in SCORED_FILTER_KEYS):
        broad_args['score_threshold'] = RELAX_THRESHOLD_STEPS[-1]
    broad = execute_mcp_tool('search_database', broad_args, ai_config)
    if 'error' in broad:
        return strict_result
    pool_songs = broad.get('songs', []) or []
    if len(pool_songs) <= len(strict_songs):
        return strict_result

    log_messages.append(
        f"   underfilled: hard cut left {len(strict_songs)} songs (target {target_count}) -> "
        f"re-queried without {dropped} ({len(pool_songs)}-song pool), "
        "applying them as a soft re-rank instead"
    )
    feats = _fetch_pool_features([s['item_id'] for s in pool_songs])
    final, _matched, _moved = rerank(pool_songs, filter_args, feats, log_messages)
    return {"songs": final, "message": broad.get('message', '')}


def _run_search_database_with_relax(
    filter_args: Dict,
    ai_config: Dict,
    target_count: int,
    log_messages: List[str],
    pool_target: Optional[int] = None,
) -> Dict:
    from tasks.ai.tools import execute_mcp_tool

    has_scored = any(filter_args.get(k) for k in SCORED_FILTER_KEYS)
    if not has_scored:
        result = execute_mcp_tool('search_database', filter_args, ai_config)
    else:
        result = None
        for step_threshold in RELAX_THRESHOLD_STEPS:
            args = dict(filter_args)
            args['score_threshold'] = step_threshold
            step_result = execute_mcp_tool('search_database', args, ai_config)
            if 'error' in step_result:
                return step_result
            songs = step_result.get('songs', [])
            log_messages.append(
                f"   relax: score_threshold={step_threshold} -> {len(songs)} songs"
            )
            result = step_result
            if len(songs) >= target_count:
                break
        if result is None:
            result = {"songs": [], "message": "relax loop produced no result"}
    if 'error' in result or not pool_target:
        return result
    return _broaden_underfilled(
        filter_args, result, ai_config, target_count, pool_target, log_messages
    )


_GROUNDING_FILTER_KEYS = (
    'genres', 'moods', 'voices',
    'year_min', 'year_max',
    'energy_min', 'energy_max',
    'tempo_min', 'tempo_max',
)
_GATE_FILTER_KEYS = (
    'key', 'scale', 'min_rating', 'instrumental', 'album',
    'exclude_artists', 'exclude_genres', 'duration_min', 'duration_max', 'added_within_days',
)


def _ground_knowledge_lookup(plan: 'ToolPlan', log_messages: List[str]) -> None:
    filt = plan.filter or {}
    grounding = {
        k: v for k in _GROUNDING_FILTER_KEYS
        if (v := filt.get(k)) not in (None, '', [], {})
    }
    gate = {
        k: v for k in _GATE_FILTER_KEYS
        if (v := filt.get(k)) not in (None, '', [], {})
    }

    for p in plan.primaries:
        if not isinstance(p, dict) or p.get('name') != 'knowledge_lookup':
            continue
        args = p.setdefault('arguments', {})
        if grounding:
            args['grounding_filter'] = dict(grounding)
        if gate:
            args['gate_filter'] = dict(gate)

    if grounding or gate:
        log_messages.append(
            f"   AI brainstorming: filter grounding={grounding or '-'} gate={gate or '-'} "
            "merged INTO the recipe (applied inside the tool, not as a post-filter)"
        )
        plan.notes.append(
            f"constraints {dict(grounding, **gate)} were applied inside the brainstorm "
            "search itself, so the suggestions are never re-filtered afterwards"
        )

    if filt.get('artist'):
        plan.notes.append(
            f"artist '{filt['artist']}' was not applied to the brainstorm: a popularity "
            "request narrowed to one artist would return only that artist"
        )

    plan.filter = None


def _named_only_plan(plan: 'ToolPlan', log_messages: List[str]) -> Optional['ToolPlan']:
    named = {key: plan.filter[key] for key in ('artist', 'album') if (plan.filter or {}).get(key)}
    if not named or (plan.filter == named and not plan.primaries):
        return None
    note = "no song of theirs has everything the request asks for, so all their songs are used"
    _tell([note], log_messages)
    return ToolPlan(filter=named, notes=[note])


def _finish_plan(
    plan: 'ToolPlan',
    wishes: Dict,
    ai_config: Dict,
    log_messages: List[str],
    *,
    library_context: Optional[Dict] = None,
    collection_cap: int = 1000,
    target_song_count: Optional[int] = None,
    raw_request: str = '',
    allow_rescue: bool = True,
):
    has_knowledge = any(p.get('name') == 'knowledge_lookup' for p in plan.primaries)
    if plan.filter is not None and has_knowledge:
        _ground_knowledge_lookup(plan, log_messages)

    exec_result = yield from _execute_plan(
        plan,
        ai_config,
        log_messages,
        library_context=library_context,
        collection_cap=collection_cap,
        target_song_count=target_song_count,
    )

    if not exec_result['songs'] and allow_rescue:
        named_only = _named_only_plan(plan, log_messages)
        second = named_only or _synthesize_rescue_plan(raw_request, wishes, log_messages)
        if second.primaries or second.filter is not None:
            second.notes = plan.notes + second.notes
            return (
                yield from _finish_plan(
                    second, wishes, ai_config, log_messages,
                    library_context=library_context,
                    collection_cap=collection_cap,
                    target_song_count=target_song_count,
                    raw_request=raw_request,
                    allow_rescue=named_only is not None,
                )
            )

    history = exec_result['tools_used_history']
    summary = exec_result['tool_execution_summary']
    return _shape_result({
        "songs": exec_result['songs'],
        "song_sources": exec_result['song_sources'],
        "tools_used_history": history,
        "tool_execution_summary": summary,
        "detected_min_rating": exec_result['detected_min_rating'],
        "plan_notes": plan.notes,
        "executed_query_str": f"{len(history)} searches: {' -> '.join(summary)}",
        "filter_applied": plan.filter is not None,
    }, wishes, log_messages, plan)


def run_request(
    asked: Dict,
    ai_config: Dict,
    log_messages: List[str],
    *,
    library_context: Optional[Dict] = None,
    collection_cap: int = 1000,
    target_song_count: Optional[int] = None,
):
    request, form, wishes = asked['request'], asked['form'], dict(asked['wishes'])
    if form is None:
        _tell(wish_lines(wishes), log_messages)
        plan = _synthesize_rescue_plan(request, wishes, log_messages)
        plan.notes.append(
            "the AI could not read your request, so this playlist comes from a direct "
            "match of its words"
        )
    else:
        remarks: List[str] = []
        form = _look_up_names(form, wishes, request, remarks, (library_context or {}).get('year_max'))
        _tell([*form_lines(form), *wish_lines(wishes['filled']), *remarks], log_messages)
        plan = _plan_from_form(form, wishes, request, log_messages)
        _strip_unrated_filter(plan, library_context, log_messages)
        _apply_instruments(plan, log_messages)
        _prepare_journey(plan, target_song_count, log_messages)
    refinements = [call for call in plan.refine if call not in plan.primaries]
    n_calls = len(plan.primaries) + len(refinements) + (plan.filter is not None)
    log_messages.append(f"AI emitted {n_calls} tool call(s)")
    yield
    return (
        yield from _finish_plan(
            plan, wishes, ai_config, log_messages,
            library_context=library_context,
            collection_cap=collection_cap,
            target_song_count=target_song_count,
            raw_request=request,
            allow_rescue=form is not None,
        )
    )


BACKFILL_POOL_FACTOR = 4


def _backfill_genre_matches(
    filt: Dict,
    pool_songs: List[Dict],
    feats: Dict,
    ai_config: Dict,
    target_song_count: int,
    log_messages: List[str],
) -> List[Dict]:
    from tasks.ai.tools import execute_mcp_tool
    from tasks.ai.tool_impl import _fetch_pool_features

    if not filt.get('genres'):
        return pool_songs
    full = count_full_matches(pool_songs, filt, feats)
    if full >= target_song_count:
        return pool_songs
    args = {k: v for k, v in filt.items() if k in FILTER_ALL_KEYS}
    args['get_songs'] = max(200, target_song_count * BACKFILL_POOL_FACTOR)
    res = execute_mcp_tool('search_database', args, ai_config)
    pooled = {s.get('item_id') for s in pool_songs}
    extra = [s for s in res.get('songs') or [] if s.get('item_id') and s['item_id'] not in pooled]
    if not extra:
        return pool_songs
    feats.update(_fetch_pool_features([s['item_id'] for s in extra]))
    log_messages.append(
        f"   pool backfill: only {full} of {len(pool_songs)} pooled songs match every requested "
        f"value (target {target_song_count}); added {len(extra)} library songs that do, "
        "ranked after the similar ones"
    )
    return pool_songs + extra


def _keep_named(
    filt: Dict, pool_songs: List[Dict], feats: Dict, ai_config: Dict, log_messages: List[str]
) -> List[Dict]:
    from tasks.ai.tools import execute_mcp_tool
    from tasks.ai.tool_impl import _fetch_pool_features

    named = {key: filt[key] for key in ('artist', 'album') if filt.get(key)}
    found = execute_mcp_tool('search_database', {**named, 'get_songs': COMPOSITION_POOL_TARGET}, ai_config)
    own = {song['item_id']: song for song in found.get('songs') or [] if song.get('item_id')}
    kept = [song for song in pool_songs if song.get('item_id') in own]
    seen = {song['item_id'] for song in kept}
    others = [song for item_id, song in own.items() if item_id not in seen]
    feats.update(_fetch_pool_features([song['item_id'] for song in others]))
    log_messages.append(
        f"   only the named music: {len(kept)} of {len(pool_songs)} pooled songs are theirs; "
        f"{len(others)} more of their songs rank after those"
    )
    return kept + others


def _attach_instruments(filt: Dict, songs: List[Dict], feats: Dict, log_messages: List[str]) -> None:
    from tasks.ai.calibration import concept_percentiles

    terms = list(filt.get('instruments') or [])
    todo = [s['item_id'] for s in songs if 'instrument_pct' not in (feats.get(s['item_id']) or {})]
    if not terms or not todo:
        return
    try:
        scored = concept_percentiles(todo, terms)
    except Exception:
        logger.exception("Scoring the pool for the requested instruments failed")
        scored = {}
    for item_id in todo:
        feats.setdefault(item_id, {})['instrument_pct'] = scored.get(item_id, {})
    clear = sum(
        1 for s in songs
        if all((feats.get(s['item_id']) or {}).get('instrument_pct', {}).get(t, 0.0) >= INSTRUMENT_HIT for t in terms)
    )
    log_messages.append(
        f"   instrument check {terms}: {clear} of {len(songs)} pooled songs are in the library's "
        f"top {int(round((1 - INSTRUMENT_HIT) * 100))}% for it"
    )


def _backfill_instrument_matches(
    plan: 'ToolPlan',
    pool_songs: List[Dict],
    feats: Dict,
    ai_config: Dict,
    target_song_count: int,
    log_messages: List[str],
) -> List[Dict]:
    from tasks.ai.tools import execute_mcp_tool

    filt = plan.filter
    if count_full_matches(pool_songs, filt, feats) >= target_song_count:
        return pool_songs
    queries = [
        (p.get('arguments') or {}).get('query') for p in plan.primaries
        if p.get('name') == 'text_match' and (p.get('arguments') or {}).get('mode', 'audio') == 'audio'
    ]
    query = next((q for q in queries if q), None) or ' '.join(filt['instruments'])
    res = execute_mcp_tool('text_match', {
        'query': query,
        'mode': 'audio',
        'get_songs': INSTRUMENT_BACKFILL_SONGS,
        'steering': _steering_for(filt, INSTRUMENT_BACKFILL_WEIGHT),
    }, ai_config)
    pooled = {s.get('item_id') for s in pool_songs}
    extra = [s for s in res.get('songs') or [] if s.get('item_id') and s['item_id'] not in pooled]
    if not extra:
        return pool_songs
    log_messages.append(
        f"   instrument backfill: too few pooled songs carry every requested value; added "
        f"{len(extra)} songs from a search led by {filt['instruments']}"
    )
    from tasks.ai.tool_impl import _fetch_pool_features

    feats.update(_fetch_pool_features([s['item_id'] for s in extra]))
    merged = pool_songs + extra
    _attach_instruments(filt, extra, feats, log_messages)
    return merged


def _genre_purity_sort(songs: List[Dict], genres: List[str], log_messages: List[str]) -> List[Dict]:
    from tasks.ai.tool_impl import _fetch_pool_features

    wanted = {g.lower() for g in genres}
    try:
        feats = _fetch_pool_features([s['item_id'] for s in songs])
    except Exception:
        logger.exception("Reading genre tags for the purity order failed")
        return songs
    ranks = [
        genre_style_rank((feats.get(s['item_id']) or {}).get('mood_vector') or '', wanted)
        for s in songs
    ]
    order = sorted(range(len(songs)), key=lambda i: ranks[i])
    if order != list(range(len(songs))):
        log_messages.append(
            f"   genre purity: {ranks.count(0)} of {len(songs)} songs have {sorted(wanted)} as their "
            "main style and lead the list"
        )
    return [songs[i] for i in order]


def _demote_non_songs(songs: List[Dict], log_messages: List[str], short_floor: Optional[float]) -> None:
    from tasks.ai.tool_impl import _fetch_pool_features

    lengths: Dict = {}
    if short_floor:
        try:
            feats = _fetch_pool_features([s['item_id'] for s in songs if s.get('item_id')])
            lengths = {k: (v or {}).get('duration') for k, v in feats.items()}
        except Exception:
            logger.exception("Reading track lengths for the non-song demotion failed")

    def _is_non_song(s):
        if _NON_SONG_TITLE_RE.search(s.get('title') or ''):
            return True
        length = lengths.get(s.get('item_id'))
        return bool(short_floor) and length is not None and 0 < float(length) < short_floor

    demoted = [s for s in songs if _is_non_song(s)]
    if not demoted or len(demoted) == len(songs):
        return
    demoted_ids = {id(s) for s in demoted}
    songs[:] = [s for s in songs if id(s) not in demoted_ids] + demoted
    log_messages.append(
        f"   non-song tracks (intro/skit/interlude titles or very short): {len(demoted)} moved to the end"
    )


def _has_places(calls: List[Dict]) -> bool:
    args = calls[0]['arguments'] if calls and all(call['name'] == 'seed_search' for call in calls) else {}
    seeds = args.get('seeds') or []
    return bool(seeds) and (args.get('blend_mode') != 'union' or any(seed.get('type') == 'song' for seed in seeds))


def _refined(plan: 'ToolPlan', songs: List[Dict], near: Dict[str, float], log_messages: List[str]) -> Dict[str, float]:
    from tasks.ai.calibration import text_ranks

    ids = [song['item_id'] for song in songs]
    fit = {item_id: near.get(item_id, 0.0) if _has_places(plan.primaries) else 1.0 for item_id in ids}
    for call in plan.refine:
        query, mode = call['arguments']['query'], call['arguments']['mode']
        what = 'words' if mode == 'lyrics' else 'sound'
        log_messages.append(f"\nREFINE: {call['name']}")
        try:
            ranks = text_ranks(ids, query, mode)
        except Exception:
            logger.exception("Comparing the candidates with a text failed")
            ranks = {}
        if ranks:
            fit = {item_id: value * ranks.get(item_id, 0.0) for item_id, value in fit.items()}
            log_messages.append(f"   refined by {what} '{query}': {len(ranks)} of {len(ids)} candidates compared")
        else:
            plan.notes.append(f"the {what} of the songs could not be compared with '{query}'")
            log_messages.append(f"   {plan.notes[-1]}")
    best_first = sorted(ids, key=lambda item_id: -fit[item_id])
    return {item_id: 1.0 - place / len(ids) for place, item_id in enumerate(best_first)}


def _execute_plan(
    plan: 'ToolPlan',
    ai_config: Dict,
    log_messages: List[str],
    *,
    library_context: Optional[Dict] = None,
    collection_cap: int = 1000,
    target_song_count: Optional[int] = None,
):
    from tasks.ai.tools import execute_mcp_tool
    from tasks.ai.tool_impl import _fetch_pool_features

    if target_song_count is None:
        target_song_count = config.INSTANT_PLAYLIST_DEFAULT_N_RESULTS

    detected_min_rating: Optional[int] = None
    if plan.filter and plan.filter.get('min_rating'):
        try:
            detected_min_rating = int(plan.filter['min_rating'])
        except (TypeError, ValueError):
            pass

    all_songs: List[Dict] = []
    ids_seen: set = set()
    keys_seen: set = set()
    song_sources: Dict[str, int] = {}
    tools_used_history: List[Dict] = []
    tool_execution_summary: List[str] = []
    tool_call_counter = 0

    def _add_songs(songs, call_index):
        added = 0
        for s in songs or []:
            iid = s.get('item_id')
            if not iid or iid in ids_seen:
                continue
            key = (s.get('title', '').strip().lower(), s.get('artist', '').strip().lower())
            if key in keys_seen:
                continue
            all_songs.append(s)
            ids_seen.add(iid)
            keys_seen.add(key)
            song_sources[iid] = call_index
            added += 1
            if len(all_songs) >= collection_cap:
                break
        return added

    def _summary(name: str, args: Dict, n_added: int) -> str:
        parts = []
        if name == 'search_database':
            for k in ('artist', 'album'):
                v = args.get(k)
                if v:
                    parts.append(f"{k}='{v if isinstance(v, str) else ' or '.join(v)}'")
            for k in ('genres', 'voices', 'moods', 'exclude_artists', 'exclude_genres'):
                v = args.get(k)
                if v:
                    parts.append(f"{k}={v}")
            for k in ('scale', 'key', 'min_rating'):
                v = args.get(k)
                if v:
                    parts.append(f"{k}={v}")
            if args.get('tempo_min') is not None or args.get('tempo_max') is not None:
                parts.append(f"tempo={args.get('tempo_min', '')}..{args.get('tempo_max', '')}")
            if args.get('energy_min') is not None or args.get('energy_max') is not None:
                parts.append(f"energy={args.get('energy_min', '')}..{args.get('energy_max', '')}")
            if args.get('year_min') is not None or args.get('year_max') is not None:
                parts.append(f"year={args.get('year_min', '')}..{args.get('year_max', '')}")
            if args.get('duration_min') is not None or args.get('duration_max') is not None:
                parts.append(f"duration={args.get('duration_min', '')}..{args.get('duration_max', '')}s")
            if args.get('added_within_days'):
                parts.append(f"added_within_days={args['added_within_days']}")
        elif name == 'seed_search':
            seeds = args.get('seeds') or []
            blend = args.get('blend_mode', 'union')
            seed_summary = []
            for s in seeds[:4]:
                if isinstance(s, dict):
                    if s.get('type') == 'song':
                        seed_summary.append(f"song:'{s.get('title', '')}'")
                    elif s.get('type') == 'artist':
                        seed_summary.append(f"artist:'{s.get('name', '')}'")
            if seed_summary:
                parts.append(f"seeds=[{', '.join(seed_summary)}]")
            if blend and blend != 'union':
                parts.append(f"blend={blend}")
        elif name == 'text_match':
            q = (args.get('query') or '')[:40]
            mode = args.get('mode', 'audio')
            if q:
                parts.append(f"query='{q}'")
            parts.append(f"mode={mode}")
        elif name == 'knowledge_lookup':
            req = (args.get('user_request') or '')[:35]
            if req:
                parts.append(f"req='{req}...'")
        body = ", ".join(parts) if parts else ""
        return f"{name}({body}, +{n_added})" if body else f"{name}(+{n_added})"

    filt = plan.filter or {}
    if plan.refine or (plan.primaries and filt):
        pool_target = COMPOSITION_POOL_TARGET
        db_total = library_context.get('total_songs', 0) if library_context else 0
        if db_total and db_total < pool_target:
            pool_target = db_total
        log_messages.append(
            f"\n--- Composition: {len(plan.primaries)} primary call(s)"
            + (f" + {len(plan.refine)} refinement(s)" if plan.refine else '') + (" + 1 filter" if filt else '')
            + f" (pool target {pool_target}) ---"
        )
        pool_songs: List[Dict] = []
        pool_ids: set = set()
        sim_by_id: Dict[str, float] = {}
        primary_logs: List[tuple] = []
        for tc in plan.primaries:
            tn = tc.get('name')
            ta = dict(tc.get('arguments', {}) or {})
            ta['get_songs'] = pool_target
            if tn == 'text_match' and ta.get('mode', 'audio') == 'audio' and filt.get('instruments'):
                ta['steering'] = _steering_for(filt, INSTRUMENT_STEER_WEIGHT)
            pretty = {k: v for k, v in ta.items() if k != 'get_songs'}
            log_messages.append(f"\nPRIMARY: {tn}")
            try:
                log_messages.append(f"   Arguments: {json.dumps(pretty, indent=2, default=str)}")
            except TypeError:
                log_messages.append(f"   Arguments: {pretty}")
            res = execute_mcp_tool(tn, ta, ai_config)
            if 'error' in res:
                log_messages.append(f"   error {tn}: {res['error']}")
                primary_logs.append((tn, ta, 0, True, res.get('error', '')))
                continue
            songs = res.get('songs', [])
            if res.get('message'):
                for line in res['message'].split('\n'):
                    if line.strip():
                        log_messages.append(f"   {line}")
            added_to_pool = 0
            n_songs = len(songs)
            for idx, s in enumerate(songs):
                iid = s.get('item_id')
                if not iid:
                    continue
                sim_by_id[iid] = sim_by_id.get(iid, 0.0) + (1.0 - idx / n_songs)
                if iid not in pool_ids:
                    pool_songs.append(s)
                    pool_ids.add(iid)
                    added_to_pool += 1
            log_messages.append(
                f"   pooled {added_to_pool}/{len(songs)} unique (pool={len(pool_songs)})"
            )
            primary_logs.append((tn, ta, added_to_pool, False, res.get('message', '')))
            yield

        feats = _fetch_pool_features([s['item_id'] for s in pool_songs]) if filt else {}
        is_own = bool(filt.get('artist') or filt.get('album'))
        if is_own:
            pool_songs = _keep_named(filt, pool_songs, feats, ai_config, log_messages)
        pool_songs = _apply_exclusions(pool_songs, filt, feats, log_messages, notes=plan.notes)
        if plan.refine and pool_songs:
            sim_by_id = _refined(plan, pool_songs, sim_by_id, log_messages)
            pool_songs.sort(key=lambda s: -sim_by_id[s['item_id']])
            yield
        instruments = bool(filt.get('instruments'))
        if pool_songs and instruments:
            _attach_instruments(filt, pool_songs, feats, log_messages)
        if pool_songs:
            pool_songs = _backfill_genre_matches(
                filt, pool_songs, feats, ai_config, target_song_count, log_messages
            )
        if pool_songs and instruments:
            _attach_instruments(filt, pool_songs, feats, log_messages)
            if not is_own and not any(call.get('name') == 'seed_search' for call in plan.primaries):
                pool_songs = _backfill_instrument_matches(
                    plan, pool_songs, feats, ai_config, target_song_count, log_messages
                )
        yield

        for tn, ta, pooled, errored, msg in primary_logs:
            tools_used_history.append(
                {
                    'name': tn,
                    'args': ta,
                    'songs': pooled if pool_songs else 0,
                    'error': errored,
                    'call_index': tool_call_counter,
                    'result_message': msg,
                    'role': 'pool',
                }
            )
            tool_execution_summary.append(_summary(tn, ta, pooled if pool_songs else 0))
            tool_call_counter += 1

        steps = [('refine', call['name'], call['arguments']) for call in plan.refine]
        if filt:
            steps.append(('rerank', 'search_database', filt))
        if pool_songs:
            final = pool_songs
            if filt:
                final, _matched, _moved = rerank(pool_songs, filt, feats, log_messages, sim_by_id=sim_by_id)
            else:
                _demote_non_songs(final, log_messages, _short_track_floor(filt))
            yield

            added = _add_songs(final, tool_call_counter + len(steps) - 1)
            for role, tn, args in steps:
                tools_used_history.append(
                    {'name': tn, 'args': dict(args), 'songs': added, 'call_index': tool_call_counter, 'role': role}
                )
                tool_execution_summary.append(_summary(tn, args, added))
                tool_call_counter += 1
        else:
            log_messages.append("   composition pool empty (no songs, or all excluded)")

    else:
        all_calls: List[Dict] = list(plan.primaries)
        if plan.filter is not None:
            all_calls.append({'name': 'search_database', 'arguments': dict(plan.filter)})
        for tc in all_calls:
            tn = tc.get('name')
            ta = dict(tc.get('arguments', {}) or {})
            if 'get_songs' not in ta:
                ta['get_songs'] = max(200, target_song_count * 2)
            pretty = {k: v for k, v in ta.items() if k != 'get_songs'}
            log_messages.append(f"\nTOOL: {tn}")
            try:
                log_messages.append(f"   Arguments: {json.dumps(pretty, indent=2, default=str)}")
            except TypeError:
                log_messages.append(f"   Arguments: {pretty}")
            if tn == 'search_database':
                relax_pool_target = COMPOSITION_POOL_TARGET
                db_total = library_context.get('total_songs', 0) if library_context else 0
                if db_total and db_total < relax_pool_target:
                    relax_pool_target = db_total
                res = _run_search_database_with_relax(
                    ta, ai_config, target_song_count, log_messages,
                    pool_target=relax_pool_target,
                )
                if ta.get('genres') and not ta.get('album') and not ta.get('artist') and res.get('songs'):
                    res['songs'] = _genre_purity_sort(res['songs'], ta['genres'], log_messages)
            else:
                res = execute_mcp_tool(tn, ta, ai_config)
            if 'error' in res:
                log_messages.append(f"   error: {res['error']}")
                tools_used_history.append(
                    {
                        'name': tn,
                        'args': ta,
                        'songs': 0,
                        'error': True,
                        'call_index': tool_call_counter,
                        'result_message': res.get('error', ''),
                    }
                )
                tool_execution_summary.append(_summary(tn, ta, 0))
                tool_call_counter += 1
                continue
            songs = res.get('songs', [])
            if res.get('message'):
                for line in res['message'].split('\n'):
                    if line.strip():
                        log_messages.append(f"   {line}")
            added = _add_songs(songs, tool_call_counter)
            log_messages.append(f"   retrieved {len(songs)} songs, added {added} new")
            tools_used_history.append(
                {
                    'name': tn,
                    'args': ta,
                    'songs': added,
                    'call_index': tool_call_counter,
                    'result_message': res.get('message', ''),
                }
            )
            tool_execution_summary.append(_summary(tn, ta, added))
            tool_call_counter += 1
            yield
            if len(all_songs) >= collection_cap:
                log_messages.append(f"collection cap {collection_cap} reached, stopping")
                break

        if not (plan.filter and plan.filter.get('album')) and _journey_call(plan) is None:
            _demote_non_songs(all_songs, log_messages, _short_track_floor(plan.filter or {}))

    return {
        "songs": all_songs,
        "song_sources": song_sources,
        "tools_used_history": tools_used_history,
        "tool_execution_summary": tool_execution_summary,
        "detected_min_rating": detected_min_rating,
    }
