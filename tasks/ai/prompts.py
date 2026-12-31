# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Prompt templates for the playlist AI.

Central store of every prompt string the AI layer sends: the playlist naming
templates, the request form of the Instant Playlist chat and the grounded
brainstorm recipe. Used by ``planner``, ``api`` and ``tool_impl``.

Main Features:
* build_title_naming_prompt renders the classic full-title naming prompt: the
  user-editable instructions followed by a fixed sample of the playlist songs, so
  editing the instructions can never change what data is sent
* build_request_form_prompt explains every box of ``request_form.FORM`` in one
  line and shows four solved requests. Every solved form has all its boxes, so a
  model that is not held to the shape still sees it complete
* The form prompt never names a tool: the model says what was asked, the code
  decides how to search
"""

import json
from datetime import date

import config


NAMING_MODES = ('concept', 'title')

TITLE_PROMPT_PLAYLIST_HEADER = 'This is the playlist:\n'


def normalize_naming_mode(mode) -> str:
    mode = str(mode or '').strip().lower()
    return mode if mode in NAMING_MODES else NAMING_MODES[0]


def title_prompt_song_block(songs, max_songs: int) -> str:
    sample = list(songs or [])[: max(1, int(max_songs))]
    lines = '\n'.join(
        f"- {title or 'Unknown Title'} by {author or 'Unknown Artist'}"
        for _item_id, title, author in sample
    )
    return f'{TITLE_PROMPT_PLAYLIST_HEADER}{lines}\n\n'


TITLE_PROMPT_RECENT_TITLES = 8


def title_prompt_used_titles_block(used_titles) -> str:
    recent = [title for title in (used_titles or []) if title][-TITLE_PROMPT_RECENT_TITLES:]
    if not recent:
        return ''
    return 'Titles already used, do not reuse them: ' + ' | '.join(recent) + '\n\n'


def build_title_naming_prompt(instructions: str, songs, max_songs: int, used_titles=None) -> str:
    return (
        (instructions or '').rstrip()
        + '\n\n'
        + title_prompt_song_block(songs, max_songs)
        + title_prompt_used_titles_block(used_titles)
    )


playlist_concept_prompt_template = (
    "Concept extraction only. Genre: {genre}. Verified evidence: {evidence}. "
    "{dimension_rule} Use one ordinary word. Concept only: no genre, title, "
    "explanation, marketing/container word, or invented context. {avoid_rule}"
    "Return {candidate_count} different candidate words on one line, comma "
    "separated, best first. No numbering, no explanation."
)


def _artist_entry(words, artist, role):
    return {'words': words, 'kind': 'artist', 'title': '', 'artist': artist, 'role': role}


_SOLVED_REQUESTS = (
    ('Artist A, only calmer, and leave out Band B', {
        'english': 'Music like Artist A, only calmer, and without Band B.',
        'names': [
            _artist_entry('Artist A', 'Artist A', 'similar'),
            _artist_entry('leave out Band B', 'Band B', 'skip'),
        ],
        'limits': [{'words': 'only calmer', 'field': 'energy', 'value': 'lower'}],
    }),
    ('warm me up with Song 1 by Artist A, then little by little up to Band B', {
        'english': 'Begin with Song 1 by Artist A, then move little by little up to Band B.',
        'journey': {
            'start': {'title': 'Song 1', 'artist': 'Artist A'},
            'end': {'title': '', 'artist': 'Band B'},
        },
    }),
    ('give me Artist C with harp, none over 5 minutes, not the folk ones', {
        'english': 'Play Artist C songs with harp, none over 5 minutes, and not the folk ones.',
        'no_styles': ['folk'],
        'names': [_artist_entry('give me Artist C', 'Artist C', 'play')],
        'sound': 'harp',
        'limits': [{'words': 'none over 5 minutes', 'field': 'minutes', 'from': 0, 'to': 5}],
    }),
    ('the big Nigerian soul and funk hits of the seventies, sung by women', {
        'english': 'The big Nigerian soul and funk hits of the seventies, sung by women.',
        'styles': ['soul', 'funk'],
        'origin': {'words': 'Nigerian', 'value': 'Nigeria'},
        'years': {'words': 'of the seventies', 'from': 1970, 'to': 1979},
        'singer': 'female',
        'famous': True,
    }),
)


def build_request_form_prompt(user_request: str, empty_form: dict) -> str:
    solved = '\n'.join(
        f'"{request}"\n{json.dumps({**empty_form, **boxes})}' for request, boxes in _SOLVED_REQUESTS
    )
    return f"""You read a music request and fill in a form. An app uses the form to search the user's own library. Today is {date.today().isoformat()}.
Fill a box only with what the request says. Leave the others empty.

english: the request translated into one plain English sentence, nothing added and nothing left out.
styles: musical styles the listener wants, in English, for example rock or techno.
no_styles: musical styles the listener refuses.
origin: the country, language or scene of the music, in English, only when the request names it, with the exact words copied from the request.
journey: only when the playlist must begin at one song or artist and change step by step until it arrives at another one.
names: every other song, artist or album in the request, each once. words = the exact words copied from the request. role =
  play = play this artist's own songs, or this album
  similar = play other music that is similar to it
  blend = play music that mixes its sound with the sound of the other name
  skip = never play it
  unlike = nothing that sounds like it
only_others: true only when the request wants other artists than the named ones, for example someone new who sounds like them, with the exact words copied from the request.
years: first and last release year, with the exact words copied from the request. One year alone is written twice, 0 = no limit on that side. Work them out when the request names a time or an event.
moods: any of {', '.join(config.OTHER_FEATURE_LABELS)}.
singer: female, male, nobody (instrumental), somebody (must have vocals), or any when the request does not say.
no_versions: recordings the listener refuses, any of live, remix, cover, demo, acoustic, karaoke.
sound: how the music sounds (instruments, texture, atmosphere), in English.
lyrics: what the words of the songs are about, in English.
famous: true only when the request asks for hits, classics, the best or what many people know.
limits: one entry for each other limit the request states. words = the exact words copied from the request. field =
  bpm = beats or steps per minute from, to (one value alone is written twice, 0 = no limit on that side)
  pace = slow, medium, fast, or slower, faster than the named music
  energy = low, medium, high, or lower, higher than the named music
  key = musical key in English
  minutes = length of each song in minutes from, to (0 = no limit on that side)
  added_days = put into the library in the last N days (1 = since yesterday, 7 = this week, 30 = recently)
  stars = the user's own rating, at least N stars
  songs = how many songs the playlist has
  total_minutes = how long the whole playlist lasts, in minutes
  per_artist = most songs from one artist (1 = never the same artist twice)

EXAMPLES
{solved}

Request: "{user_request}"
JSON:"""


def build_ai_brainstorm_prompt(user_request: str) -> str:
    from tasks.ai.vocab import GENRE_VOCAB

    genres_line = ", ".join(GENRE_VOCAB)
    moods_line = ", ".join(config.OTHER_FEATURE_LABELS)
    voices_line = ", ".join(config.VOICE_VOCAB)
    return f"""You are a music expert. Turn the request into a RECIPE used to search a music library.
You do NOT know which songs are in the library, so you MUST NOT name any songs. Describe and categorise only; the library does the finding.

User request: "{user_request}"

Return ONE JSON object with EXACTLY this shape:
{{"filters": {{"genres": [], "moods": [], "voices": [], "year_min": null, "year_max": null, "energy_min": null, "energy_max": null, "tempo_min": null, "tempo_max": null}}, "sound_descriptions": [], "seed_artists": [], "lyric_themes": []}}

FIELD GUIDE (leave a field empty/null when the request does not imply it -- never invent constraints):
- filters.genres: 0+ values, chosen ONLY from: {genres_line}
- filters.moods: 0+ values, chosen ONLY from: {moods_line}
- filters.voices: 0+ values, chosen ONLY from: {voices_line}
- filters.year_min / year_max: 4-digit years. A decade like "90s" -> 1990 and 1999. "90s and 2000s" -> 1990 and 2009.
- filters.energy_min / energy_max: numbers 0.0 (calm) to 1.0 (intense).
- filters.tempo_min / tempo_max: BPM, 40 to 200.
- sound_descriptions: 2 to {config.AI_BRAINSTORM_SOUND_DESCRIPTIONS_MAX} vivid phrases describing HOW the ideal songs SOUND (instruments, production, era, energy, vibe). This is the most important field. NOT song names.
- seed_artists: up to {config.AI_BRAINSTORM_SEED_ARTISTS_MAX} well-known ARTISTS that exemplify the request. Artists ONLY, never songs. Omit if none are obvious.
- lyric_themes: 0 to {config.AI_BRAINSTORM_LYRIC_THEMES_MAX} short phrases ONLY when the request is about a TOPIC the lyrics should cover (e.g. "heartbreak", "summer roadtrip").

RULES:
- NEVER output a song title anywhere.
- genres / moods / voices MUST come from the lists above, or be left empty.
- Output ONLY the JSON object. No markdown fences, no comments, no extra text.

EXAMPLE -- request "100 of the best rap songs from the 90s and 2000s" (write real artist names where the example has <...>):
{{"filters": {{"genres": ["Hip-Hop"], "moods": [], "voices": [], "year_min": 1990, "year_max": 2009, "energy_min": 0.5, "energy_max": 1.0, "tempo_min": null, "tempo_max": null}}, "sound_descriptions": ["gritty 90s east coast boom bap hip hop with hard-hitting drums and jazzy samples", "glossy early 2000s mainstream rap with heavy bass and crossover hooks"], "seed_artists": ["<a real artist>", "<another real artist>"], "lyric_themes": []}}

Now produce the JSON recipe for "{user_request}":"""
