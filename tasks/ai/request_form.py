# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""The form the AI fills in for a playlist request, and the checks on it.

A small model understands a request but is bad at operating tools, so it only
fills in this form; ``planner`` turns the checked form into a plan. ``prompts``
explains the boxes to the model and ``api`` sends the shape to the provider.

Main Features:
* FORM is the JSON schema of the answer: a journey, names with one role each
  (play, similar, blend, skip, unlike), styles, origin, years, moods, singer,
  sound, lyrics and one entry per limit. It has no choice that does not exist
* read_form takes the raw answer of any provider: missing boxes become empty,
  broken entries are dropped, text around the JSON is ignored
* check_form does not look at how the request is worded. What the model filled in
  must be in the request: a name by its quote or by itself, years, origin, limits and
  refused versions by their words, which may come from the model's English sentence.
  An artist next to a title that the request does not name is marked as a guess, and
  a name the request calls an album is marked too. A title and an artist given apart
  but side by side are joined on trial: the artist is kept, the library decides
* A journey needs two different ends; a missing one is the only other liked name.
  One phrase has one meaning, the same name counts once, a refused style is not a
  wanted one, and a style, instrument or voice word is not a name. "play" becomes
  "similar" next to a refused artist, when other or similar artists are wanted, and
  for an album when the model's own sentence says "like" or "similar to" it
* A limit that cannot be meant is dropped, such as songs of 150 minutes, 1 BPM or a
  playlist of 1 song, and so is a playlist length that is the number per artist and
  a sound that only repeats a limit
* When a request is only about a topic, the topic goes on to the end of its phrase
* form_lines and wish_lines say in short phrases what was understood, for the chat page
"""

import json
import math
import re
from typing import Dict, List, Optional

from rapidfuzz import fuzz

import config
from tasks.ai.vocab import (
    ALIAS_GENRE,
    GENRE_VOCAB,
    INSTRUMENT_WORDS,
    OUT_OF_VOCAB_GENRES,
    SOUND_DESCRIPTORS,
)

QUOTED = 85
END_QUOTED = 80
SAME_PHRASE = 90
WHOLE_WORD = 4
FIRST_YEAR, LAST_YEAR = 1900, 2100
LONG_SONG_MINUTES = 30
SLOWEST_BPM, FASTEST_BPM = 30, 300

LIKED_ROLES = ('blend', 'similar')
WANTED_ROLES = (*LIKED_ROLES, 'play')
REFUSED_ROLES = ('unlike', 'skip')

_STYLE_WORDS = {
    word.lower()
    for word in (*ALIAS_GENRE, *GENRE_VOCAB, *INSTRUMENT_WORDS, *OUT_OF_VOCAB_GENRES, *SOUND_DESCRIPTORS)
}
_VOICE_WORDS_RE = re.compile(
    r'(?:fe)?males?|wom[ae]n|m[ae]n|(?:(?:fe)?male|wom[ae]n|m[ae]n|girl|boy)\s+'
    r'(?:singers?|vocals?|vocalists?|voices?|rappers?|artists?|bands?|groups?)'
)
_ALBUM_RE = re.compile(r'\b(?:album|record|lp|ep)\b')
_REFUSAL_RE = re.compile(r'(?:no|not|nothing|without|never|avoid)\b', re.IGNORECASE)


def _text(size):
    return {'type': 'string', 'maxLength': size}


def _one_of(*values):
    return {'type': 'string', 'enum': list(values)}


def _list_of(items, most):
    return {'type': 'array', 'maxItems': most, 'items': items}


def _boxes(**boxes):
    return {
        'type': 'object', 'additionalProperties': False,
        'properties': boxes, 'required': list(boxes),
    }


_WORDS = _text(80)
_WHOLE = {'type': 'integer'}
_YES_NO = {'type': 'boolean'}
_END = _boxes(title=_text(80), artist=_text(80))


def _span(number):
    return {'from': number, 'to': number}


def _limit(field, **boxes):
    return _boxes(words=_WORDS, field=_one_of(field), **boxes)


FORM = _boxes(
    english=_text(200),
    styles=_list_of(_text(40), 4),
    no_styles=_list_of(_text(40), 4),
    origin=_boxes(words=_WORDS, value=_text(40)),
    journey=_boxes(start=_END, end=_END),
    names=_list_of(
        _boxes(
            words=_WORDS,
            kind=_one_of('song', 'artist', 'album'),
            title=_text(80),
            artist=_text(80),
            role=_one_of('play', 'similar', 'blend', 'skip', 'unlike'),
        ),
        6,
    ),
    only_others=_boxes(value=_YES_NO, words=_WORDS),
    years=_boxes(words=_WORDS, **_span(_WHOLE)),
    moods=_list_of(_one_of(*config.OTHER_FEATURE_LABELS), 2),
    singer=_one_of('any', 'female', 'male', 'nobody', 'somebody'),
    no_versions=_list_of(_one_of('live', 'remix', 'cover', 'demo', 'acoustic', 'karaoke'), 6),
    sound=_text(120),
    lyrics=_text(120),
    famous=_YES_NO,
    limits=_list_of(
        {
            'anyOf': [
                _limit('bpm', **_span(_WHOLE)),
                _limit('pace', value=_one_of('slow', 'medium', 'fast', 'slower', 'faster')),
                _limit('energy', value=_one_of('low', 'medium', 'high', 'lower', 'higher')),
                _limit('minutes', **_span({'type': 'number'})),
                _limit('added_days', value=_WHOLE),
                _limit('stars', value=_WHOLE),
                _limit('songs', value=_WHOLE),
                _limit('total_minutes', value=_WHOLE),
                _limit('per_artist', value=_WHOLE),
                _limit('key', value=_text(40)),
            ]
        },
        8,
    ),
)


def _fitted_number(value, whole):
    try:
        number = 0.0 if isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(number) or number <= 0:
        return 0
    return int(number) if whole or number == int(number) else number


def _fitted_text(value, shape):
    text = '' if value is None or isinstance(value, (bool, dict, list)) else ' '.join(str(value).split())
    if 'enum' in shape:
        return text.lower() if text.lower() in shape['enum'] else None
    return text[:shape['maxLength']]


def _fitted(value, shape):
    if 'anyOf' in shape:
        field = value.get('field') if isinstance(value, dict) else None
        shape = next((s for s in shape['anyOf'] if field in s['properties']['field']['enum']), None)
        if shape is None:
            return None
    if shape['type'] == 'object':
        boxes = shape['properties']
        if isinstance(value, str) and 'words' in boxes:
            value = {'words': value}
        value = value if isinstance(value, dict) else {}
        return {name: _fitted(value.get(name), box) for name, box in boxes.items()}
    if shape['type'] == 'array':
        items = value if isinstance(value, list) else [value] if value else []
        items = (_fitted(item, shape['items']) for item in items)
        return [item for item in items if item not in (None, '')][:shape['maxItems']]
    if shape['type'] == 'boolean':
        return value is True or str(value).strip().lower() == 'true'
    if shape['type'] == 'string':
        return _fitted_text(value, shape)
    return _fitted_number(value, shape['type'] == 'integer')


def blank_form() -> Dict:
    return {**_fitted({}, FORM), 'singer': 'any'}


def _json_objects(text):
    decoder, start = json.JSONDecoder(), text.find('{')
    while start >= 0:
        try:
            value, start = decoder.raw_decode(text, start)
            yield value
        except (ValueError, RecursionError):
            start += 1
        start = text.find('{', start)


def read_form(answer: str) -> Optional[Dict]:
    forms = [value for value in _json_objects(answer) if value.keys() & FORM['properties'].keys()]
    if not forms:
        return None
    form = _fitted(forms[-1], FORM)
    form['singer'] = form['singer'] or 'any'
    return form


def _quoted(words, text, closeness=QUOTED):
    return bool(words) and fuzz.partial_ratio(words.lower(), text) >= closeness


def _words_of(text):
    return set(re.findall(r'\w+', text.lower()))


def _said(words, sentences):
    return any(_quoted(words, sentence) for sentence in sentences)


def _misquoted(entry, text):
    number = str(entry.get('value'))
    return number in re.findall(r'\d+', text) and number not in re.findall(r'\d+', entry['words'])


def _same_phrase(words, others):
    return fuzz.ratio(words.lower(), others.lower()) >= SAME_PHRASE


def _part_of(part, whole):
    return re.search(rf'(?<!\w){re.escape(part)}(?!\w)', whole) is not None


def label(name: Dict) -> str:
    return name['title'] or name['artist']


def _is_a_guess(title, artist, text):
    if not title or not artist:
        return False
    words = {word for word in _words_of(artist) if len(word) >= WHOLE_WORD}
    is_said = _quoted(artist, text, END_QUOTED) or bool(words & _words_of(text))
    return not is_said or artist.lower() == title.lower()


def _named(entry, text):
    entry = dict(entry, role=entry['role'] or 'similar')
    kind, title, artist = entry['kind'], entry['title'], entry['artist']
    if not title and not artist:
        title, artist = ('', entry['words']) if kind == 'artist' else (entry['words'], '')
    if (kind == 'artist' and not artist) or (kind in ('artist', None) and artist.lower() == title.lower()):
        title, artist = '', artist or title
    if kind != 'album' or not title:
        kind = 'song' if title else 'artist'
    if kind == 'song' and entry['role'] == 'play':
        entry['role'] = 'similar'
    return {
        **entry, 'kind': kind, 'title': title, 'artist': artist, 'words': entry['words'] or title or artist,
        'guess': _is_a_guess(title, artist, text),
    }


def _is_a_name(entry):
    return not any(
        word in _STYLE_WORDS or _VOICE_WORDS_RE.fullmatch(word)
        for word in (label(entry).lower(), entry['words'].lower())
    )


def _songs_with_artists(names, text, english):
    used = set()
    for song in names:
        if song['kind'] == 'artist' or song['artist']:
            continue
        title = re.escape(song['title'].lower())
        for artist in names:
            if artist['kind'] != 'artist' or (artist['role'] in REFUSED_ROLES) != (song['role'] in REFUSED_ROLES):
                continue
            name = re.escape(artist['artist'].lower())
            if re.search(rf'{title}\W{{0,3}}(?:\w{{1,4}}\W{{1,2}})?{name}|{name}\W{{1,3}}{title}', text):
                is_by = re.search(rf'{title}\W{{0,3}}by\W{{1,2}}{name}', f'{english}\n{text}')
                song.update(artist=artist['artist'], apart=None if is_by else artist)
                used.add(id(artist))
                break
    return [entry for entry in names if id(entry) not in used]


def _said_by(entry, other):
    if other['kind'] == entry['kind'] and (other['title'].lower(), other['artist'].lower()) == (
        entry['title'].lower(), entry['artist'].lower()
    ):
        return 'same'
    if entry['kind'] != 'artist':
        return ''
    name = entry['artist'].lower()
    if other['kind'] != 'artist' and other['artist'].lower() == name:
        return 'more'
    inside = _part_of(name, other['artist'].lower()) or _part_of(name, other['title'].lower())
    return 'more' if inside and entry['words'].lower() in other['words'].lower() else ''


def _once_each(names, roles):
    group = sorted((entry for entry in names if entry['role'] in roles), key=lambda e: roles.index(e['role']))
    kept = []
    for place, entry in enumerate(group):
        said = [_said_by(entry, other) for other in group if other is not entry]
        if 'more' in said or any(_said_by(entry, other) == 'same' for other in group[:place]):
            continue
        kept.append(entry)
    return [entry for entry in names if any(entry is one for one in kept)]


def _says_more_than(form, *boxes):
    blank = blank_form()
    return any(form[box] != blank[box] for box in form if box not in ('english', *boxes))


def _says_others(entry, form):
    others = form['only_others']
    return others['value'] and label(entry).islower() and _same_phrase(entry['words'], others['words'])


def _says_album(entry, names, text):
    marks = {other[box].lower(): '\n' for other in names for box in ('title', 'artist')}
    marks.update({entry['artist'].lower(): ' ', label(entry).lower(): '#'})
    longest_first = '|'.join(re.escape(name) for name in sorted(marks, key=len, reverse=True) if name)
    parts = re.sub(rf'(?<!\w)(?:{longest_first})(?!\w)', lambda name: marks[name.group()], text).split('\n')
    near = [part for part in parts if '#' in part] or parts
    return 'albums' in text or any(_ALBUM_RE.search(part) for part in near)


def _role(entry, english):
    if entry['kind'] != 'album' or entry['role'] != 'play':
        return entry['role']
    between = '|'.join(('the', 'album', *([rf"{re.escape(entry['artist'].lower())}(?:'s)?"] if entry['artist'] else [])))
    title = re.escape(entry['title'].lower())
    is_like = re.search(rf'\b(?:like|similar to)\W+(?:(?:{between})\W+)*{title}(?!\w)', english)
    return 'similar' if is_like else 'play'


def _names(form, text):
    entries = [entry for entry in form['names'] if entry['title'] or entry['artist']]
    if not entries and not _says_more_than(form, 'journey', 'names', 'only_others'):
        entries = [entry for entry in form['names'] if entry['words']]
    english = form['english'].lower()
    names = _songs_with_artists([_named(entry, text) for entry in entries], text, english)
    names = [
        dict(entry, role=_role(entry, english), says_album=_says_album(entry, names, f'{english}\n{text}'))
        for entry in names
        if (_quoted(entry['words'], text) or _quoted(label(entry), text))
        and _is_a_name(entry) and not _says_others(entry, form)
    ]
    names = _once_each(names, WANTED_ROLES) + _once_each(names, REFUSED_ROLES)
    refused = {entry['artist'].lower(): entry['role'] for entry in names
               if entry['role'] in REFUSED_ROLES and entry['kind'] == 'artist'}
    wants_similar = refused or any(
        entry['kind'] == 'artist' and entry['role'] == 'similar' and not label(entry) for entry in form['names']
    )
    out = []
    for entry in names:
        clash = refused.get(entry['artist'].lower()) if entry['kind'] == 'artist' else None
        if entry['role'] in WANTED_ROLES and clash == 'unlike':
            continue
        is_own = entry['role'] == 'play' and entry['kind'] == 'artist'
        out.append(dict(entry, role='similar') if is_own and wants_similar else entry)
    return out


def _other_end(end, names):
    others = [
        entry for entry in names
        if entry['role'] in WANTED_ROLES and label(entry).lower() != label(end).lower()
        and not _said_by(end, entry) and not _said_by(entry, end)
    ]
    is_clear = len(others) == 1 and others[0]['role'] != 'blend'
    return dict(others[0], role='similar') if is_clear else None


def _journey(form, names, text):
    sides = [_named({**end, 'words': '', 'kind': None, 'role': 'similar'}, text) for end in form['journey'].values()]
    sides = [end if _quoted(label(end), text, END_QUOTED) else None for end in sides]
    ends = [end for end in sides if end]
    if len(ends) == 1:
        ends = [end for end in (side or _other_end(ends[0], names) for side in sides) if end]
    known = {label(entry).lower() for entry in names}
    places = [label(end).lower() for end in ends]
    if len(set(places)) == 2 or (len(ends) == 2 and ends[0]['artist'].lower() != ends[1]['artist'].lower()):
        if set(places) <= {label(entry).lower() for entry in names if entry['role'] == 'blend'}:
            return [], names
        return ends, [entry for entry in names if entry['role'] in REFUSED_ROLES]
    return [], names + [end for end in ends[:1] if label(end).lower() not in known]


def _says_which_music(form):
    return bool(form['origin']['value']) or any(form[box] for box in ('styles', 'moods', 'sound', 'lyrics', 'famous'))


def _wants_only_others(form, names, limits, text):
    roles = {entry['role'] for entry in names}
    liked = roles & set(LIKED_ROLES)
    if liked and any(limit['field'] == 'per_artist' and not limit['value'] for limit in limits):
        return True
    words = form['only_others']['words'].lower()
    if not form['only_others']['value'] or not words:
        return form['only_others']['value'] and liked == {'similar'}
    quotes = [entry['words'].lower() for entry in (*names, *limits) if not _misquoted(entry, text)]
    if not _quoted(words, text, SAME_PHRASE) or words in quotes:
        return False
    rest = words
    for entry in names:
        for part in sorted((entry['words'], entry['title'], entry['artist']), key=len, reverse=True):
            rest = rest.replace(part.lower(), ' ') if part else rest
    if not roles & set(WANTED_ROLES):
        return bool(names) and rest == words and not _says_which_music(form)
    return len(re.findall(r'\w+', rest)) > (rest != words)


def _years(form, limits, sentences):
    words = form['years']['words']
    if not _said(words, sentences) or any(_same_phrase(words, limit['words']) for limit in limits):
        return {}
    years = {side: form['years'][side] for side in ('from', 'to') if FIRST_YEAR <= form['years'][side] <= LAST_YEAR}
    if len(years) == 2 and years['from'] > years['to']:
        years = {'from': years['to'], 'to': years['from']}
    return years


def _origin(form, sentences):
    words, value = form['origin']['words'].lower(), form['origin']['value']
    topic = form['lyrics'].lower()
    return value if value and _said(words, sentences) and words not in topic and value.lower() not in topic else ''


def _sound(form, limits):
    told = (' '.join(str(value) for box, value in limit.items() if box != 'words') for limit in limits)
    is_a_limit = any(_words_of(form['sound']) <= _words_of(limit) for limit in told)
    return '' if is_a_limit or _REFUSAL_RE.match(form['sound']) else form['sound']


def _refused_versions(form, sentences):
    wanted = _words_of(' '.join((*form['styles'], form['sound'])))
    return [version for version in form['no_versions'] if version not in wanted and _said(version, sentences)]


def _topic(form):
    topic, english = re.sub(r'^about\s+', '', form['lyrics'], flags=re.IGNORECASE), form['english']
    if _REFUSAL_RE.match(topic):
        return ''
    place = english.lower().find(topic.lower())
    if not topic or place < 0 or _says_more_than(form, 'lyrics', 'moods'):
        return topic
    return topic + re.match(r'[^,.;:!?]*', english[place + len(topic):]).group().rstrip()


def _is_possible(limit, number):
    if limit['field'] == 'bpm':
        return SLOWEST_BPM <= number <= FASTEST_BPM
    return 0 < number <= LONG_SONG_MINUTES or str(number) in limit['words']


def _possible(limit):
    if limit['field'] == 'songs' and limit['value'] == 1 and '1' not in limit['words']:
        return None
    if 'value' in limit:
        return limit if limit['value'] else None
    span = {side: limit[side] if limit[side] and _is_possible(limit, limit[side]) else 0 for side in ('from', 'to')}
    return {**limit, **span} if any(span.values()) else None


def check_form(form: Dict, request: str) -> Dict:
    text = ' '.join(request.lower().split())
    sentences = (form['english'].lower(), text)
    quoted_limits = [limit for limit in form['limits'] if _said(limit['words'], sentences)]
    per_artist = [limit['value'] for limit in quoted_limits if limit['field'] == 'per_artist']
    limits = [
        limit for limit in map(_possible, quoted_limits)
        if limit and not (limit['field'] == 'stars' and form['famous'])
        and not (limit['field'] == 'songs' and limit['value'] in per_artist)
    ]
    names = _names(form, text)
    only_others = _wants_only_others(form, names, quoted_limits, text)
    if only_others:
        is_liked = any(entry['role'] in WANTED_ROLES for entry in names)
        names = [dict(entry, role='similar') if entry['role'] == 'play' or not is_liked else entry for entry in names]
    journey, names = _journey(form, names, text)
    styles, no_styles = (
        [style for style in dict.fromkeys(form[box]) if _said(style, sentences)]
        for box in ('styles', 'no_styles')
    )
    refused = {style.lower() for style in no_styles}
    return {
        **form,
        'styles': [style for style in styles if style.lower() not in refused],
        'no_styles': no_styles,
        'origin': _origin(form, sentences),
        'journey': journey,
        'names': names,
        'only_others': only_others and not journey,
        'years': _years(form, limits, sentences),
        'no_versions': _refused_versions(form, sentences),
        'sound': _sound(form, limits),
        'lyrics': _topic(form),
        'limits': limits,
    }


def full_label(name: Dict) -> str:
    text = f"{name['title']} by {name['artist']}" if name['title'] and name['artist'] else label(name)
    return f'the album {text}' if name['kind'] == 'album' else text


_ROLE_LINES = {
    'play': 'play {}', 'similar': 'music similar to {}', 'blend': 'a mix of {}',
    'skip': 'never {}', 'unlike': 'nothing that sounds like {}',
}
_SINGER_LINES = {
    'female': 'female singers', 'male': 'male singers', 'nobody': 'instrumental', 'somebody': 'with vocals',
}
_LIMIT_LINES = {
    'bpm': '{} BPM', 'pace': 'pace {}', 'energy': 'energy {}', 'key': 'key {}', 'minutes': 'songs of {} minutes',
    'added_days': 'added in the last {} days', 'stars': 'rated {} stars or more', 'songs': '{} songs',
    'total_minutes': '{} minutes in total', 'per_artist': 'at most {} per artist',
}


def _span_text(span):
    low, high = (span.get(side) or 0 for side in ('from', 'to'))
    if low and high:
        return f'{low:g}' if low == high else f'{low:g} to {high:g}'
    return f'{low:g} or more' if low else f'up to {high:g}'


def form_lines(form: Dict) -> List[str]:
    lines: List[str] = []
    if form['journey']:
        lines.append('a journey from ' + ' to '.join(full_label(end) for end in form['journey']))
    for role, line in _ROLE_LINES.items():
        named = [full_label(name) for name in form['names'] if name['role'] == role]
        if named:
            lines.append(line.format(' and '.join(named)))
    if form['only_others']:
        lines.append('only other artists than those')
    for box, line in (
        ('styles', 'styles {}'), ('no_styles', 'no {}'), ('moods', 'mood {}'), ('no_versions', 'no {} versions'),
    ):
        if form[box]:
            lines.append(line.format(', '.join(form[box])))
    if form['origin']:
        lines.append(f"music from {form['origin']}")
    if form['famous']:
        lines.append('well known songs')
    if form['years']:
        lines.append(f"released {_span_text(form['years'])}")
    if form['singer'] in _SINGER_LINES:
        lines.append(_SINGER_LINES[form['singer']])
    for box, line in (('sound', 'the sound of {}'), ('lyrics', 'words about {}')):
        if form[box]:
            lines.append(line.format(form[box]))
    for limit in form['limits']:
        value = limit['value'] if 'value' in limit else _span_text(limit)
        lines.append(_LIMIT_LINES[limit['field']].format(value))
    return lines


def wish_lines(wishes: Dict) -> List[str]:
    def span(name, unit=1):
        ends = (('from', wishes.get(f'{name}_min')), ('to', wishes.get(f'{name}_max')))
        return {side: value / unit for side, value in ends if value}

    level = {('from',): 'high', ('to',): 'low', ('from', 'to'): 'medium'}.get(tuple(span('energy')))
    told = [
        *((line, found and _span_text(found)) for line, found in (
            ('released {}', span('year')), (_LIMIT_LINES['bpm'], span('tempo')), (_LIMIT_LINES['minutes'], span('duration', 60)),
        )),
        *((line, ', '.join(wishes.get(key) or [])) for line, key in (
            ('styles {}', 'genres'), ('no {}', 'exclude_genres'), ('mood {}', 'moods'), ('no {} versions', 'exclude_versions'),
        )),
        *((_LIMIT_LINES[field], wishes.get(key)) for field, key in (
            ('pace', 'pace_change'), ('energy', 'energy_change'), ('added_days', 'added_within_days'),
            ('songs', 'song_count'), ('per_artist', 'max_per_artist'),
        )),
        (_LIMIT_LINES['energy'], level),
        (_LIMIT_LINES['key'], ' '.join(filter(None, (wishes.get('key'), wishes.get('scale'))))),
        (_LIMIT_LINES['total_minutes'], round((wishes.get('total_seconds') or 0) / 60)),
        ('{}', {True: _SINGER_LINES['nobody'], False: _SINGER_LINES['somebody']}.get(wishes.get('instrumental'))),
    ]
    return [line.format(value) for line, value in told if value]
