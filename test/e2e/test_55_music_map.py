# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Browser checks for the Music Map page, drawn for real with a mocked API.

The page is rendered from its own template, layout, styles and scripts, with
invented songs at known coordinates, so every gesture lands on a known song and
every drawing check reads real pixels. Chromium runs with software WebGL, so no
graphics card and no running stack are needed.

Main Features:
* A click adds one song; Shift + drag and the Lasso button add an area; a plain
  drag moves the map and adds nothing; the wheel zooms at the mouse position.
* Songs are solid, have no dark border and match the screen pixels at every
  scaling and zoom, also when the window moves to another screen.
* Background, songs, path, marks and genre list follow the light or dark theme of
  the app, also when it is switched, and a genre keeps its color at every map size.
* A hidden genre disappears from the map and no gesture can pick its songs.
* The selection only grows, stops at 1000 songs, and list, map marks and the
  Song Path button always agree after REMOVE, Clear all and a created playlist.
* Song Path keeps the walked order and its switches hide it. Its numbers are the
  places in the song list, also when some songs are not on the map; every path is
  its own line, and a part that failed stays open.
* Phones: one finger moves, two fingers zoom, a tap adds, Select area lassos.
* Search marks a song without moving the map, and Refresh starts over.
* Opened while the server still prepares the map after a restart, the page says so
  on the map, asks again and draws it alone; an empty library is not asked again.
* A song clicked while another map size loads keeps its mark if it is still there.
* A browser without WebGL gets a plain message and no script error, a lost
  graphics context comes back with Refresh, and the Back button redraws the map,
  also when either happens in the middle of a drawing.
* On an iPhone held sideways, which reports its upright width, the songs still
  fill the whole map.
"""

import json
import mimetypes
import urllib.parse
from pathlib import Path

import pytest
from jinja2 import Environment, FileSystemLoader

ROOT = Path(__file__).resolve().parents[2]
ORIGIN = 'http://audiomuse.test'
ENDPOINTS = {
    'map_bp.map_api': '/api/map',
    'ivf_bp.search_tracks_endpoint': '/api/search_tracks',
    'path_bp.find_path_endpoint': '/api/find_path',
    'ivf_bp.create_media_server_playlist': '/api/create_playlist',
}
SOFTWARE_WEBGL = ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist']
SCREENS = {1: 0, 2: 1400, 1.25: 2800, 1.5: 4200}
NUMBERS_ON_THE_MAP = """
    window.numbers = [];
    const { clearRect, fillText } = CanvasRenderingContext2D.prototype;
    CanvasRenderingContext2D.prototype.clearRect = function (...box) {
        if (this.canvas.matches('.map-front')) window.numbers = [];
        return clearRect.apply(this, box);
    };
    CanvasRenderingContext2D.prototype.fillText = function (text, ...place) {
        if (/^\\d+$/.test(text)) window.numbers.push(Number(text));
        return fillText.call(this, text, ...place);
    };
"""
WEBGL_CONTEXTS = """
    window.contexts = [];
    const original = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (kind, ...rest) {
        const context = original.call(this, kind, ...rest);
        if (kind.includes('webgl') && !window.contexts.includes(context)) window.contexts.push(context);
        return context;
    };
"""
FRAMES_ON_HOLD = """
    const nextFrame = window.requestAnimationFrame.bind(window);
    window.requestAnimationFrame = callback => nextFrame(time => (window.onHold ? window.requestAnimationFrame(callback) : callback(time)));
"""
pytestmark = pytest.mark.browser


def _song(item_id, x, y, genre):
    return {'item_id': item_id, 'title': f'Title {item_id}', 'artist': f'Artist {item_id}',
            'embedding_2d': [x, y], 'mood_vector': genre}


def _block(prefix, genre, left, top, step=0.2):
    return [_song(f'{prefix}{i}', round(left + step * (i % 3), 3), round(top - step * (i // 3), 3), genre) for i in range(9)]


SONGS = _block('r', 'rock', -1.0, 0.7) + _block('f', 'folk', -0.9, 0.6) + _block('j', 'jazz', 0.6, -0.3)


def _genres(songs):
    grouped = {}
    for song in songs:
        grouped.setdefault(song['mood_vector'], []).append(song['embedding_2d'])
    return [{'name': name, 'count': len(spots), 'x': spots[0][0], 'y': spots[0][1]} for name, spots in grouped.items()]


def _html():
    env = Environment(loader=FileSystemLoader(str(ROOT / 'templates')), autoescape=True)
    env.globals.update(
        url_for=lambda name, **kw: f"/static/{kw['filename']}" if name == 'static' else ENDPOINTS.get(name, f'/{name}'),
        g={}, request={'script_root': ''},
    )
    return env.get_template('map.html').render(
        title='Music Map', active='map', app_version='test', setup_saved=True, vocal_filter_enabled=True,
        search_page_size=20, search_min_chars=1,
    )


class MapPage:
    def __init__(self, page, songs):
        self.page, self.songs, self.asked, self.playlists, self.problems = page, songs, [], [], []
        self.html = _html()
        self.answers = {'/api/search_tracks': [], '/api/find_path': {'path': []}}
        self.held, self.building = None, False
        page.on('pageerror', lambda error: self.problems.append(str(error)))
        page.on('console', lambda message: self.problems.append(message.text) if message.type == 'error' else None)
        page.route(ORIGIN + '/**', self._serve)

    def _serve(self, route):
        url = urllib.parse.urlsplit(route.request.url)
        query = dict(urllib.parse.parse_qsl(url.query))
        if url.path == '/':
            route.fulfill(content_type='text/html', body=self.html)
        elif url.path.startswith('/static/'):
            asset = ROOT / url.path.lstrip('/')
            route.fulfill(content_type=mimetypes.guess_type(asset.name)[0] or 'text/plain', body=asset.read_bytes())
        elif url.path == '/api/map':
            self.asked.append(query['percent'])
            body = {'items': self.songs, 'projection': 'precomputed', 'count': len(self.songs), 'genres': _genres(self.songs)}
            if self.building:
                route.fulfill(json={'items': [], 'projection': 'none', 'building': True})
            elif self.held is None:
                route.fulfill(json=body)
            else:
                self.held.append(lambda: route.fulfill(json=body))
        elif url.path == '/api/create_playlist':
            self.playlists.append(json.loads(route.request.post_data))
            route.fulfill(json={'message': 'Playlist ready'})
        else:
            answer = self.answers.get(url.path, {})
            answer = answer(query) if callable(answer) else answer
            route.fulfill(json=answer or {'error': 'Nothing found'}, status=404 if answer is None else 200)

    def open(self):
        self.page.goto(ORIGIN + '/')
        self.wait_status('Showing')
        self.page.evaluate("document.getElementById('plot').scrollIntoView({block: 'center'})")
        return self

    def wait_status(self, start):
        self.page.wait_for_function("start => document.getElementById('map-status').textContent.startsWith(start)", arg=start)
        return self.page.text_content('#map-status')

    def settle(self):
        self.page.wait_for_timeout(250)

    @property
    def selected(self):
        return self.page.evaluate('window._plotSelection')

    def inside(self, x, y):
        box = self.page.locator('#plot').bounding_box()
        xs, ys = zip(*(song['embedding_2d'] for song in self.songs))
        half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2
        across, up = (max(xs) - min(xs)) / 2 / half, (max(ys) - min(ys)) / 2 / half
        zoom = 0.9 * min(box['width'] / box['height'] / across, 1 / up) * box['height'] / 2
        return (box['width'] / 2 + (x - (max(xs) + min(xs)) / 2) / half * zoom,
                box['height'] / 2 - (y - (max(ys) + min(ys)) / 2) / half * zoom)

    def at(self, item_id):
        song = next(song for song in self.songs if song['item_id'] == item_id)
        return self.on_screen(*song['embedding_2d'])

    def on_screen(self, x, y):
        box = self.page.locator('#plot').bounding_box()
        left, top = self.inside(x, y)
        return box['x'] + left, box['y'] + top

    def outline(self, left, top, right, bottom):
        corners = [(left, top), (right, top), (right, bottom), (left, bottom), (left, top + 0.02)]
        return [self.on_screen(x, y) for x, y in corners]

    def drag(self, points, shift=False):
        mouse = self.page.mouse
        if shift:
            self.page.keyboard.down('Shift')
        mouse.move(*points[0])
        mouse.down()
        for point in points[1:]:
            mouse.move(*point, steps=8)
            self.page.wait_for_timeout(20)
        mouse.up()
        if shift:
            self.page.keyboard.up('Shift')
        self.settle()

    def ink(self, layer, x, y, reach=3):
        left, top = self.inside(x, y)
        return self.page.evaluate(
            """([layer, x, y, reach]) => {
                const canvas = document.querySelector('.' + layer);
                const ratio = canvas.width / canvas.getBoundingClientRect().width;
                const side = Math.ceil(2 * reach * ratio);
                const data = canvas.getContext('2d').getImageData((x - reach) * ratio, (y - reach) * ratio, side, side).data;
                let best = [0, 0, 0, 0];
                for (let i = 0; i < data.length; i += 4) if (data[i + 3] > best[3]) best = Array.from(data.slice(i, i + 4));
                return best;
            }""", [layer, left, top, reach])

    def sharp(self):
        return self.page.evaluate(
            """() => Array.from(document.querySelectorAll('.map-layer')).every(canvas => {
                const box = canvas.getBoundingClientRect();
                return Math.abs(box.width * devicePixelRatio - canvas.width) < 0.1 && Math.abs(box.height * devicePixelRatio - canvas.height) < 0.1;
            })""")

    def search_mark(self, x, y):
        left, top = self.inside(x, y)
        return self.page.evaluate(
            """([x, y]) => {
                const canvas = document.querySelector('.map-front');
                const ratio = canvas.width / canvas.getBoundingClientRect().width;
                const data = canvas.getContext('2d').getImageData((x - 14) * ratio, (y - 14) * ratio, 28 * ratio, 28 * ratio).data;
                for (let i = 0; i < data.length; i += 4)
                    if (data[i] > 230 && data[i + 1] > 210 && data[i + 2] < 100 && data[i + 3] > 60) return true;
                return false;
            }""", [left, top])


@pytest.fixture(scope='module')
def map_browser(playwright):
    screens = ''.join(f'{{{left},0 1400x900 devicePixelRatio={scaling}}}' for scaling, left in SCREENS.items())
    browser = playwright.chromium.launch(args=[*SOFTWARE_WEBGL, f'--screen-info={screens}'])
    yield browser
    browser.close()


@pytest.fixture
def open_map(map_browser):
    contexts = []

    def _open(songs=None, script=None, **options):
        context = map_browser.new_context(**{'viewport': {'width': 1280, 'height': 900}, **options})
        contexts.append(context)
        context.set_default_timeout(15000)
        if script:
            context.add_init_script(script)
        return MapPage(context.new_page(), SONGS if songs is None else songs)

    yield _open
    for context in contexts:
        context.close()


@pytest.fixture
def phone(open_map):
    view = open_map(viewport={'width': 393, 'height': 852}, has_touch=True, is_mobile=True, device_scale_factor=2).open()
    touch = view.page.context.new_cdp_session(view.page)

    def fingers(kind, *points):
        touch.send('Input.dispatchTouchEvent', {'type': kind, 'touchPoints': [{'x': x, 'y': y, 'id': i} for i, (x, y) in enumerate(points)]})
        view.page.wait_for_timeout(20)

    return view, fingers


def _walked(item_id, genre='rock'):
    return {'item_id': item_id, 'title': f'Title {item_id}', 'author': f'Artist {item_id}', 'mood_vector': f'{genre}:0.7,sad:0.2'}


def _numbers(view):
    return sorted(view.page.evaluate('window.numbers'))


def _ids(prefix):
    return {f'{prefix}{i}' for i in range(9)}


def test_songs_are_drawn_in_their_genre_color_and_a_click_adds_one(open_map):
    view = open_map().open()
    assert view.page.text_content('#map-status') == 'Showing 27 songs'
    assert view.ink('map-songs', 0.6, -0.3, reach=1) == [0xff, 0xe6, 0x6d, 255]
    view.page.mouse.click(*view.at('j0'))
    view.settle()
    view.page.mouse.click(*view.at('r4'))
    view.settle()
    view.page.mouse.click(*view.at('r4'))
    view.settle()
    assert view.selected == ['j0', 'r4']
    assert view.page.locator('.selection-list-item').count() == 2
    assert view.page.is_enabled('#song-path-btn')
    assert view.problems == []


def test_hover_names_the_song_as_plain_text(open_map):
    songs = [dict(song) for song in SONGS]
    songs[0]['title'] = '<img src=x onerror="window.injected=1">'
    view = open_map(songs).open()
    view.page.mouse.move(*view.at('r0'), steps=3)
    view.page.wait_for_selector('.map-tip:not([hidden])')
    assert view.page.text_content('.map-tip-title') == songs[0]['title']
    assert view.page.text_content('.map-tip-genre') == 'rock'
    assert view.page.evaluate('window.injected') is None


def test_shift_drag_and_the_lasso_button_add_an_area_and_a_plain_drag_moves(open_map):
    view = open_map().open()
    jazz = view.outline(0.5, -0.2, 1.1, -0.8)
    view.drag(jazz, shift=True)
    assert set(view.selected) == _ids('j')
    view.page.click('#map-lasso')
    assert view.page.get_attribute('#map-lasso', 'aria-pressed') == 'true'
    view.drag(view.outline(-1.05, 0.75, -0.55, 0.65))
    assert set(view.selected) == _ids('j') | {'r0', 'r1', 'r2'}
    view.page.click('#map-lasso')
    x, y = view.at('r8')
    view.drag([(x + 40, y + 60), (x + 160, y + 60)])
    assert set(view.selected) == _ids('j') | {'r0', 'r1', 'r2'}
    view.page.mouse.click(x + 120, y)
    view.settle()
    assert view.selected[-1] == 'r8'
    view.page.click('#map-fit')
    view.settle()
    view.page.mouse.click(*view.at('f8'))
    view.settle()
    assert view.selected[-1] == 'f8'
    assert view.problems == []


def test_the_wheel_zooms_around_the_mouse_and_the_page_stays(open_map):
    view = open_map().open()
    scroll = view.page.evaluate('window.scrollY')
    x, y = view.at('r4')
    view.page.mouse.move(x, y)
    for _ in range(4):
        view.page.mouse.wheel(0, -120)
        view.page.wait_for_timeout(60)
    view.page.wait_for_timeout(600)
    assert view.page.evaluate('window.scrollY') == scroll
    neighbour = view.at('r5')
    view.page.mouse.click(*neighbour)
    view.settle()
    assert view.selected == []
    view.page.mouse.click(x, y)
    view.settle()
    assert view.selected == ['r4']


@pytest.mark.parametrize('scaling', [1, 1.25, 1.5, 2, 3])
def test_songs_are_solid_and_sharp_at_every_screen_scaling_and_zoom(open_map, scaling):
    view = open_map(device_scale_factor=scaling).open()
    assert view.sharp()
    x, y = view.at('j4')
    solid = """() => {
        const canvas = document.querySelector('.map-songs');
        const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
        const count = { solid: 0, soft: 0, dark: 0 };
        for (let i = 3; i < data.length; i += 4) {
            if (data[i]) count[data[i] === 255 ? 'solid' : 'soft']++;
            if (data[i] === 255 && Math.max(data[i - 3], data[i - 2], data[i - 1]) < 150) count.dark++;
        }
        return count;
    }"""
    for _ in range(3):
        drawn = view.page.evaluate(solid)
        assert drawn['solid'] > drawn['soft'], drawn
        assert drawn['dark'] == 0, drawn
        view.page.mouse.move(x, y)
        for _ in range(3):
            view.page.mouse.wheel(0, -120)
            view.page.wait_for_timeout(60)
        view.page.wait_for_timeout(500)
    view.page.mouse.click(x, y)
    view.settle()
    assert view.selected == ['j4']


def test_the_drawing_follows_the_window_to_a_screen_with_another_scaling(open_map):
    view = open_map(viewport=None, no_viewport=True).open()
    browser = view.page.context.new_cdp_session(view.page)
    window = browser.send('Browser.getWindowForTarget')['windowId']
    for width, scaling in ((1200, 1), (1200, 2), (1000, 1.25), (1000, 1), (1200, 1.5)):
        browser.send('Browser.setWindowBounds', {'windowId': window, 'bounds': {'left': SCREENS[scaling] + 50, 'top': 0, 'width': width, 'height': 800}})
        view.page.wait_for_function('([width, scaling]) => innerWidth === width && devicePixelRatio === scaling', arg=[width, scaling])
        view.settle()
        assert view.sharp(), (width, scaling)
        assert view.ink('map-songs', 0.6, -0.3)[3] == 255
    view.page.mouse.click(*view.at('j0'))
    view.settle()
    assert view.selected == ['j0']
    assert view.problems == []


def test_colors_follow_the_theme_of_the_app_and_stay_with_their_genre(open_map):
    view = open_map(color_scheme='dark')
    view.answers['/api/find_path'] = {'path': [_walked('r0'), _walked('j8')]}
    view.open()
    paint = "node => [getComputedStyle(document.querySelector('#plot')).backgroundColor, ...Array.from(document.querySelectorAll('.genre-item span'), swatch => swatch.style.background)]"
    spots = {'rock': (-1.0, 0.7), 'folk': (-0.9, 0.6), 'jazz': (0.6, -0.3)}

    def songs():
        return ['rgb({}, {}, {})'.format(*view.ink('map-songs', *spot, reach=1)[:3]) for spot in spots.values()]

    dark = ['rgb(255, 107, 107)', 'rgb(94, 234, 212)', 'rgb(253, 224, 71)']
    light = ['rgb(255, 107, 107)', 'rgb(78, 205, 196)', 'rgb(255, 230, 109)']
    assert view.page.evaluate(paint) == ['rgb(17, 24, 39)', *dark]
    assert songs() == dark
    view.page.evaluate("addToSelection(['r0', 'j8'])")
    view.page.click('#song-path-btn')
    view.wait_status('Built')
    line = (-0.25, 0.175)
    assert view.ink('map-front', *line, reach=5) == [0xf3, 0xf4, 0xf6, 255]
    view.page.evaluate("document.getElementById('dark-mode-toggle').click()")
    view.settle()
    assert view.page.evaluate(paint) == ['rgb(255, 255, 255)', *light]
    assert songs() == light
    assert view.ink('map-front', *line, reach=5) == [0, 0, 0, 255]
    assert view.selected == ['r0', 'j8']
    view.songs = SONGS[::-1]
    view.page.click('#btn-pct-100')
    view.wait_status('Showing')
    view.settle()
    assert songs() == light
    view.page.evaluate("document.getElementById('dark-mode-toggle').click()")
    view.settle()
    assert songs() == dark
    assert view.problems == []


def test_a_hidden_genre_disappears_and_cannot_be_picked(open_map):
    view = open_map().open()
    area = view.outline(-1.1, 0.8, -0.4, 0.1)
    assert view.ink('map-songs', -0.9, 0.6)[3] > 200
    view.page.click('.genre-item[data-genre="folk"]')
    view.settle()
    assert view.page.text_content('#map-status') == 'Showing 18 songs (filtered)'
    assert view.ink('map-songs', -0.9, 0.6)[3] == 0
    assert view.ink('map-songs', -1.0, 0.7)[3] > 200
    view.page.mouse.click(*view.at('f0'))
    view.settle()
    assert view.selected == []
    view.drag(area, shift=True)
    assert set(view.selected) == _ids('r')
    view.page.click('text=Hide all')
    view.settle()
    assert view.page.text_content('#map-status') == 'Showing 0 songs (filtered)'
    assert view.ink('map-songs', 0.6, -0.3)[3] == 0
    view.page.click('text=Show all')
    view.settle()
    assert view.page.text_content('#map-status') == 'Showing 27 songs'
    assert view.ink('map-songs', -0.9, 0.6)[3] > 200
    view.drag(area, shift=True)
    assert set(view.selected) == _ids('r') | _ids('f')
    assert view.problems == []


def test_the_selection_stops_at_a_thousand_songs(open_map):
    songs = [_song(f's{i}', round(-1 + 2 * (i % 40) / 39, 3), round(-1 + 2 * (i // 40) / 29, 3), 'rock') for i in range(1200)]
    view = open_map(songs).open()
    view.drag(view.outline(-1.05, 1.05, 1.05, -1.05), shift=True)
    assert len(set(view.selected)) == 1000
    assert 'capped at 1000' in view.page.text_content('#map-status')
    assert view.page.is_disabled('#song-path-btn')
    assert view.page.locator('.selection-list-item').count() == 1000


def test_remove_clear_all_and_a_created_playlist_keep_everything_in_step(open_map):
    view = open_map().open()
    ring_j1, ring_j2 = (0.8, -0.3), (1.0, -0.3)
    view.drag(view.outline(0.5, -0.2, 1.1, -0.4), shift=True)
    assert set(view.selected) == {'j0', 'j1', 'j2'}
    assert view.ink('map-front', *ring_j1, reach=8)[3] > 200
    assert view.ink('map-front', *ring_j2, reach=8)[3] > 200
    view.page.locator('.selection-list-item', has_text='Title j2').locator('button').click()
    assert set(view.selected) == {'j0', 'j1'}
    assert view.ink('map-front', *ring_j1, reach=8)[3] > 200
    assert view.ink('map-front', *ring_j2, reach=8)[3] == 0
    view.page.click('#selection-clear')
    assert view.selected == []
    assert view.ink('map-front', *ring_j1, reach=8)[3] == 0
    assert view.page.is_disabled('#song-path-btn')
    view.page.click('#create-playlist')
    assert view.wait_status('No songs selected')
    view.drag(view.outline(0.5, -0.2, 1.1, -0.4), shift=True)
    chosen = view.selected
    view.page.click('#create-playlist')
    assert view.wait_status('Playlist ready')
    assert [playlist['track_ids'] for playlist in view.playlists] == [chosen]
    assert view.selected == []
    assert view.page.locator('.selection-list-item').count() == 0
    assert view.page.is_disabled('#song-path-btn')
    assert view.problems == []


def test_song_path_keeps_the_walked_order_and_its_switches_hide_it(open_map):
    view = open_map(script=NUMBERS_ON_THE_MAP)
    walk = ['r0', 'outside1', 'outside2', 'f8', 'outside3', 'j8']
    view.answers['/api/find_path'] = {'path': [_walked(item_id, 'jazz') for item_id in walk]}
    view.open()
    view.page.mouse.click(*view.at('r0'))
    view.settle()
    view.page.mouse.click(*view.at('j8'))
    view.settle()
    view.page.click('#song-path-btn')
    assert view.wait_status('Built') == 'Built path with 6 songs from 1 segments'
    assert view.selected == walk
    assert '[jazz] Title outside2 - Artist outside2' in view.page.text_content('#selection-list')
    line = (0.25, -0.25)
    assert view.ink('map-front', *line, reach=5)[3] > 200
    assert _numbers(view) == [1, 4, 6]
    view.page.click('#overlay-toggle-path')
    assert view.ink('map-front', *line, reach=5)[3] == 0
    assert _numbers(view) == [1, 4, 6]
    view.page.click('#overlay-toggle-points')
    assert _numbers(view) == []
    view.page.click('#overlay-toggle-path')
    assert view.ink('map-front', *line, reach=5)[3] > 200
    view.page.click('#refresh-map')
    view.wait_status('Showing')
    assert view.selected == []
    assert view.ink('map-front', *line, reach=5)[3] == 0
    assert view.problems == []


def test_every_song_path_is_its_own_line_and_a_failed_part_stays_open(open_map):
    view = open_map(script=NUMBERS_ON_THE_MAP)

    def walk(query):
        ends = [query['start_song_id'], query['end_song_id']]
        return None if ends == ['f8', 'j8'] else {'path': [_walked(item_id) for item_id in ends]}

    def build(*ids):
        view.page.click('#selection-clear')
        view.page.evaluate('ids => addToSelection(ids)', list(ids))
        view.page.click('#song-path-btn')
        return view.wait_status('Built')

    def line(x, y):
        return view.ink('map-front', x, y, reach=5)[3]

    view.answers['/api/find_path'] = walk
    view.open()
    build('r0', 'r2')
    assert _numbers(view) == [1, 2]
    build('j6', 'j8')
    assert _numbers(view) == [1, 1, 2, 2]
    assert line(-0.7, 0.7) > 200
    assert line(0.7, -0.7) > 200
    assert line(0, 0) == 0
    view.page.click('#refresh-map')
    view.wait_status('Showing')
    assert '(1 failed: ' in build('r0', 'f8', 'j8', 'j2')
    assert view.selected == ['r0', 'f8', 'j8', 'j2']
    assert _numbers(view) == [1, 2, 3, 4]
    assert line(-0.75, 0.45) > 200
    assert line(1.0, -0.6) > 200
    assert line(0.25, -0.25) == 0


def test_search_marks_the_song_without_moving_the_map(open_map):
    view = open_map()
    view.answers['/api/search_tracks'] = [{'item_id': 'f4', 'title': 'Title f4', 'author': 'Artist f4'}]
    view.open()
    view.page.fill('#search_query_map', 'f4')
    view.page.click('#map_search_btn')
    assert view.wait_status('Highlighted') == 'Highlighted: Title f4 - Artist f4'
    assert view.selected == ['f4']
    assert view.search_mark(-0.7, 0.4)
    view.page.click('#overlay-toggle-search')
    assert not view.search_mark(-0.7, 0.4)
    view.page.click('#overlay-toggle-search')
    assert view.search_mark(-0.7, 0.4)
    view.page.evaluate("document.getElementById('plot').scrollIntoView({block: 'center'})")
    view.page.mouse.click(*view.at('j4'))
    view.settle()
    assert view.selected == ['f4', 'j4']


def test_a_map_size_reloads_and_keeps_hidden_genres(open_map):
    view = open_map().open()
    view.page.click('.genre-item[data-genre="folk"]')
    view.settle()
    view.page.click('#btn-pct-100')
    view.page.wait_for_function("document.getElementById('map-status').textContent === 'Showing 18 songs (filtered)'")
    view.settle()
    assert view.asked == ['25', '100']
    assert view.ink('map-songs', -0.9, 0.6)[3] == 0
    assert view.ink('map-songs', 0.6, -0.3)[3] > 200
    view.songs = []
    view.page.click('#btn-pct-50')
    view.page.wait_for_function("document.getElementById('map-status').textContent === 'Showing 0 songs'")
    view.settle()
    drawn = "name => document.querySelector(name).getContext('2d').getImageData(0, 0, 900, 600).data.some(value => value)"
    assert not any(view.page.evaluate(drawn, layer) for layer in ('.map-songs', '.map-front'))
    view.songs = SONGS
    view.page.click('#btn-pct-75')
    view.page.wait_for_function("document.getElementById('map-status').textContent === 'Showing 18 songs (filtered)'")
    view.settle()
    assert view.ink('map-songs', 0.6, -0.3)[3] > 200
    assert view.problems == []


def test_a_window_shorter_than_the_map_still_shows_all_of_it(open_map):
    view = open_map(viewport={'width': 1280, 'height': 900}).open()
    view.page.set_viewport_size({'width': 900, 'height': 480})
    view.settle()
    view.settle()
    assert view.page.locator('#plot').bounding_box()['height'] <= 480
    assert view.ink('map-songs', -1.0, 0.7)[3] > 200
    assert view.ink('map-songs', 1.0, -0.7)[3] > 200


def test_an_iphone_held_sideways_shows_songs_on_the_whole_map(open_map):
    songs = [_song(f's{i}', -1 + i / 10, 0.1 * (i % 2), 'rock') for i in range(21)]
    upright = "Object.defineProperties(Screen.prototype, { availWidth: { get: () => 393 }, availHeight: { get: () => 852 } });"
    view = open_map(songs, script=upright, viewport={'width': 852, 'height': 393}, has_touch=True, is_mobile=True, device_scale_factor=3).open()
    for size in (None, {'width': 393, 'height': 852}, {'width': 852, 'height': 393}, {'width': 852, 'height': 360}):
        if size:
            view.page.set_viewport_size(size)
            view.page.wait_for_timeout(400)
            view.page.evaluate("AudioMuseMap.fit()")
            view.settle()
        assert view.sharp()
        assert [i for i, song in enumerate(songs) if view.ink('map-songs', *song['embedding_2d'])[3] != 255] == [], size
    assert view.problems == []


def test_phone_tap_adds_one_finger_moves_and_two_fingers_zoom(phone):
    view, fingers = phone
    x, y = view.at('j4')
    fingers('touchStart', (x + 9, y + 6))
    fingers('touchEnd')
    view.settle()
    assert view.selected == ['j4']
    start = view.at('r8')
    fingers('touchStart', (200, start[1]))
    for step in range(1, 9):
        fingers('touchMove', (200 + 10 * step, start[1]))
    fingers('touchEnd')
    view.settle()
    assert view.selected == ['j4']
    fingers('touchStart', (start[0] + 80, start[1]))
    fingers('touchEnd')
    view.settle()
    assert view.selected == ['j4', 'r8']
    view.page.tap('#map-fit')
    view.settle()
    x, y = view.at('r4')
    fingers('touchStart', (x - 20, y), (x + 20, y))
    for step in range(1, 9):
        fingers('touchMove', (x - 20 - 5 * step, y), (x + 20 + 5 * step, y))
    fingers('touchEnd')
    view.settle()
    assert view.selected == ['j4', 'r8']
    fingers('touchStart', view.at('r5'))
    fingers('touchEnd')
    view.settle()
    assert 'r5' not in view.selected
    fingers('touchStart', (x, y))
    fingers('touchEnd')
    view.settle()
    assert view.selected == ['j4', 'r8', 'r4']
    assert view.problems == []


def test_phone_select_area_draws_a_lasso(phone):
    view, fingers = phone
    assert view.page.is_hidden('#map-lasso')
    view.page.tap('#map-select-toggle')
    assert view.page.text_content('#map-select-toggle') == 'Done selecting'
    view.page.evaluate("document.getElementById('plot').scrollIntoView({block: 'center'})")
    outline = view.outline(0.5, -0.2, 1.1, -0.8)
    fingers('touchStart', outline[0])
    for here, there in zip(outline, outline[1:]):
        for step in range(1, 7):
            fingers('touchMove', tuple(a + (b - a) * step / 6 for a, b in zip(here, there)))
    fingers('touchEnd')
    view.settle()
    assert set(view.selected) == _ids('j')
    view.page.tap('#map-select-toggle')
    assert view.page.text_content('#map-select-toggle') == 'Select area'
    assert view.problems == []


def test_opened_right_after_a_restart_the_map_waits_and_appears_by_itself(open_map):
    view = open_map()
    view.building = True
    view.page.goto(ORIGIN + '/')
    message = view.wait_status('The server has just started')
    assert view.page.inner_text('#map-message') == message
    view.page.click('#btn-pct-50')
    view.page.wait_for_function("performance.getEntriesByType('resource').filter(e => e.name.includes('percent=50')).length > 1")
    assert view.asked[0] == '25'
    assert view.asked.count('50') >= 2
    view.building = False
    assert view.wait_status('Showing') == 'Showing 27 songs'
    view.settle()
    assert view.page.text_content('#map-message') == ''
    assert view.ink('map-songs', 0.6, -0.3)[3] > 200
    asked = list(view.asked)
    assert asked[1:] == ['50'] * (len(asked) - 1)
    view.page.wait_for_timeout(2500)
    assert view.asked == asked
    view.songs = []
    view.page.click('#btn-pct-75')
    view.page.wait_for_function("document.getElementById('map-message').textContent === 'Showing 0 songs'")
    view.page.wait_for_timeout(2500)
    assert view.asked == [*asked, '75']
    assert view.problems == []


def test_songs_clicked_during_a_reload_keep_their_mark_only_if_still_on_the_map(open_map):
    view = open_map().open()
    view.held, view.songs = [], [song for song in SONGS if song['item_id'] != 'f8']
    view.page.click('#btn-pct-50')
    view.page.wait_for_function("document.getElementById('map-status').textContent === 'Loading...'")
    for item_id in ('j5', 'r4'):
        view.page.mouse.click(*view.at(item_id))
        view.settle()
    view.page.evaluate("addToSelection(['f8'])")
    assert view.selected == ['j5', 'r4', 'f8']
    for answer in view.held:
        answer()
    assert view.wait_status('Showing') == 'Showing 26 songs'
    assert view.selected == ['j5', 'r4']
    assert view.page.locator('.selection-list-item').count() == 2
    assert view.page.is_enabled('#song-path-btn')
    assert view.ink('map-front', 1.0, -0.5, reach=8)[3] > 200
    assert view.problems == []


def test_a_lost_graphics_context_and_the_back_button_bring_the_map_back(open_map):
    view = open_map(script=WEBGL_CONTEXTS).open()
    view.page.evaluate("contexts[contexts.length - 1].getExtension('WEBGL_lose_context').loseContext()")
    assert 'Refresh' in view.wait_status('The browser stopped drawing the map')
    view.page.click('#refresh-map')
    view.wait_status('Showing 27')
    view.settle()
    assert view.ink('map-songs', 0.6, -0.3)[3] > 200
    view.page.evaluate("window.dispatchEvent(new PageTransitionEvent('pagehide', { persisted: true }))")
    assert view.ink('map-songs', 0.6, -0.3)[3] == 0
    view.page.evaluate("window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: true }))")
    view.wait_status('Showing 27')
    view.settle()
    assert view.ink('map-songs', 0.6, -0.3)[3] > 200
    view.page.mouse.click(*view.at('j0'))
    view.settle()
    assert view.selected == ['j0']
    assert view.problems == []


@pytest.mark.parametrize('stage', ['draw', 'hide'])
@pytest.mark.parametrize('how', ['context lost', 'page left'])
def test_an_interrupted_drawing_does_not_block_the_next_one(open_map, stage, how):
    view = open_map(script=WEBGL_CONTEXTS + FRAMES_ON_HOLD).open()
    view.page.evaluate('window.onHold = true')
    view.page.click('#btn-pct-50' if stage == 'draw' else '.genre-item[data-genre="folk"]')
    view.page.wait_for_timeout(500)
    if how == 'context lost':
        view.page.evaluate("contexts[contexts.length - 1].getExtension('WEBGL_lose_context').loseContext()")
        view.wait_status('The browser stopped drawing the map')
        view.page.evaluate('window.onHold = false')
        view.settle()
        assert 'Refresh' in view.page.text_content('#map-status')
        view.page.click('#refresh-map')
    else:
        view.page.evaluate("window.dispatchEvent(new PageTransitionEvent('pagehide', { persisted: true }))")
        view.page.evaluate("window.onHold = false; window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: true }))")
    assert view.wait_status('Showing') == ('Showing 18 songs (filtered)' if (stage, how) == ('hide', 'context lost') else 'Showing 27 songs')
    view.settle()
    assert view.ink('map-songs', 0.6, -0.3)[3] > 200
    view.page.click('#btn-pct-75')
    view.page.wait_for_function("document.getElementById('map-status').textContent === 'Loading...'")
    view.wait_status('Showing')
    assert view.problems == []


def test_without_webgl_the_page_says_so_and_does_not_break(open_map):
    view = open_map(script="""
        const original = HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext = function (kind, ...rest) {
            return kind.includes('webgl') ? null : original.call(this, kind, ...rest);
        };
    """)
    view.answers['/api/search_tracks'] = [{'item_id': 'f4', 'title': 'Title f4', 'author': 'Artist f4'}]
    view.page.goto(ORIGIN + '/')
    assert 'WebGL' in view.wait_status('This browser cannot draw the map')
    view.page.click('.genre-item[data-genre="folk"]')
    view.page.click('#map-zoom-in')
    view.page.click('#map-fit')
    view.page.fill('#search_query_map', 'f4')
    view.page.click('#map_search_btn')
    view.wait_status('Highlighted')
    assert view.selected == ['f4']
    assert view.problems == []
