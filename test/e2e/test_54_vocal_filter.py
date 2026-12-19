# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Browser checks for the vocal switch, using the real controls and mocked searches.

Main Features:
* DCLAP tabs save a shared list with the mode of its last successful search.
* Independent hyperbolic tabs keep the right seed verdict during navigation;
  the Hierarchy Directory has no switch and never sends a vocal mode, even
  when it saves a playlist after another tab searched with Only.
* An older response cannot overwrite a newer search's playlist mode.
* Switches start at the wizard's default; without them everything is Mixed.
* A new mode reloads the Music Map at its current size, and the Song Path
  drawn on it sends the mode the shown map was loaded with.
"""

import re
from pathlib import Path

import pytest
from jinja2 import Template

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.browser


def _load(page, template, enabled=True, default='mixed', extra=''):
    layout = (ROOT / 'templates/includes/layout.html').read_text(encoding='utf-8')
    source = (ROOT / 'templates' / template).read_text(encoding='utf-8')
    switches = re.findall(r'{{ vocal_filter\(.*?\) }}', source)
    panes = ''.join(f'<div class="tab-pane">{switch}<div id="list{i}"></div></div>'
                    for i, switch in enumerate(switches))
    html = Template(layout.partition('<!DOCTYPE html>')[0] + panes + extra).render(
        vocal_filter_enabled=enabled, vocal_filter_default=default,
    )
    page.route('http://audiomuse.test/', lambda route: route.fulfill(content_type='text/html', body=html))
    page.goto('http://audiomuse.test/')
    page.evaluate("""() => {
        window.showTab = i => document.querySelectorAll('.tab-pane').forEach((el, j) => el.hidden = i !== j);
        showTab(0);
        window.fetch = async input => {
            const url = new URL(input, location.href);
            if (url.searchParams.has('slow')) await new Promise(resolve => { window.finish = resolve; });
            return {ok: !url.searchParams.has('fail'), mode: url.searchParams.get('vocal_mode'),
                    json: async () => ({eligible: [false]})};
        };
        window.modeFor = async endpoint => (await fetch('/music/api/' + endpoint)).mode;
    }""")
    page.add_script_tag(path=str(ROOT / 'static/vocal_filter.js'))


def test_shared_results_survive_a_tab_switch_and_failed_search(page):
    _load(page, 'clap_search.html')
    assert page.evaluate("modeFor('clap/search')") is None
    page.check('#vocal-instrumental')
    assert page.evaluate("modeFor('clap/search')") == 'instrumental_only'
    page.evaluate('showTab(1)')
    page.check('#vocal-vocals-song')
    assert page.evaluate("modeFor('search_tracks')") is None
    assert page.evaluate("modeFor('clap/search_by_song?fail')") == 'vocals_only'
    assert page.evaluate("modeFor('create_playlist')") == 'instrumental_only'
    assert page.evaluate("modeFor('clap/search_by_song')") == 'vocals_only'
    page.evaluate('showTab(0)')
    assert page.evaluate("modeFor('create_playlist')") == 'vocals_only'


def test_seed_check_uses_its_own_list_even_after_switching_tabs(page):
    _load(page, 'hyperbolic.html')
    assert page.evaluate("document.querySelectorAll('.vocal-switch').length") == 2
    page.check('#vocal-instrumental')
    assert page.evaluate("modeFor('hyperbolic/similar')") == 'instrumental_only'
    assert page.evaluate("modeFor('hyperbolic/tree')") is None
    page.evaluate('showTab(1)')
    page.check('#vocal-mixed-journey')
    assert page.evaluate("modeFor('hyperbolic/journey')") is None
    assert page.evaluate("modeFor('create_playlist')") is None
    assert page.evaluate("async () => (await AudioMuseVocals.allowed(['seed'], document.querySelector('#list0'))).size") == 0


def test_a_tab_without_a_switch_always_saves_as_mixed(page):
    _load(page, 'hyperbolic.html', default='instrumental_only')
    page.evaluate("""() => document.body.insertAdjacentHTML('beforeend',
        '<div class="tab-pane"><div id="list-tree"></div></div>')""")
    assert page.evaluate("modeFor('hyperbolic/similar')") == 'instrumental_only'
    page.evaluate('showTab(2)')
    assert page.evaluate("modeFor('create_playlist')") is None
    assert page.evaluate("modeFor('hyperbolic/tree')") is None
    assert page.evaluate("[AudioMuseVocals.mode, AudioMuseVocals.filtered]") == ['mixed', False]
    assert page.evaluate("async () => (await AudioMuseVocals.allowed(['seed'], document.querySelector('#list-tree'))).size") == 1
    page.evaluate('showTab(0)')
    assert page.evaluate("modeFor('create_playlist')") == 'instrumental_only'


def test_superseded_search_does_not_change_the_playlist_mode(page):
    _load(page, 'similarity.html')
    page.evaluate("() => { window.old = modeFor('similar_tracks?slow'); }")
    page.check('#vocal-vocals')
    assert page.evaluate("modeFor('similar_tracks')") == 'vocals_only'
    page.evaluate('async () => { finish(); await window.old; }')
    assert page.evaluate("modeFor('create_playlist')") == 'vocals_only'


def test_switches_start_at_the_wizard_default(page):
    _load(page, 'similarity.html', default='instrumental_only')
    assert page.evaluate("document.querySelector('.vocal-switch input:checked').value") == 'instrumental_only'
    assert page.evaluate("modeFor('similar_tracks')") == 'instrumental_only'
    page.check('#vocal-mixed')
    assert page.evaluate("modeFor('similar_tracks')") is None
    assert page.evaluate("AudioMuseVocals.defaultMode") == 'instrumental_only'


def test_a_new_mode_reloads_the_map_and_its_song_path_follows_the_shown_map(page):
    _load(page, 'map.html', extra='<div id="map_size"></div><button id="btn-pct-50" class="btn-primary"></button>')
    source = (ROOT / 'templates/map.html').read_text(encoding='utf-8')
    start = source.index('function activeMapPct()')
    end = source.index("document.getElementById('btn-pct-25')", start)
    page.evaluate("""(code) => {
        window.loads = [];
        window.loadAndPlot = async pct => loads.push([pct, (await fetch('/music/api/map?percent=' + pct)).mode]);
        (0, eval)(code);
    }""", source[start:end])
    page.check('#vocal-instrumental')
    page.wait_for_function('loads.length === 1')
    assert page.evaluate('loads') == [['50', 'instrumental_only']]
    assert page.evaluate("modeFor('find_path?start_song_id=a&end_song_id=b')") == 'instrumental_only'
    page.check('#vocal-mixed')
    page.wait_for_function('loads.length === 2')
    assert page.evaluate('loads[1]') == ['50', None]
    assert page.evaluate("modeFor('find_path?start_song_id=a&end_song_id=b')") is None


def test_map_path_does_not_restore_a_filtered_out_seed(page):
    _load(page, 'map.html', default='instrumental_only', extra=(
        '<div id="map_size"></div><button id="song-path-btn"></button><span id="map-status"></span>'
    ))
    source = (ROOT / 'templates/map.html').read_text(encoding='utf-8')
    start = source.index("document.getElementById('song-path-btn').onclick")
    end = source.index("</script>", start)
    page.evaluate("""(code) => {
        window.mapRun = 1;
        window._plotSelection = ['excluded', 'end'];
        window.registerSongMetadata = window.drawPathOnMap = window.renderSelectionPanel =
            window.updateSongPathButtonState = () => {};
        window.fetch = url => url.startsWith('/api/instrumental?')
            ? Promise.resolve({ok: true, json: async () => ({eligible: [false, true]})})
            : Promise.resolve({ok: true, json: async () => ({path: [{item_id: 'middle'}, {item_id: 'end'}]})});
        (0, eval)(code);
    }""", source[start:end].replace("{{ url_for('path_bp.find_path_endpoint') }}", "/api/find_path"))
    page.evaluate("document.getElementById('song-path-btn').onclick()")
    assert page.evaluate('window._plotSelection') == ['middle', 'end']


def test_repeated_search_rechecks_the_seed_after_a_map_rebuild(page):
    _load(page, 'similarity.html', default='instrumental_only')
    assert page.evaluate("modeFor('similar_tracks')") == 'instrumental_only'
    assert page.evaluate("async () => (await AudioMuseVocals.allowed(['seed'])).has('seed')") is False
    page.evaluate("""() => {
        const previous = window.fetch;
        window.fetch = url => url.startsWith('/api/instrumental?')
            ? Promise.resolve({ok: true, json: async () => ({eligible: [true]})})
            : previous(url);
    }""")
    assert page.evaluate("modeFor('similar_tracks')") == 'instrumental_only'
    assert page.evaluate("async () => (await AudioMuseVocals.allowed(['seed'])).has('seed')") is True


def test_without_clap_and_lyrics_there_is_no_switch_and_everything_is_mixed(page):
    _load(page, 'similarity.html', enabled=False, default='instrumental_only')
    assert page.evaluate("document.querySelectorAll('.vocal-switch').length") == 0
    assert page.evaluate("modeFor('similar_tracks')") is None
    assert page.evaluate("[AudioMuseVocals.mode, AudioMuseVocals.filtered, AudioMuseVocals.radioSelect('vocals_only')]") == [
        'mixed', False, None,
    ]
    assert page.evaluate("async () => [...await AudioMuseVocals.allowed(['seed', ''])]") == ['seed']
