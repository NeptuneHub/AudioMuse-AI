// AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
// Copyright (C) 2025 NeptuneHub
// SPDX-License-Identifier: AGPL-3.0-only

// Every page load starts at the setup wizard's default (Mixed unless changed);
// Mixed sends no vocal_mode at all. A new search
// uses the switch; results on screen keep the mode they were searched with until
// the next one, so a playlist save or an artist expansion never re-filters them.
// Tabs with the same data-searches share a result list. Separate lists
// keep their own modes, and a failed or superseded search changes nothing.
// Radios carry their own mode and must not inherit the open page's. A tab
// without a switch (the Hierarchy Directory) is always Mixed, saves included.
// Without CLAP and lyrics analysis no switch is rendered: everything is Mixed.
(function () {
    const groups = Array.from(document.querySelectorAll('.vocal-filter .vocal-switch'));
    if (!groups.length) {
        window.AudioMuseVocals = {
            mode: 'mixed',
            defaultMode: 'mixed',
            filtered: false,
            allowed: async ids => new Set(ids.filter(Boolean).map(String)),
            radioSelect: () => null
        };
        return;
    }
    const searches = new Set([
        'similar_tracks', 'alchemy', 'find_path', 'similar_artists', 'album_creation/generate',
        'clap/search', 'clap/search_by_song', 'map', 'recording_search/search', 'recording_search/by_track',
        'sonic_fingerprint/generate', 'hyperbolic/similar', 'hyperbolic/journey',
        'chatPlaylist', 'chatPlaylistStream'
    ]);
    const followUps = new Set(['max_distance', 'artist_tracks', 'create_playlist']);
    // Song Path preloads the entire coordinate map for its chart, including
    // unfiltered seed positions. Only find_path produces playable results.
    if (document.getElementById('path-form')) searches.delete('map');
    // On the map, paths are built from the currently displayed selection.
    if (document.getElementById('map_size')) {
        searches.delete('find_path');
        followUps.add('find_path');
    }
    const owners = new Map();
    groups.forEach(group => (group.dataset.searches || '').split(/\s+/).filter(Boolean)
        .forEach(endpoint => owners.set(endpoint, group)));
    const modes = Array.from(groups[0].querySelectorAll('input'), input => ({
        value: input.value,
        label: groups[0].querySelector(`label[for="${input.id}"]`).textContent
    }));
    const initial = groups[0].dataset.default || 'mixed';
    let selected = initial;
    const shown = new Map();
    const pending = new Map();
    let lastGroup = groups[0];

    function resultKey(group) {
        return group.dataset.searches || group;
    }

    function activeGroup() {
        const visible = groups.find(group => group.offsetParent !== null);
        if (visible) return visible;
        const pane = Array.from(document.querySelectorAll('.tab-pane')).find(el => el.offsetParent !== null);
        return pane && !pane.querySelector('.vocal-switch') ? null : lastGroup;
    }

    function shownMode(list) {
        const owner = list?.closest('.tab-pane')?.querySelector('.vocal-switch') || activeGroup();
        if (!owner) return 'mixed';
        return shown.get(resultKey(owner)) ?? selected;
    }

    function render() {
        groups.forEach(group => {
            group.querySelectorAll('input').forEach(input => { input.checked = input.value === selected; });
        });
    }
    groups.forEach(group => group.addEventListener('change', event => {
        selected = event.target.value;
        render();
    }));
    window.addEventListener('pageshow', event => {
        if (!event.persisted) return;
        selected = initial;
        render();
    });
    render();

    const verdicts = new Map();
    async function allowed(ids, list) {
        const mode = shownMode(list);
        const wanted = [...new Set(ids.filter(Boolean).map(String))];
        if (mode === 'mixed') return new Set(wanted);
        const missing = wanted.filter(id => !verdicts.has(`${mode}|${id}`));
        for (let start = 0; start < missing.length; start += 50) {
            const part = missing.slice(start, start + 50);
            const params = new URLSearchParams({ vocal_mode: mode });
            part.forEach(id => params.append('item_id', id));
            try {
                const response = await fetch(`/api/instrumental?${params}`);
                const body = response.ok ? await response.json() : null;
                if (Array.isArray(body?.eligible)) part.forEach((id, i) => verdicts.set(`${mode}|${id}`, body.eligible[i] === true));
            } catch (error) {
                console.error('Instrumental check failed:', error);
            }
        }
        return new Set(wanted.filter(id => verdicts.get(`${mode}|${id}`)));
    }

    window.AudioMuseVocals = {
        get mode() { return shownMode(); },
        defaultMode: initial,
        get filtered() { return shownMode() !== 'mixed'; },
        allowed,
        radioSelect(mode) {
            const field = document.createElement('select');
            field.setAttribute('aria-label', 'Radio instrumental filter');
            field.className = 'radio-vocal-mode';
            modes.forEach(option => field.add(new Option(option.label, option.value)));
            field.value = modes.some(option => option.value === mode) ? mode : 'mixed';
            return field;
        }
    };

    const chainedFetch = window.fetch;
    window.fetch = function (input, init) {
        const isRequest = input instanceof Request;
        const url = new URL(isRequest ? input.url : input, window.location.href);
        const api = url.pathname.lastIndexOf('/api/');
        const endpoint = api >= 0 ? url.pathname.slice(api + 5) : '';
        if (url.origin !== window.location.origin || !(searches.has(endpoint) || followUps.has(endpoint))) {
            return chainedFetch.call(this, input, init);
        }
        const search = searches.has(endpoint);
        const group = search ? (owners.get(endpoint) || activeGroup()) : activeGroup();
        if (!group) return chainedFetch.call(this, input, init);
        const key = resultKey(group);
        const mode = url.searchParams.get('vocal_mode') ?? (search ? selected : (shown.get(key) ?? selected));
        if (mode !== 'mixed' && !url.searchParams.has('vocal_mode')) {
            url.searchParams.set('vocal_mode', mode);
            input = isRequest ? new Request(url, input) : url.pathname + url.search + url.hash;
        }
        if (!search) return chainedFetch.call(this, input, init);
        lastGroup = group;
        const token = Symbol();
        pending.set(key, token);
        return chainedFetch.call(this, input, init).then(response => {
            if (response.ok && pending.get(key) === token) shown.set(key, mode);
            return response;
        });
    };
})();
