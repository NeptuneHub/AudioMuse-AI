// AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
// Copyright (C) 2025 NeptuneHub
// SPDX-License-Identifier: AGPL-3.0-only

// Every page load starts at Mixed, which sends no vocal_mode at all. A new search
// uses the switch; results on screen keep the mode they were searched with until
// the next one, so a playlist save or an artist expansion never re-filters them.
// Each switch keeps the mode of its own results: a page with several tabs (a
// switch with data-searches owns those endpoints) never lets one tab's search
// change another tab's saves, and a failed search changes nothing.
// Radios carry their own mode and must not inherit the open page's.
(function () {
    const groups = Array.from(document.querySelectorAll('.vocal-filter .vocal-switch'));
    if (!groups.length) return;
    const searches = new Set([
        'similar_tracks', 'alchemy', 'find_path', 'similar_artists', 'album_creation/generate',
        'clap/search', 'clap/search_by_song', 'map', 'recording_search/search', 'recording_search/by_track',
        'sonic_fingerprint/generate', 'hyperbolic/similar', 'hyperbolic/journey', 'hyperbolic/tree',
        'chatPlaylist', 'chatPlaylistStream'
    ]);
    const followUps = new Set(['max_distance', 'artist_tracks', 'create_playlist']);
    // Song Path preloads the entire coordinate map for its chart, including
    // unfiltered seed positions. Only find_path produces playable results.
    if (document.getElementById('path-form')) searches.delete('map');
    const owners = new Map();
    groups.forEach(group => (group.dataset.searches || '').split(/\s+/).filter(Boolean)
        .forEach(endpoint => owners.set(endpoint, group)));
    const modes = Array.from(groups[0].querySelectorAll('input'), input => ({
        value: input.value,
        label: groups[0].querySelector(`label[for="${input.id}"]`).textContent
    }));
    let selected = 'mixed';
    const shown = new Map();
    let lastGroup = groups[0];

    function activeGroup() {
        return groups.find(group => group.offsetParent !== null) || lastGroup;
    }

    function shownMode() {
        return shown.get(activeGroup()) ?? selected;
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
        selected = 'mixed';
        render();
    });
    render();

    const verdicts = new Map();
    async function allowed(ids) {
        const mode = shownMode();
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
        const mode = search ? selected : (shown.get(group) ?? selected);
        if (mode !== 'mixed' && !url.searchParams.has('vocal_mode')) {
            url.searchParams.set('vocal_mode', mode);
            input = isRequest ? new Request(url, input) : url.pathname + url.search + url.hash;
        }
        if (!search) return chainedFetch.call(this, input, init);
        lastGroup = group;
        return chainedFetch.call(this, input, init).then(response => {
            if (response.ok) shown.set(group, mode);
            return response;
        });
    };
})();
