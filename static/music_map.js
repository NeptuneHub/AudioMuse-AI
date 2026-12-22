/* AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
 * Copyright (C) 2025 NeptuneHub
 * SPDX-License-Identifier: AGPL-3.0-only
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU Affero General Public License v3.0. See the LICENSE file
 * in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>
 *
 * Draws the Music Map and turns mouse and touch gestures into picked songs. The
 * page owns the data, the selection and every request; this file only draws.
 *
 * Three stacked canvases: a soft genre glow, the songs (regl-scatterplot, WebGL)
 * and a front layer with genre names, song path, search and selection marks. The
 * outer two follow the camera from the library's synchronous `drawing` event, so
 * they move in the same frame as the songs.
 *
 * The library keeps its own selection and replaces it on every click, so here it
 * is only the last gesture: it is reported through onPick and cleared at once.
 * The library reads the mouse only, so touch drives its camera directly. The
 * wheel is handled here too, to ease the zoom instead of jumping per notch.
 */
(function () {
    const GENRE_COLORS = {
        'rock': '#ff5c5c', 'classic rock': '#ff8066', 'hard rock': '#f03e3e', 'alternative rock': '#ff8a5c',
        'indie rock': '#ffa07a', 'progressive rock': '#e8747c', 'alternative': '#ffa94d', 'indie': '#ffc078',
        'indie pop': '#ffd8a8', 'metal': '#a9b8cf', 'heavy metal': '#8197b8', 'punk': '#ff3d81',
        'pop': '#ffe066', 'catchy': '#fff3bf', 'happy': '#ffd43b', 'oldies': '#d9b38c',
        '60s': '#d8a47f', '70s': '#e0b084', '80s': '#f7a8ff', '90s': '#c0a0ff', '00s': '#ffb3c6',
        'electronic': '#4dabf7', 'electronica': '#74c0fc', 'electro': '#339af0', 'house': '#22b8cf',
        'dance': '#3bc9db', 'party': '#66d9e8', 'ambient': '#63e6be', 'chillout': '#96f2d7',
        'chill': '#38d9a9', 'mellow': '#8ce99a', 'easy listening': '#b2f2bb', 'beautiful': '#c3fae8',
        'jazz': '#b197fc', 'soul': '#e599f7', 'rnb': '#da77f2', 'funk': '#f783ac', 'blues': '#5c7cfa',
        'sexy': '#ff8fab', 'sad': '#748ffc', 'hip-hop': '#ff922b', 'folk': '#a9e34b', 'country': '#c0eb75',
        'acoustic': '#d8f5a2', 'guitar': '#94d82d', 'instrumental': '#ced4da', 'experimental': '#9775fa',
        'female vocalists': '#fcc2d7', 'female vocalist': '#faa2c1', 'male vocalists': '#a5d8ff',
        'unknown': '#868e96'
    };
    const GLOW_CELLS = 160;
    const GLOW_SPAN = 1.3;
    const GLOW_BLUR = 3;
    const GLOW_FULL = 0.4;
    const MAX_ZOOM = 80;
    const MIN_ZOOM = 0.6;
    const STEP_RADIUS = 10;
    const NAME_SHIFT_PX = 28;
    const TAP_MOVE_PX = 10;
    const TAP_REACH_PX = 24;
    const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';

    let options = null;
    let host = null;
    let back = null;
    let songsCanvas = null;
    let front = null;
    let tip = null;
    let plot = null;
    let camera = null;
    let resizeWatch = null;
    let glow = null;
    let songs = [];
    let xs = new Float32Array(0);
    let ys = new Float32Array(0);
    let visible = new Uint8Array(0);
    let names = [];
    let hidden = new Set();
    let frame = { cx: 0, cy: 0, half: 1, ex: 1, ey: 1 };
    let fitted = null;
    let width = 1;
    let height = 1;
    let selection = [];
    let paths = [];
    let search = null;
    let shown = { search: true, path: true, points: true };
    let lassoOn = false;
    let lassoTrail = null;
    let touch = null;
    let lassoEndedAt = -Infinity;
    let zoomGoal = null;
    let queue = Promise.resolve();

    function hexFromHue(hue) {
        const channel = n => {
            const k = (n + hue / 30) % 12;
            const value = 0.68 - 0.27 * Math.max(-1, Math.min(k - 3, 9 - k, 1));
            return Math.round(value * 255).toString(16).padStart(2, '0');
        };
        return `#${channel(0)}${channel(8)}${channel(4)}`;
    }

    function colorFor(genre) {
        const key = String(genre || 'unknown').toLowerCase();
        if (GENRE_COLORS[key]) return GENRE_COLORS[key];
        let hash = 0;
        for (const letter of key) hash = (hash * 31 + letter.codePointAt(0)) | 0;
        return hexFromHue(Math.abs(hash) % 360);
    }

    function rgbOf(hex) {
        return [1, 3, 5].map(at => Number.parseInt(hex.slice(at, at + 2), 16));
    }

    function toPlot(x, y) {
        return [(x - frame.cx) / frame.half, (y - frame.cy) / frame.half];
    }

    function toScreen(x, y) {
        const view = camera.view;
        return [
            (((view[0] * x + view[12]) * height) / width + 1) * width / 2,
            (1 - view[5] * y - view[13]) * height / 2
        ];
    }

    function fromScreen(px, py) {
        const [vx, vy] = viewPoint(px, py);
        const view = camera.view;
        return [(vx - view[12]) / view[0], (vy - view[13]) / view[5]];
    }

    function viewPoint(px, py) {
        return [(px / width * 2 - 1) * width / height, 1 - py / height * 2];
    }

    function localPoint(event) {
        const box = host.getBoundingClientRect();
        return [event.clientX - box.left, event.clientY - box.top];
    }

    function zoomLevel() {
        return fitted ? camera.view[0] / fitted[0] : 1;
    }

    function isFitted() {
        return Boolean(fitted) && [0, 12, 13].every(at => Math.abs(camera.view[at] - fitted[at]) < 1e-4);
    }

    function fit() {
        if (!plot) return;
        zoomGoal = null;
        const scale = 0.9 * Math.min(width / height / frame.ex, 1 / frame.ey);
        fitted = new Float32Array([scale, 0, 0, 0, 0, scale, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
        plot.view(fitted.slice());
    }

    function clampedFactor(factor) {
        const level = zoomLevel();
        return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, level * factor)) / level;
    }

    function zoomTo(factor, px, py) {
        if (!plot || !songs.length) return;
        const running = zoomGoal !== null;
        const left = running ? zoomGoal.left : 1;
        zoomGoal = { left: clampedFactor(left * factor), px, py };
        if (!running) requestAnimationFrame(easeZoom);
    }

    function easeZoom() {
        if (!zoomGoal || !plot) return;
        const done = Math.abs(Math.log(zoomGoal.left)) < 0.004;
        const step = done ? zoomGoal.left : Math.pow(zoomGoal.left, 0.28);
        camera.scale(step, viewPoint(zoomGoal.px, zoomGoal.py));
        plot.redraw();
        zoomGoal.left /= step;
        if (done) zoomGoal = null;
        else requestAnimationFrame(easeZoom);
    }

    function blur(values, size) {
        const pass = (source, step, line) => {
            const out = new Float32Array(source.length);
            for (let row = 0; row < size; row++) {
                for (let at = 0; at < size; at++) {
                    let total = 0;
                    for (let near = Math.max(0, at - GLOW_BLUR); near <= Math.min(size - 1, at + GLOW_BLUR); near++) {
                        total += source[row * line + near * step];
                    }
                    out[row * line + at * step] = total / (2 * GLOW_BLUR + 1);
                }
            }
            return out;
        };
        let result = values;
        for (let round = 0; round < 3; round++) result = pass(pass(result, 1, size), size, 1);
        return result;
    }

    function buildGlow() {
        const size = GLOW_CELLS;
        const layers = [0, 1, 2, 3].map(() => new Float32Array(size * size));
        const colors = new Map();
        for (let i = 0; i < songs.length; i++) {
            if (!visible[i]) continue;
            const column = Math.floor((xs[i] / GLOW_SPAN + 1) / 2 * size);
            const row = Math.floor((1 - ys[i] / GLOW_SPAN) / 2 * size);
            const cell = row * size + column;
            const genre = songs[i].genre;
            if (!colors.has(genre)) colors.set(genre, rgbOf(colorFor(genre)));
            const color = colors.get(genre);
            layers[0][cell] += color[0];
            layers[1][cell] += color[1];
            layers[2][cell] += color[2];
            layers[3][cell] += 1;
        }
        const [red, green, blue, count] = layers.map(layer => blur(layer, size));
        const full = count.reduce((top, value) => Math.max(top, value), GLOW_FULL);
        glow = document.createElement('canvas');
        glow.width = size;
        glow.height = size;
        const image = new ImageData(size, size);
        for (let cell = 0; cell < count.length; cell++) {
            if (!count[cell]) continue;
            image.data[cell * 4] = red[cell] / count[cell];
            image.data[cell * 4 + 1] = green[cell] / count[cell];
            image.data[cell * 4 + 2] = blue[cell] / count[cell];
            image.data[cell * 4 + 3] = 150 * (1 - Math.exp(-3 * Math.pow(count[cell] / full, 0.7)));
        }
        glow.getContext('2d').putImageData(image, 0, 0);
    }

    function cleared(canvas) {
        const context = canvas.getContext('2d');
        const ratio = window.devicePixelRatio || 1;
        context.setTransform(ratio, 0, 0, ratio, 0, 0);
        context.clearRect(0, 0, width, height);
        return context;
    }

    function drawGlow() {
        const context = cleared(back);
        if (!glow || !plot) return;
        const strength = 1 - Math.log2(Math.max(1, zoomLevel())) / 2;
        if (strength <= 0) return;
        const [left, top] = toScreen(-GLOW_SPAN, GLOW_SPAN);
        const [right, bottom] = toScreen(GLOW_SPAN, -GLOW_SPAN);
        context.globalAlpha = strength;
        context.imageSmoothingQuality = 'high';
        context.drawImage(glow, left, top, right - left, bottom - top);
        context.globalAlpha = 1;
    }

    function nameSpot(name, half, tall, taken) {
        const [x, y] = toScreen(name.x, name.y);
        for (const shift of [0, -NAME_SHIFT_PX, NAME_SHIFT_PX]) {
            const box = { x, y: y + shift, half, tall };
            const inside = x - half >= 0 && x + half <= width && box.y - tall >= 0 && box.y + tall <= height;
            const free = taken.every(other => Math.abs(other.x - x) >= other.half + half || Math.abs(other.y - box.y) >= other.tall + tall);
            if (inside && free) return box;
        }
        return null;
    }

    function drawNames(context, blocked) {
        const biggest = names.length ? names[0].count : 1;
        const limit = Math.ceil((width < 500 ? 6 : 12) * Math.max(1, zoomLevel()));
        const taken = blocked.map(([x, y]) => ({ x, y, half: STEP_RADIUS, tall: STEP_RADIUS }));
        let drawn = 0;
        context.save();
        context.textAlign = 'center';
        context.textBaseline = 'middle';
        context.lineJoin = 'round';
        context.letterSpacing = '1.5px';
        for (const name of names) {
            if (drawn >= limit) break;
            if (hidden.has(name.name) || name.name === 'unknown') continue;
            const size = (width < 500 ? 11 : 12) + 8 * Math.sqrt(name.count / biggest);
            const text = name.name.toUpperCase();
            context.font = `600 ${size}px ${FONT}`;
            const spot = nameSpot(name, context.measureText(text).width / 2 + 8, size / 2 + 5, taken);
            if (!spot) continue;
            taken.push(spot);
            drawn++;
            context.lineWidth = 4;
            context.strokeStyle = '#050816';
            context.strokeText(text, spot.x, spot.y);
            context.fillStyle = '#f8fafc';
            context.fillText(text, spot.x, spot.y);
        }
        context.restore();
    }

    function ring(context, x, y, radius, lineWidth, style) {
        context.beginPath();
        context.arc(x, y, radius, 0, 2 * Math.PI);
        context.lineWidth = lineWidth;
        context.strokeStyle = style;
        context.stroke();
    }

    function drawSelection(context, steps) {
        const radius = selection.length > 200 ? 4 : 6;
        const marked = new Set(shown.points ? steps.map(step => `${step.x} ${step.y}`) : []);
        for (const point of selection) {
            if (marked.has(`${point.x} ${point.y}`)) continue;
            const [x, y] = toScreen(point.x, point.y);
            if (x < -radius || y < -radius || x > width + radius || y > height + radius) continue;
            ring(context, x, y, radius, 1.75, 'rgba(255, 255, 255, 0.95)');
        }
    }

    function pathSteps() {
        const steps = [];
        for (const point of paths.flat()) {
            const last = steps.at(-1);
            if (!last || last.x !== point.x || last.y !== point.y) steps.push(point);
        }
        return steps;
    }

    function numberedSteps(places) {
        const numbered = [];
        if (!places.length) return numbered;
        for (const at of new Set([0, places.length - 1, ...places.keys()])) {
            const [x, y] = places[at];
            const free = numbered.every(other => Math.hypot(places[other][0] - x, places[other][1] - y) > 2 * STEP_RADIUS + 1);
            if (free) numbered.push(at);
        }
        return numbered;
    }

    function drawPathLine(context, places) {
        context.lineJoin = 'round';
        context.lineCap = 'round';
        context.beginPath();
        places.forEach(([x, y]) => context.lineTo(x, y));
        context.lineWidth = 8;
        context.strokeStyle = 'rgba(255, 214, 102, 0.25)';
        context.stroke();
        context.lineWidth = 2.5;
        context.strokeStyle = 'rgba(255, 236, 179, 0.95)';
        context.stroke();
    }

    function drawSteps(context, steps, places, numbered) {
        const large = new Set(numbered);
        steps.forEach((step, at) => {
            if (!large.has(at)) drawStep(context, places[at], 4, colorFor(step.genre));
        });
        context.font = `700 10px ${FONT}`;
        context.textAlign = 'center';
        context.textBaseline = 'middle';
        for (const at of numbered) {
            drawStep(context, places[at], STEP_RADIUS, colorFor(steps[at].genre));
            context.fillStyle = '#0b1020';
            context.fillText(String(at + 1), places[at][0], places[at][1] + 0.5);
        }
    }

    function drawStep(context, [x, y], radius, color) {
        context.beginPath();
        context.arc(x, y, radius, 0, 2 * Math.PI);
        context.fillStyle = color;
        context.fill();
        context.lineWidth = 1.5;
        context.strokeStyle = '#ffffff';
        context.stroke();
    }

    function drawSearch(context) {
        if (!search || !shown.search) return;
        const [x, y] = toScreen(search.x, search.y);
        ring(context, x, y, 17, 5, 'rgba(255, 235, 59, 0.3)');
        ring(context, x, y, 11, 3, '#ffeb3b');
    }

    function drawTrail(context) {
        if (!lassoTrail || lassoTrail.length < 2) return;
        context.beginPath();
        lassoTrail.forEach(([x, y]) => context.lineTo(x, y));
        context.fillStyle = 'rgba(77, 171, 247, 0.15)';
        context.fill();
        context.lineWidth = 2;
        context.strokeStyle = '#74c0fc';
        context.stroke();
    }

    function drawFront() {
        const context = cleared(front);
        if (!plot || !fitted) return;
        const steps = pathSteps();
        const places = steps.map(step => toScreen(step.x, step.y));
        const numbered = shown.points ? numberedSteps(places) : [];
        drawNames(context, numbered.map(at => places[at]));
        drawSelection(context, steps);
        if (shown.path && places.length > 1) drawPathLine(context, places);
        if (shown.points) drawSteps(context, steps, places, numbered);
        drawSearch(context);
        drawTrail(context);
    }

    function drawLayers() {
        if (plot && !fitted) return;
        drawGlow();
        drawFront();
    }

    function measure() {
        const box = host.getBoundingClientRect();
        if (!box.width || !box.height) return;
        const wasFitted = plot && isFitted();
        const ratio = window.devicePixelRatio || 1;
        width = box.width;
        height = box.height;
        for (const canvas of [back, front]) {
            canvas.width = Math.round(width * ratio);
            canvas.height = Math.round(height * ratio);
        }
        if (wasFitted) fit();
        drawLayers();
    }

    function hideTip() {
        tip.hidden = true;
        host.classList.remove('over-song');
    }

    function showTip(at) {
        const song = songs[at];
        if (!song || !plot) return;
        const [x, y] = toScreen(xs[at], ys[at]);
        tip.querySelector('.map-tip-title').textContent = song.title || '(unknown)';
        tip.querySelector('.map-tip-artist').textContent = song.artist || '';
        tip.querySelector('.map-tip-genre').textContent = song.genre;
        tip.style.setProperty('--tip-color', colorFor(song.genre));
        tip.hidden = false;
        host.classList.add('over-song');
        const left = Math.min(Math.max(8, x - tip.offsetWidth / 2), width - tip.offsetWidth - 8);
        const above = y - tip.offsetHeight - 14;
        tip.style.transform = `translate(${left}px, ${above > 4 ? above : y + 16}px)`;
    }

    function nearestSong(px, py) {
        const [x, y] = fromScreen(px, py);
        let best = -1;
        let reach = Math.pow(TAP_REACH_PX * 2 / height / camera.view[5], 2);
        for (let i = 0; i < xs.length; i++) {
            if (!visible[i]) continue;
            const distance = (xs[i] - x) ** 2 + (ys[i] - y) ** 2;
            if (distance < reach) {
                reach = distance;
                best = i;
            }
        }
        return best;
    }

    function onSelect({ points }) {
        const picked = points.map(at => songs[at]?.id).filter(Boolean);
        plot?.deselect({ preventEvent: true });
        if (picked.length && performance.now() - lassoEndedAt > 80) options.onPick(picked);
    }

    function onTouchStart(event) {
        if (!plot || !songs.length) return;
        event.preventDefault();
        hideTip();
        zoomGoal = null;
        const points = Array.from(event.touches, localPoint);
        touch = { points, start: points[0], moved: points.length > 1 };
        lassoTrail = lassoOn && points.length === 1 ? [points[0]] : null;
    }

    function onTouchMove(event) {
        if (!touch) return;
        event.preventDefault();
        const points = Array.from(event.touches, localPoint);
        if (points.length !== touch.points.length) {
            touch.points = points;
            return;
        }
        if (Math.hypot(points[0][0] - touch.start[0], points[0][1] - touch.start[1]) > TAP_MOVE_PX) touch.moved = true;
        if (lassoTrail) {
            lassoTrail.push(points[0]);
            drawFront();
            return;
        }
        if (!touch.moved) return;
        const middle = list => [0, 1].map(axis => list.reduce((sum, point) => sum + point[axis], 0) / list.length);
        const [from, to] = [middle(touch.points), middle(points)];
        camera.pan([(to[0] - from[0]) * 2 / height, (from[1] - to[1]) * 2 / height]);
        if (points.length > 1) {
            const spread = list => Math.hypot(list[0][0] - list[1][0], list[0][1] - list[1][1]) || 1;
            camera.scale(clampedFactor(spread(points) / spread(touch.points)), viewPoint(to[0], to[1]));
        }
        plot.redraw();
        touch.points = points;
    }

    function onTouchEnd(event) {
        if (!touch) return;
        event.preventDefault();
        if (event.touches.length) {
            touch.points = Array.from(event.touches, localPoint);
            touch.start = touch.points[0];
            touch.moved = true;
            lassoTrail = null;
            return;
        }
        const { moved, start } = touch;
        const trail = lassoTrail;
        touch = null;
        lassoTrail = null;
        if (event.type === 'touchcancel') {
            drawFront();
            return;
        }
        if (moved) {
            if (trail && trail.length > 2) plot.lassoSelect(trail.map(([x, y]) => fromScreen(x, y)), { isGl: true });
            drawFront();
            return;
        }
        const at = nearestSong(...start);
        if (at < 0) return;
        showTip(at);
        options.onPick([songs[at].id]);
    }

    function onWheel(event) {
        if (!plot || !songs.length) return;
        event.preventDefault();
        const unit = event.deltaMode === 1 ? 24 : 1;
        const speed = event.ctrlKey ? 0.012 : 0.0028;
        const move = Math.max(-240, Math.min(240, event.deltaY * unit));
        zoomTo(Math.exp(-move * speed), ...localPoint(event));
    }

    function canDraw() {
        const probe = document.createElement('canvas').getContext('webgl');
        const ready = Boolean(probe?.getExtension('OES_texture_float'));
        probe?.getExtension('WEBGL_lose_context')?.loseContext();
        return ready;
    }

    function createPlot() {
        plot = window.createScatterplot({
            canvas: songsCanvas,
            colorBy: 'valueA',
            opacityBy: 'density',
            opacityByDensityFill: 0.3,
            antiAliasing: 1,
            pointColorHover: [1, 1, 1, 1],
            pointColorActive: [1, 1, 1, 1],
            pointOutlineWidth: 2,
            pointSizeMouseDetection: 9,
            lassoColor: [0.45, 0.75, 0.99, 1],
            deselectOnDblClick: false,
            deselectOnEscape: false,
            actionKeyMap: { lasso: 'shift' }
        });
        camera = plot.get('camera');
        camera.config({ isZoom: false });
        plot.get('renderer').canvas.addEventListener('webglcontextlost', () => {
            if (!plot) return;
            destroyPlot();
            options.onError('The browser stopped drawing the map. Press Refresh to load it again.');
        });
        plot.subscribe('drawing', ({ isViewChanged }) => {
            if (!isViewChanged) return;
            hideTip();
            drawLayers();
        });
        plot.subscribe('pointover', showTip);
        plot.subscribe('pointout', hideTip);
        plot.subscribe('select', onSelect);
        plot.subscribe('lassoEnd', () => { lassoEndedAt = performance.now(); });
        applyLasso();
    }

    function destroyPlot() {
        const old = plot;
        plot = null;
        camera = null;
        fitted = null;
        zoomGoal = null;
        glow = null;
        songs = [];
        if (old) old.destroy();
        if (host) {
            hideTip();
            songsCanvas.getContext('2d').clearRect(0, 0, songsCanvas.width, songsCanvas.height);
            cleared(back);
            cleared(front);
        }
    }

    function applyLasso() {
        host.classList.toggle('lasso-on', lassoOn);
        plot?.set({ mouseMode: lassoOn ? 'lasso' : 'panZoom' });
    }

    function pointSize(count) {
        if (count < 1500) return 7;
        if (count < 10000) return 5;
        return count < 60000 ? 4 : 3;
    }

    async function applyHidden() {
        const seen = [];
        for (let i = 0; i < songs.length; i++) {
            visible[i] = hidden.has(songs[i].genre) ? 0 : 1;
            if (visible[i]) seen.push(i);
        }
        buildGlow();
        if (seen.length === songs.length) await plot.unfilter({ preventEvent: true });
        else await plot.filter(seen, { preventEvent: true });
        if (plot) drawLayers();
    }

    async function draw(list, genres) {
        clearOverlays();
        if (!list.length) {
            destroyPlot();
            return true;
        }
        if (!plot && !canDraw()) {
            options.onError('This browser cannot draw the map: WebGL is off or not supported.');
            return false;
        }
        if (!plot) createPlot();
        const low = [Infinity, Infinity];
        const high = [-Infinity, -Infinity];
        for (const song of list) {
            low[0] = Math.min(low[0], song.x);
            low[1] = Math.min(low[1], song.y);
            high[0] = Math.max(high[0], song.x);
            high[1] = Math.max(high[1], song.y);
        }
        const spanX = (high[0] - low[0]) / 2;
        const spanY = (high[1] - low[1]) / 2;
        const half = Math.max(spanX, spanY) || 1;
        frame = {
            cx: (low[0] + high[0]) / 2, cy: (low[1] + high[1]) / 2, half,
            ex: Math.max(0.05, spanX / half), ey: Math.max(0.05, spanY / half)
        };
        const codes = new Map();
        const nextXs = new Float32Array(list.length);
        const nextYs = new Float32Array(list.length);
        const points = list.map((song, i) => {
            if (!codes.has(song.genre)) codes.set(song.genre, codes.size);
            [nextXs[i], nextYs[i]] = toPlot(song.x, song.y);
            return [nextXs[i], nextYs[i], codes.get(song.genre)];
        });
        songs = list;
        xs = nextXs;
        ys = nextYs;
        visible = new Uint8Array(list.length).fill(1);
        names = genres.map(({ name, count, x, y }) => {
            const [px, py] = toPlot(x, y);
            return { name, count, x: px, y: py };
        });
        plot.set({ pointColor: Array.from(codes.keys(), colorFor), pointSize: pointSize(list.length) });
        await plot.draw(points, { zDataType: 'categorical' });
        if (plot) await applyHidden();
        fit();
        return Boolean(plot);
    }

    function load(list, genres) {
        const turn = queue.then(() => draw(list, genres));
        queue = turn.catch(() => {});
        return turn;
    }

    function hideGenres(genres) {
        hidden = new Set(genres);
        const turn = queue.then(() => (plot && songs.length ? applyHidden() : undefined));
        queue = turn.catch(() => {});
        return turn;
    }

    function placed(points) {
        return points.filter(point => Number.isFinite(point.x) && Number.isFinite(point.y)).map(point => {
            const [x, y] = toPlot(point.x, point.y);
            return { x, y, genre: point.genre };
        });
    }

    function setSelection(points) {
        selection = placed(points);
        if (front) drawFront();
    }

    function addPath(points) {
        paths.push(placed(points));
        drawFront();
    }

    function setSearch(point) {
        search = point ? placed([point])[0] || null : null;
        drawFront();
    }

    function toggle(layer) {
        shown[layer] = !shown[layer];
        drawFront();
        return shown[layer];
    }

    function clearOverlays() {
        selection = [];
        paths = [];
        search = null;
        if (front) drawFront();
    }

    function setLasso(on) {
        lassoOn = Boolean(on);
        applyLasso();
    }

    function layer(name) {
        const canvas = document.createElement('canvas');
        canvas.className = `map-layer ${name}`;
        host.prepend(canvas);
        return canvas;
    }

    function init(settings) {
        options = settings;
        host = settings.host;
        front = layer('map-front');
        songsCanvas = layer('map-songs');
        back = layer('map-back');
        tip = document.createElement('div');
        tip.className = 'map-tip';
        tip.hidden = true;
        for (const part of ['title', 'artist', 'genre']) {
            const line = document.createElement('div');
            line.className = `map-tip-${part}`;
            tip.append(line);
        }
        host.append(tip);
        songsCanvas.addEventListener('wheel', onWheel, { passive: false });
        songsCanvas.addEventListener('touchstart', onTouchStart, { passive: false });
        songsCanvas.addEventListener('touchmove', onTouchMove, { passive: false });
        songsCanvas.addEventListener('touchend', onTouchEnd, { passive: false });
        songsCanvas.addEventListener('touchcancel', onTouchEnd, { passive: false });
        resizeWatch = new ResizeObserver(measure);
        resizeWatch.observe(host);
        measure();
    }

    window.AudioMuseMap = {
        init, load, hideGenres, setSelection, addPath, setSearch, toggle, clearOverlays, setLasso, fit, colorFor,
        zoom: factor => zoomTo(factor, width / 2, height / 2),
        destroy: destroyPlot
    };
})();
