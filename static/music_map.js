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
 * Two stacked canvases: the songs (regl-scatterplot, WebGL) and a front layer
 * with genre names, song path, search and selection marks. The front follows the
 * camera from the library's synchronous `drawing` event, so it moves in the same
 * frame as the songs. Both match the screen pixels exactly, or they look blurred.
 *
 * Colors follow the light or dark theme of the app and change with it. A genre gets
 * the next color the first time it is seen and keeps it for every map size. `ink`
 * draws the path line and all borders: black on white, light on dark.
 *
 * Songs are solid, without a border, so neighbours of one genre join into a shape.
 * Smooth rims are slow on very big maps and dense screens, where nobody sees them:
 * above SMOOTH_SONGS, counted at 100% screen scaling, the rim is hard.
 *
 * The library draws on a hidden canvas as big as the window, but never wider than
 * the screen, and an iPhone held sideways still reports its upright width: songs
 * were missing at both sides. sizeRenderer gives that canvas the size of the map,
 * again after every window resize, because the library then sets its own size.
 *
 * The library ends a drawing only with its next frame, which never comes once the
 * plot is destroyed: `interrupted` ends the wait, or no later map would be drawn.
 *
 * The library keeps its own selection and replaces it on every click, so here it
 * is only the last gesture: it is reported through onPick and cleared at once.
 * The library reads the mouse only, so touch drives its camera directly. The
 * wheel is handled here too, to ease the zoom instead of jumping per notch.
 */
(function () {
    const THEMES = {
        light: {
            back: '#ffffff', text: '#1f2937', ink: '#000000', unknown: '#888888',
            songs: ['#ff6b6b', '#4ecdc4', '#ffe66d', '#a8e6cf', '#ff8b94', '#ffaaa5', '#88d8b0', '#ffd93d',
                '#6c5ce7', '#fdcb6e', '#636e72', '#00b894', '#0984e3', '#e84393', '#00cec9']
        },
        dark: {
            back: '#111827', text: '#f3f4f6', ink: '#f3f4f6', unknown: '#9ca3af',
            songs: ['#ff6b6b', '#5eead4', '#fde047', '#86efac', '#fda4af', '#fca5a5', '#6ee7b7', '#fde047',
                '#a78bfa', '#fcd34d', '#9ca3af', '#34d399', '#60a5fa', '#f472b6', '#22d3ee']
        }
    };
    const SMOOTH_SONGS = 60000;
    const MAX_ZOOM = 80;
    const MIN_ZOOM = 0.6;
    const STEP_RADIUS = 10;
    const NAME_SHIFT_PX = 28;
    const TAP_MOVE_PX = 10;
    const TAP_REACH_PX = 24;
    const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';

    let options = null;
    let host = null;
    let songsCanvas = null;
    let front = null;
    let tip = null;
    let plot = null;
    let camera = null;
    let resizeWatch = null;
    let screenRatio = 0;
    let theme = THEMES.light;
    const genrePlaces = new Map();
    let drawnGenres = [];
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
    let steps = [];
    let search = null;
    let shown = { search: true, path: true, points: true };
    let lassoOn = false;
    let lassoTrail = null;
    let touch = null;
    let lassoEndedAt = -Infinity;
    let zoomGoal = null;
    let queue = Promise.resolve();
    let interrupted = null;
    let interrupt = null;

    function pageTheme() {
        const dark = [document.body, document.documentElement].some(node => node.classList.contains('dark-mode'));
        return dark ? THEMES.dark : THEMES.light;
    }

    function colorFor(genre) {
        const place = genrePlaces.get(genre);
        return place === undefined || genre === 'unknown' ? theme.unknown : theme.songs[place % theme.songs.length];
    }

    function plotColors() {
        return {
            pointColor: drawnGenres.map(colorFor), pointColorHover: theme.ink, pointColorActive: theme.ink,
            lassoColor: theme.ink
        };
    }

    function followTheme() {
        const next = pageTheme();
        if (next === theme) return;
        theme = next;
        hideTip();
        if (plot && drawnGenres.length) plot.set(plotColors());
        drawLayers();
        options.onColors();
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

    function cleared(canvas) {
        const context = canvas.getContext('2d');
        const ratio = window.devicePixelRatio || 1;
        context.setTransform(ratio, 0, 0, ratio, 0, 0);
        context.clearRect(0, 0, width, height);
        return context;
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
            context.strokeStyle = theme.back;
            context.strokeText(text, spot.x, spot.y);
            context.fillStyle = theme.text;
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

    function drawSelection(context) {
        const radius = selection.length > 200 ? 4 : 6;
        const covered = [...(shown.points ? steps : []), ...(shown.search && search ? [search] : [])];
        const marked = new Set(covered.map(point => `${point.x} ${point.y}`));
        for (const point of selection) {
            if (marked.has(`${point.x} ${point.y}`)) continue;
            const [x, y] = toScreen(point.x, point.y);
            if (x < -radius || y < -radius || x > width + radius || y > height + radius) continue;
            ring(context, x, y, radius, 1.75, theme.ink);
        }
    }

    function endsFirst({ lines }) {
        const walked = Array.from(new Map(lines.flat().map(point => [point.step, point])).values());
        return walked.length > 2 ? [walked[0], walked.at(-1), ...walked.slice(1, -1)] : walked;
    }

    function numberedSteps(places) {
        const numbered = [];
        places.forEach(([x, y], at) => {
            const free = numbered.every(other => Math.hypot(places[other][0] - x, places[other][1] - y) > 2 * STEP_RADIUS + 1);
            if (free) numbered.push(at);
        });
        return numbered;
    }

    function drawPathLines(context) {
        context.lineJoin = 'round';
        context.lineCap = 'round';
        context.beginPath();
        for (const line of paths.flatMap(path => path.lines)) {
            line.forEach((point, at) => {
                const place = toScreen(point.x, point.y);
                if (at) context.lineTo(...place);
                else context.moveTo(...place);
            });
        }
        context.lineWidth = 3;
        context.strokeStyle = theme.ink;
        context.stroke();
    }

    function drawSteps(context, places, numbered) {
        const large = new Set(numbered);
        steps.forEach((step, at) => {
            if (!large.has(at)) drawStep(context, places[at], 4, colorFor(step.genre));
        });
        context.font = `700 10px ${FONT}`;
        context.textAlign = 'center';
        context.textBaseline = 'middle';
        for (const at of numbered) {
            drawStep(context, places[at], STEP_RADIUS, colorFor(steps[at].genre));
            context.fillStyle = '#000000';
            context.fillText(String(steps[at].step), places[at][0], places[at][1] + 0.5);
        }
    }

    function drawStep(context, [x, y], radius, color) {
        context.beginPath();
        context.arc(x, y, radius, 0, 2 * Math.PI);
        context.fillStyle = color;
        context.fill();
        context.lineWidth = 1.5;
        context.strokeStyle = theme.ink;
        context.stroke();
    }

    function drawSearch(context) {
        if (!search || !shown.search) return;
        const [x, y] = toScreen(search.x, search.y);
        ring(context, x, y, 11, 3, theme.ink);
        context.fillStyle = 'rgba(255, 235, 59, 0.35)';
        context.fill();
    }

    function drawTrail(context) {
        if (!lassoTrail || lassoTrail.length < 2) return;
        context.beginPath();
        lassoTrail.forEach(([x, y]) => context.lineTo(x, y));
        context.fillStyle = 'rgba(128, 128, 128, 0.2)';
        context.fill();
        context.lineWidth = 2;
        context.strokeStyle = theme.ink;
        context.stroke();
    }

    function drawFront() {
        const context = cleared(front);
        if (!plot || !fitted) return;
        const places = steps.map(step => toScreen(step.x, step.y));
        const numbered = shown.points ? numberedSteps(places) : [];
        drawNames(context, numbered.map(at => places[at]));
        drawSelection(context);
        if (shown.path) drawPathLines(context);
        if (shown.points) drawSteps(context, places, numbered);
        drawSearch(context);
        drawTrail(context);
    }

    function drawLayers() {
        if (plot && !fitted) return;
        drawFront();
    }

    function watchScreen(ratio) {
        screenRatio = ratio;
        window.matchMedia(`(resolution: ${ratio}dppx)`).addEventListener('change', measure, { once: true });
    }

    function sizeRenderer() {
        const renderer = plot?.get('renderer');
        if (!renderer) return;
        const { canvas } = renderer;
        if (canvas.width !== front.width || canvas.height !== front.height) renderer.resize(width, height);
    }

    function measure() {
        const box = host.getBoundingClientRect();
        if (!box.width || !box.height) return;
        const wasFitted = plot && isFitted();
        const ratio = window.devicePixelRatio || 1;
        const [across, down] = [box.width, box.height].map(side => Math.floor(side * ratio + 0.01));
        width = (across + 0.01) / ratio;
        height = (down + 0.01) / ratio;
        front.width = across;
        front.height = down;
        for (const canvas of [songsCanvas, front]) {
            canvas.style.width = `${width}px`;
            canvas.style.height = `${height}px`;
        }
        if (ratio !== screenRatio) watchScreen(ratio);
        sizeRenderer();
        plot?.set({ width, height });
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
            width,
            height,
            colorBy: 'valueA',
            opacity: 1,
            pointOutlineWidth: 2,
            pointSizeMouseDetection: 9,
            deselectOnDblClick: false,
            deselectOnEscape: false,
            actionKeyMap: { lasso: 'shift' }
        });
        interrupted = new Promise(resolve => { interrupt = resolve; });
        sizeRenderer();
        for (const change of ['resize', 'orientationchange']) window.addEventListener(change, sizeRenderer);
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
        songs = [];
        if (old) {
            for (const change of ['resize', 'orientationchange']) window.removeEventListener(change, sizeRenderer);
            old.destroy();
            interrupt();
        }
        if (host) {
            hideTip();
            songsCanvas.getContext('2d').clearRect(0, 0, songsCanvas.width, songsCanvas.height);
            cleared(front);
        }
    }

    function applyLasso() {
        host.classList.toggle('lasso-on', lassoOn);
        plot?.set({ mouseMode: lassoOn ? 'lasso' : 'panZoom' });
    }

    function pointSize(count) {
        if (count < 1500) return 9.5;
        if (count < 10000) return 6.8;
        return count < SMOOTH_SONGS ? 5.4 : 4;
    }

    function untilDrawn(drawing) {
        return Promise.race([drawing, interrupted]);
    }

    async function applyHidden() {
        const seen = [];
        for (let i = 0; i < songs.length; i++) {
            visible[i] = hidden.has(songs[i].genre) ? 0 : 1;
            if (visible[i]) seen.push(i);
        }
        if (seen.length === songs.length) await untilDrawn(plot.unfilter({ preventEvent: true }));
        else await untilDrawn(plot.filter(seen, { preventEvent: true }));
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
        drawnGenres = Array.from(codes.keys());
        plot.set({
            ...plotColors(),
            pointSize: pointSize(list.length),
            antiAliasing: list.length * screenRatio ** 2 < SMOOTH_SONGS ? 0.6 : 0.01
        });
        await untilDrawn(plot.draw(points, { zDataType: 'categorical' }));
        if (plot) await applyHidden();
        fit();
        return Boolean(plot);
    }

    function load(list, genres) {
        for (const song of list) if (!genrePlaces.has(song.genre)) genrePlaces.set(song.genre, genrePlaces.size);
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
            return { x, y, genre: point.genre, step: point.step };
        });
    }

    function setSelection(points) {
        selection = placed(points);
        if (front) drawFront();
    }

    function addPath(points, walk) {
        let path = paths.find(known => known.walk === walk);
        if (!path) {
            path = { walk, lines: [] };
            paths.unshift(path);
        }
        path.lines.push(placed(points));
        steps = paths.flatMap(endsFirst);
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
        steps = [];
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
        theme = pageTheme();
        front = layer('map-front');
        songsCanvas = layer('map-songs');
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
        const themeWatch = new MutationObserver(followTheme);
        for (const node of [document.body, document.documentElement]) themeWatch.observe(node, { attributes: true, attributeFilter: ['class'] });
    }

    window.AudioMuseMap = {
        init, load, hideGenres, setSelection, addPath, setSearch, toggle, clearOverlays, setLasso, fit, colorFor,
        zoom: factor => zoomTo(factor, width / 2, height / 2),
        destroy: destroyPlot
    };
})();
