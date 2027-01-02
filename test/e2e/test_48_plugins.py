# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""The plugin manager's read and install paths on a live stack.

The install test seeds the catalog cache and serves a local plugin archive, so
the install itself needs no network. Applying the plugin triggers a real restart
of the queue workers through the harness control server.

Main Features:
* the installed list is empty with no restart pending
* the repository list carries the default catalog
* settings of an unknown plugin are 404 for GET and POST
* satisfying and unsatisfied requirements both behave correctly without pip
"""

import functools
import hashlib
import http.server
import json
import os
import threading
import time
import zipfile

import pytest

pytestmark = pytest.mark.e2e


def test_installed_list_is_empty(stack, api):
    body = api.json('GET', '/api/plugins/installed')
    assert body['plugins'] == []
    assert not body.get('restart_pending')
    assert isinstance(body.get('pip_supported'), bool)


def test_repositories_have_a_default(stack, api):
    body = api.json('GET', '/api/plugins/repos')
    assert isinstance(body.get('repos'), list)
    assert body['repos']
    assert body.get('default')


def test_unknown_plugin_settings(stack, api):
    assert api.get('/api/plugins/settings/nope').status_code == 404
    assert api.post('/api/plugins/settings/nope', json={}).status_code == 404


def _write_plugin_archive(root, plugin_id, requirement, init_source):
    archive_name = f'{plugin_id}-1.0.0.zip'
    archive_path = os.path.join(root, archive_name)
    manifest = {
        'id': plugin_id,
        'name': plugin_id.replace('_', ' ').title(),
        'version': '1.0.0',
        'min_core_version': '2.5.0',
        'requirements': [requirement],
        'targets': ['worker'],
    }
    with zipfile.ZipFile(archive_path, 'w') as zf:
        zf.writestr('plugin.json', json.dumps(manifest))
        zf.writestr('__init__.py', init_source)
    with open(archive_path, 'rb') as handle:
        checksum = hashlib.md5(handle.read(), usedforsecurity=False).hexdigest()
    return archive_name, manifest, checksum


def _install_catalog_cache(db, port, plugins):
    cache_plugins = []
    for archive_name, manifest, checksum in plugins:
        source_url = f'http://127.0.0.1:{port}/{archive_name}'
        release = {
            'version': manifest['version'],
            'min_core_version': manifest['min_core_version'],
            'changelog': '',
            'sourceUrl': source_url,
            'checksum': checksum,
            'requirements': manifest['requirements'],
            'targets': manifest['targets'],
        }
        cache_plugins.append({
            'id': manifest['id'],
            'name': manifest['name'],
            'description': '',
            'author': '',
            'image_url': '',
            'latest_version': manifest['version'],
            'source_url': source_url,
            'checksum': checksum,
            'changelog': '',
            'min_core_version': manifest['min_core_version'],
            'targets': manifest['targets'],
            'requirements': manifest['requirements'],
            'versions': [release],
            'source_repo': None,
            'installed_version': None,
        })
    cache = {'at': time.time(), 'plugins': cache_plugins, 'errors': []}
    with db.cursor() as cur:
        cur.execute(
            "INSERT INTO app_config (key, value) VALUES ('PLUGIN_CATALOG_CACHE', %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            (json.dumps(cache),),
        )
    db.commit()


def _read_config_values(db, keys):
    with db.cursor() as cur:
        cur.execute("SELECT key, value FROM app_config WHERE key = ANY(%s)", (list(keys),))
        found = dict(cur.fetchall())
    return {key: found.get(key) for key in keys}


def _write_config_values(db, values):
    with db.cursor() as cur:
        for key, value in values.items():
            if value is None:
                cur.execute("DELETE FROM app_config WHERE key = %s", (key,))
                continue
            if isinstance(value, bool):
                value = 'true' if value else 'false'
            cur.execute(
                "INSERT INTO app_config (key, value) VALUES (%s, %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                (key, str(value)),
            )
    db.commit()


@pytest.fixture(autouse=True)
def _quiet_catalog(db):
    previous = _read_config_values(db, ('PLUGIN_CATALOG_CACHE',))
    _write_config_values(db, {
        'PLUGIN_CATALOG_CACHE': json.dumps({'at': time.time(), 'plugins': [], 'errors': []}),
    })
    yield
    _write_config_values(db, previous)


def test_plugin_requirements_use_runtime_without_pip(stack, api, db):
    keys = ('PLUGINS_ENABLED', 'PLUGIN_ALLOW_PIP', 'PLUGIN_CATALOG_CACHE')
    previous = _read_config_values(db, keys)
    config_changed = False
    server = None
    thread = None
    try:
        saved = api.json(
            'POST', '/api/setup', expect=200,
            json={'config': {'PLUGINS_ENABLED': 'true', 'PLUGIN_ALLOW_PIP': 'false'}},
        )
        config_changed = True
        assert saved.get('status') in ('ok', 'partial'), saved
        for worker in stack.workers.values():
            worker.wait_ready(180)
        repo = os.path.join(stack.run_dir, 'plugin-http')
        os.makedirs(repo, exist_ok=True)
        server = http.server.ThreadingHTTPServer(
            ('127.0.0.1', 0),
            functools.partial(http.server.SimpleHTTPRequestHandler, directory=repo),
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        satisfied = _write_plugin_archive(
            repo,
            'requirement_probe',
            'requests>=2.31',
            'import requests\n\ndef register(ctx):\n    pass\n',
        )
        missing = _write_plugin_archive(
            repo,
            'requirement_unavailable',
            'definitely-not-installed-package>=1',
            "raise RuntimeError('unsatisfied requirement plugin must not be imported')\n",
        )
        _install_catalog_cache(db, port, [satisfied, missing])
        installed = api.json(
            'POST', '/api/plugins/install', expect=200,
            json={'id': 'requirement_probe'},
        )
        assert installed['deps_ok'] is True, installed
        assert not os.path.isdir(os.path.join(stack.data_root, 'plugins', '_lib'))
        refused = api.json(
            'POST', '/api/plugins/install', expect=200,
            json={'id': 'requirement_unavailable'},
        )
        assert refused['deps_ok'] is False, refused
        assert 'definitely-not-installed-package' in refused.get('deps_error', ''), refused
        applied = api.json('POST', '/api/plugins/apply', expect=200)
        assert applied.get('status') == 'ok' or applied.get('workers_restart_published') is True, applied
        deadline = time.monotonic() + 120
        by_id = {}
        while time.monotonic() < deadline:
            by_id = {
                entry['id']: entry for entry in api.json('GET', '/api/plugins/installed')['plugins']
            }
            probe = by_id.get('requirement_probe') or {}
            unavailable = by_id.get('requirement_unavailable') or {}
            if (
                probe.get('load_status') == 'ok'
                and unavailable.get('load_status') == 'incompatible'
            ):
                break
            time.sleep(1)
        assert by_id.get('requirement_probe', {}).get('load_status') == 'ok', by_id
        assert by_id.get('requirement_unavailable', {}).get('load_status') == 'incompatible', by_id
    finally:
        for plugin_id in ('requirement_probe', 'requirement_unavailable'):
            api.post('/api/plugins/uninstall', json={'id': plugin_id})
        restore = {
            key: previous[key]
            for key in ('PLUGINS_ENABLED', 'PLUGIN_ALLOW_PIP')
            if previous.get(key) is not None
        }
        if config_changed and restore:
            api.post('/api/setup', json={'config': restore})
            for worker in stack.workers.values():
                worker.wait_ready(180)
        _write_config_values(db, {'PLUGIN_CATALOG_CACHE': previous['PLUGIN_CATALOG_CACHE']})
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(3)
