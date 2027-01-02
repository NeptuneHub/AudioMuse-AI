# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Unit tests for the plugin loader, registry, and API surface.

Exercises version compatibility, zip-slip-safe extraction and manifest parsing,
DB-materialization with a faked data layer, per-plugin load failure isolation,
and the author-facing API (context recording, table namespacing, settings).

Main Features:
* No real database or network: the data layer and connections are monkeypatched.
* Covers the security-critical zip validation and boot failure-isolation paths.
"""

import hashlib
import io
import os
import sys
import sysconfig
import types
import zipfile

import pytest

import config
import database
import plugin.api as api
import plugin.manager as manager


def _make_zip(files, wrap_dir=None):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as zf:
        for name, content in files.items():
            arc = f'{wrap_dir}/{name}' if wrap_dir else name
            zf.writestr(arc, content)
    return buffer.getvalue()


def _make_unsafe_zip(member):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as zf:
        zf.writestr('plugin.json', '{"id": "demo"}')
        zf.writestr(member, 'x')
    return buffer.getvalue()


def _write_plugin(root, plugin_id, init_body):
    directory = root / plugin_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'plugin.json').write_text('{"id": "%s"}' % plugin_id, encoding='utf-8')
    (directory / '__init__.py').write_text(init_body, encoding='utf-8')


def _record(plugin_id, enabled=True, requirements=None, manifest=None):
    return {
        'id': plugin_id,
        'name': plugin_id,
        'version': '1.0.0',
        'manifest': manifest if manifest is not None else {},
        'checksum': 'x',
        'requirements': requirements or [],
        'enabled': enabled,
        'settings': {},
        'source_repo': None,
        'load_status': None,
        'menu_items': [],
        'cron_tasks': {},
        'onnx_providers': [],
        'error': None,
    }


class _DummyConn:
    def close(self):
        pass


@pytest.fixture(autouse=True)
def _reset_namespace():
    original_sys_path = list(sys.path)

    def _clear():
        for name in [n for n in sys.modules
                     if n == manager.NAMESPACE or n.startswith(manager.NAMESPACE + '.')]:
            sys.modules.pop(name, None)
    _clear()
    yield
    _clear()
    sys.path[:] = original_sys_path


_ORIGINAL_ENVIRONMENT_DIST_VERSIONS = manager.PluginManager._environment_dist_versions


@pytest.fixture(autouse=True)
def _isolate_plugin_environment(monkeypatch):
    monkeypatch.setattr(
        manager.PluginManager,
        '_environment_dist_versions',
        lambda self: {},
    )
    yield


class TestVersionCompare:
    def test_equal_is_compatible(self):
        assert manager.version_ge('v2.5.0', '2.5.0') is True

    def test_newer_current_is_compatible(self):
        assert manager.version_ge('v2.6.0', '2.5.0') is True

    def test_older_current_is_incompatible(self):
        assert manager.version_ge('v2.5.0', '2.6.0') is False

    def test_missing_requirement_is_compatible(self):
        assert manager.version_ge('2.5.0', None) is True
        assert manager.version_ge('2.5.0', '') is True

    def test_short_requirement(self):
        assert manager.version_ge('2.5.0', '2.4') is True


class TestCronTaskFallback:
    def test_worker_only_plugin_resolves_from_persisted_manifest(self):
        mgr = manager.PluginManager()
        mgr.records = {'jobber': _record('jobber', manifest={
            'targets': ['worker'],
            'cron_tasks': {'daily': {'dotted': 'audiomuse_plugins.jobber.tasks.daily', 'queue': 'default'}},
        })}
        task = mgr.get_cron_task('plugin.jobber.daily')
        assert task == {'dotted': 'audiomuse_plugins.jobber.tasks.daily', 'queue': 'default'}

    def test_loaded_registration_wins_over_manifest(self):
        mgr = manager.PluginManager()
        record = _record('jobber', manifest={
            'cron_tasks': {'daily': {'dotted': 'stale.path', 'queue': 'default'}},
        })
        record['cron_tasks'] = {'daily': {'dotted': 'audiomuse_plugins.jobber.tasks.daily', 'queue': 'high'}}
        mgr.records = {'jobber': record}
        assert mgr.get_cron_task('plugin.jobber.daily')['queue'] == 'high'

    def test_disabled_plugin_never_dispatches(self):
        mgr = manager.PluginManager()
        mgr.records = {'jobber': _record('jobber', enabled=False, manifest={
            'cron_tasks': {'daily': {'dotted': 'audiomuse_plugins.jobber.tasks.daily', 'queue': 'default'}},
        })}
        assert mgr.get_cron_task('plugin.jobber.daily') is None

    def test_malformed_persisted_entry_is_ignored(self):
        mgr = manager.PluginManager()
        mgr.records = {'jobber': _record('jobber', manifest={'cron_tasks': {'daily': 'not-a-dict'}})}
        assert mgr.get_cron_task('plugin.jobber.daily') is None


class TestCronTaskDescription:
    def _task(self):
        def daily():
            pass
        daily.__module__ = 'audiomuse_plugins.jobber.tasks'
        return daily

    def test_add_cron_task_keeps_a_trimmed_bounded_description(self):
        ctx = api.PluginContext('jobber', 'web')
        ctx.add_cron_task('daily', self._task(), description='  Nightly cleanup.  ')
        ctx.add_cron_task('long', self._task(), description='x' * 400)
        ctx.add_cron_task('plain', self._task())
        ctx.add_cron_task('blank', self._task(), description='   ')

        assert ctx.cron_tasks['daily']['description'] == 'Nightly cleanup.'
        assert len(ctx.cron_tasks['long']['description']) == api.CRON_DESCRIPTION_MAX
        assert 'description' not in ctx.cron_tasks['plain']
        assert 'description' not in ctx.cron_tasks['blank']

    def test_listing_carries_loaded_then_persisted_descriptions(self):
        mgr = manager.PluginManager()
        record = _record('jobber', manifest={'cron_tasks': {
            'daily': {'dotted': 'a.b.daily', 'queue': 'default', 'description': 'stale'},
            'weekly': {'dotted': 'a.b.weekly', 'queue': 'default', 'description': 'Weekly report.'},
            'bare': {'dotted': 'a.b.bare', 'queue': 'default'},
        }})
        record['cron_tasks'] = {
            'daily': {'dotted': 'a.b.daily', 'queue': 'default', 'description': 'Nightly cleanup.'},
        }
        mgr.records = {'jobber': record}

        items = {item['task']: item for item in mgr.available_cron_tasks()}

        assert items['daily']['description'] == 'Nightly cleanup.'
        assert items['weekly']['description'] == 'Weekly report.'
        assert 'description' not in items['bare']


def test_dequeued_cron_plugin_with_wiped_claim_does_not_import_plugin(monkeypatch):
    import taskqueue
    from taskqueue import TaskCancelled

    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: 'plugin-cancelled')
    monkeypatch.setattr(manager.plugin_manager, 'setup_namespace', lambda: None)
    monkeypatch.setattr('tasks.task_run._read_task_statuses', lambda _conn, ids: {})
    import_module = pytest.MonkeyPatch()
    try:
        import_module.setattr(
            manager.importlib,
            'import_module',
            lambda _name: (_ for _ in ()).throw(
                AssertionError('cancelled plugin must not be imported')
            ),
        )
        with pytest.raises(TaskCancelled):
            manager.run_plugin_task(
                'audiomuse_plugins.demo.tasks.daily',
                server_scope='all',
                task_claim_required=True,
            )
    finally:
        import_module.undo()


class TestRequirementPinning:
    def _lib_with(self, tmp_path, name, version):
        dist = tmp_path / '_lib' / f'{name}-{version}.dist-info'
        dist.mkdir(parents=True)
        (dist / 'METADATA').write_text(
            f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n', encoding='utf-8'
        )

    def test_changed_pin_triggers_reinstall(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(config, 'PLUGIN_ALLOW_PIP', True)
        self._lib_with(tmp_path, 'matplotlib', '3.7.0')
        installed = {'specs': None}

        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, '_pip_install', lambda specs: installed.__setitem__('specs', specs) or True)
        mgr.records = {'withreq': _record('withreq', requirements=['matplotlib==3.9.0'])}

        mgr.ensure_requirements()

        assert installed['specs'] == ['matplotlib==3.9.0']

    def test_satisfied_pin_skips_pip(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(config, 'PLUGIN_ALLOW_PIP', True)
        self._lib_with(tmp_path, 'matplotlib', '3.9.0')
        calls = {'n': 0}

        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, '_pip_install', lambda specs: calls.__setitem__('n', calls['n'] + 1) or True)
        mgr.records = {'withreq': _record('withreq', requirements=['matplotlib==3.9.0'])}

        mgr.ensure_requirements()

        assert calls['n'] == 0

    def test_range_pin_is_validated(self):
        assert manager._valid_requirement('matplotlib==3.9.0') is True
        assert manager._valid_requirement('matplotlib>=3.8,<4') is True
        assert manager._valid_requirement('-r requirements.txt') is False


class TestFrozenRuntimeRequirements:
    def _write_dist(self, root, name, version):
        dist = root / f'{name.replace("-", "_")}-{version}.dist-info'
        dist.mkdir(parents=True, exist_ok=True)
        (dist / 'METADATA').write_text(
            f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n',
            encoding='utf-8',
        )

    def _set_runtime(self, monkeypatch, tmp_path, runtime=()):
        runtime_dir = tmp_path / 'runtime'
        runtime_dir.mkdir()
        for name, version in runtime:
            self._write_dist(runtime_dir, name, version)
        lib_dir = tmp_path / '_lib'
        stdlib_roots = {
            os.path.realpath(sysconfig.get_path('stdlib')),
            os.path.realpath(sysconfig.get_path('platstdlib')),
        }
        package_roots = set()
        for key in ('purelib', 'platlib'):
            path = sysconfig.get_path(key)
            if path:
                package_roots.add(os.path.realpath(path))
        package_roots.update(
            os.path.realpath(path)
            for path in sys.path
            if os.path.basename(path.rstrip(os.sep)) in ('site-packages', 'dist-packages')
        )
        repo_root = os.path.realpath(os.path.join(os.path.dirname(__file__), '..', '..'))
        test_root = os.path.realpath(os.path.dirname(__file__))

        def _is_under(path, root):
            return path == root or path.startswith(root + os.sep)

        def _keep_path(path):
            resolved = os.path.realpath(path or os.getcwd())
            if resolved == str(lib_dir):
                return False
            if any(_is_under(resolved, root) for root in package_roots):
                return False
            if resolved in (repo_root, test_root):
                return True
            return any(_is_under(resolved, root) for root in stdlib_roots)

        monkeypatch.setattr(
            sys,
            'path',
            [str(runtime_dir)] + [p for p in sys.path if _keep_path(p)],
        )
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(config, 'APP_VERSION', 'v2.5.0')
        return runtime_dir, lib_dir

    def _new_manager(self, monkeypatch):
        mgr = manager.PluginManager()
        monkeypatch.setattr(
            mgr,
            '_environment_dist_versions',
            types.MethodType(_ORIGINAL_ENVIRONMENT_DIST_VERSIONS, mgr),
        )
        return mgr

    def test_frozen_build_accepts_satisfied_runtime_requirement(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.9.0')])
        _write_plugin(tmp_path, 'withdep', 'def register(ctx):\n    pass\n')

        mgr = self._new_manager(monkeypatch)
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        mgr.records = {'withdep': _record('withdep', requirements=['matplotlib>=3.8'])}
        mgr.setup_namespace()

        mgr.ensure_requirements('worker')
        assert mgr.records['withdep']['load_status'] is None

        mgr.load('worker')
        assert mgr.records['withdep']['load_status'] == 'ok'

    def test_frozen_build_skips_unsatisfied_runtime_requirement(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.7.0')])
        _write_plugin(tmp_path, 'baddep', "raise RuntimeError('must not import')\n")

        mgr = self._new_manager(monkeypatch)
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        mgr.records = {'baddep': _record('baddep', requirements=['matplotlib>=3.8'])}
        mgr.setup_namespace()

        mgr.ensure_requirements('worker')
        assert mgr.records['baddep']['load_status'] == 'incompatible'

        mgr.load('worker')
        assert mgr.records['baddep']['load_status'] == 'incompatible'

    def _install_manager(self, monkeypatch, tmp_path, frozen=True):
        monkeypatch.setattr(sys, 'frozen', frozen, raising=False)
        monkeypatch.setattr(database, 'upsert_plugin', lambda *a, **k: None)
        monkeypatch.setattr(database, 'connect_raw', lambda: _DummyConn())
        state = {
            'statuses': [],
            'cleared_deps': [],
            'cleared_incompatible': [],
            'hooks': [],
        }
        monkeypatch.setattr(
            database, 'set_plugin_load_status',
            lambda plugin_id, status, conn=None, role=None, error=None:
                state['statuses'].append((plugin_id, status, role, error)),
        )
        monkeypatch.setattr(
            database, 'clear_plugin_deps_failed',
            lambda plugin_id, conn=None: state['cleared_deps'].append(plugin_id),
        )
        monkeypatch.setattr(
            database, 'clear_plugin_load_status',
            lambda plugin_id, conn=None, role=None: state['cleared_incompatible'].append(plugin_id),
        )
        mgr = self._new_manager(monkeypatch)
        monkeypatch.setattr(mgr, '_purge_modules', lambda plugin_id: None)
        monkeypatch.setattr(mgr, '_materialize_one', lambda *a, **k: None)
        monkeypatch.setattr(
            mgr, 'run_install_hooks',
            lambda plugin_id: state['hooks'].append(plugin_id),
        )
        return mgr, state

    def test_frozen_install_package_accepts_satisfied_requirements(self, monkeypatch, tmp_path):
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.9.0')])
        mgr, state = self._install_manager(monkeypatch, tmp_path)
        manifest = {
            'id': 'demo', 'name': 'Demo', 'version': '1.0.0',
            'min_core_version': '2.5.0', 'requirements': ['matplotlib>=3.8'],
        }
        _manifest, deps_ok, deps_error = mgr.install_package(
            _make_zip({'__init__.py': ''}), manifest, source_url='https://e/demo.zip'
        )
        assert deps_ok is True
        assert deps_error is None
        assert state['hooks'] == ['demo']
        assert state['cleared_deps'] == ['demo']
        assert state['cleared_incompatible'] == ['demo']

    def test_frozen_install_package_clears_stale_record_deps_error(self, monkeypatch, tmp_path):
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.9.0')])
        mgr, state = self._install_manager(monkeypatch, tmp_path)
        mgr.records = {'demo': {'deps_error': 'old failure'}}
        manifest = {
            'id': 'demo', 'name': 'Demo', 'version': '1.0.0',
            'min_core_version': '2.5.0', 'requirements': ['matplotlib>=3.8'],
        }
        _manifest, deps_ok, _deps_error = mgr.install_package(
            _make_zip({'__init__.py': ''}), manifest, source_url='https://e/demo.zip'
        )
        assert deps_ok is True
        assert 'deps_error' not in mgr.records['demo']
        assert state['cleared_incompatible'] == ['demo']

    def test_frozen_install_package_reports_unsatisfied_requirements(self, monkeypatch, tmp_path):
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.7.0')])
        mgr, state = self._install_manager(monkeypatch, tmp_path)
        manifest = {
            'id': 'demo', 'name': 'Demo', 'version': '1.0.0',
            'min_core_version': '2.5.0', 'requirements': ['matplotlib>=3.8'],
        }
        _manifest, deps_ok, deps_error = mgr.install_package(
            _make_zip({'__init__.py': ''}), manifest, source_url='https://e/demo.zip'
        )
        assert deps_ok is False
        assert 'matplotlib>=3.8' in deps_error
        assert 'without pip installs' in deps_error
        assert state['statuses'] == [('demo', 'incompatible', 'flask', deps_error)]
        assert state['hooks'] == []
        assert state['cleared_incompatible'] == []

    def test_frozen_install_package_clears_stale_record_deps_error_on_failure(
        self, monkeypatch, tmp_path
    ):
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.7.0')])
        mgr, state = self._install_manager(monkeypatch, tmp_path)
        mgr.records = {'demo': {'deps_error': 'old failure', 'error': 'old error', 'load_status': 'error'}}
        manifest = {
            'id': 'demo', 'name': 'Demo', 'version': '1.0.0',
            'min_core_version': '2.5.0', 'requirements': ['matplotlib>=3.8'],
        }
        _manifest, deps_ok, _deps_error = mgr.install_package(
            _make_zip({'__init__.py': ''}), manifest, source_url='https://e/demo.zip'
        )
        assert deps_ok is False
        assert 'deps_error' not in mgr.records['demo']
        assert 'error' not in mgr.records['demo']
        assert mgr.records['demo']['load_status'] == 'incompatible'

    def test_pip_disabled_accepts_satisfied_runtime_requirement(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', False, raising=False)
        monkeypatch.setattr(config, 'PLUGIN_ALLOW_PIP', False)
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.9.0')])
        _write_plugin(tmp_path, 'withdep', 'def register(ctx):\n    pass\n')
        mgr = self._new_manager(monkeypatch)
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        mgr.records = {'withdep': _record('withdep', requirements=['matplotlib>=3.8'])}
        mgr.setup_namespace()

        mgr.ensure_requirements('worker')
        assert mgr.records['withdep']['load_status'] is None
        mgr.load('worker')
        assert mgr.records['withdep']['load_status'] == 'ok'

    def test_satisfied_runtime_requirement_clears_incompatible_status(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.9.0')])
        _write_plugin(tmp_path, 'withdep', 'def register(ctx):\n    pass\n')
        cleared = []
        monkeypatch.setattr(database, 'connect_raw', lambda: _DummyConn())
        monkeypatch.setattr(
            database, 'clear_plugin_load_status',
            lambda plugin_id, conn=None, role=None: cleared.append(plugin_id),
        )
        mgr = self._new_manager(monkeypatch)
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        record = _record('withdep', requirements=['matplotlib>=3.8'])
        record['load_status'] = 'incompatible'
        mgr.records = {'withdep': record}
        mgr.setup_namespace()

        mgr.ensure_requirements('worker')
        assert record['load_status'] is None
        assert cleared == ['withdep']
        mgr.load('worker')
        assert record['load_status'] == 'ok'

    def test_clear_incompatible_status_uses_loaded_role(self, monkeypatch):
        captured = []
        monkeypatch.setattr(database, 'connect_raw', lambda: _DummyConn())
        monkeypatch.setattr(
            database, 'clear_plugin_load_status',
            lambda plugin_id, conn=None, role=None: captured.append((plugin_id, role)),
        )
        mgr = manager.PluginManager()
        mgr._loaded_role = 'web'
        mgr._clear_incompatible_status('demo')
        mgr._loaded_role = 'worker'
        mgr._clear_incompatible_status('demo')
        mgr._clear_incompatible_status('demo', role='flask')
        assert captured == [('demo', 'flask'), ('demo', 'worker'), ('demo', 'flask')]

    def test_runtime_distribution_wins_over_plugin_lib(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
        runtime_dir, lib_dir = self._set_runtime(
            monkeypatch, tmp_path, runtime=[('matplotlib', '3.9.0')]
        )
        self._write_dist(lib_dir, 'matplotlib', '3.7.0')
        mgr = self._new_manager(monkeypatch)
        mgr.setup_namespace()
        assert str(lib_dir) in sys.path

        assert mgr._installed_dist_versions(include_environment=True)['matplotlib'] == '3.9.0'
        assert mgr._install_specs(['matplotlib>=3.8'], ['withdep']) is True

    def test_frozen_requirement_uses_actual_runtime_version(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
        runtime_dir, lib_dir = self._set_runtime(
            monkeypatch, tmp_path, runtime=[('matplotlib', '3.7.0')]
        )
        self._write_dist(lib_dir, 'matplotlib', '3.9.0')
        mgr = self._new_manager(monkeypatch)
        mgr.setup_namespace()
        assert str(lib_dir) in sys.path

        assert mgr._installed_dist_versions(include_environment=True)['matplotlib'] == '3.7.0'
        assert mgr._install_specs(['matplotlib>=3.8'], ['withdep']) is False

    def test_plugin_lib_is_fallback_when_runtime_lacks_package(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
        runtime_dir, lib_dir = self._set_runtime(monkeypatch, tmp_path, runtime=[])
        self._write_dist(lib_dir, 'matplotlib', '3.9.0')
        mgr = self._new_manager(monkeypatch)
        mgr.setup_namespace()

        assert mgr._installed_dist_versions(include_environment=True)['matplotlib'] == '3.9.0'
        assert mgr._install_specs(['matplotlib>=3.8'], ['withdep']) is True

    def test_frozen_install_specs_uses_runtime_distributions(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
        self._set_runtime(monkeypatch, tmp_path, runtime=[('onnxruntime', '1.28.0')])
        mgr = self._new_manager(monkeypatch)

        assert mgr._install_specs(['onnxruntime>=1.24.4'], ['vulkan_backend']) is True
        assert mgr._install_specs(['onnxruntime>=1.30'], ['vulkan_backend']) is False

    def test_invalid_requirement_is_not_accepted_when_pip_is_disabled(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.9.0')])
        _write_plugin(tmp_path, 'baddep', "raise RuntimeError('must not import')\n")
        mgr = self._new_manager(monkeypatch)
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        mgr.records = {'baddep': _record('baddep', requirements=['-r requirements.txt'])}
        mgr.setup_namespace()

        mgr.ensure_requirements('worker')
        assert mgr.records['baddep']['load_status'] == 'incompatible'
        mgr.load('worker')
        assert mgr.records['baddep']['load_status'] == 'incompatible'

    def test_pip_enabled_skips_pip_when_runtime_satisfies_requirement(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', False, raising=False)
        monkeypatch.setattr(config, 'PLUGIN_ALLOW_PIP', True)
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.9.0')])
        mgr = self._new_manager(monkeypatch)
        calls = []
        monkeypatch.setattr(mgr, '_pip_install', lambda specs: calls.append(specs) or True)
        mgr.records = {'withreq': _record('withreq', requirements=['matplotlib>=3.8'])}
        mgr.setup_namespace()

        mgr.ensure_requirements()
        assert calls == []
        assert 'deps_error' not in mgr.records['withreq']

    def test_pip_enabled_refuses_to_shadow_runtime_version(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', False, raising=False)
        monkeypatch.setattr(config, 'PLUGIN_ALLOW_PIP', True)
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.7.0')])
        mgr = self._new_manager(monkeypatch)
        calls = []
        monkeypatch.setattr(mgr, '_pip_install', lambda specs: calls.append(specs) or True)
        mgr.records = {'withreq': _record('withreq', requirements=['matplotlib==3.9.0'])}
        mgr.setup_namespace()

        mgr.ensure_requirements()
        assert calls == []
        assert 'matplotlib==3.9.0' in mgr.records['withreq']['deps_error']
        assert 'conflicting version' in mgr.records['withreq']['deps_error']
        assert 'bundled in AudioMuse-AI' in mgr.last_pip_error

    def test_pip_enabled_refuses_invalid_requirement(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', False, raising=False)
        monkeypatch.setattr(config, 'PLUGIN_ALLOW_PIP', True)
        self._set_runtime(monkeypatch, tmp_path, runtime=[])
        mgr = self._new_manager(monkeypatch)
        calls = []
        monkeypatch.setattr(mgr, '_pip_install', lambda specs: calls.append(specs) or True)
        mgr.records = {'withreq': _record('withreq', requirements=['-r requirements.txt'])}
        mgr.setup_namespace()

        mgr.ensure_requirements()
        assert calls == []
        assert '-r requirements.txt' in mgr.records['withreq']['deps_error']
        assert 'invalid plugin requirement' in mgr.last_pip_error

    def test_satisfied_runtime_requirement_preserves_incompatible_for_newer_core(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.9.0')])
        _write_plugin(tmp_path, 'withdep', 'def register(ctx):\n    pass\n')
        cleared = []
        monkeypatch.setattr(database, 'connect_raw', lambda: _DummyConn())
        monkeypatch.setattr(
            database, 'clear_plugin_load_status',
            lambda plugin_id, conn=None, role=None: cleared.append(plugin_id),
        )
        mgr = self._new_manager(monkeypatch)
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        record = _record(
            'withdep',
            requirements=['matplotlib>=3.8'],
            manifest={'min_core_version': '9.9.9'},
        )
        record['load_status'] = 'incompatible'
        mgr.records = {'withdep': record}
        mgr.setup_namespace()

        mgr.ensure_requirements('worker')
        assert record['load_status'] == 'incompatible'
        assert cleared == []
        mgr.load('worker')
        assert record['load_status'] == 'incompatible'

    def test_satisfied_runtime_requirement_clears_stale_deps_error(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.9.0')])
        _write_plugin(tmp_path, 'withdep', 'def register(ctx):\n    pass\n')
        mgr = self._new_manager(monkeypatch)
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        record = _record('withdep', requirements=['matplotlib>=3.8'])
        record['deps_error'] = 'old install failure'
        record['load_status'] = 'deps_failed'
        mgr.records = {'withdep': record}
        mgr.setup_namespace()

        mgr.ensure_requirements('worker')
        assert 'deps_error' not in record
        mgr.load('worker')
        assert record['load_status'] == 'ok'

    def test_host_distribution_outside_runtime_dir_is_ignored(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
        runtime_dir, _lib_dir = self._set_runtime(
            monkeypatch, tmp_path, runtime=[('matplotlib', '3.9.0')]
        )
        host_dir = tmp_path / 'host-site'
        self._write_dist(host_dir, 'matplotlib', '3.11.2')
        monkeypatch.setattr(sys, 'path', [str(runtime_dir), str(host_dir)] + sys.path)
        mgr = self._new_manager(monkeypatch)

        versions = mgr._installed_dist_versions(include_environment=True)
        assert versions['matplotlib'] == '3.9.0'

    def test_unsatisfied_runtime_requirement_clears_stale_deps_error(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.7.0')])
        _write_plugin(tmp_path, 'withdep', 'raise RuntimeError("must not import")\n')
        mgr = self._new_manager(monkeypatch)
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        record = _record('withdep', requirements=['matplotlib>=3.8'])
        record['deps_error'] = 'old install failure'
        record['error'] = 'old load failure'
        mgr.records = {'withdep': record}
        mgr.setup_namespace()

        mgr.ensure_requirements('worker')
        assert record['load_status'] == 'incompatible'
        assert 'deps_error' not in record
        assert 'error' not in record
        mgr.load('worker')
        assert record['load_status'] == 'incompatible'
        assert 'deps_error' not in record

    def test_non_string_requirement_is_not_treated_as_valid(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.9.0')])
        _write_plugin(tmp_path, 'withdep', 'raise RuntimeError("must not import")\n')
        mgr = self._new_manager(monkeypatch)
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        mgr.records = {'withdep': _record('withdep', requirements=[None])}
        mgr.setup_namespace()

        assert mgr._install_specs([None], ['withdep']) is False
        mgr.ensure_requirements('worker')
        assert mgr.records['withdep']['load_status'] == 'incompatible'
        mgr.load('worker')
        assert mgr.records['withdep']['load_status'] == 'incompatible'

    def test_distribution_without_version_is_skipped(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
        runtime_dir, _lib_dir = self._set_runtime(
            monkeypatch, tmp_path, runtime=[('matplotlib', '3.9.0')]
        )
        broken = runtime_dir / 'broken-0.dist-info'
        broken.mkdir()
        (broken / 'METADATA').write_text(
            'Metadata-Version: 2.1\nName: broken\n',
            encoding='utf-8',
        )
        mgr = self._new_manager(monkeypatch)

        versions = mgr._installed_dist_versions(include_environment=True)
        assert versions['matplotlib'] == '3.9.0'
        assert 'broken' not in versions
        assert 'None' not in versions.values()

    def test_pip_enabled_install_package_reports_runtime_conflict(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGIN_ALLOW_PIP', True)
        self._set_runtime(monkeypatch, tmp_path, runtime=[('matplotlib', '3.7.0')])
        mgr, state = self._install_manager(monkeypatch, tmp_path, frozen=False)
        calls = []
        monkeypatch.setattr(mgr, '_pip_install', lambda specs: calls.append(specs) or True)
        manifest = {
            'id': 'demo', 'name': 'Demo', 'version': '1.0.0',
            'min_core_version': '2.5.0', 'requirements': ['matplotlib==3.9.0'],
        }
        mgr.records = {'demo': {'load_status': None}}
        _manifest, deps_ok, deps_error = mgr.install_package(
            _make_zip({'__init__.py': ''}), manifest, source_url='https://e/demo.zip'
        )
        assert deps_ok is False
        assert 'matplotlib==3.9.0' in deps_error
        assert 'bundled in AudioMuse-AI' in deps_error
        assert calls == []
        assert state['statuses'] == [('demo', 'deps_failed', 'flask', deps_error)]
        assert state['hooks'] == ['demo']
        assert mgr.records['demo']['load_status'] == 'deps_failed'
        assert mgr.records['demo']['deps_error'] == deps_error


class TestPipInstallArgs:
    def test_pip_argv_includes_upgrade_and_prunes_stale_dist_info(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGIN_ALLOW_PIP', True)
        stale = tmp_path / '_lib' / 'matplotlib-3.7.0.dist-info'
        stale.mkdir(parents=True)
        (stale / 'METADATA').write_text('Metadata-Version: 2.1\nName: matplotlib\nVersion: 3.7.0\n', encoding='utf-8')
        seen = {}

        def fake_run(argv, **kwargs):
            seen['argv'] = argv
            return None

        monkeypatch.setattr(manager.subprocess, 'run', fake_run)
        mgr = manager.PluginManager()
        assert mgr._pip_install(['matplotlib==3.9']) is True
        assert '--upgrade' in seen['argv']
        assert not stale.exists()


class TestReplaceDir:
    def test_replaces_existing_target(self, tmp_path):
        old = tmp_path / 'plug'
        old.mkdir()
        (old / 'stale.py').write_text('OLD = 1\n', encoding='utf-8')
        fresh = tmp_path / 'incoming'
        fresh.mkdir()
        (fresh / '__init__.py').write_text('NEW = 1\n', encoding='utf-8')
        manager._replace_dir(str(fresh), str(old))
        assert (old / '__init__.py').is_file()
        assert not (old / 'stale.py').exists()
        leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith('.plugin_old_')]
        assert leftovers == []


class TestZipSafety:
    def test_safe_members(self):
        assert manager._is_safe_member('a/b.py') is True
        assert manager._is_safe_member('plugin.json') is True

    def test_unsafe_members(self):
        assert manager._is_safe_member('../evil.py') is False
        assert manager._is_safe_member('/etc/passwd') is False
        assert manager._is_safe_member('a/../../b') is False

    def test_safe_extract_rejects_zip_slip(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        pkg = _make_unsafe_zip('../evil.py')
        target = str(tmp_path / 'demo')
        with pytest.raises(ValueError):
            manager._safe_extract(pkg, target)

    def test_safe_extract_rejects_target_escape(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path / 'plugins'))
        pkg = _make_zip({'plugin.json': '{"id": "demo"}'})
        with pytest.raises(ValueError):
            manager._safe_extract(pkg, str(tmp_path / 'outside'))

    def test_safe_extract_writes_files(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        pkg = _make_zip({'plugin.json': '{"id": "demo"}', '__init__.py': 'X = 1\n'})
        target = tmp_path / 'demo'
        manager._safe_extract(pkg, str(target))
        assert (target / 'plugin.json').is_file()
        assert (target / '__init__.py').read_text(encoding='utf-8') == 'X = 1\n'

    def test_plugin_path_rejects_invalid_ids(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        for bad in ['../evil', 'a/b', '', 'Upper', '.hidden', 'x/../..']:
            with pytest.raises(ValueError):
                manager._plugin_path(bad)

    def test_plugin_path_accepts_valid_id(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        assert manager._plugin_path('song_counter').endswith('song_counter')


def _plugin_row(plugin_id, checksum, source_url='https://example.com/x.zip', enabled=True,
                requirements=None, targets=None):
    manifest = {'id': plugin_id}
    if targets is not None:
        manifest['targets'] = targets
    return {
        'id': plugin_id, 'name': plugin_id, 'version': '1.0.0', 'manifest': manifest,
        'source_url': source_url, 'checksum': checksum, 'requirements': requirements or [],
        'enabled': enabled, 'settings': {}, 'source_repo': None, 'load_status': None,
        'installed_at': None, 'updated_at': None,
    }


class TestSync:
    def test_downloads_missing_code_from_source_url_with_warning(self, monkeypatch, tmp_path, caplog):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        pkg = _make_zip({'plugin.json': '{"id": "demo"}', '__init__.py': ''})
        checksum = hashlib.md5(pkg, usedforsecurity=False).hexdigest()
        rows = [
            _plugin_row('demo', checksum, source_url='https://example.com/demo.zip'),
            _plugin_row('off', 'y', source_url='https://example.com/off.zip', enabled=False),
        ]
        downloads = {'n': 0}

        def _fake_download(url, max_bytes):
            downloads['n'] += 1
            return pkg

        monkeypatch.setattr(database, 'connect_raw', lambda: _DummyConn())
        monkeypatch.setattr(database, 'list_plugins', lambda conn=None: rows)
        monkeypatch.setattr(manager, '_download_url', _fake_download)

        mgr = manager.PluginManager()
        with caplog.at_level('WARNING'):
            mgr.sync()

        assert (tmp_path / 'demo' / 'plugin.json').is_file()
        assert (tmp_path / 'demo' / '.checksum').read_text(encoding='utf-8').strip() == checksum
        assert not (tmp_path / 'off').exists()
        assert downloads['n'] == 1
        assert any('was not found on disk' in r.message for r in caplog.records)

    def test_does_not_download_when_code_present(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        pkg = _make_zip({'plugin.json': '{"id": "demo"}', '__init__.py': ''})
        checksum = hashlib.md5(pkg, usedforsecurity=False).hexdigest()
        manager._safe_extract(pkg, str(tmp_path / 'demo'))
        (tmp_path / 'demo' / '.checksum').write_text(checksum, encoding='utf-8')

        def _boom(url, max_bytes):
            raise AssertionError('should not re-download when code is present')

        monkeypatch.setattr(database, 'connect_raw', lambda: _DummyConn())
        monkeypatch.setattr(database, 'list_plugins', lambda conn=None: [_plugin_row('demo', checksum)])
        monkeypatch.setattr(manager, '_download_url', _boom)

        mgr = manager.PluginManager()
        mgr.sync()
        assert mgr.records['demo']['load_status'] != 'error'

    def test_missing_code_and_no_source_url_is_error(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(database, 'connect_raw', lambda: _DummyConn())
        monkeypatch.setattr(database, 'list_plugins',
                            lambda conn=None: [_plugin_row('demo', 'abc', source_url=None)])

        mgr = manager.PluginManager()
        mgr.sync()
        assert mgr.records['demo']['load_status'] == 'error'


class TestBootDbWait:
    def test_retries_until_db_ready(self, monkeypatch):
        monkeypatch.setattr(config, 'PLUGIN_BOOT_DB_WAIT_SECONDS', 60)
        monkeypatch.setattr(manager.time, 'sleep', lambda _s: None)
        calls = {'n': 0}

        def _connect():
            calls['n'] += 1
            if calls['n'] < 3:
                raise OSError('connection refused')
            return _DummyConn()

        monkeypatch.setattr(database, 'connect_raw', _connect)
        manager._wait_for_db()
        assert calls['n'] == 3

    def test_gives_up_after_deadline(self, monkeypatch):
        monkeypatch.setattr(config, 'PLUGIN_BOOT_DB_WAIT_SECONDS', 0)
        monkeypatch.setattr(manager.time, 'sleep', lambda _s: None)

        def _connect():
            raise OSError('connection refused')

        monkeypatch.setattr(database, 'connect_raw', _connect)
        with pytest.raises(OSError):
            manager._wait_for_db()


class TestRequirements:
    def test_reinstall_warning_when_lib_missing(self, monkeypatch, tmp_path, caplog):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(config, 'PLUGIN_ALLOW_PIP', True)
        (tmp_path / '_lib').mkdir()
        installed = {'specs': None}

        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, '_pip_install', lambda specs: installed.__setitem__('specs', specs) or True)
        mgr.records = {'withreq': _record('withreq', requirements=['matplotlib'])}

        with caplog.at_level('WARNING'):
            mgr.ensure_requirements()

        assert installed['specs'] == ['matplotlib']
        assert any('missing or version-mismatched' in r.message and 'withreq' in r.message
                   for r in caplog.records)

    def test_pip_skipped_when_dep_already_present(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(config, 'PLUGIN_ALLOW_PIP', True)
        dist = tmp_path / '_lib' / 'matplotlib-3.8.0.dist-info'
        dist.mkdir(parents=True)
        (dist / 'METADATA').write_text('Metadata-Version: 2.1\nName: matplotlib\nVersion: 3.8.0\n', encoding='utf-8')
        calls = {'n': 0}

        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, '_pip_install', lambda specs: calls.__setitem__('n', calls['n'] + 1) or True)
        mgr.records = {'withreq': _record('withreq', requirements=['matplotlib'])}

        mgr.ensure_requirements()

        assert calls['n'] == 0


class TestTargets:
    def test_default_targets_are_both(self):
        assert manager._plugin_targets({}) == {'flask', 'worker'}
        assert manager._plugin_targets({'targets': []}) == {'flask', 'worker'}
        assert manager._plugin_targets({'targets': ['garbage']}) == {'flask', 'worker'}

    def test_explicit_targets_are_honored(self):
        assert manager._plugin_targets({'targets': ['flask']}) == {'flask'}
        assert manager._plugin_targets({'targets': ['web', 'online']}) == {'flask'}
        assert manager._plugin_targets({'targets': ['worker', 'batch']}) == {'worker'}

    def test_string_targets_are_treated_as_a_single_token(self):
        assert manager._plugin_targets({'targets': 'worker'}) == {'worker'}
        assert manager._plugin_targets({'targets': 'flask'}) == {'flask'}

    def test_worker_skips_flask_only_code(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        rows = [_plugin_row('flaskonly', 'abc', source_url='https://example.com/f.zip', targets=['flask'])]
        monkeypatch.setattr(database, 'connect_raw', lambda: _DummyConn())
        monkeypatch.setattr(database, 'list_plugins', lambda conn=None: rows)

        def _boom(url, max_bytes):
            raise AssertionError('worker must not download a flask-only plugin')

        monkeypatch.setattr(manager, '_download_url', _boom)

        mgr = manager.PluginManager()
        mgr.sync(role='worker')
        assert 'flaskonly' in mgr.records
        assert mgr.records['flaskonly']['load_status'] != 'error'

    def test_worker_downloads_worker_targeted_code(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        pkg = _make_zip({'plugin.json': '{"id": "job"}', '__init__.py': ''})
        checksum = hashlib.md5(pkg, usedforsecurity=False).hexdigest()
        rows = [_plugin_row('job', checksum, source_url='https://example.com/job.zip', targets=['worker'])]
        downloads = {'n': 0}

        def _fake(url, max_bytes):
            downloads['n'] += 1
            return pkg

        monkeypatch.setattr(database, 'connect_raw', lambda: _DummyConn())
        monkeypatch.setattr(database, 'list_plugins', lambda conn=None: rows)
        monkeypatch.setattr(manager, '_download_url', _fake)

        mgr = manager.PluginManager()
        mgr.sync(role='worker')
        assert downloads['n'] == 1

    def test_worker_skips_flask_only_requirements(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(config, 'PLUGIN_ALLOW_PIP', True)

        mgr = manager.PluginManager()
        calls = {'specs': None}
        monkeypatch.setattr(mgr, '_pip_install', lambda specs: calls.__setitem__('specs', specs) or True)
        mgr.records = {'flaskonly': _record('flaskonly', requirements=['matplotlib'],
                                            manifest={'targets': ['flask']})}

        mgr.ensure_requirements(role='worker')

        assert calls['specs'] is None

    def test_worker_does_not_load_flask_only_plugin(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(config, 'APP_VERSION', 'v2.5.0')
        _write_plugin(tmp_path, 'flaskonly', 'raise RuntimeError("must not import on worker")\n')

        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        mgr.records = {'flaskonly': _record('flaskonly', manifest={'targets': ['flask']})}
        mgr.load('worker')

        assert mgr.records['flaskonly']['load_status'] != 'error'


class TestInstallOrdering:
    def test_broadcast_fires_after_db_commit_before_local_pip(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        pkg = _make_zip({'__init__.py': ''})
        order = []
        monkeypatch.setattr(database, 'upsert_plugin', lambda *a, **k: order.append('db_commit'))

        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, 'setup_namespace', lambda: None)
        monkeypatch.setattr(mgr, '_purge_modules', lambda pid: None)
        monkeypatch.setattr(mgr, '_materialize_one', lambda *a, **k: order.append('flask_code'))
        monkeypatch.setattr(mgr, '_install_specs', lambda *a, **k: order.append('flask_pip') or True)
        monkeypatch.setattr(mgr, 'run_install_hooks', lambda pid: order.append('flask_hooks'))

        _manifest, deps_ok, deps_error = mgr.install_package(
            pkg, {'id': 'demo', 'version': '1.0.0'}, source_url='https://example.com/demo.zip',
            on_registered=lambda pid: order.append('broadcast'),
        )

        assert order.index('db_commit') < order.index('flask_code') < order.index('broadcast')
        assert order.index('broadcast') < order.index('flask_pip') < order.index('flask_hooks')
        assert deps_ok is True
        assert deps_error is None
        assert mgr._runtime_dirty is True


class TestRestartPending:
    def _snapshot_mgr(self):
        mgr = manager.PluginManager()
        mgr.records = {'demo': _record('demo')}
        mgr.records['demo']['checksum'] = 'abc'
        mgr._boot_snapshot = {'demo': ('abc', True)}
        return mgr

    def test_unknown_before_load(self):
        mgr = manager.PluginManager()
        assert mgr.restart_pending([]) is None

    def test_false_when_db_matches_snapshot(self):
        mgr = self._snapshot_mgr()
        assert mgr.restart_pending([{'id': 'demo', 'checksum': 'abc', 'enabled': True}]) is False

    def test_true_on_checksum_change(self):
        mgr = self._snapshot_mgr()
        assert mgr.restart_pending([{'id': 'demo', 'checksum': 'NEW', 'enabled': True}]) is True

    def test_true_on_enable_flip_and_new_plugin(self):
        mgr = self._snapshot_mgr()
        assert mgr.restart_pending([{'id': 'demo', 'checksum': 'abc', 'enabled': False}]) is True
        assert mgr.restart_pending([
            {'id': 'demo', 'checksum': 'abc', 'enabled': True},
            {'id': 'other', 'checksum': 'x', 'enabled': True},
        ]) is True

    def test_true_after_uninstall_reinstall_same_version(self):
        mgr = self._snapshot_mgr()
        mgr._runtime_dirty = True
        assert mgr.restart_pending([{'id': 'demo', 'checksum': 'abc', 'enabled': True}]) is True


class TestAvailableCronTasks:
    def test_merges_memory_and_manifest_and_skips_disabled(self):
        mgr = manager.PluginManager()
        loaded = _record('loaded')
        loaded['cron_tasks'] = {'live': {'dotted': 'audiomuse_plugins.loaded.t.live', 'queue': 'default'}}
        persisted = _record('persisted', manifest={
            'targets': ['worker'],
            'cron_tasks': {'nightly': {'dotted': 'audiomuse_plugins.persisted.t.nightly', 'queue': 'high'}},
        })
        off = _record('off', enabled=False, manifest={
            'cron_tasks': {'never': {'dotted': 'audiomuse_plugins.off.t.never', 'queue': 'default'}},
        })
        mgr.records = {'loaded': loaded, 'persisted': persisted, 'off': off}
        loaded['name'] = 'Loaded Plugin'
        persisted['name'] = None
        tasks = mgr.available_cron_tasks()
        assert [t['task_type'] for t in tasks] == ['plugin.loaded.live', 'plugin.persisted.nightly']
        assert [t['plugin_name'] for t in tasks] == ['Loaded Plugin', 'persisted']


class TestInstallFromManifest:
    def _mgr(self, monkeypatch, tmp_path, stored):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(config, 'APP_VERSION', 'v2.5.0')
        monkeypatch.setattr(database, 'upsert_plugin',
                            lambda *a, **k: stored.update({'args': a}))
        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, 'setup_namespace', lambda: None)
        monkeypatch.setattr(mgr, '_purge_modules', lambda pid: None)
        monkeypatch.setattr(mgr, '_materialize_one', lambda *a, **k: None)
        monkeypatch.setattr(mgr, '_install_specs', lambda *a, **k: True)
        monkeypatch.setattr(mgr, 'run_install_hooks', lambda pid: None)
        return mgr

    def test_stores_manifest_from_catalog_not_zip(self, monkeypatch, tmp_path):
        stored = {}
        mgr = self._mgr(monkeypatch, tmp_path, stored)
        pkg = _make_zip({'__init__.py': ''})
        manifest = {'id': 'demo', 'name': 'Demo', 'version': '2.0.0',
                    'min_core_version': '2.5.0', 'requirements': []}
        mgr.install_package(pkg, manifest, source_url='https://e/demo.zip')
        assert stored['args'][0] == 'demo'
        assert stored['args'][2] == '2.0.0'
        assert stored['args'][3] is manifest

    def test_rejects_checksum_mismatch(self, monkeypatch, tmp_path):
        mgr = self._mgr(monkeypatch, tmp_path, {})
        pkg = _make_zip({'__init__.py': ''})
        with pytest.raises(ValueError):
            mgr.install_package(pkg, {'id': 'demo'}, source_url='https://e/demo.zip',
                                expected_checksum='deadbeef')

    def test_rejects_incompatible_min_core(self, monkeypatch, tmp_path):
        mgr = self._mgr(monkeypatch, tmp_path, {})
        pkg = _make_zip({'__init__.py': ''})
        with pytest.raises(ValueError):
            mgr.install_package(pkg, {'id': 'demo', 'min_core_version': '9.9.9'},
                                source_url='https://e/demo.zip')

    def test_rejects_invalid_id(self, monkeypatch, tmp_path):
        mgr = self._mgr(monkeypatch, tmp_path, {})
        pkg = _make_zip({'__init__.py': ''})
        with pytest.raises(ValueError):
            mgr.install_package(pkg, {'id': 'Bad Id'}, source_url='https://e/demo.zip')


class TestLoadIsolation:
    def test_failure_isolated(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(config, 'APP_VERSION', 'v2.5.0')
        _write_plugin(tmp_path, 'goodp', 'def register(ctx):\n    pass\n')
        _write_plugin(tmp_path, 'badp', "def register(ctx):\n    raise RuntimeError('boom')\n")

        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        mgr.records = {'goodp': _record('goodp'), 'badp': _record('badp')}
        mgr.load('worker')

        assert mgr.records['goodp']['load_status'] == 'ok'
        assert mgr.records['badp']['load_status'] == 'error'
        assert mgr.records['badp']['error']

    def test_incompatible_version_skipped(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(config, 'APP_VERSION', 'v2.5.0')
        _write_plugin(tmp_path, 'futurep', 'def register(ctx):\n    pass\n')

        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        mgr.records = {'futurep': _record('futurep', manifest={'min_core_version': '9.9.9'})}
        mgr.load('worker')

        assert mgr.records['futurep']['load_status'] == 'incompatible'

    def test_disabled_not_loaded(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        _write_plugin(tmp_path, 'offp', "def register(ctx):\n    raise RuntimeError('should not run')\n")

        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        mgr.records = {'offp': _record('offp', enabled=False)}
        mgr.load('worker')

        assert mgr.records['offp']['load_status'] is None

    def test_settings_endpoint_captured(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        _write_plugin(tmp_path, 'setp', "def register(ctx):\n    ctx.set_settings_page('setp.settings')\n")

        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        mgr.records = {'setp': _record('setp')}
        mgr.load('web')

        assert mgr.get_settings_endpoint('setp') == 'setp.settings'
        assert mgr.get_settings_endpoint('missing') is None

    def test_settings_detected_by_convention_and_menu_hidden(self, monkeypatch, tmp_path):
        from flask import Flask

        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        code = (
            "from flask import Blueprint\n"
            "bp = Blueprint('conv', __name__)\n"
            "@bp.route('/')\n"
            "def home():\n    return 'h'\n"
            "@bp.route('/settings')\n"
            "def settings():\n    return 's'\n"
            "def register(ctx):\n"
            "    ctx.add_blueprint(bp)\n"
            "    ctx.add_menu_item('Conv', 'conv.home')\n"
            "    ctx.add_menu_item('Conv Settings', 'conv.settings')\n"
        )
        _write_plugin(tmp_path, 'conv', code)

        app = Flask('convtest')
        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        mgr.records = {'conv': _record('conv')}
        mgr.load('web', flask_app=app)

        assert mgr.get_settings_endpoint('conv') == 'conv.settings'
        assert [m['label'] for m in mgr.menu_items()] == ['Conv']

    def test_bad_menu_endpoint_warns_but_still_loads(self, monkeypatch, tmp_path, caplog):
        from flask import Flask

        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        code = (
            "from flask import Blueprint\n"
            "bp = Blueprint('bad', __name__)\n"
            "@bp.route('/')\n"
            "def home():\n    return 'h'\n"
            "def register(ctx):\n"
            "    ctx.add_blueprint(bp)\n"
            "    ctx.add_menu_item('Bad', 'bad.does_not_exist')\n"
        )
        _write_plugin(tmp_path, 'bad', code)

        app = Flask('badtest')
        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        mgr.records = {'bad': _record('bad')}
        with caplog.at_level('WARNING'):
            mgr.load('web', flask_app=app)

        assert mgr.records['bad']['load_status'] == 'ok'
        assert any('not registered' in r.message for r in caplog.records)


class TestRegistryLookups:
    def test_get_cron_task_and_onnx(self):
        mgr = manager.PluginManager()
        record = _record('demo')
        record['load_status'] = 'ok'
        record['cron_tasks'] = {'daily': {'dotted': 'audiomuse_plugins.demo.tasks.daily', 'queue': 'high'}}
        record['onnx_providers'] = [{'name': 'X', 'options': {}, 'position': 'before_cpu'}]
        mgr.records = {'demo': record}

        assert mgr.get_cron_task('plugin.demo.daily')['queue'] == 'high'
        assert mgr.get_cron_task('plugin.demo.missing') is None
        assert mgr.get_cron_task('analysis') is None
        assert mgr.get_onnx_providers()[0]['name'] == 'X'

    def test_menu_items_only_from_loaded(self):
        mgr = manager.PluginManager()
        ok = _record('ok')
        ok['load_status'] = 'ok'
        ok['menu_items'] = [{'label': 'A', 'endpoint': 'ok.home', 'admin_only': False}]
        broken = _record('broken')
        broken['load_status'] = 'error'
        broken['menu_items'] = [{'label': 'B', 'endpoint': 'broken.home', 'admin_only': False}]
        mgr.records = {'ok': ok, 'broken': broken}

        labels = [m['label'] for m in mgr.menu_items()]
        assert labels == ['A']


class TestApiSurface:
    def test_valid_plugin_id(self):
        assert api.valid_plugin_id('hello_world') is True
        assert api.valid_plugin_id('Hello') is False
        assert api.valid_plugin_id('9bad') is False
        assert api.valid_plugin_id('') is False

    def test_dotted_path(self):
        def f():
            pass
        f.__module__ = 'audiomuse_plugins.demo.tasks'
        assert api.dotted_path(f) == 'audiomuse_plugins.demo.tasks.f'
        assert api.dotted_path('a.b.c') == 'a.b.c'

    def test_context_records_by_target(self):
        ctx = api.PluginContext('demo', 'worker')

        def task():
            pass
        task.__module__ = 'audiomuse_plugins.demo.tasks'
        task.__name__ = 'task'

        ctx.add_menu_item('Hello', 'demo.home')
        ctx.add_cron_task('daily', task)
        ctx.register_onnx_provider('X', {'a': 1})
        ctx.on_song_analyzed(task)

        assert ctx.menu_items[0]['endpoint'] == 'demo.home'
        assert ctx.cron_tasks['daily']['dotted'] == 'audiomuse_plugins.demo.tasks.task'
        assert ctx.onnx_providers[0]['options'] == {'a': 1}
        assert ctx.song_analyzed_hooks == [task]

    def test_table_namespacing_infers_plugin(self):
        namespace = {'__name__': 'audiomuse_plugins.demo.tasks', 'table': api.table}
        exec('def call():\n    return table("runs")', namespace)
        assert namespace['call']() == 'plugin_demo__runs'

    def test_table_rejects_bad_name(self):
        namespace = {'__name__': 'audiomuse_plugins.demo.tasks', 'table': api.table}
        exec('def call():\n    return table("Bad-Name")', namespace)
        with pytest.raises(ValueError):
            namespace['call']()

    def test_get_setting_reads_db(self, monkeypatch):
        monkeypatch.setattr(database, 'get_plugin_settings', lambda pid: {'greeting': 'hi'})
        namespace = {'__name__': 'audiomuse_plugins.demo', 'get_setting': api.get_setting}
        exec('def call():\n    return get_setting("greeting", "default")', namespace)
        assert namespace['call']() == 'hi'

    def test_get_setting_falls_back_to_default(self, monkeypatch):
        monkeypatch.setattr(database, 'get_plugin_settings', lambda pid: {})
        namespace = {'__name__': 'audiomuse_plugins.demo', 'get_setting': api.get_setting}
        exec('def call():\n    return get_setting("missing", "default")', namespace)
        assert namespace['call']() == 'default'


class TestSongAnalyzedHooks:
    def _mgr(self, hooks_by_plugin):
        mgr = manager.PluginManager()
        mgr.records = {
            pid: {'load_status': 'ok', 'song_analyzed_hooks': hooks}
            for pid, hooks in hooks_by_plugin.items()
        }
        return mgr

    def test_aggregates_ok_records_only(self):
        def a(payload):
            pass

        def b(payload):
            pass

        mgr = self._mgr({'a': [a], 'b': [b]})
        mgr.records['b']['load_status'] = 'error'
        assert mgr.song_analyzed_hooks() == [a]

    def test_run_calls_all_and_isolates_failures(self):
        seen = []

        def good(payload):
            seen.append('good')

        def bad(payload):
            raise RuntimeError('boom')

        def good2(payload):
            seen.append('good2')

        mgr = self._mgr({'p': [good, bad, good2]})
        mgr.run_song_analyzed({'item_id': 'x'})
        assert seen == ['good', 'good2']

    def test_multiple_plugins_run_in_sequence_and_isolated(self):
        seen = []

        def a1(payload):
            seen.append('a1')

        def a2(payload):
            seen.append('a2')

        def b_bad(payload):
            raise RuntimeError('boom')

        def c1(payload):
            seen.append('c1')

        mgr = self._mgr({'a': [a1, a2], 'b': [b_bad], 'c': [c1]})
        mgr.run_song_analyzed({'item_id': 'x'})
        assert seen == ['a1', 'a2', 'c1']

    def test_deps_failed_plugin_hooks_stay_active(self):
        def a(payload):
            pass

        mgr = self._mgr({'a': [a]})
        mgr.records['a']['load_status'] = 'deps_failed'
        assert mgr.song_analyzed_hooks() == [a]


class TestMultiPluginConflicts:
    def test_conflicting_pin_surfaces_deps_error_on_the_unmet_plugin(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(config, 'PLUGIN_ALLOW_PIP', True)
        dist = tmp_path / '_lib' / 'matplotlib-3.9.0.dist-info'
        dist.mkdir(parents=True)
        (dist / 'METADATA').write_text(
            'Metadata-Version: 2.1\nName: matplotlib\nVersion: 3.9.0\n', encoding='utf-8'
        )
        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, '_pip_install', lambda specs: True)
        mgr.records = {
            'wants39': _record('wants39', requirements=['matplotlib==3.9.0']),
            'wants37': _record('wants37', requirements=['matplotlib==3.7.0']),
        }

        mgr.ensure_requirements()

        assert 'deps_error' not in mgr.records['wants39']
        assert 'matplotlib==3.7.0' in mgr.records['wants37']['deps_error']
        assert 'conflicting version' in mgr.records['wants37']['deps_error']

    def test_load_persists_deps_failed_but_plugin_still_loads(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(config, 'APP_VERSION', 'v2.5.0')
        _write_plugin(tmp_path, 'conflicted', 'def register(ctx):\n    pass\n')
        persisted = {}

        mgr = manager.PluginManager()
        monkeypatch.setattr(
            mgr, '_persist_status',
            lambda pid, status, role=None, error=None: persisted.__setitem__(pid, (status, error)),
        )
        record = _record('conflicted')
        record['deps_error'] = 'unsatisfied requirement(s) after install: matplotlib==3.7.0'
        mgr.records = {'conflicted': record}
        mgr.load('worker')

        assert record['load_status'] == 'deps_failed'
        assert 'matplotlib==3.7.0' in record['error']
        assert persisted['conflicted'][0] == 'deps_failed'

    def test_blueprint_named_after_plugin_id_loads_without_warning(self, monkeypatch, tmp_path, caplog):
        import flask

        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(config, 'APP_VERSION', 'v2.5.0')
        _write_plugin(tmp_path, 'goodname', (
            "from flask import Blueprint\n"
            "bp = Blueprint('goodname', __name__)\n"
            "def register(ctx):\n"
            "    ctx.add_blueprint(bp)\n"
        ))
        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        mgr.records = {'goodname': _record('goodname')}
        with caplog.at_level('WARNING'):
            mgr.load('web', flask_app=flask.Flask(__name__))
        assert mgr.records['goodname']['load_status'] == 'ok'
        assert not any('names its Blueprint' in r.message for r in caplog.records)

    def test_blueprint_not_named_after_plugin_id_warns_but_loads(self, monkeypatch, tmp_path, caplog):
        import flask

        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(config, 'APP_VERSION', 'v2.5.0')
        _write_plugin(tmp_path, 'oddname', (
            "from flask import Blueprint\n"
            "bp = Blueprint('something_else', __name__)\n"
            "def register(ctx):\n"
            "    ctx.add_blueprint(bp)\n"
        ))
        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        mgr.records = {'oddname': _record('oddname')}
        with caplog.at_level('WARNING'):
            mgr.load('web', flask_app=flask.Flask(__name__))
        assert mgr.records['oddname']['load_status'] == 'ok'
        assert any('names its Blueprint' in r.message for r in caplog.records)

    def test_duplicate_blueprint_name_fails_with_clear_error_and_isolates(self, monkeypatch, tmp_path):
        import flask

        monkeypatch.setattr(config, 'PLUGINS_DIR', str(tmp_path))
        monkeypatch.setattr(config, 'PLUGINS_ENABLED', True)
        monkeypatch.setattr(config, 'APP_VERSION', 'v2.5.0')
        body = (
            "from flask import Blueprint\n"
            "bp = Blueprint('dup', __name__)\n"
            "def register(ctx):\n"
            "    ctx.add_blueprint(bp)\n"
        )
        _write_plugin(tmp_path, 'firstp', body)
        _write_plugin(tmp_path, 'secondp', body)

        app = flask.Flask(__name__)
        mgr = manager.PluginManager()
        monkeypatch.setattr(mgr, '_persist_status', lambda *a, **k: None)
        mgr.records = {'firstp': _record('firstp'), 'secondp': _record('secondp')}
        mgr.load('web', flask_app=app)

        assert mgr.records['firstp']['load_status'] == 'ok'
        assert mgr.records['secondp']['load_status'] == 'error'
        assert 'rename the Blueprint' in mgr.records['secondp']['error']


class TestRunSongAnalyzedHookHelper:
    class _PM:
        def __init__(self, listeners):
            self._listeners = listeners
            self.received = None

        def enabled(self):
            return True

        def song_analyzed_hooks(self):
            return self._listeners

        def run_song_analyzed(self, payload):
            self.received = payload

    def test_noop_when_no_listeners(self, monkeypatch):
        import tasks.analysis.helper as ah
        pm = self._PM([])
        monkeypatch.setattr('plugin.manager.plugin_manager', pm)
        ah.run_song_analyzed_hook({'Id': '1'}, '/tmp/a.mp3', None, None, None, None, 'alb', 'Album', 'run-7')
        assert pm.received is None

    def test_builds_and_forwards_payload(self, monkeypatch):
        import tasks.analysis.helper as ah
        pm = self._PM([lambda payload: None])
        monkeypatch.setattr('plugin.manager.plugin_manager', pm)
        ah.run_song_analyzed_hook(
            {'Id': 42, 'Name': 'Song', 'AlbumArtist': 'Artist', 'Album': 'Alb'},
            '/tmp/a.mp3', {'tempo': 120}, None, None, {'happy': 0.9}, 'alb-id', 'Album', 'run-7',
        )
        assert pm.received['item_id'] == '42'
        assert pm.received['run_id'] == 'run-7'
        assert pm.received['audio_path'] == '/tmp/a.mp3'
        assert pm.received['metadata']['title'] == 'Song'
        assert pm.received['metadata']['artist'] == 'Artist'
        assert pm.received['metadata']['album_id'] == 'alb-id'
        assert pm.received['analysis'] == {'tempo': 120}
        assert pm.received['top_moods'] == {'happy': 0.9}

    def test_payload_names_the_server_the_song_was_analyzed_from(self, monkeypatch):
        import tasks.analysis.helper as ah
        from tasks.mediaserver import context as ms_context

        pm = self._PM([lambda payload: None])
        monkeypatch.setattr('plugin.manager.plugin_manager', pm)

        with ms_context.use_server(
            {'server_id': 'srv-plex', 'name': 'Plex Living Room', 'server_type': 'plex'}
        ):
            ah.run_song_analyzed_hook(
                {'Id': 'plex-42', 'Name': 'Song'}, '/tmp/a.mp3',
                None, None, None, None, 'alb', 'Album', 'run-7',
            )

        assert pm.received['server_id'] == 'srv-plex'
        assert pm.received['server_name'] == 'Plex Living Room'
        assert pm.received['item_id'] == 'plex-42', (
            "item_id is the id ON that server, so server_id/name is what scopes it"
        )

    def test_server_identity_failure_never_breaks_the_hook(self, monkeypatch):
        import tasks.analysis.helper as ah

        pm = self._PM([lambda payload: None])
        monkeypatch.setattr('plugin.manager.plugin_manager', pm)
        import tasks.analysis.song as analysis_song
        monkeypatch.setattr(analysis_song, 'analysis_server_identity', lambda: (None, None))
        ah.run_song_analyzed_hook(
            {'Id': '1'}, '/tmp/a.mp3', None, None, None, None, 'alb', 'Album', 'run-7'
        )
        assert pm.received['server_id'] is None
        assert pm.received['server_name'] is None


class TestPluginTaskRunsPerServer:

    @staticmethod
    def _servers(monkeypatch, servers):
        from tasks.mediaserver import registry

        monkeypatch.setattr(registry, 'servers_for_scope', lambda scope, conn=None: servers)
        monkeypatch.setattr(
            registry, 'context_for',
            lambda sid, conn=None: next(
                (s for s in servers if s and s['server_id'] == sid and not s['is_default']),
                None,
            ),
        )

    def test_no_scope_runs_once_unbound(self, monkeypatch):
        from plugin.manager import _run_per_server
        from tasks.mediaserver import context

        seen = []
        result = _run_per_server(
            lambda: seen.append(context.active_server_id()) or 'done', None, (), {}
        )
        assert result == 'done'
        assert seen == [None]

    def test_scope_binds_each_server_in_turn(self, monkeypatch):
        from plugin.manager import _run_per_server
        from tasks.mediaserver import context

        servers = [
            {'server_id': 'd1', 'name': 'Main', 'server_type': 'jellyfin',
             'creds': {}, 'music_libraries': '', 'is_default': True},
            {'server_id': 's2', 'name': 'Second', 'server_type': 'plex',
             'creds': {}, 'music_libraries': '', 'is_default': False},
        ]
        self._servers(monkeypatch, servers)

        seen = []
        results = _run_per_server(
            lambda: seen.append(context.active_server_id()) or 'ran', 'all', (), {}
        )
        assert seen == ['d1', 's2']
        assert results == ['ran', 'ran']

    def test_single_server_scope_returns_one_result(self, monkeypatch):
        from plugin.manager import _run_per_server

        servers = [
            {'server_id': 'd1', 'name': 'Main', 'server_type': 'jellyfin',
             'creds': {}, 'music_libraries': '', 'is_default': True},
        ]
        self._servers(monkeypatch, servers)
        assert _run_per_server(lambda: 'only', 'all', (), {}) == 'only'

    def test_scope_is_never_forwarded_to_the_plugin_function(self, monkeypatch):
        from plugin.manager import _run_per_server

        servers = [
            {'server_id': 'd1', 'name': 'Main', 'server_type': 'jellyfin',
             'creds': {}, 'music_libraries': '', 'is_default': True},
        ]
        self._servers(monkeypatch, servers)

        captured = {}

        def plugin_task(*args, **kwargs):
            captured['args'] = args
            captured['kwargs'] = kwargs

        _run_per_server(plugin_task, 'all', ('x',), {'y': 1})
        assert captured['args'] == ('x',)
        assert captured['kwargs'] == {'y': 1}

    def test_the_runner_ends_its_read_transaction_before_the_plugin_runs(self, monkeypatch):
        from unittest.mock import MagicMock

        from flask import Flask, g

        from plugin.manager import _run_per_server

        servers = [
            {'server_id': 'd1', 'name': 'Main', 'server_type': 'jellyfin',
             'creds': {}, 'music_libraries': '', 'is_default': True},
        ]
        self._servers(monkeypatch, servers)
        order = []
        db = MagicMock()
        db.commit.side_effect = lambda: order.append('commit')

        with Flask(__name__).app_context():
            g.db = db
            _run_per_server(lambda: order.append('plugin'), 'all', (), {})

        assert order == ['commit', 'plugin'], (
            'a long plugin run must not keep the music_servers read open: a restarting '
            'Flask waits for that lock before it can serve a page'
        )


def test_a_plugin_whose_entry_point_is_gone_is_a_permanent_failure(monkeypatch):
    import types

    import taskqueue
    from taskqueue import TaskFailed

    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: 'plugin-gone')
    monkeypatch.setattr(manager.plugin_manager, 'setup_namespace', lambda: None)
    module = types.ModuleType('audiomuse_plugins.demo.tasks')
    monkeypatch.setattr(manager.importlib, 'import_module', lambda _name: module)

    with pytest.raises(TaskFailed):
        manager.run_plugin_task('audiomuse_plugins.demo.tasks.daily', server_scope='all')


def test_a_plugin_return_that_is_not_a_dict_is_not_stored_on_the_row(monkeypatch):
    import datetime
    import types

    import taskqueue

    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: 'plugin-scalar')
    monkeypatch.setattr(manager.plugin_manager, 'setup_namespace', lambda: None)
    module = types.ModuleType('audiomuse_plugins.demo.tasks')
    module.daily = lambda *a, **k: datetime.datetime(2026, 9, 5)
    monkeypatch.setattr(manager.importlib, 'import_module', lambda _name: module)
    monkeypatch.setattr(
        manager, '_run_per_server', lambda func, scope, args, kwargs, **_: func()
    )

    result = manager.run_plugin_task('audiomuse_plugins.demo.tasks.daily', server_scope='all')

    assert result == {'message': 'Plugin task completed successfully.'}, (
        'a scalar the plugin returns is not a summary; wrapped into the row it '
        'reaches json.dumps in finish_task, and a value JSON cannot encode leaves '
        'a blocking plugin row RUNNING with every cron start refused behind it'
    )


def test_a_row_queued_with_the_old_claim_flag_never_hands_it_to_the_plugin(monkeypatch):
    import types

    import taskqueue

    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: 'plugin-old-row')
    monkeypatch.setattr(manager.plugin_manager, 'setup_namespace', lambda: None)
    module = types.ModuleType('audiomuse_plugins.demo.tasks')
    module.daily = lambda *a, **k: {'ok': True}
    monkeypatch.setattr(manager.importlib, 'import_module', lambda _name: module)
    seen = {}
    monkeypatch.setattr(
        manager, '_run_per_server',
        lambda func, scope, args, kwargs, **_: seen.update({'kwargs': kwargs}) or {'ok': True},
    )

    manager.run_plugin_task(
        'audiomuse_plugins.demo.tasks.daily', server_scope='all', task_claim_required=True,
    )

    assert seen['kwargs'] == {}, (
        'a row queued before the flag was retired still carries it in its payload; '
        'the plugin function must not receive an argument it never declared'
    )


def test_a_successful_plugin_run_records_a_one_line_recap(monkeypatch):
    import types

    import taskqueue

    monkeypatch.setattr(taskqueue, 'current_task_id', lambda: 'plugin-ok')
    monkeypatch.setattr(manager.plugin_manager, 'setup_namespace', lambda: None)
    module = types.ModuleType('audiomuse_plugins.demo.tasks')
    module.daily = lambda *a, **k: {'ok': True}
    monkeypatch.setattr(manager.importlib, 'import_module', lambda _name: module)
    monkeypatch.setattr(
        manager, '_run_per_server', lambda func, scope, args, kwargs, **_: {'ok': True}
    )

    saved = {}
    monkeypatch.setattr(
        database, 'save_task_status',
        lambda *a, **k: saved.update({'args': a, 'kwargs': k}),
    )

    result = manager.run_plugin_task('audiomuse_plugins.demo.tasks.daily', server_scope='all')

    assert saved == {}, (
        'the plugin task writes no terminal row of its own any more; SUCCESS and '
        'the one-line recap are written by the queue from what it returns'
    )
    assert result['ok'] is True
    assert result['message'], 'the recap line is the message the task returns'
