# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Plugin loader, registry, and lifecycle manager.

Materializes installed plugin code from the canonical ``plugins`` DB table into
the local ``PLUGINS_DIR`` cache, optionally pip-installs declared requirements,
imports each plugin through the ``audiomuse_plugins`` namespace package, and
invokes ``register(ctx)`` with per-plugin failure isolation so a bad plugin can
never stop the app from booting. Also installs/uninstalls packages and dispatches
plugin cron/queue tasks inside a Flask app context.

Main Features:
* ``sync`` + ``ensure_requirements`` + ``load`` boot sequence shared by web and workers.
* Zip-slip-safe extraction, md5/size/version validation, and DB-backed canonical storage.
* ``run_plugin_task`` runs a plugin task by dotted path inside an app context,
  once per server in scope through the shared per-server loop, with the shared
  cancel check between servers and a row_heartbeat around each call: the plugin
  function is one opaque call that writes no row, and without the heartbeat a
  legitimately long one looked wedged to the nudge and was killed at the limit.
  The same cancel check is forced once before the plugin module is even
  imported, so a row a cancel wiped or a parent finished imports nothing. It
  used to have a hand-rolled copy of that check behind a ``task_claim_required``
  kwarg; the kwarg is dropped from the stored payload of a row queued before
  the change and stays a reserved name a plugin task may not declare.
"""

import contextlib
import hashlib
import importlib
import importlib.metadata
import io
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import zipfile

from flask import g, has_app_context
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import config
import database
from plugin import net
from plugin.api import PluginContext, NAMESPACE, valid_plugin_id

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None
try:
    import msvcrt as _msvcrt
except ImportError:
    _msvcrt = None

logger = logging.getLogger(__name__)

_MANIFEST_NAME = 'plugin.json'


def _parse_version(value):
    text = str(value or '').strip().lstrip('vV')
    nums = []
    for part in re.split(r'[.\-+]', text):
        match = re.match(r'\d+', part)
        nums.append(int(match.group()) if match else 0)
    return tuple(nums) if nums else (0,)


def version_ge(current, required):
    if not required:
        return True
    return _parse_version(current) >= _parse_version(required)


def _is_safe_member(name):
    if not name:
        return True
    normalized = name.replace('\\', '/')
    if normalized.startswith('/') or (len(normalized) > 1 and normalized[1] == ':'):
        return False
    return '..' not in normalized.split('/')


def _validate_zip_safe(zip_file):
    for member in zip_file.namelist():
        if not _is_safe_member(member):
            raise ValueError(f'Unsafe path in plugin package: {member}')


def _read_marker(path):
    try:
        with open(path, 'r', encoding='utf-8') as fh:
            return fh.read().strip()
    except OSError:
        return None


def _write_marker(path, value):
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(str(value))


def _resolve_extract_root(staging):
    if os.path.isfile(os.path.join(staging, _MANIFEST_NAME)):
        return staging
    entries = os.listdir(staging)
    if len(entries) == 1:
        inner = os.path.join(staging, entries[0])
        if os.path.isdir(inner) and os.path.isfile(os.path.join(inner, _MANIFEST_NAME)):
            return inner
    return staging


def _plugin_path(plugin_id):
    if not valid_plugin_id(plugin_id):
        raise ValueError(f'Invalid plugin id: {plugin_id!r}')
    base = os.path.realpath(config.PLUGINS_DIR)
    target = os.path.realpath(os.path.join(base, plugin_id))
    if os.path.commonpath([base, target]) != base:
        raise ValueError(f'Plugin path escapes the plugin directory: {plugin_id!r}')
    return target


def _replace_dir(root, target):
    if not os.path.isdir(target):
        os.replace(root, target)
        return
    parent = os.path.dirname(target)
    aside = os.path.join(parent, f'.plugin_old_{os.getpid()}_{os.urandom(4).hex()}')
    last_error = None
    for _attempt in range(5):
        try:
            os.replace(target, aside)
            last_error = None
            break
        except OSError as exc:
            last_error = exc
            time.sleep(0.3)
    if last_error is not None:
        raise last_error
    os.replace(root, target)
    shutil.rmtree(aside, ignore_errors=True)


def _safe_extract(package_bytes, target):
    base = os.path.realpath(config.PLUGINS_DIR)
    target = os.path.realpath(target)
    if os.path.commonpath([base, target]) != base:
        raise ValueError('Plugin extraction target escapes the plugin directory')
    parent = os.path.dirname(target)
    os.makedirs(parent, exist_ok=True)
    staging = tempfile.mkdtemp(prefix='.plugin_stage_', dir=parent)
    try:
        with zipfile.ZipFile(io.BytesIO(package_bytes)) as zf:
            _validate_zip_safe(zf)
            zf.extractall(staging)
        root = _resolve_extract_root(staging)
        _replace_dir(root, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _valid_requirement(spec):
    if not isinstance(spec, str) or not spec.strip() or spec.strip().startswith('-'):
        return False
    try:
        Requirement(spec)
        return True
    except Exception:
        return False


_PLUGIN_ROLES = ('flask', 'worker')

_LOADED_STATUSES = ('ok', 'deps_failed')


def _analysis_provider_entry(value):
    if isinstance(value, dict) and 'factory' in value:
        return {'factory': value['factory'], 'cache': bool(value.get('cache', True))}
    return {'factory': value, 'cache': True}


def _plugin_targets(manifest):
    raw = (manifest or {}).get('targets')
    if not raw:
        return set(_PLUGIN_ROLES)
    if isinstance(raw, str):
        raw = [raw]
    targets = set()
    for value in raw:
        token = str(value).strip().lower()
        if token in ('flask', 'web', 'online'):
            targets.add('flask')
        elif token in ('worker', 'batch'):
            targets.add('worker')
    return targets or set(_PLUGIN_ROLES)


def _role_target(role):
    return 'worker' if role == 'worker' else 'flask'


def _cron_task_description(loaded, persisted, name):
    task = loaded[name] if name in loaded else persisted.get(name)
    description = task.get('description') if isinstance(task, dict) else None
    return description if isinstance(description, str) and description else None


def _download_url(url, max_bytes):
    return net.download(url, max_bytes)


def _acquire_install_lock():
    os.makedirs(config.PLUGINS_DIR, exist_ok=True)
    fh = open(os.path.join(config.PLUGINS_DIR, '.install.lock'), 'a+')
    try:
        if _fcntl is not None:
            _fcntl.flock(fh.fileno(), _fcntl.LOCK_EX)
        elif _msvcrt is not None:
            fh.seek(0)
            while True:
                try:
                    _msvcrt.locking(fh.fileno(), _msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.2)
    except Exception:
        fh.close()
        raise
    return fh


def _release_install_lock(fh):
    try:
        if _fcntl is not None:
            _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)
        elif _msvcrt is not None:
            fh.seek(0)
            try:
                _msvcrt.locking(fh.fileno(), _msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
    finally:
        fh.close()


@contextlib.contextmanager
def _install_lock():
    fh = _acquire_install_lock()
    try:
        yield
    finally:
        _release_install_lock(fh)


class PluginManager:
    def __init__(self):
        self.records = {}
        self._loaded_role = None
        self._boot_snapshot = None
        self._runtime_dirty = False
        self.last_pip_error = None
        self._analysis_provider_cache = {}
        self._analysis_provider_owners = {}

    def enabled(self):
        return bool(config.PLUGINS_ENABLED)

    def setup_namespace(self):
        os.makedirs(config.PLUGINS_DIR, exist_ok=True)
        module = sys.modules.get(NAMESPACE)
        if module is None:
            module = types.ModuleType(NAMESPACE)
            module.__path__ = []
            module.__package__ = NAMESPACE
            sys.modules[NAMESPACE] = module
        if not hasattr(module, '__path__'):
            module.__path__ = []
        if config.PLUGINS_DIR not in module.__path__:
            module.__path__.append(config.PLUGINS_DIR)
        lib_dir = os.path.join(config.PLUGINS_DIR, '_lib')
        if os.path.isdir(lib_dir) and lib_dir not in sys.path:
            sys.path.append(lib_dir)

    def _materialize_one(self, plugin_id, checksum, package_bytes):
        target = _plugin_path(plugin_id)
        marker = os.path.join(target, '.checksum')
        if os.path.isdir(target) and _read_marker(marker) == checksum:
            return
        with _install_lock():
            if os.path.isdir(target) and _read_marker(marker) == checksum:
                return
            _safe_extract(package_bytes, target)
            _write_marker(marker, checksum or '')

    def _runs_here(self, record, role):
        if role is None:
            return True
        return _role_target(role) in _plugin_targets(record.get('manifest'))

    def sync(self, conn=None, role=None):
        self._analysis_provider_cache = {}
        self._analysis_provider_owners = {}
        if not self.enabled():
            self.records = {}
            return
        own = conn is None
        connection = conn or database.connect_raw()
        try:
            rows = database.list_plugins(connection)
            records = {}
            for row in rows:
                record = dict(row)
                record.setdefault('load_status', row.get('load_status'))
                record['menu_items'] = []
                record['settings_endpoint'] = None
                record['cron_tasks'] = {}
                record['onnx_providers'] = []
                record['analysis_providers'] = {}
                record['song_analyzed_hooks'] = []
                record['error'] = None
                records[row['id']] = record
                if row['enabled'] and self._runs_here(record, role):
                    try:
                        self._ensure_code(row)
                    except Exception as exc:
                        logger.exception('Failed to provide code for plugin %s', row['id'])
                        record['load_status'] = 'error'
                        record['error'] = str(exc)
            self.records = records
        finally:
            if own:
                connection.close()

    def _ensure_code(self, row):
        plugin_id = row['id']
        checksum = row.get('checksum')
        target = _plugin_path(plugin_id)
        marker = os.path.join(target, '.checksum')
        if os.path.isdir(target) and (not checksum or _read_marker(marker) == checksum):
            return
        source_url = row.get('source_url')
        if not source_url:
            raise RuntimeError(
                f'plugin code for "{plugin_id}" is missing and it has no source_url to re-download it '
                '- reinstall it from the Plugins catalog'
            )
        logger.warning(
            'Installed plugin "%s" was not found on disk; re-downloading it from %s',
            plugin_id, source_url,
        )
        package = _download_url(source_url, config.PLUGIN_MAX_DOWNLOAD_MB * 1024 * 1024)
        got = hashlib.md5(package, usedforsecurity=False).hexdigest()
        if checksum and got.lower() != str(checksum).lower():
            raise ValueError(f'plugin "{plugin_id}" re-download checksum mismatch')
        self._materialize_one(plugin_id, checksum or got, package)

    def _prune_stale_dist_info(self, lib_dir, specs):
        names = set()
        for spec in specs:
            try:
                names.add(canonicalize_name(Requirement(spec).name))
            except Exception:
                continue
        try:
            entries = os.listdir(lib_dir)
        except OSError:
            return
        for entry in entries:
            if not entry.endswith('.dist-info'):
                continue
            dist_name = entry[: -len('.dist-info')].rsplit('-', 1)[0]
            if canonicalize_name(dist_name) in names:
                shutil.rmtree(os.path.join(lib_dir, entry), ignore_errors=True)

    def _pip_install(self, specs):
        if not specs:
            return True
        if not config.PLUGIN_ALLOW_PIP or getattr(sys, 'frozen', False):
            return False
        if not all(_valid_requirement(s) for s in specs):
            logger.error('Refusing pip install: plugin requirements contain unsafe specifiers: %s', specs)
            return False
        lib_dir = os.path.join(config.PLUGINS_DIR, '_lib')
        os.makedirs(lib_dir, exist_ok=True)
        self._prune_stale_dist_info(lib_dir, specs)
        try:
            subprocess.run(
                [sys.executable, '-m', 'pip', 'install', '--upgrade', '--target', lib_dir,
                 '--no-input', *specs],
                check=True,
                capture_output=True,
                timeout=600,
            )
        except Exception as exc:
            stderr = getattr(exc, 'stderr', None) or b''
            if isinstance(stderr, bytes):
                stderr = stderr.decode('utf-8', errors='replace')
            self.last_pip_error = (stderr.strip() or str(exc))[-400:]
            logger.exception('pip install failed for plugin requirements: %s', specs)
            return False
        self.last_pip_error = None
        if lib_dir not in sys.path:
            sys.path.append(lib_dir)
        importlib.invalidate_caches()
        return True

    def _ensure_lib_on_path(self):
        lib_dir = os.path.join(config.PLUGINS_DIR, '_lib')
        if os.path.isdir(lib_dir) and lib_dir not in sys.path:
            sys.path.append(lib_dir)

    @staticmethod
    def _add_distribution_versions(versions, distributions):
        for dist in distributions:
            try:
                metadata = dist.metadata
                name = metadata['Name'] if metadata else None
                version = dist.version if metadata else None
            except Exception:
                logger.warning('Could not read distribution metadata for %r', dist, exc_info=True)
                continue
            if not name or version is None:
                continue
            versions.setdefault(canonicalize_name(name), str(version))
        return versions

    def _environment_dist_versions(self):
        lib_dir = os.path.join(config.PLUGINS_DIR, '_lib')
        lib_real = os.path.realpath(lib_dir)
        runtime_paths = [
            path for path in sys.path
            if os.path.realpath(path or os.curdir) != lib_real
        ]
        versions = {}
        try:
            self._add_distribution_versions(
                versions,
                importlib.metadata.distributions(path=runtime_paths),
            )
        except Exception:
            logger.exception('Could not read installed runtime dependencies')
        return versions

    def _installed_dist_versions(self, include_environment=False):
        versions = self._environment_dist_versions() if include_environment else {}
        lib_dir = os.path.join(config.PLUGINS_DIR, '_lib')
        if os.path.isdir(lib_dir):
            try:
                self._add_distribution_versions(
                    versions,
                    importlib.metadata.distributions(path=[lib_dir]),
                )
            except Exception:
                logger.exception('Could not read installed plugin dependencies from _lib')
        return versions

    def _missing_specs(self, specs, have=None):
        if have is None:
            have = self._installed_dist_versions()
        missing = []
        for spec in specs:
            try:
                req = Requirement(spec)
            except Exception:
                missing.append(spec)
                continue
            try:
                if req.marker is not None and not req.marker.evaluate():
                    continue
            except Exception:
                pass
            installed = have.get(canonicalize_name(req.name))
            if installed is None:
                missing.append(spec)
                continue
            if req.specifier:
                try:
                    satisfied = req.specifier.contains(installed, prereleases=True)
                except Exception:
                    satisfied = False
                if not satisfied:
                    missing.append(spec)
        return missing

    def _runtime_requirement_conflicts(self, missing_specs, runtime_versions):
        conflicts = []
        for spec in missing_specs:
            try:
                name = canonicalize_name(Requirement(spec).name)
            except Exception:
                continue
            if name in runtime_versions:
                conflicts.append((spec, runtime_versions[name]))
        return conflicts

    def _reject_invalid_specs(self, missing_specs):
        invalid = [spec for spec in missing_specs if not _valid_requirement(spec)]
        if not invalid:
            return False
        self.last_pip_error = 'invalid plugin requirement(s): ' + ', '.join(invalid)
        logger.error('Refusing invalid plugin requirement(s): %s', invalid)
        return True

    def _install_specs(self, requirements, plugin_ids=None):
        self.last_pip_error = None
        raw_requirements = list(requirements or [])
        invalid = [str(s) for s in raw_requirements if not isinstance(s, str)]
        specs = sorted({s for s in raw_requirements if isinstance(s, str)})
        self._ensure_lib_on_path()
        if invalid:
            self.last_pip_error = 'invalid plugin requirement(s): ' + ', '.join(invalid)
            logger.error('Refusing invalid plugin requirement(s): %s', invalid)
            return False
        if not specs:
            return True
        frozen = getattr(sys, 'frozen', False)
        allow_pip = config.PLUGIN_ALLOW_PIP and not frozen
        runtime_versions = self._environment_dist_versions()
        have = dict(runtime_versions)
        lib_dir = os.path.join(config.PLUGINS_DIR, '_lib')
        if os.path.isdir(lib_dir):
            self._add_distribution_versions(
                have,
                importlib.metadata.distributions(path=[lib_dir]),
            )
        missing = self._missing_specs(specs, have=have)
        if not missing:
            return True
        if self._reject_invalid_specs(missing):
            return False
        if not allow_pip:
            return False
        conflicts = self._runtime_requirement_conflicts(missing, runtime_versions)
        if conflicts:
            details = ', '.join(f'{spec} (runtime has {version})' for spec, version in conflicts)
            self.last_pip_error = (
                'plugin requirement(s) conflict with the version bundled in AudioMuse-AI: ' + details
            )
            logger.warning('%s', self.last_pip_error)
            return False
        with _install_lock():
            runtime_versions = self._environment_dist_versions()
            have = dict(runtime_versions)
            if os.path.isdir(lib_dir):
                self._add_distribution_versions(
                    have,
                    importlib.metadata.distributions(path=[lib_dir]),
                )
            missing = self._missing_specs(specs, have=have)
            if not missing:
                return True
            if self._reject_invalid_specs(missing):
                return False
            conflicts = self._runtime_requirement_conflicts(missing, runtime_versions)
            if conflicts:
                details = ', '.join(f'{spec} (runtime has {version})' for spec, version in conflicts)
                self.last_pip_error = (
                    'plugin requirement(s) conflict with the version bundled in AudioMuse-AI: ' + details
                )
                logger.warning('%s', self.last_pip_error)
                return False
            logger.warning(
                'Dependencies for plugin(s) %s are missing or version-mismatched; installing from PyPI: %s',
                ', '.join(sorted(plugin_ids)) if plugin_ids else '?',
                missing,
            )
            return self._pip_install(missing)

    def ensure_requirements(self, role=None):
        if not self.enabled():
            return
        frozen = getattr(sys, 'frozen', False)
        install_supported = config.PLUGIN_ALLOW_PIP and not frozen
        specs = []
        plugins_with_reqs = []
        have = self._installed_dist_versions(include_environment=True) if not install_supported else None
        for plugin_id, record in self.records.items():
            if record['enabled'] and record['requirements'] and self._runs_here(record, role):
                if not install_supported:
                    reqs = sorted({str(s) for s in record['requirements'] if isinstance(s, str)})
                    invalid = [s for s in record['requirements'] if not isinstance(s, str)]
                    missing = [str(s) for s in invalid] + self._missing_specs(reqs, have=have)
                    if missing:
                        record['load_status'] = 'incompatible'
                        record.pop('deps_error', None)
                        record.pop('error', None)
                        self._persist_status(
                            plugin_id,
                            'incompatible',
                            role=_role_target(role) if role is not None else None,
                        )
                        logger.warning(
                            'Plugin %s has unsatisfied requirement(s) in a build without pip installs: %s',
                            plugin_id, missing,
                        )
                    else:
                        record.pop('deps_error', None)
                        manifest = record.get('manifest') or {}
                        if (
                            record.get('load_status') == 'incompatible'
                            and version_ge(config.APP_VERSION, manifest.get('min_core_version'))
                        ):
                            record['load_status'] = None
                            self._clear_incompatible_status(
                                plugin_id,
                                _role_target(role) if role is not None else None,
                            )
                        logger.info(
                            'Plugin %s requirements are already satisfied by the runtime environment: %s',
                            plugin_id, reqs,
                        )
                else:
                    specs.extend(record['requirements'])
                    plugins_with_reqs.append(plugin_id)
        if not self._install_specs(specs, plugins_with_reqs) and len(plugins_with_reqs) > 1:
            for plugin_id in plugins_with_reqs:
                record = self.records[plugin_id]
                if not self._install_specs(record['requirements'], [plugin_id]):
                    logger.error(
                        'Dependency install failed for plugin %s: %s',
                        plugin_id, record['requirements'],
                    )
        have = self._installed_dist_versions(include_environment=True) if plugins_with_reqs else {}
        for plugin_id in plugins_with_reqs:
            record = self.records[plugin_id]
            raw_requirements = record['requirements']
            unmet = [
                str(s) for s in raw_requirements if not isinstance(s, str)
            ] + self._missing_specs(
                sorted({str(s) for s in raw_requirements if isinstance(s, str)}),
                have=have,
            )
            if unmet:
                record.pop('error', None)
                record['deps_error'] = (
                    'unsatisfied requirement(s) after install: ' + ', '.join(unmet) +
                    ' (another plugin or a package bundled with AudioMuse-AI may pin a conflicting version of the same package)'
                )
                logger.error('Plugin %s has %s', plugin_id, record['deps_error'])
            else:
                record.pop('deps_error', None)

    def _persist_status(self, plugin_id, status, role=None, error=None):
        if role is None and self._loaded_role is not None:
            role = _role_target(self._loaded_role)
        try:
            connection = database.connect_raw()
            try:
                database.set_plugin_load_status(plugin_id, status, connection, role=role, error=error)
            finally:
                connection.close()
        except Exception:
            logger.exception('Failed to persist load_status for plugin %s', plugin_id)

    def _clear_incompatible_status(self, plugin_id, role=None):
        if role is None and self._loaded_role is not None:
            role = _role_target(self._loaded_role)
        try:
            connection = database.connect_raw()
            try:
                database.clear_plugin_load_status(plugin_id, connection, role=role)
            finally:
                connection.close()
        except Exception:
            logger.exception('Failed to clear incompatible status for plugin %s', plugin_id)

    def _purge_modules(self, plugin_id):
        prefix = f'{NAMESPACE}.{plugin_id}'
        for name in [n for n in sys.modules if n == prefix or n.startswith(prefix + '.')]:
            sys.modules.pop(name, None)

    def _import_plugin(self, plugin_id):
        return importlib.import_module(f'{NAMESPACE}.{plugin_id}')

    def _build_context(self, plugin_id, role):
        module = self._import_plugin(plugin_id)
        register = getattr(module, 'register', None)
        ctx = PluginContext(plugin_id, role)
        if callable(register):
            register(ctx)
        return ctx

    def load(self, role, flask_app=None):
        if not self.enabled():
            return
        self.setup_namespace()
        self._loaded_role = role
        app_obj = flask_app
        if app_obj is None:
            from flask_app import app as app_obj
        no_pip = getattr(sys, 'frozen', False) or not config.PLUGIN_ALLOW_PIP
        runtime_have = self._installed_dist_versions(include_environment=True) if no_pip else None
        for plugin_id, record in self.records.items():
            if not record['enabled']:
                continue
            if not self._runs_here(record, role):
                self._persist_status(plugin_id, None, error=None)
                continue
            if record.get('error'):
                self._persist_status(plugin_id, 'error', error=record.get('error'))
                continue
            if not version_ge(config.APP_VERSION, record['manifest'].get('min_core_version')):
                record['load_status'] = 'incompatible'
                self._persist_status(plugin_id, 'incompatible')
                continue
            if record.get('requirements') and no_pip:
                reqs = sorted({str(s) for s in record['requirements'] if isinstance(s, str)})
                invalid = [str(s) for s in record['requirements'] if not isinstance(s, str)]
                missing = [str(s) for s in invalid] + self._missing_specs(reqs, have=runtime_have)
                if missing:
                    record['load_status'] = 'incompatible'
                    record.pop('deps_error', None)
                    record.pop('error', None)
                    self._persist_status(plugin_id, 'incompatible')
                    logger.warning(
                        'Skipping plugin %s: requirement(s) not available in this build: %s',
                        plugin_id, missing,
                    )
                    continue
            try:
                with app_obj.app_context():
                    ctx = self._build_context(plugin_id, role)
                    record['menu_items'] = ctx.menu_items
                    record['settings_endpoint'] = ctx.settings_endpoint
                    record['cron_tasks'] = {**(ctx.tasks or {}), **(ctx.cron_tasks or {})}
                    record['onnx_providers'] = ctx.onnx_providers
                    record['analysis_providers'] = ctx.analysis_providers
                    record['song_analyzed_hooks'] = ctx.song_analyzed_hooks
                    if role == 'web' and flask_app is not None and ctx.blueprint is not None:
                        if ctx.blueprint.name != plugin_id:
                            logger.warning(
                                'Plugin %s names its Blueprint %r; the convention is to name it '
                                'after the plugin id, otherwise it can collide with another plugin',
                                plugin_id, ctx.blueprint.name,
                            )
                        if ctx.blueprint.name in flask_app.blueprints:
                            raise ValueError(
                                f'blueprint name "{ctx.blueprint.name}" is already registered by '
                                'another plugin or by the app; rename the Blueprint (use your plugin id)'
                            )
                        flask_app.register_blueprint(ctx.blueprint, url_prefix=f'/plugins/{plugin_id}')
                        if not record['settings_endpoint']:
                            candidate = f'{ctx.blueprint.name}.settings'
                            if candidate in flask_app.view_functions:
                                record['settings_endpoint'] = candidate
                    if role == 'web' and flask_app is not None:
                        self._warn_unknown_menu_endpoints(record['menu_items'], flask_app, plugin_id)
                    if role == 'web':
                        self._run_hooks(ctx.flask_start, plugin_id, 'flask_start')
                    elif role == 'worker':
                        self._run_hooks(ctx.worker_start, plugin_id, 'worker_start')
                deps_error = record.get('deps_error')
                if deps_error:
                    record['load_status'] = 'deps_failed'
                    record['error'] = deps_error
                    self._persist_status(plugin_id, 'deps_failed', error=deps_error)
                else:
                    record['load_status'] = 'ok'
                    record['error'] = None
                    self._persist_status(plugin_id, 'ok')
            except Exception as exc:
                logger.exception('Failed to load plugin %s', plugin_id)
                record['load_status'] = 'error'
                record['error'] = str(exc)
                self._persist_status(plugin_id, 'error', error=str(exc))
        self._boot_snapshot = {
            pid: (rec.get('checksum'), bool(rec.get('enabled')))
            for pid, rec in self.records.items()
        }

    def _run_hooks(self, hooks, plugin_id, label):
        for hook in hooks or []:
            try:
                hook()
            except Exception:
                logger.exception('Plugin %s %s hook failed', plugin_id, label)

    def _warn_unknown_menu_endpoints(self, menu_items, flask_app, plugin_id):
        for entry in menu_items or []:
            endpoint = entry.get('endpoint')
            if endpoint not in flask_app.view_functions:
                logger.warning(
                    'Plugin %s menu item "%s" points at endpoint %r which is not registered; '
                    'the link stays hidden until the endpoint resolves',
                    plugin_id, entry.get('label'), endpoint,
                )

    def install_package(self, package_bytes, manifest, source_url, source_repo=None,
                        expected_checksum=None, on_registered=None):
        max_bytes = config.PLUGIN_MAX_DOWNLOAD_MB * 1024 * 1024
        if len(package_bytes) > max_bytes:
            raise ValueError(f'Plugin package exceeds {config.PLUGIN_MAX_DOWNLOAD_MB} MB limit')
        checksum = hashlib.md5(package_bytes, usedforsecurity=False).hexdigest()
        if expected_checksum and checksum.lower() != str(expected_checksum).lower():
            raise ValueError('Plugin package checksum mismatch')
        try:
            with zipfile.ZipFile(io.BytesIO(package_bytes)) as zf:
                _validate_zip_safe(zf)
        except zipfile.BadZipFile as exc:
            raise ValueError('Invalid plugin package: not a valid zip archive') from exc
        manifest = manifest or {}
        plugin_id = manifest.get('id')
        if not valid_plugin_id(plugin_id):
            raise ValueError('Invalid or missing plugin id (expected ^[a-z][a-z0-9_]{1,63}$)')
        if not version_ge(config.APP_VERSION, manifest.get('min_core_version')):
            raise ValueError(
                f"Plugin requires core >= {manifest.get('min_core_version')} (current {config.APP_VERSION})"
            )
        requirements = manifest.get('requirements') or []
        for spec in requirements:
            if not _valid_requirement(spec):
                raise ValueError(f'Invalid or unsafe plugin requirement: {spec!r}')
        previous_cron_tasks = None
        try:
            existing = database.get_plugin(plugin_id)
            if existing:
                previous_cron_tasks = (existing.get('manifest') or {}).get('cron_tasks')
        except Exception:
            previous_cron_tasks = None
        database.upsert_plugin(
            plugin_id,
            manifest.get('name') or plugin_id,
            manifest.get('version'),
            manifest,
            source_url,
            checksum,
            requirements,
            source_repo,
        )
        if previous_cron_tasks:
            try:
                database.set_plugin_cron_tasks(plugin_id, previous_cron_tasks)
            except Exception:
                logger.exception('Failed to carry over cron task declarations for plugin %s', plugin_id)
        self.setup_namespace()
        self._purge_modules(plugin_id)
        self._materialize_one(plugin_id, checksum, package_bytes)
        if on_registered:
            try:
                on_registered(plugin_id)
            except Exception:
                logger.exception('Plugin %s on_registered callback failed', plugin_id)
        deps_ok = self._install_specs(requirements, [plugin_id])
        deps_error = None
        pip_possible = config.PLUGIN_ALLOW_PIP and not getattr(sys, 'frozen', False)
        existing_record = self.records.get(plugin_id)
        if not deps_ok:
            if pip_possible:
                deps_error = self.last_pip_error or 'dependency install failed; check the container logs'
            else:
                reqs = sorted({str(s) for s in (requirements or []) if isinstance(s, str)})
                invalid = [str(s) for s in (requirements or []) if not isinstance(s, str)]
                missing = invalid + self._missing_specs(
                    reqs,
                    have=self._installed_dist_versions(include_environment=True),
                )
                deps_error = (
                    'unsatisfied requirement(s) in a build without pip installs: '
                    + ', '.join(missing or reqs)
                )
            status = 'deps_failed' if pip_possible else 'incompatible'
            if existing_record is not None:
                existing_record['load_status'] = status
                existing_record.pop('error', None)
                if pip_possible:
                    existing_record['deps_error'] = deps_error
                else:
                    existing_record.pop('deps_error', None)
            self._persist_status(plugin_id, status, role='flask', error=deps_error)
        else:
            self._persist_status(plugin_id, None, role='flask', error=None)
            self._clear_incompatible_status(plugin_id, role='flask')
            if existing_record is not None:
                existing_record.pop('deps_error', None)
                existing_record['load_status'] = None
                existing_record['error'] = None
            try:
                connection = database.connect_raw()
                try:
                    database.clear_plugin_deps_failed(plugin_id, connection)
                finally:
                    connection.close()
            except Exception:
                logger.exception('Failed to clear deps_failed status for plugin %s', plugin_id)
        if deps_ok or pip_possible:
            self.run_install_hooks(plugin_id)
        self._runtime_dirty = True
        return manifest, deps_ok, deps_error

    def run_install_hooks(self, plugin_id):
        from flask_app import app

        self.setup_namespace()
        self._purge_modules(plugin_id)
        try:
            ctx = self._build_context(plugin_id, 'install')
        except Exception:
            logger.exception('Plugin %s import failed during install hooks', plugin_id)
            return
        try:
            database.set_plugin_cron_tasks(
                plugin_id, {**(ctx.tasks or {}), **(ctx.cron_tasks or {})}
            )
        except Exception:
            logger.exception('Failed to persist cron task declarations for plugin %s', plugin_id)
        if not ctx.install_hooks:
            return
        with app.app_context():
            db = database.get_db()
            for hook in ctx.install_hooks:
                try:
                    hook(db)
                except Exception:
                    logger.exception('Plugin %s install hook failed', plugin_id)

    def uninstall(self, plugin_id, purge_data=False):
        if not valid_plugin_id(plugin_id):
            raise ValueError('Invalid plugin id')
        database.delete_cron_rows_for_plugin(plugin_id)
        if purge_data:
            database.drop_plugin_data_tables(plugin_id)
        database.delete_plugin(plugin_id)
        plugins_root = os.path.realpath(config.PLUGINS_DIR)
        target = os.path.realpath(os.path.join(plugins_root, plugin_id))
        if target != plugins_root and os.path.commonpath([plugins_root, target]) == plugins_root:
            shutil.rmtree(target, ignore_errors=True)
        self._purge_modules(plugin_id)
        self.records.pop(plugin_id, None)
        self._runtime_dirty = True

    def set_enabled(self, plugin_id, enabled):
        database.set_plugin_enabled(plugin_id, enabled)
        record = self.records.get(plugin_id)
        if record is not None:
            record['enabled'] = bool(enabled)

    def get_cron_task(self, task_type):
        if not task_type or not task_type.startswith('plugin.'):
            return None
        remainder = task_type[len('plugin.'):]
        plugin_id, _, name = remainder.partition('.')
        record = self.records.get(plugin_id)
        if not record or not record.get('enabled'):
            return None
        task = record.get('cron_tasks', {}).get(name)
        if task:
            return task
        persisted = (record.get('manifest') or {}).get('cron_tasks') or {}
        task = persisted.get(name)
        return task if isinstance(task, dict) and task.get('dotted') else None

    def available_cron_tasks(self):
        items = []
        for plugin_id, record in self.records.items():
            if not record.get('enabled'):
                continue
            loaded = record.get('cron_tasks') or {}
            names = set(loaded)
            persisted = (record.get('manifest') or {}).get('cron_tasks') or {}
            names.update(
                name for name, task in persisted.items()
                if isinstance(task, dict) and task.get('dotted')
            )
            for name in sorted(names):
                item = {
                    'task_type': f'plugin.{plugin_id}.{name}',
                    'plugin': plugin_id,
                    'plugin_name': record.get('name') or plugin_id,
                    'task': name,
                }
                description = _cron_task_description(loaded, persisted, name)
                if description:
                    item['description'] = description
                items.append(item)
        return sorted(items, key=lambda e: e['task_type'])

    def get_settings_endpoint(self, plugin_id):
        record = self.records.get(plugin_id)
        return record.get('settings_endpoint') if record else None

    def settings_endpoints(self):
        return {
            record['settings_endpoint']
            for record in self.records.values()
            if record.get('settings_endpoint')
        }

    def get_onnx_providers(self):
        providers = []
        for record in self.records.values():
            if record.get('load_status') in _LOADED_STATUSES:
                providers.extend(record.get('onnx_providers', []))
        return providers

    def get_analysis_provider(self, component):
        if component in self._analysis_provider_cache:
            return self._analysis_provider_cache[component]
        owners = [
            plugin_id for plugin_id, record in self.records.items()
            if record.get('load_status') in _LOADED_STATUSES
            and record.get('analysis_providers', {}).get(component) is not None
        ]
        if len(owners) > 1:
            logger.warning(
                'Plugins %s all provide the analysis component %r; trying them in that order',
                ', '.join(owners), component,
            )
        for plugin_id in owners:
            entry = _analysis_provider_entry(
                self.records[plugin_id]['analysis_providers'][component]
            )
            try:
                factory = entry['factory']
                provider = factory() if callable(factory) else factory
            except Exception:
                logger.exception(
                    'Plugin %s: its analysis provider for %r failed to resolve; '
                    'falling back to the next provider or the built-in one',
                    plugin_id, component,
                )
                continue
            if provider is None:
                logger.warning(
                    'Plugin %s: its analysis provider factory for %r returned None; '
                    'falling back to the next provider or the built-in one',
                    plugin_id, component,
                )
                continue
            self._analysis_provider_owners[component] = plugin_id
            if len(owners) > 1:
                logger.warning(
                    'Plugin %s: its analysis provider for %r is the one in use',
                    plugin_id, component,
                )
            if entry['cache']:
                self._analysis_provider_cache[component] = provider
            return provider
        self._analysis_provider_owners.pop(component, None)
        return None

    def analysis_provider_owner(self, component):
        return self._analysis_provider_owners.get(component)

    def song_analyzed_hooks(self):
        hooks = []
        for record in self.records.values():
            if record.get('load_status') in _LOADED_STATUSES:
                hooks.extend(record.get('song_analyzed_hooks', []))
        return hooks

    def run_song_analyzed(self, payload):
        for hook in self.song_analyzed_hooks():
            try:
                hook(payload)
            except Exception:
                logger.exception('Plugin song-analyzed hook %s failed', getattr(hook, '__module__', '?'))

    def menu_items(self):
        items = []
        for record in self.records.values():
            if record.get('load_status') not in _LOADED_STATUSES:
                continue
            settings_ep = record.get('settings_endpoint')
            for entry in record.get('menu_items', []):
                if settings_ep and entry.get('endpoint') == settings_ep:
                    continue
                items.append(entry)
        return items

    def registry(self):
        summary = []
        for plugin_id, record in self.records.items():
            summary.append({
                'id': plugin_id,
                'name': record.get('name'),
                'version': record.get('version'),
                'enabled': bool(record.get('enabled')),
                'load_status': record.get('load_status'),
                'error': record.get('error'),
            })
        return summary

    def restart_pending(self, db_plugins):
        if self._boot_snapshot is None:
            return None
        if self._runtime_dirty:
            return True
        current = {
            p['id']: (p.get('checksum'), bool(p.get('enabled')))
            for p in db_plugins
        }
        return current != self._boot_snapshot


plugin_manager = PluginManager()


def run_plugin_task(dotted, *args, server_scope=None, **kwargs):
    from flask_app import app
    import taskqueue
    from taskqueue import TaskFailed
    from tasks.task_run import cancel_guard

    kwargs.pop('task_claim_required', None)
    plugin_manager.setup_namespace()
    module_path, _, fn_name = dotted.rpartition('.')
    task_id = taskqueue.current_task_id()
    with app.app_context(), cancel_guard(task_id) as cancel:
        cancel(force=True)
        try:
            module = importlib.import_module(module_path)
        except ModuleNotFoundError:
            recovery = PluginManager()
            recovery.setup_namespace()
            recovery.sync(role=None)
            recovery.ensure_requirements(role=None)
            importlib.invalidate_caches()
            try:
                module = importlib.import_module(module_path)
            except ModuleNotFoundError as exc:
                raise TaskFailed(
                    f"plugin module {module_path} is not installed on this worker even "
                    "after a re-sync; no retry can change that"
                ) from exc
        try:
            func = getattr(module, fn_name)
        except AttributeError as exc:
            raise TaskFailed(
                f"plugin module {module_path} has no function {fn_name}; no retry "
                "can change that"
            ) from exc
        result = _run_per_server(
            func, server_scope, args, kwargs, cancel=cancel, task_id=task_id,
        )
        summary = dict(result) if isinstance(result, dict) else {}
        summary.setdefault('message', 'Plugin task completed successfully.')
        return summary


def _run_per_server(func, server_scope, args, kwargs, cancel=None, task_id=None):
    from tasks.recovery import row_heartbeat, slow_step_budget_minutes
    from tasks.task_run import for_each_server_in_scope

    budget = slow_step_budget_minutes(config.QUEUE_WEDGED_MAIN_TASK_MINUTES)

    def step(_server, name):
        if has_app_context() and g.get('db') is not None:
            g.db.commit()
        with row_heartbeat(
            task_id,
            f"the plugin function on {name}, one call that writes no row until it "
            "returns",
            stop_after_minutes=budget,
        ):
            return func(*args, **kwargs)

    if not server_scope:
        return step(None, 'default server')
    servers, results, failed = for_each_server_in_scope(server_scope, step, cancel=cancel)
    if failed and not results:
        raise RuntimeError('Plugin task failed on every server: ' + ', '.join(failed))
    if failed:
        logger.warning(
            'Plugin task completed on %d/%d servers; it failed on %s',
            len(results), len(servers), ', '.join(failed),
        )
    return results[0] if len(results) == 1 else results


_presync_lock = threading.Lock()


def _wait_for_db():
    deadline = time.monotonic() + config.PLUGIN_BOOT_DB_WAIT_SECONDS
    attempt = 0
    while True:
        attempt += 1
        try:
            database.connect_raw().close()
            if attempt > 1:
                logger.info('Database is ready; loading plugins')
            return
        except Exception:
            if time.monotonic() >= deadline:
                raise
            if attempt == 1:
                logger.warning(
                    'Database not ready yet; waiting up to %ss before loading plugins',
                    config.PLUGIN_BOOT_DB_WAIT_SECONDS,
                )
            time.sleep(config.PLUGIN_BOOT_DB_WAIT_INTERVAL)


def boot(role, flask_app=None):
    if not plugin_manager.enabled():
        return
    try:
        _wait_for_db()
        database.ensure_plugins_table()
        plugin_manager.setup_namespace()
        plugin_manager.sync(role=role)
        plugin_manager.ensure_requirements(role=role)
        plugin_manager.load(role, flask_app=flask_app)
    except Exception:
        logger.exception('Plugin subsystem boot failed; continuing without plugins')


def worker_presync():
    if not plugin_manager.enabled():
        return
    with _presync_lock:
        try:
            _wait_for_db()
            database.ensure_plugins_table()
            plugin_manager.setup_namespace()
            plugin_manager.sync(role='worker')
            plugin_manager.ensure_requirements(role='worker')
            worker_plugins = sorted(
                pid for pid, record in plugin_manager.records.items()
                if record['enabled'] and plugin_manager._runs_here(record, 'worker')
            )
            if worker_plugins:
                logger.info('Worker plugins ready (code + dependencies): %s', ', '.join(worker_plugins))
            else:
                logger.info('No installed plugin targets this worker; nothing to install here')
        except Exception:
            logger.exception('Plugin pre-sync on worker failed; continuing')
