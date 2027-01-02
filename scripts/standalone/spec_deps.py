# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Standalone build metadata collection helpers.

Collects the distribution metadata closure for the requirements file of one
standalone target, keeping only distributions whose modules were actually
collected by PyInstaller.

Main Features:
* Parses recursively included requirements files with markers applied.
* Walks installed distribution requirements to collect transitive metadata.
* Skips build-only, excluded, unbundled, and container-only distributions.
"""

import importlib.machinery
import importlib.metadata
import os

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

BUILD_ONLY_DISTS = {
    'pip',
    'setuptools',
    'wheel',
    'pyinstaller',
    'pyinstaller-hooks-contrib',
}

CONTAINER_ONLY_DISTS = {
    'gunicorn',
}


def requirement_names(path):
    names = []
    base = os.path.dirname(path)
    with open(path, encoding='utf-8') as handle:
        for raw in handle:
            line = raw.split('#', 1)[0].strip()
            if not line:
                continue
            if line.startswith('-r ') or line.startswith('--requirement '):
                names.extend(requirement_names(os.path.join(base, line.split(None, 1)[1].strip())))
                continue
            if line.startswith('-r') and len(line) > 2:
                names.extend(requirement_names(os.path.join(base, line[2:].strip())))
                continue
            if line.startswith('--requirement='):
                names.extend(requirement_names(os.path.join(base, line.split('=', 1)[1].strip())))
                continue
            if line.startswith('-'):
                continue
            try:
                requirement = Requirement(line)
            except Exception:
                continue
            try:
                if requirement.marker is not None and not requirement.marker.evaluate():
                    continue
            except Exception:
                continue
            names.append(canonicalize_name(requirement.name))
    return names


def installed_distributions():
    installed = {}
    for dist in importlib.metadata.distributions():
        try:
            name = dist.metadata['Name'] if dist.metadata else None
        except Exception:
            name = None
        if name:
            installed.setdefault(canonicalize_name(name), dist)
    return installed


def _module_from_path(parts, allow_extension):
    if not parts or any(part in ('', '.', '..') for part in parts):
        return None
    if parts[0].endswith(('.dist-info', '.data', '.egg-info')):
        return None
    if '__pycache__' in parts:
        return None
    filename = parts[-1]
    if filename.endswith('.py'):
        stem = filename[:-3]
    elif filename.endswith('.pyc'):
        stem = filename[:-4].split('.', 1)[0]
    elif allow_extension:
        stem = None
        for suffix in sorted(importlib.machinery.EXTENSION_SUFFIXES, key=len, reverse=True):
            if filename.endswith(suffix):
                stem = filename[:-len(suffix)]
                break
        if stem is None:
            return None
    else:
        return None
    if not stem:
        return None
    if stem == '__init__':
        return '.'.join(parts[:-1]) if len(parts) > 1 else None
    return '.'.join((*parts[:-1], stem))


def _distribution_modules(dist):
    modules = set()
    for file in getattr(dist, 'files', None) or []:
        try:
            parts = tuple(str(part) for part in file.parts)
        except AttributeError:
            parts = tuple(str(file).replace('\\', '/').split('/'))
        module = _module_from_path(parts, allow_extension=True)
        if module:
            modules.add(module)
    if not modules:
        try:
            text = dist.read_text('top_level.txt') or ''
        except Exception:
            text = ''
        modules.update(line.strip() for line in text.splitlines() if line.strip())
    if not modules:
        try:
            name = dist.metadata['Name']
        except Exception:
            name = None
        if name:
            modules.add(canonicalize_name(name).replace('-', '_'))
    return modules


def collected_modules(pure=(), binaries=(), datas=()):
    modules = set()
    for entry in pure:
        name = entry[0] if entry else None
        if isinstance(name, str) and name:
            modules.add(name.replace('\\', '/').replace('/', '.'))
    for dest, _src, typecode in binaries:
        if typecode != 'EXTENSION':
            continue
        module = _module_from_path(
            tuple(str(dest).replace('\\', '/').split('/')),
            allow_extension=True,
        )
        if module:
            modules.add(module)
    for dest, _src, _typecode in datas:
        module = _module_from_path(
            tuple(str(dest).replace('\\', '/').split('/')),
            allow_extension=False,
        )
        if module:
            modules.add(module)
    return modules


def _module_prefixes(modules):
    prefixes = set()
    for module in modules:
        parts = str(module).split('.')
        for index in range(1, len(parts) + 1):
            prefixes.add('.'.join(parts[:index]))
    return prefixes


def runtime_distributions(requirements_path, collected_modules, excludes=(), installed=None):
    installed = installed if installed is not None else installed_distributions()
    excluded = {canonicalize_name(name) for name in excludes}
    excluded.update(BUILD_ONLY_DISTS)
    excluded.update(CONTAINER_ONLY_DISTS)
    present = _module_prefixes(collected_modules)
    pending = list(requirement_names(requirements_path))
    runtime = []
    seen = set()
    while pending:
        key = canonicalize_name(pending.pop())
        if key in seen or key in excluded:
            continue
        dist = installed.get(key)
        if dist is None:
            continue
        seen.add(key)
        if any(module in present for module in _distribution_modules(dist)):
            runtime.append(dist)
        try:
            requires = dist.requires or []
        except Exception:
            requires = []
        for requirement_text in requires:
            try:
                requirement = Requirement(requirement_text)
            except Exception:
                continue
            try:
                if requirement.marker is not None and not requirement.marker.evaluate():
                    continue
            except Exception:
                continue
            pending.append(canonicalize_name(requirement.name))
    return sorted(runtime, key=lambda dist: canonicalize_name(dist.metadata['Name']))


def metadata_datas(requirements_path, collected_modules, excludes=(), installed=None):
    from PyInstaller.utils.hooks import copy_metadata

    entries = []
    seen_destinations = set()
    for dist in runtime_distributions(
        requirements_path, collected_modules, excludes=excludes, installed=installed
    ):
        metadata = copy_metadata(dist.metadata['Name'])
        for src, dst in metadata:
            if dst in seen_destinations:
                continue
            seen_destinations.add(dst)
            entries.append((src, dst))
    return entries
