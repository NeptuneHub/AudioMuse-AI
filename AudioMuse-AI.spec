# -*- mode: python ; coding: utf-8 -*-
import glob
import importlib.util
import os
import platform
import sys

from PyInstaller.building.utils import format_binaries_and_datas
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = SPECPATH
NATIVE = os.path.join(ROOT, "native-build")
sys.path.insert(0, NATIVE)

_cfg_path = os.path.join(ROOT, "scripts", "standalone", "config.py")
_cfg_spec = importlib.util.spec_from_file_location("_amai_build_config", _cfg_path)
_cfg = importlib.util.module_from_spec(_cfg_spec)
_cfg_spec.loader.exec_module(_cfg)

_spec_deps_path = os.path.join(ROOT, "scripts", "standalone", "spec_deps.py")
_spec_deps_spec = importlib.util.spec_from_file_location("_amai_spec_deps", _spec_deps_path)
_spec_deps = importlib.util.module_from_spec(_spec_deps_spec)
_spec_deps_spec.loader.exec_module(_spec_deps)

target = _cfg.resolve_target(os.environ.get("AUDIOMUSE_BUILD_TARGET"))
cfg = _cfg.PLATFORMS[target]
arch = _cfg.normalize_arch(platform.machine(), target)
USE_PGSERVER = _cfg.use_pgserver(cfg["use_pgserver"], arch)

_app_ver = _cfg.read_app_version(ROOT)
if cfg["bundle"]:
    cfg["bundle"]["info_plist"]["CFBundleShortVersionString"] = _app_ver or "0.0.0"

datas = [
    (os.path.join(ROOT, "templates"), "templates"),
    (os.path.join(ROOT, "static"), "static"),
    (os.path.join(ROOT, "model"), "model"),
    (os.path.join(ROOT, "tasks", "vocal_prompts.npz"), "tasks"),
    (os.path.join(ROOT, "mood_centroids_real_080_clap.json"), "."),
    (os.path.join(ROOT, "genre_subgenre.json"), "."),
    (os.path.join(ROOT, "dclap_sae_concepts.json"), "."),
    # The plugins admin page lives in the blueprint's own template folder; without
    # this entry every native build 500s with TemplateNotFound on /plugins.
    (os.path.join(ROOT, "plugin", "templates"), os.path.join("plugin", "templates")),
]
for _src, _dst in cfg["extra_datas"]:
    datas.append((os.path.join(ROOT, _src), _dst))

if USE_PGSERVER:
    try:
        datas += collect_data_files("pgserver")
    except Exception:
        USE_PGSERVER = False
if not USE_PGSERVER:
    datas += [(os.path.join(ROOT, cfg["vendor_dir"], "postgres", arch), "pgsql")]

for _pkg in ("librosa", "soxr", "flasgger", "wn", "langdetect"):
    datas += collect_data_files(_pkg)
datas += collect_data_files("transformers", include_py_files=False)

binaries = [
]
for _pkg in ("av", "psycopg2"):
    binaries += collect_dynamic_libs(_pkg)

# Chromaprint's fpcalc: bundled only if vendored. Absent, the standalone build still
# runs; it just ships without acoustic-fingerprint collection (dedup falls back to the
# MusiCNN embedding + duration exactly as before). See native-build/<os>/vendor/README.
_fpcalc = os.path.join(
    ROOT, cfg["vendor_dir"], "fpcalc", arch,
    "fpcalc.exe" if target == "windows" else "fpcalc",
)
if os.path.exists(_fpcalc):
    binaries.append((_fpcalc, "."))

# numkong's Windows wheel links LLVM's libomp but, unlike its mac/linux wheels, does not bundle it.
if target == "windows":
    _omp = os.path.join(ROOT, cfg["vendor_dir"], "numkong", arch, _cfg.windows_omp_dll(arch))
    if not os.path.exists(_omp):
        raise SystemExit(f"Missing vendored OpenMP runtime: {_omp} "
                         "(see native-build/windows/vendor/README.md).")
    binaries.append((_omp, "numkong"))

if USE_PGSERVER:
    _pg_contrib = os.path.join(ROOT, cfg["vendor_dir"], "pg-contrib", arch)
    _pg_dst = "pgserver/pginstall"
    for _f in glob.glob(os.path.join(_pg_contrib, "extension", "*")):
        datas.append((_f, f"{_pg_dst}/share/postgresql/extension"))
    for _f in glob.glob(os.path.join(_pg_contrib, "tsearch_data", "*")):
        datas.append((_f, f"{_pg_dst}/share/postgresql/tsearch_data"))
    for _f in glob.glob(os.path.join(_pg_contrib, "lib", cfg["pg_contrib_glob"])):
        binaries.append((_f, f"{_pg_dst}/lib/postgresql"))

hiddenimports = [
    "app",
    "taskqueue",
    "taskqueue.worker",
    "taskqueue.maintenance",
    "taskqueue.control",
    "waitress",
    "flasgger",
    "numkong",
    "numkong._numkong",
]
hiddenimports += cfg["extra_hiddenimports"]
for _mod in ("tasks", "lyrics", "sklearn", "joblib", *cfg["collect_submodules"]):
    hiddenimports += collect_submodules(_mod)
hiddenimports = list(dict.fromkeys(hiddenimports))

excludes = list(cfg["excludes_base"])
if not USE_PGSERVER:
    excludes.append("pgserver")
    hiddenimports = [h for h in hiddenimports if not h.startswith("pgserver")]

a = Analysis(
    [os.path.join(ROOT, cfg["launcher"])],
    pathex=[ROOT, NATIVE],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[os.path.join(NATIVE, "macos", "hooks")],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

# Plugin requirements are checked with importlib.metadata in the frozen runtime,
# so copy metadata only for bundled distributions from the requirements closure.
_collected_modules = _spec_deps.collected_modules(a.pure, a.binaries, a.datas)
_datas = _spec_deps.metadata_datas(
    os.path.join(ROOT, "requirements", f"{target}.txt"),
    _collected_modules,
    excludes=excludes,
)
_existing_destinations = {os.path.normcase(dest) for dest, _src, _type in a.datas}
for _dest, _src in sorted(format_binaries_and_datas(_datas)):
    _key = os.path.normcase(_dest)
    if _key in _existing_destinations:
        continue
    _existing_destinations.add(_key)
    a.datas.append((_dest, _src, "DATA"))

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AudioMuse-AI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=cfg["console"],
    **({"icon": os.path.join(ROOT, cfg["exe_icon"])} if cfg["exe_icon"] else {}),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="AudioMuse-AI",
)

if cfg["bundle"]:
    _b = cfg["bundle"]
    app = BUNDLE(
        coll,
        name=_b["name"],
        icon=os.path.join(ROOT, _b["icon"]),
        bundle_identifier=_b["bundle_identifier"],
        info_plist=_b["info_plist"],
    )
