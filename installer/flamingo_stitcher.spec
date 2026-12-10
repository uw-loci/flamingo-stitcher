# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the standalone Flamingo Stitcher GUI (Windows and Linux).

Build (from the repo root):
    pyinstaller installer/flamingo_stitcher.spec

Produces a one-folder bundle at ``dist/FlamingoStitcher/`` containing
``FlamingoStitcher.exe`` (Windows) or ``FlamingoStitcher`` (Linux). On Windows
the Inno Setup script (installer/installer.iss) wraps that folder into an
installer; on Linux installer/linux/build_tarball.sh packs it into a tarball.

napari/vispy/matplotlib are deliberately EXCLUDED — the GUI does not need them
(the optional background-zero preview is disabled when napari is absent).
"""

import os
import importlib.metadata

from PyInstaller.utils.hooks import collect_all, collect_data_files

# PyInstaller resolves relative paths in a spec relative to the spec's own
# directory (SPECPATH), NOT the invocation CWD. Anchor everything on the repo
# root (the parent of installer/) so paths work regardless of where the build
# is launched from.
ROOT = os.path.dirname(os.path.abspath(SPECPATH))

datas = []
binaries = []
hiddenimports = []

# The scientific stack ships data files, compiled extensions, and lazily
# imported submodules that PyInstaller's static analysis misses. collect_all
# pulls submodules + data + dylibs for each.
collect_pkgs = [
    "dask",
    "zarr",
    "numcodecs",
    "ngff_zarr",
    "multiview_stitcher",
    "tifffile",
    "scipy",
    "skimage",          # pulled in by multiview-stitcher / dask-image
    "dask_image",
    "xarray",
    "spatial_image",
    "multiscale_spatial_image",
    # ngff-zarr / multiscale-spatial-image generate image pyramids via
    # itkwasm-downsample, which runs a WebAssembly module through the wasmtime
    # runtime. wasmtime ships a native `_wasmtime.dll` (under
    # wasmtime/<platform>/) and the itkwasm-*-wasi packages ship `.wasi`/`.wasm`
    # payloads — all loaded by explicit path at runtime, so PyInstaller's static
    # analysis misses them unless we collect the packages wholesale. Without this
    # a stitch dies at the registration step with
    #   "Failed to load dynlib/dll '...\\wasmtime\\win32-x86_64\\_wasmtime.dll'".
    "wasmtime",
    "itkwasm",
    # certifi ships cacert.pem; the GUI updater's HTTPS call to api.github.com
    # needs it because the frozen build has no system CA store.
    "certifi",
    # multiview-stitcher's registration.py unconditionally imports vis_utils,
    # which imports matplotlib (+ mpl_toolkits) at module load. Excluding
    # matplotlib therefore makes `import multiview_stitcher.registration` raise
    # ImportError and breaks every stitch at Step 3. collect_all pulls in its
    # mpl-data (fonts/styles) too. We never plot — it's an import-time dep only.
    "matplotlib",
    # multiview-stitcher's global optimization (param_resolution) imports pandas,
    # but pandas is only imported inside the lazily-loaded registration path, so
    # PyInstaller's static analysis misses it. Without collect_all, registration
    # dies mid-run with "Missing optional dependency 'pandas'" and the stitch
    # silently falls back to metadata-only positions. (Same class of bug as the
    # matplotlib/wasmtime entries above.)
    "pandas",
    # Destriping uses the VENDORED pystripe stripe filter (_pystripe_core), which
    # needs only numpy/scipy/pywt/scikit-image — no more dcimg/imageio/tqdm/the
    # full pystripe package (whose lazy imports kept failing to bundle and greyed
    # out the Destripe checkbox in v0.9.3/0.9.4). pywt has compiled C extensions
    # that a plain lazy import misses, so collect it explicitly. scipy + skimage
    # are already collected above.
    "pywt",
]
# Pull in every installed itkwasm* pipeline package (itkwasm-downsample,
# itkwasm-downsample-wasi, etc.) so their wasm payloads ship too.
for dist in importlib.metadata.distributions():
    dist_name = (dist.metadata["Name"] or "").replace("-", "_").lower()
    if dist_name.startswith("itkwasm") and dist_name not in collect_pkgs:
        collect_pkgs.append(dist_name)

for pkg in collect_pkgs:
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception as exc:  # a missing optional pkg should not break the build
        print(f"[spec] collect_all({pkg!r}) skipped: {exc}")

# wasmtime loads its native library by path from wasmtime/<platform>/. On Linux
# collect_all does not pick up that .so (the Windows .dll does come through), and
# a Linux build then fails every stitch at the pyramid step. Copy whatever native
# library the installed wasmtime ships, keeping its folder.
try:
    import wasmtime as _wasmtime

    _wt_root = os.path.dirname(_wasmtime.__file__)
    for _dirpath, _dirs, _files in os.walk(_wt_root):
        for _f in _files:
            if _f.endswith((".so", ".dll", ".dylib")):
                _rel = os.path.relpath(_dirpath, os.path.dirname(_wt_root))
                binaries.append((os.path.join(_dirpath, _f), _rel))
except ImportError:
    print("[spec] wasmtime not installed: pyramid generation will fail in this build")

# Bundle the vendored config YAMLs so config_loader finds them at runtime,
# plus the pixi manifest for the one-click flat-field environment.
datas += collect_data_files(
    "flamingo_stitcher", includes=["configs/*.yaml", "docs/*.md", "preprocessing/*.toml"]
)
# App icon + legacy preprocessing scripts + the standalone worker source.
# isolated_worker.py is shipped as a data file (not just bundled bytecode) so
# preprocessing_env can stage it into the pixi env and run it by path.
datas += [
    (os.path.join(ROOT, "src/flamingo_stitcher/gui/flamingo_icon.png"), "flamingo_stitcher/gui"),
    (os.path.join(ROOT, "src/flamingo_stitcher/gui/working_flamingos.gif"), "flamingo_stitcher/gui"),
    (os.path.join(ROOT, "src/flamingo_stitcher/isolated_worker.py"), "flamingo_stitcher"),
    (os.path.join(ROOT, "scripts/create_preprocessing_env.bat"), "scripts"),
    (os.path.join(ROOT, "scripts/create_preprocessing_env.sh"), "scripts"),
]

# PyImarisWriter (optional, Windows-only) — include if installed.
try:
    d, b, h = collect_all("PyImarisWriter")
    datas += d
    binaries += b
    hiddenimports += h
except Exception:
    pass

a = Analysis(
    [os.path.join(ROOT, "installer", "launcher.py")],
    pathex=[os.path.join(ROOT, "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        "napari",
        "vispy",
        # NOTE: matplotlib is NOT excluded — multiview-stitcher imports it at
        # module load (registration.py -> vis_utils). It is collected above.
        "IPython",
        "tkinter",
        "pytest",
        "pyqtgraph",
        "notebook",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

# Bootloader splash screen — the C bootloader shows this the instant the exe
# launches, BEFORE any Python imports run, so the user gets immediate feedback
# during the ~10-15 s heavy-import startup (numpy/scipy/dask/multiview-stitcher
# /skimage/matplotlib/wasmtime). It is closed from app.main() once the window
# is up, via the runtime `pyi_splash` module. The Tcl/Tk the splash needs is
# bundled automatically by PyInstaller and is independent of the excluded
# Python `tkinter` module.
# The splash needs Tcl/Tk from the build Python. The release runners have it; a
# Python built without tkinter builds without the splash instead of failing.
try:
    import tkinter  # noqa: F401
    _have_tk = True
except ImportError:
    _have_tk = False
    print("[spec] tkinter not available: building without the startup splash")

splash = None if not _have_tk else Splash(
    os.path.join(ROOT, "src/flamingo_stitcher/gui/splash.png"),
    binaries=a.binaries,
    datas=a.datas,
    text_pos=(20, 272),
    text_size=9,
    text_color="#aab0c0",
    text_default="Starting...",
    always_on_top=True,
)

exe = EXE(
    pyz,
    a.scripts,
    *([splash] if splash else []),  # in one-folder mode its binaries go in COLLECT
    [],
    exclude_binaries=True,
    name="FlamingoStitcher",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # GUI app — no console window
    icon=os.path.join(ROOT, "src/flamingo_stitcher/gui/flamingo_icon.ico") if os.name == "nt" else None,
)

coll = COLLECT(
    exe,
    *([splash.binaries] if splash else []),
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="FlamingoStitcher",
)
