# -*- python -*-
"""PyInstaller spec for the dettato app - one-dir, never one-file.

One-dir because a one-file bundle unpacks torch plus ~110 MB of weights into /tmp at every start.

    pyinstaller packaging/dettato.spec                  -> packaging/dist/dettato/dettato      (console: CLI + window)

On Linux that one file is enough: launched without arguments it opens the window, and a launcher does not show a
terminal. Windows wants a console-free twin for double-clicking (build.ps1 makes it with DETTATO_CONSOLE=0 and puts
the .exe next to the first one, so the ``_internal`` folder is shared). Run the build on the platform you want to
ship for (Linux builds Linux, Windows builds Windows).

The weights are not needed to build: the app downloads them on first start. If ``packaging/weights/`` exists
(build.sh --offline / build.ps1 -Offline), the four model repos ride along and dettato.hub finds them offline.

The build environment must hold a CPU-only torch (pip install torch --index-url
https://download.pytorch.org/whl/cpu): a ROCm torch from the build machine would never run on the target.
With DETTATO_GPU=cuda (build.sh --gpu, build.ps1 -Gpu) this same spec builds the NVIDIA variant instead: the CUDA
torch plus its cuDNN/cuBLAS runtime stay inside the bundle, so any machine with an NVIDIA GPU and a current driver
picks cuda by itself and everything else still runs on CPU. ROCm is never bundled either way.
"""
import importlib.util
import os
from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

ROOT = Path(SPEC).resolve().parent.parent            # the repository root; SPEC is this file's folder
PKG = ROOT / "packaging"

name = os.environ.get("DETTATO_NAME", "dettato")
console = os.environ.get("DETTATO_CONSOLE", "1") == "1"
gpu_cuda = os.environ.get("DETTATO_GPU", "") == "cuda"     # --gpu builds keep the NVIDIA runtime, CPU builds drop it
icon = PKG / "icon.ico"

# what torch and huggingface_hub read at run time: their own package data and their version numbers
datas = copy_metadata("huggingface_hub") + collect_data_files("pretty_midi")   # pretty_midi: its instrument tables
weights = PKG / "weights"
if weights.is_dir():
    datas.append((str(weights), "weights"))          # bundled weights: dettato.hub.bundled_dir() finds these

# Wine cannot import Qt6Core (Windows' system icuuc.dll is absent), so PyInstaller's introspective Qt hooks skip
# the platform plugins there. They are mandatory on native Windows, not optional decoration; collect them explicitly.
plugin_binaries = []
if sys.platform == "win32":
    pyside_spec = importlib.util.find_spec("PySide6")
    if pyside_spec is None or pyside_spec.origin is None:
        raise RuntimeError("PySide6 package not found for Windows plugin collection")
    pyside_dir = Path(pyside_spec.origin).resolve().parent
    for relative in ("platforms/qwindows.dll", "platforms/qminimal.dll", "platforms/qoffscreen.dll",
                     "styles/qmodernwindowsstyle.dll"):
        source = pyside_dir / "plugins" / relative
        if not source.is_file():
            raise RuntimeError(f"required Qt plugin missing from PySide6: {source}")
        plugin_binaries.append((str(source), str(Path("PySide6/plugins") / Path(relative).parent)))

hiddenimports = [
    "dettato.cli", "dettato.gui", "dettato.hub", "dettato.pipeline", "dettato.tuning",
    "dettato.transcriber", "dettato.evidence", "dettato.grouper", "dettato.drums",
]

excludes = [
    # Qt parts dettato never touches - without these the bundle carries Qml, Quick and a whole browser engine
    "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQuickWidgets",
    "PySide6.QtQuickControls2", "PySide6.QtNetwork", "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets", "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtSql",
    "PySide6.QtTest", "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets", "PySide6.QtSvg", "PySide6.QtSvgWidgets", "PySide6.QtDesigner",
    "PySide6.QtHelp", "PySide6.QtPrintSupport", "PySide6.QtTextToSpeech", "PySide6.QtRemoteObjects",
    "PySide6.QtSerialPort", "PySide6.QtSerialBus", "PySide6.QtPositioning", "PySide6.QtLocation",
    "PySide6.QtSensors", "PySide6.QtNfc", "PySide6.QtBluetooth", "PySide6.QtScxml", "PySide6.Qt3DCore",
    "PySide6.Qt3DRender", "PySide6.Qt3DInput", "PySide6.Qt3DLogic", "PySide6.Qt3DAnimation",
    "PySide6.QtGraphs", "PySide6.QtHttpServer", "PySide6.QtWebChannel", "PySide6.QtWebSockets",
    # torch's optional corners. ``torch.distributed`` has to stay: ``torch.utils.data`` imports it at import time,
    # so dropping it drops the whole app. What goes are the parts nothing here touches.
    "torch.utils.tensorboard", "torch.utils.bottleneck", "torch.utils.mobile_optimizer",
    # torch.compile machinery only; dettato never compiles, triton's package data is ~500 MB of kernel blobs
    "triton",
    "matplotlib", "PIL", "pandas", "tkinter", "lib2to3",
]

a = Analysis(
    [str(PKG / "entry.py")],
    pathex=[str(ROOT / "src")],
    binaries=plugin_binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)


def _drop(entries, needles, keep=()):
    """Throw away collected files the app never needs; entries are ``(destination, source, kind)`` tuples."""
    out = []
    for e in entries:
        dest = str(e[0]).replace("\\", "/").casefold()
        if any(k.casefold() in dest for k in keep) or not any(n.casefold() in dest for n in needles):
            out.append(e)
    return out


# What the hooks gather but dettato never loads: torch's ~160 MB of test fixtures and helper binaries, the ROCm runtime
# that torch/cuda/_utils.py probes with ctypes (this build machine happens to have one - a CPU-only bundle has no use
# for it, and a target without ROCm could not load it either), and Qt's Qml/Quick/Multimedia/ffmpeg libraries, which the
# Qt hook hands over although the window paints with QPainter alone. ``torch/bin`` goes except for its shm manager:
# ``import torch`` refuses to run without it.
leftovers = ("torch/test/", "torch/bin/", "torch/include/", "torch/share/", "torchgen/",
             "PySide6/Qt/qml/", "PySide6/Qt/samples/", "PySide6/include/", "PySide6/typesystems/")
keep_one = () if sys.platform == "win32" else ("torch/bin/torch_shm_manager",)
junk_libs = ("amdhip64", "libhiprtc", "hsa-runtime", "librocblas", "librocprofiler", "librocp", "amd_comgr",
             "Qt6Quick", "Qt6Qml", "Qt6Pdf", "Qt6Multimedia", "Qt6WebEngine", "Qt6Designer",
             "Qt6ShaderTools", "avcodec", "avformat", "avutil", "swresample", "swscale", "libopus")
if not gpu_cuda:
    # the CPU-only torch wheel never uses them; a leftover from a CUDA/ROCm build machine must not sneak in
    junk_libs += ("cudnn", "torch_cuda")
a.datas = _drop(a.datas, leftovers, keep_one)
a.binaries = _drop(a.binaries, leftovers + junk_libs, keep_one)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,                                  # onedir: the binaries live in _internal, next to the exe
    name=name,
    debug=False,
    strip=False,
    upx=False,
    console=console,                                   # False: double-click without a black console window
    icon=str(icon) if icon.is_file() else None,
)

coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name=name)
