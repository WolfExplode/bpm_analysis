# -*- mode: python ; coding: utf-8 -*-
# Build:  pyinstaller packaging/BPM_Analyzer.spec --noconfirm   (from the repo root)
# Output: dist/BPM_Analyzer.exe
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).parent
ENGINE = ROOT / "pcg" / "engine"

# The engine reads its own sources at runtime (code fingerprint, config.py via runpy),
# so ship the .py files beside the compiled modules, plus the trained models.
datas = []
for p in ENGINE.rglob("*"):
    if p.suffix in (".py", ".npz") and "__pycache__" not in p.parts:
        datas.append((str(p), str(p.parent.relative_to(ROOT))))

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=collect_submodules("pcg"),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "plotly", "torch", "IPython", "PyQt5", "PyQt6", "pytest"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="BPM_Analyzer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
)
