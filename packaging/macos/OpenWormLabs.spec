# PyInstaller recipe for OpenWormLabs.app. Run packaging/macos/build.sh rather than this file directly.
import tomllib
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
READS = "OpenWormLabs reads the videos in the folder you choose. It never changes them."

a = Analysis(
    [str(ROOT / "packaging" / "macos" / "main.py")],
    pathex=[str(ROOT / "src")],
    datas=[(str(ROOT / "configs"), "configs"), *collect_data_files("openwormlabs")],
    hiddenimports=collect_submodules("openwormlabs"),  # pipeline stages are imported by name
    excludes=["tkinter", "pytest", "playwright", "IPython", "PyInstaller"],
)
exe = EXE(PYZ(a.pure), a.scripts, [], exclude_binaries=True, name="OpenWormLabs", console=False, argv_emulation=False)
app = BUNDLE(
    COLLECT(exe, a.binaries, a.datas, name="OpenWormLabs"),
    name="OpenWormLabs.app",
    icon=str(ROOT / "build" / "macos" / "OpenWormLabs.icns"),
    bundle_identifier="org.openwormlabs.OpenWormLabs",
    version=VERSION,
    info_plist={
        "CFBundleName": "OpenWormLabs",
        "CFBundleDisplayName": "OpenWormLabs",
        "NSHumanReadableCopyright": "Made by Kingsley Chen",
        "LSMinimumSystemVersion": "14.0",  # the bundled NumPy and SciPy need macOS 14 (checked by build.sh)
        "NSHighResolutionCapable": True,
        "NSDesktopFolderUsageDescription": READS,
        "NSDocumentsFolderUsageDescription": READS,
        "NSDownloadsFolderUsageDescription": READS,
        "NSRemovableVolumesUsageDescription": READS,
        "NSNetworkVolumesUsageDescription": READS,
    },
)
