#!/bin/bash
# Build the Mac app and its installer disk image:
#   dist/OpenWormLabs-<version>-mac-<arm64|x86_64>.dmg   (open it, drag OpenWormLabs to Applications)
# Run from anywhere, on a Mac, after the source install in README.md:  packaging/macos/build.sh
# The app is built for this Mac's processor; build on an Intel Mac for an Intel version.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
VERSION=$($PY -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')
DMG="dist/OpenWormLabs-$VERSION-mac-$(uname -m).dmg"
WORK=build/macos

$PY -m pip install -q -r packaging/macos/requirements.txt
rm -rf "$WORK" dist/OpenWormLabs dist/OpenWormLabs.app "$DMG"
mkdir -p "$WORK" dist
$PY packaging/macos/make_icon.py "$WORK/OpenWormLabs.icns"
$PY -m PyInstaller --noconfirm --log-level WARN --distpath "$WORK/dist" --workpath "$WORK" packaging/macos/OpenWormLabs.spec
APP="$WORK/dist/OpenWormLabs.app"

# The app must not need a newer macOS than its Info.plist says (the newest any bundled library needs).
NEED=$(find "$APP" -type f \( -perm -u+x -o -name '*.so' -o -name '*.dylib' \) -exec vtool -show-build {} \; 2>/dev/null \
       | awk '$1 == "minos" {print $2}' | sort -t. -k1,1n -k2,2n | tail -1)
[ -n "$NEED" ] || { echo "could not read which macOS the bundled libraries need (vtool)"; exit 1; }
SAYS=$(/usr/libexec/PlistBuddy -c "Print :LSMinimumSystemVersion" "$APP/Contents/Info.plist")
[ "$(printf '%s\n%s\n' "$NEED" "$SAYS" | sort -t. -k1,1n -k2,2n | tail -1)" = "$SAYS" ] \
  || { echo "bundled libraries need macOS $NEED; set LSMinimumSystemVersion in OpenWormLabs.spec"; exit 1; }
codesign --verify --deep --strict "$APP"  # PyInstaller signs it ad hoc (no Apple Developer ID)

# The disk image: the app and a shortcut to Applications, so installing is one drag.
mkdir "$WORK/dmg"
mv "$APP" "$WORK/dmg/"
ln -s /Applications "$WORK/dmg/Applications"
hdiutil create -quiet -volname OpenWormLabs -srcfolder "$WORK/dmg" -format UDZO "$DMG"
rm -rf "$WORK"
echo "Built $DMG ($(du -h "$DMG" | cut -f1)), for macOS $SAYS or newer."
