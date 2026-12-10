#!/bin/sh
# Pack dist/FlamingoStitcher (a PyInstaller build) into the Linux release tarball.
#   installer/linux/build_tarball.sh VERSION   ->  dist/FlamingoStitcher-VERSION-linux-x86_64.tar.gz
set -eu
VERSION="$1"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
NAME="FlamingoStitcher-$VERSION-linux-x86_64"
STAGE="$ROOT/dist/$NAME"

test -x "$ROOT/dist/FlamingoStitcher/FlamingoStitcher"
rm -rf "$STAGE"
mkdir -p "$STAGE"
cp -a "$ROOT/dist/FlamingoStitcher" "$STAGE/FlamingoStitcher"
cp "$ROOT/installer/linux/install.sh" "$ROOT/installer/linux/flamingo-stitcher.desktop.in" "$STAGE/"
cp "$ROOT/src/flamingo_stitcher/gui/flamingo_icon.png" "$STAGE/flamingo-stitcher.png"
cp "$ROOT/installer/linux/README.txt" "$STAGE/README.txt"
# The tarball's top level is the FlamingoStitcher/ folder plus the installer files,
# which is the layout the in-app updater expects.
tar -C "$STAGE" -czf "$ROOT/dist/$NAME.tar.gz" .
echo "$ROOT/dist/$NAME.tar.gz"
