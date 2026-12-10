#!/bin/sh
# Install Flamingo Stitcher for the current user, from the unpacked release folder.
#   ./install.sh            install (or update) into ~/.local/share/flamingo-stitcher
#   ./install.sh --remove   remove it again (your settings are kept)
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
DEST="$DATA/flamingo-stitcher"
BIN="$HOME/.local/bin"
APPS="$DATA/applications"
ICONS="$DATA/icons/hicolor/256x256/apps"

if [ "${1:-}" = "--remove" ]; then
    rm -rf "$DEST/FlamingoStitcher" "$BIN/flamingo-stitcher" \
           "$APPS/flamingo-stitcher.desktop" "$ICONS/flamingo-stitcher.png"
    echo "Removed Flamingo Stitcher. Settings in ~/.config/flamingo-stitcher are kept."
    exit 0
fi

if [ ! -x "$HERE/FlamingoStitcher/FlamingoStitcher" ]; then
    echo "Run this from the unpacked release folder (it must contain FlamingoStitcher/)." >&2
    exit 1
fi

mkdir -p "$DEST" "$BIN" "$APPS" "$ICONS"
rm -rf "$DEST/FlamingoStitcher.installing"
cp -a "$HERE/FlamingoStitcher" "$DEST/FlamingoStitcher.installing"
rm -rf "$DEST/FlamingoStitcher"
mv "$DEST/FlamingoStitcher.installing" "$DEST/FlamingoStitcher"

ln -sf "$DEST/FlamingoStitcher/FlamingoStitcher" "$BIN/flamingo-stitcher"
cp "$HERE/flamingo-stitcher.png" "$ICONS/flamingo-stitcher.png"
sed "s|@EXEC@|$DEST/FlamingoStitcher/FlamingoStitcher|" \
    "$HERE/flamingo-stitcher.desktop.in" > "$APPS/flamingo-stitcher.desktop"
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS" || true

echo "Installed. Start it from your applications menu, or run: flamingo-stitcher"
case ":$PATH:" in
    *":$BIN:"*) ;;
    *) echo "($BIN is not on your PATH; open a new terminal or add it.)" ;;
esac
