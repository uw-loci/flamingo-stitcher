Flamingo Stitcher for Linux (x86_64)

Install for your user:
    ./install.sh
Then start "Flamingo Stitcher" from the applications menu, or run flamingo-stitcher.

Remove:
    ./install.sh --remove

Run without installing:
    ./FlamingoStitcher/FlamingoStitcher

The X11 libraries Qt needs are included. If it still does not start and the
terminal mentions the Qt "xcb" platform plugin, install them system-wide
(Ubuntu/Debian):
    sudo apt install libxcb-xinerama0 libxkbcommon-x11-0 libxcb-icccm4 \
        libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 \
        libxcb-shape0 libxcb-xfixes0 libxcb-xkb1 libxcb-util1 libegl1

Imaris (.ims) output is not available on Linux. OME-Zarr and OME-TIFF are.
Updates: the Updates tab installs new versions in place.
