#!/usr/bin/env bash
# Build the gyroflow fork and install it to ~/.local/opt/gyroflow.
# Dependencies live in this repo's ext/ dir (vcpkg OpenCV 4, MDK SDK).
set -euo pipefail
cd "$(dirname "$0")"

# qmake on PATH is Qt5; Qt6's qmake6 must win for the Qt build
shim="$(mktemp -d)"
ln -s /usr/bin/qmake6 "$shim/qmake"
ln -s /usr/bin/qmlcachegen "$shim/qmlcachegen"
ln -s /usr/bin/qmlimportscanner "$shim/qmlimportscanner"

PATH="$shim:$PATH" \
MDK_SDK="$PWD/ext/mdk-sdk" \
OPENCV_INCLUDE_PATHS="$PWD/ext/vcpkg/installed/x64-linux/include/opencv4" \
OPENCV_LINK_PATHS="$PWD/ext/vcpkg/installed/x64-linux/lib" \
OPENCV_LINK_LIBS="opencv_core4,opencv_calib3d4,opencv_features2d4,opencv_imgproc4,opencv_video4,opencv_flann4,opencv_imgcodecs4,opencv_objdetect4,opencv_stitching4" \
LD_LIBRARY_PATH="$PWD/ext/mdk-sdk/lib:$PWD/target/release" \
cargo build --release

install -m755 target/release/gyroflow "$HOME/.local/opt/gyroflow/gyroflow.new"
mv -f "$HOME/.local/opt/gyroflow/gyroflow.new" "$HOME/.local/opt/gyroflow/gyroflow"
echo "Installed: $("$HOME/.local/bin/gyroflow" --version 2>/dev/null | tail -1)"
