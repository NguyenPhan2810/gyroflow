#!/usr/bin/env bash
# Cross-build the Windows app on this host with cargo-xwin and the Windows Qt/OpenCV/MDK/FFmpeg
# libs in ext-win. No VM needed.
set -euo pipefail
cd "$(dirname "$0")"

qt="$PWD/ext-linux/6.7.3/gcc_64"
rc="$PWD/ext-win-bin/rc.exe"
mkdir -p "$PWD/ext-win-bin"
[ -e "$rc" ] || ln -s "$(command -v llvm-rc)" "$rc"

export PATH="$HOME/.cargo/bin:$PWD/ext-win-bin:$qt/libexec:$PATH"
export QMAKE="$PWD/_scripts/qmake-win.sh"
export QT_INCLUDE_PATH="$PWD/ext-win/qt-msvc2019_64/include"
export QT_LIBRARY_PATH="$PWD/ext-win/qt-msvc2019_64/lib"
export RC="$rc"
export MDK_SDK="$PWD/ext-win/mdk-sdk"
export OPENCV_INCLUDE_PATHS="$PWD/ext-win/x64-windows/include/opencv4"
export OPENCV_LINK_PATHS="$PWD/ext-win/x64-windows/lib"
export OPENCV_LINK_LIBS=opencv_core4,opencv_calib3d4,opencv_features2d4,opencv_imgproc4,opencv_video4,opencv_flann4,opencv_imgcodecs4,opencv_objdetect4,opencv_stitching4
export FFMPEG_DIR="$PWD/ext-win/ffmpeg-9.1-windows-desktop-vs2026-gpl-lite"
export FFMPEG_ARCH=x64
export LIBCLANG_PATH=/usr/lib

exec cargo-xwin build --profile deploy --target x86_64-pc-windows-msvc "$@"
