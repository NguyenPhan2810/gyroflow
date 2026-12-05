#!/bin/sh
# qmake for cross-building the Windows app: the Qt tools stay native (Linux), while the
# header/library paths point at the Windows Qt copy.
qt="$(cd "$(dirname "$0")/../ext-linux/6.7.3/gcc_64" && pwd)"
case "$2" in
  QMAKE_SPEC) echo "win32-msvc" ;;
  *) exec "$qt/bin/qmake" "$@" ;;
esac
