#!/usr/bin/env bash
# Build patched FFmpeg 5.1 (codec_gazer) for Windows/MSVC — O87 R09 prep
set -uo pipefail
BUILD=/d/AI-Work/o87-dw/cg_build
PREFIX=/d/AI-Work/codec_gazer
VCVARS="C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat"
mkdir -p "$BUILD" "$PREFIX"
cd "$BUILD"

echo "== importing vcvars env"
ORIG_PATH="$PATH"
MSYS_NO_PATHCONV=1 cmd /c "D:\\AI-Work\\o87-dw\\vcvars_env.bat" 2>/dev/null | tr -d '\r' > vcvars.txt || { echo "VCVARS FAIL"; exit 1; }
while IFS= read -r line; do
  case "$line" in
    *=*)
      key="${line%%=*}"
      case "$key" in
        *[!A-Za-z0-9_]*|"") continue ;;
      esac
      export_key="$key"
      export_val="${line#*=}"
      if [ "$key" = "PATH" ]; then
        # Windows-style PATH (semicolons, backslashes) -> MSYS-style (colon, /c/)
        export_val=$(printf '%s' "$export_val" | sed 's|\\|/|g; s|;|:|g; s|\([A-Za-z]\):|/\1|g')
      fi
      export "$export_key=$export_val"
      ;;
  esac
done < vcvars.txt
export PATH="$PATH:$ORIG_PATH"
command -v cl >/dev/null && command -v nmake >/dev/null || { echo "cl/nmake not in PATH"; exit 2; }

if [ ! -f ffmpeg-5.1.tar.bz2 ]; then
  echo "== downloading ffmpeg 5.1"
  curl -fsSL --retry 5 -o ffmpeg-5.1.tar.bz2 https://ffmpeg.org/releases/ffmpeg-5.1.tar.bz2
  echo "32b56fb01ce90d452958ae25e91c9564abf49ed5453c127bec23c63e530aa8fa  ffmpeg-5.1.tar.bz2" | sha256sum -c - || exit 3
fi

if [ ! -d "$BUILD/ffmpeg-5.1" ]; then
  echo "== extracting"
  # native bsdtar cannot resolve MSYS /d/... paths; cwd is already $BUILD
  tar -xjf ffmpeg-5.1.tar.bz2 || { echo "TAR FAIL"; exit 3; }
  [ -d ffmpeg-5.1 ] || { echo "TAR: ffmpeg-5.1 dir missing after extract"; exit 3; }
fi

if [ ! -f ffmpeg-5.1/.patched ]; then
  echo "== patching"
  cp -f /d/AI-Work/tela-wt-upm/native/third_party/ffmpeg_gazer/ffmpeg-5.1.patch "$BUILD/ffmpeg_gazer.patch" || { echo "PATCH FILE COPY FAIL"; exit 4; }
  cd ffmpeg-5.1 || { echo "CD FAIL"; exit 4; }
  patch -p1 --no-backup-if-mismatch < "$BUILD/ffmpeg_gazer.patch" || exit 4
  touch .patched
fi

if [ ! -f "$PREFIX/lib/libavcodec.dll" ] && [ ! -f "$PREFIX/bin/avcodec.dll" ]; then
  echo "== configuring (MSVC/nmake)"
  cd "$BUILD/ffmpeg-5.1" || { echo "CD2 FAIL"; exit 5; }
  sh ./configure --toolchain=msvc --prefix="D:/AI-Work/codec_gazer" \
    --enable-shared --disable-static --disable-asm --disable-x86asm \
    --disable-autodetect --disable-everything --disable-programs --disable-doc \
    --disable-avdevice --disable-avfilter --disable-swscale --disable-swresample \
    --disable-network --enable-decoder=h264 --enable-decoder=h263 \
    --enable-demuxer=mov --enable-protocol=file || { echo "CONFIGURE FAIL"; exit 5; }
  echo "== nmake"
  nmake || { echo "MAKE FAIL"; exit 6; }
  echo "== nmake install"
  nmake install || { echo "INSTALL FAIL"; exit 7; }
fi

echo "== arranging prefix for CMake check (lib/libav*.dll)"
mkdir -p "$PREFIX/lib"
for m in avformat avcodec avutil; do
  for cand in "$PREFIX/bin/$m.dll" "$BUILD/ffmpeg-5.1/lib$m.dll" "$BUILD/ffmpeg-5.1/$m.dll"; do
    if [ -f "$cand" ]; then cp -f "$cand" "$PREFIX/lib/lib$m.dll"; echo "  lib/lib$m.dll <- $cand"; fi
  done
done
ls -la "$PREFIX/lib/" "$PREFIX/include" 2>/dev/null | head -20
echo "CGAZER_BUILD_DONE"