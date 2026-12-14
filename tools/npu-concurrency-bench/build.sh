#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
repo=../../../repos/tgoskits
inc=${RKNN_INCLUDE:-$repo/benchmarks/starry/orangepi-5-plus-uvc-rknn/rknn-yolov8-image/3rdparty/rknpu2/include}
out=${OUT:-./build}
cxx=${CXX:-aarch64-linux-musl-g++}
mkdir -p "$out"
if [[ -n ${GNU_ROOT:-} ]]; then
    export PATH="$GNU_ROOT/usr/bin:$PATH"
    export LD_LIBRARY_PATH="$GNU_ROOT/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
    cxx=aarch64-linux-gnu-g++-11
fi
flags=(-std=c++17 -O2 -Wall -Wextra -Werror)
if [[ -n ${GNU_ROOT:-} ]]; then
    flags+=("--sysroot=$GNU_ROOT" "-B$GNU_ROOT/usr/aarch64-linux-gnu/bin/")
fi
"$cxx" "${flags[@]}" -static pair.cpp -o "$out/pair"
"$cxx" "${flags[@]}" -isystem "$inc" rknn_multi_bench.cpp -static-libstdc++ -static-libgcc -ldl -o "$out/rknn_multi_bench"
sha256sum "$out/pair" "$out/rknn_multi_bench"
