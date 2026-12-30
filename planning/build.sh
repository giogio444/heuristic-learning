#!/usr/bin/env bash
# Run in a Linux x86-64-v3 environment with the dependencies already present.
set -eu
cd "$(dirname "$0")"
: "${VAMP_INCLUDE:?path to the directory containing vamp/}"
: "${DEPS:?directory containing Eigen, nigh, SIMDxorshift and cddlib}"
mkdir -p build
flags=(-std=c++17 -O3 -march=x86-64-v3 -fPIC -shared -DNDEBUG -ffp-contract=fast
    -I"$VAMP_INCLUDE" -I"${PDQSORT_INCLUDE:-$DEPS}" -I"$DEPS/eigen-3.4.0"
    -I"$DEPS/nigh-97130999440647c204e0265d05a997dbd8da4e70/src"
    -I"$DEPS/SIMDxorshift-857c1a01df53cf1ee1ae8db3238f0ef42ef8e490/include"
    -I"$DEPS/cddlib-0.94m/lib-src")
for src in panda/timed.cpp baxter/cpu.cpp load/query.cpp; do
    echo "Building $src"
    "${CXX:-g++}" "${flags[@]}" "$src" -o "build/${src%/*}.so"
    if [[ "${COMPACT:-0}" == 1 ]]; then
        "${CXX:-g++}" "${flags[@]}" "../compact/${src%/*}.cpp" -o "build/${src%/*}-compact.so"
    fi
done
"${CXX:-g++}" "${flags[@]}" ../adapt/p1.cpp -o build/p1.so
if [[ -n "${MUJOCO_DIR:-}" ]]; then
    "${CXX:-g++}" "${flags[@]}" -I"$MUJOCO_DIR/include" ../adapt/dual_panda_route.cpp \
        "$MUJOCO_DIR"/libmujoco.so.* -Wl,-rpath,"$MUJOCO_DIR" -o build/dual_panda_route.so
    "${CXX:-g++}" "${flags[@]}" -I"$MUJOCO_DIR/include" load/pace.cpp \
        "$MUJOCO_DIR"/libmujoco.so.* -Wl,-rpath,"$MUJOCO_DIR" -o build/pace.so
    if [[ "${COMPACT:-0}" == 1 ]]; then
        "${CXX:-g++}" "${flags[@]}" -I"$MUJOCO_DIR/include" ../compact/pace.cpp \
            "$MUJOCO_DIR"/libmujoco.so.* -Wl,-rpath,"$MUJOCO_DIR" -o build/pace-compact.so
    fi
fi
