#!/bin/bash
# Run only on inputs verified by kosmickrisp.py, in a private build directory.
set -euo pipefail
step=$1 inputs=$2 tools=$3 native=$4 llvm=$5
export KK_TOOLCHAINS="$tools" MESA_VENV="$tools/python" KK_PROFILE=playport KK_SHADER_CACHE=enabled
export PATH="$MESA_VENV/bin:$tools/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_INDEX=1 PIP_CONFIG_FILE=/dev/null
export GIT_ALLOW_PROTOCOL=file GIT_TERMINAL_PROMPT=0
unset PYTHONHOME PYTHONPATH SDKROOT CMAKE_PREFIX_PATH PKG_CONFIG_PATH
jobs=$(sysctl -n hw.ncpu)
if ((jobs > 12)); then jobs=12; fi
export JOBS="$jobs"

case "$step" in
tools)
    tar -xzf "$inputs"/cpython-*.tar.gz -C "$tools"
    "$MESA_VENV/bin/python3" -I -m pip --isolated --disable-pip-version-check install \
        --no-user --no-index --no-cache-dir \
        --no-deps --no-compile --ignore-installed "$inputs"/*.whl
    tar -xJf "$inputs"/pkgconf-*.tar.xz -C "$tools"
    cd "$tools"/pkgconf-*/
    ./configure --prefix="$tools" --disable-shared --disable-dependency-tracking
    make -j "$jobs"
    make install
    ln -sf pkgconf "$tools/bin/pkg-config"
    ;;
llvm)
    # Only clang's OpenCL headers and libraries are used by the host compilers.
    mkdir "$tools/llvm-src"
    tar -xJf "$inputs"/llvm-project-*.src.tar.xz -C "$tools/llvm-src" --strip-components 1
    cmake -S "$tools/llvm-src/llvm" -B "$tools/llvm-build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$llvm" \
        -DLLVM_ENABLE_PROJECTS=clang -DLLVM_TARGETS_TO_BUILD=AArch64 \
        -DLLVM_BUILD_LLVM_DYLIB=ON -DLLVM_LINK_LLVM_DYLIB=ON -DCLANG_LINK_CLANG_DYLIB=ON \
        -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF \
        -DLLVM_ENABLE_RTTI=ON -DLLVM_ENABLE_ASSERTIONS=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF \
        -DLLVM_ENABLE_BINDINGS=OFF -DLLVM_PARALLEL_LINK_JOBS=2 \
        -DCLANG_ENABLE_STATIC_ANALYZER=OFF -DCLANG_ENABLE_ARCMT=OFF \
        '-DLLVM_DISTRIBUTION_COMPONENTS=LLVM;llvm-config;llvm-headers;cmake-exports;clang-cpp;clang-headers;clang-resource-headers'
    cmake --build "$tools/llvm-build" --parallel "$jobs" --target install-distribution
    ;;
driver)
    export KK_LLVM_CONFIG="$llvm/bin/llvm-config"
    test "$("$KK_LLVM_CONFIG" --version)" = 22.1.8
    test -e "$llvm/lib/clang/22/include/opencl-c.h"
    test -x "$MESA_VENV/bin/meson"
    test -x "$MESA_VENV/bin/ninja"
    bash "$native/build/mesa-ios/build-kosmickrisp-bcd.sh"
    bash "$native/build/mesa-ios/kk-retry/build.sh"
    ;;
*) exit 2 ;;
esac
