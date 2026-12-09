#!/bin/bash
# cmake_build_xtensa.sh — Configure and build llama-simple for Xtensa bare-metal (HiFi5S or HiFi iQ)
# Run from $llama.cpp-hifi/
# Usage: bash cmake_build_xtensa.sh <hifi5s|hifiiq>
#   hifi5s -> build_xtensa_hifi5s/bin/llama-simple   (needs a HiFi5S core)
#   hifiiq -> build_xtensa_hifiiq/bin/llama-simple   (needs a HiFi iQ core)

# export XTENSA_CORE=<your_core_name>
# export XTENSA_TOOLCHAIN=/path/to/XtDevTools/install/tools
# export TOOLCHAIN_VER=RJ-2026.6-linux
# export XTENSA_SYSTEM=$XTENSA_TOOLCHAIN/$TOOLCHAIN_VER/XtensaTools/config
# export PATH=$XTENSA_TOOLCHAIN/$TOOLCHAIN_VER/XtensaTools/bin:$PATH

# Variant is required (CMakeLists.txt stops without -DHIFI_VARIANT)
VARIANT="$1"
if [ "${VARIANT}" != "hifi5s" ] && [ "${VARIANT}" != "hifiiq" ]; then
    echo "Usage: bash cmake_build_xtensa.sh <hifi5s|hifiiq>"
    exit 1
fi
BUILD_DIR="build_xtensa_${VARIANT}"

# Verify cmake is available
CMAKE_BIN=$(which cmake 2>/dev/null)
if [ -z "${CMAKE_BIN}" ]; then
    echo "ERROR: cmake not found in PATH."
    echo "Add cmake to PATH before running this script."
    exit 1
fi
echo "Using cmake: ${CMAKE_BIN}"
echo "Variant: ${VARIANT}   build dir: ${BUILD_DIR}"
echo "Using XTENSA_CORE: ${XTENSA_CORE}"
echo "Using XTENSA_SYSTEM: ${XTENSA_SYSTEM}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Clean previous build (re-configure ensures CMAKE_COMMAND uses the cmake found above)
rm -rf "${BUILD_DIR}"

cmake -DCMAKE_TOOLCHAIN_FILE=cmake/xtensa-hifi5s-toolchain.cmake \
      -DCMAKE_BUILD_TYPE=Release \
      -DHIFI_VARIANT="${VARIANT}" \
      -DBARE_METAL_TEST=ON \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=ON \
      -B "${BUILD_DIR}" \
      2>&1 | tee "_log_build_cmake_setup_${VARIANT}"

if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "cmake configure FAILED — see _log_build_cmake_setup_${VARIANT}"
    exit 1
fi

# Use -j2 (not -j$(nproc)) — NFS filesystems can stale-handle under heavy parallel writes.
# ggml.c alone generates 50K+ asm lines; many parallel large files can saturate NFS.
cmake --build "${BUILD_DIR}" --target llama-simple -j2 \
      2>&1 | tee "_log_build_cmake_${VARIANT}"

if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "cmake build FAILED — see _log_build_cmake_${VARIANT}"
    exit 1
fi

echo ""
echo "Build successful: ${BUILD_DIR}/bin/llama-simple"
echo "Run: xt-run --memlimit=4096 --turbo ${BUILD_DIR}/bin/llama-simple -n 16 -m <model.gguf> \"Once upon a time\""
