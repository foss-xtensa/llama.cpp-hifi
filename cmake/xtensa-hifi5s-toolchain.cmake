# Xtensa HiFi5s DSP Toolchain File
# Usage:
#   export XTENSA_TOOLS=/fac/ai_regress2/xtensa_new/XtDevTools/install/tools
#   export XTENSA_CONFIGS=/home/mikhilg/projects/user/bhanup/RJ-2025.5-linux
#   export XTENSA_CORE=hifi5s_ao_7_2GSram_L2_Def
#   export XTENSA_SYSTEM=$XTENSA_CONFIGS/$XTENSA_CORE/config
#   export PATH=$XTENSA_TOOLS/RJ-2025.5-linux/XtensaTools/bin:$PATH
#
#   cmake -DCMAKE_TOOLCHAIN_FILE=cmake/xtensa-hifi5s-toolchain.cmake \
#         -DCMAKE_BUILD_TYPE=Release \
#         -DBARE_METAL_TEST=ON \
#         -DLLAMA_BUILD_TESTS=OFF \
#         -B build_xtensa
#   cmake --build build_xtensa --target llama-simple

set(CMAKE_SYSTEM_NAME Generic)        # bare-metal — no OS
set(CMAKE_SYSTEM_PROCESSOR xtensa)

# Xtensa compiler — must be on PATH (set XTENSA_TOOLS and export PATH first)
set(CMAKE_C_COMPILER   xt-clang)
set(CMAKE_CXX_COMPILER xt-clang++)
set(CMAKE_AR           xt-ar)

# Skip compiler test (bare-metal cross-compiler can't run test binaries on host)
set(CMAKE_C_COMPILER_WORKS   1)
set(CMAKE_CXX_COMPILER_WORKS 1)

# Read Xtensa core settings from environment (must be set before running cmake)
set(XTENSA_SYSTEM $ENV{XTENSA_SYSTEM})
set(XTENSA_CORE   $ENV{XTENSA_CORE})

if(NOT XTENSA_SYSTEM OR NOT XTENSA_CORE)
    message(FATAL_ERROR
        "XTENSA_SYSTEM and XTENSA_CORE must be set before running cmake.\n"
        "  export XTENSA_SYSTEM=\$XTENSA_CONFIGS/\$XTENSA_CORE/config\n"
        "  export XTENSA_CORE=hifi5s_ao_7_2GSram_L2_Def")
endif()

# Pass --xtensa-system and --xtensa-core to every compile and link invocation
set(XT_FLAGS "--xtensa-system=${XTENSA_SYSTEM} --xtensa-core=${XTENSA_CORE}")

# Bare-metal defines — match Makefile CFLAGS/CXXFLAGS exactly
# NOTE: -DHIFI5_OPT is NOT here — Makefile only adds it for simple.cpp (SIMPLE_CXXFLAGS)
#       It is set in examples/simple/CMakeLists.txt for that target only
set(BARE_METAL_FLAGS "-DBARE_METAL_TEST -DM_PI=3.14159265358979323846 -DGGML_USE_CPU -DNDEBUG -DOPT_ISSUE_CHANGES")

# Xtensa-specific compiler flags — match Makefile CFLAGS/CXXFLAGS exactly
# -g: debug info (matches Makefile)
# NOTE: -Werror omitted — Makefile has it but it triggers on ISA intrinsic const-casts
#       when cmake compiles more translation units than Makefile
set(XT_CFLAGS "-g -O3 -LNO:simd -mcoproc -mtext-section-literals -mlongcalls -ffunction-sections -stdlib=libc++ -fno-unsafe-math-optimizations")

set(CMAKE_C_FLAGS_INIT   "${BARE_METAL_FLAGS} ${XT_CFLAGS} ${XT_FLAGS} -std=c11")
set(CMAKE_CXX_FLAGS_INIT "${BARE_METAL_FLAGS} ${XT_CFLAGS} ${XT_FLAGS} -std=c++17")

# Linker — bare-metal LSP (sim memory layout), matches Makefile LDFLAGS
set(CMAKE_EXE_LINKER_FLAGS_INIT "-mlsp=sim -std=c++17 -stdlib=libc++ ${XT_FLAGS}")

# Shared libraries not possible in bare-metal — force static
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Force static for Xtensa bare-metal" FORCE)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
