cmake_minimum_required(VERSION 3.14)
project("llama.cpp-xtensa" C CXX)

# =============================================================================
# llama.cpp bare-metal port for Xtensa HiFi5s
#
# GCC host build:
#   cmake -DCMAKE_TOOLCHAIN_FILE=cmake/x86-host-toolchain.cmake \
#         -DCMAKE_BUILD_TYPE=Release -DBARE_METAL_TEST=ON \
#         -DLLAMA_BUILD_TESTS=OFF -B build_gcc
#   cmake --build build_gcc --target llama-simple -j$(nproc)
#
# Xtensa HiFi5s / HiFi iQ build (select the core family with -DHIFI_VARIANT=hifi5s|hifiiq; required):
#   export XTENSA_SYSTEM=... XTENSA_CORE=... (see cmake/xtensa-hifi5s-toolchain.cmake)
#   cmake -DCMAKE_TOOLCHAIN_FILE=cmake/xtensa-hifi5s-toolchain.cmake \
#         -DHIFI_VARIANT=hifi5s \
#         -DCMAKE_BUILD_TYPE=Release -DBARE_METAL_TEST=ON \
#         -DLLAMA_BUILD_TESTS=OFF -B build_xtensa_hifi5s
#   cmake --build build_xtensa_hifi5s --target llama-simple
# =============================================================================

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

option(BARE_METAL_TEST "Build for bare-metal Xtensa (disables OS-dependent code)" OFF)

# Which optimised kernel set to build (Xtensa only; required there, no default):
#   hifi5s : -DHIFI5S_OPT                         (build for a HiFi5S core)
#   hifiiq : -DHIFIIQ_OPT -DWEIGHT_INTR_HIFIIQ    (build for a HiFi iQ core)
set(HIFI_VARIANT "" CACHE STRING "Xtensa kernel variant: hifi5s | hifiiq (required for the Xtensa build)")
set_property(CACHE HIFI_VARIANT PROPERTY STRINGS hifi5s hifiiq)
option(HIFI_REPACK "Repack Q8_0 weights at load time and use the repack kernels (Xtensa)" ON)

# Threads (needed for GCC host build only — bare-metal has no pthreads)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Generic")
    find_package(Threads REQUIRED)
endif()

# =============================================================================
# ggml library — core compute backend
# Sources mirror Makefile C_SRCS / CXX_SRCS exactly
# =============================================================================
add_library(ggml STATIC
    ggml/src/ggml.c
    ggml/src/ggml-alloc.c
    ggml/src/ggml-quants.c
    ggml/src/ggml-threading.cpp
    ggml/src/ggml-backend.cpp
    ggml/src/ggml-backend-reg.cpp
    ggml/src/ggml-cpu/ggml-cpu.c
    ggml/src/ggml-cpu/ggml-cpu-quants.c
    ggml/src/ggml-cpu/ggml-cpu_cpp.cpp
)

# Xtensa: the repack buffer type (hifi.cpp) and the CPU traits it builds on, as in Makefile.xtensa
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "xtensa")
    target_sources(ggml PRIVATE
        ggml/src/ggml-cpu/ggml-cpu-traits.cpp
        ggml/src/ggml-cpu/hifi/hifi.cpp
    )
endif()

target_include_directories(ggml PUBLIC
    ggml/include
    ggml/src
    ggml/src/ggml-cpu
    include
    src
)

target_compile_definitions(ggml PUBLIC GGML_USE_CPU)

# ---- Xtensa variant selection -------------------------------------------------------------------------------------
# The macros are put on the command line (PUBLIC, so llama and llama-simple get them too).  include/xtensa_hifi.h does not
# define or undefine them, so every file sees exactly the macros of the selected variant.  No source file is modified.
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "xtensa")
    target_compile_definitions(ggml PUBLIC __XTENSA__)
    # Same as Makefile.xtensa: without this, xt-clang -O3 enables -funsafe-math-optimizations / -ffp-contract=fast /
    # -fno-signed-zeros, which changes the float results (and the generated code).  PRIVATE on purpose: Makefile.xtensa passes it
    # for the ggml and llama sources but NOT for simple.cpp / simple_ppl.cpp, so it must not propagate to the executables.
    target_compile_options(ggml PRIVATE -fno-unsafe-math-optimizations)
    # Makefile.xtensa compiles every file with -save-temps=obj.  It is not only "keep the intermediate files": compiling with
    # it changes the generated code of several C++ files (unicode.cpp, llama.cpp, llama-sampling.cpp: different machine code
    # and text size vs the same command without it), so it is kept here to make the CMake objects identical to the Makefile's.
    target_compile_options(ggml PRIVATE -save-temps=obj)
    if(HIFI_REPACK)
        target_compile_definitions(ggml PUBLIC HIFI_REPACK HIFI_ENABLE_REPACK)
    endif()
    if(HIFI_VARIANT STREQUAL "hifi5s")
        target_compile_definitions(ggml PUBLIC HIFI5S_OPT)
    elseif(HIFI_VARIANT STREQUAL "hifiiq")
        target_compile_definitions(ggml PUBLIC HIFIIQ_OPT WEIGHT_INTR_HIFIIQ)
    else()
        message(FATAL_ERROR "Set -DHIFI_VARIANT=hifi5s or -DHIFI_VARIANT=hifiiq for the Xtensa build (got '${HIFI_VARIANT}')")
    endif()
endif()

# Xtensa: ggml kernels get the full -O3 (set by toolchain); no override needed.
# x86 host: keep the global flags.

# =============================================================================
# llama library — model loading, sampling, vocab
# =============================================================================
add_library(llama STATIC
    src/llama.cpp
    src/llama-vocab.cpp
    src/llama-grammar.cpp
    src/llama-sampling.cpp
    src/unicode.cpp
    src/unicode-data.cpp
)

target_include_directories(llama PUBLIC include src)
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "xtensa")
    target_compile_options(llama PRIVATE -fno-unsafe-math-optimizations -save-temps=obj)   # as for ggml (see above)
endif()
target_link_libraries(llama PUBLIC ggml)

# =============================================================================
# llama-simple — main inference binary
# =============================================================================
add_executable(llama-simple examples/simple/simple.cpp)
target_link_libraries(llama-simple PRIVATE llama ggml
    $<$<NOT:$<STREQUAL:${CMAKE_SYSTEM_NAME},Generic>>:Threads::Threads>)
target_compile_features(llama-simple PRIVATE cxx_std_17)

# simple.cpp gets -O2 -Os to match Makefile SIMPLE_CXXFLAGS (NOT global -O3)
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "xtensa")
    set_source_files_properties(examples/simple/simple.cpp PROPERTIES
        COMPILE_FLAGS "-O2 -Os -fno-strict-aliasing -fno-vectorize"
    )
endif()

# =============================================================================
# llama-simple-ppl — perplexity binary (optional)
# =============================================================================
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/simple/simple_ppl.cpp")
    add_executable(llama-simple-ppl examples/simple/simple_ppl.cpp)
    target_link_libraries(llama-simple-ppl PRIVATE llama ggml
        $<$<NOT:$<STREQUAL:${CMAKE_SYSTEM_NAME},Generic>>:Threads::Threads>)
    target_compile_features(llama-simple-ppl PRIVATE cxx_std_17)

    if(CMAKE_SYSTEM_PROCESSOR STREQUAL "xtensa")
        set_source_files_properties(examples/simple/simple_ppl.cpp PROPERTIES
            COMPILE_FLAGS "-O2 -Os -fno-strict-aliasing -fno-vectorize"
        )
    endif()
endif()

# =============================================================================
# Status
# =============================================================================
message(STATUS "")
message(STATUS "  llama.cpp bare-metal port (Xtensa HiFi5s / HiFi iQ)")
message(STATUS "  Compiler     : ${CMAKE_CXX_COMPILER}")
message(STATUS "  System       : ${CMAKE_SYSTEM_NAME} / ${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS "  Build type   : ${CMAKE_BUILD_TYPE}")
message(STATUS "  BARE_METAL   : ${BARE_METAL_TEST}")
message(STATUS "  HIFI_VARIANT : ${HIFI_VARIANT}   REPACK: ${HIFI_REPACK}")
message(STATUS "  Output dir   : ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
message(STATUS "")
