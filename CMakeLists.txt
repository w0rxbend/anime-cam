cmake_minimum_required(VERSION 3.20)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
project(anime-cam VERSION 0.2.1 LANGUAGES C CXX ASM)

if(NOT DEFINED ANIMECAM_VERSION OR ANIMECAM_VERSION STREQUAL "")
    set(ANIMECAM_VERSION "${PROJECT_VERSION}")
endif()

option(ANIMECAM_EMBED_MODELS "Embed ncnn AI models directly in .rodata for a single self-contained binary" ON)
option(ANIMECAM_STATIC_TURBOJPEG "Statically link libturbojpeg.a when available for a self-contained binary" ON)
option(ANIMECAM_REQUIRE_STATIC_TURBOJPEG "Fail configure if ANIMECAM_STATIC_TURBOJPEG=ON and libturbojpeg.a is not found" OFF)
option(ANIMECAM_SANITIZERS "Enable ASan+UBSan on anime-cam libraries, executable, and test targets" OFF)
option(ANIMECAM_TSAN "Enable ThreadSanitizer on anime-cam libraries, executable, and test targets" OFF)

if(ANIMECAM_SANITIZERS AND ANIMECAM_TSAN)
    message(FATAL_ERROR "ANIMECAM_SANITIZERS and ANIMECAM_TSAN are mutually exclusive; enable only one at a time")
endif()

if(ANIMECAM_REQUIRE_STATIC_TURBOJPEG AND NOT ANIMECAM_STATIC_TURBOJPEG)
    message(FATAL_ERROR "ANIMECAM_REQUIRE_STATIC_TURBOJPEG=ON requires ANIMECAM_STATIC_TURBOJPEG=ON")
endif()

# ncnn models (stems of models/<name>.ncnn.{param,bin}) embedded into the binary
# when ANIMECAM_EMBED_MODELS=ON. Every listed model must exist at configure time.
# The style registry (src/features/style_registry.cpp) names the stylizer stems.
set(ANIMECAM_EMBED_MODEL_NAMES
    scrfd_2.5g_kps
    dctnet_3d_h
    dctnet_handdrawn_h
    dctnet_handdrawn_bg
    dctnet_sketch_h
    dctnet_artstyle_h
    dctnet_illustration_h
    face_paint_512_v2
    matting_large
    pphumanseg
)
# Raw binary assets embedded next to the models: "<name>=<path relative to the source dir>".
set(ANIMECAM_EMBED_ASSETS
    dctnet_alpha_288.gray=models/dctnet_alpha_288.gray
)

# Pinned ncnn master commit. The Vulkan GroupNorm fix the stylizers depend on
# (593e2606, "vulkan: fuse GroupNorm statistics and normalization", PR #7395,
# 2026-12-11) is in no tagged release, so a master commit at or after it is pinned.
# Keep in sync: scripts and CI read this exact line.
set(ANIMECAM_NCNN_COMMIT 404c75f8d12363ec33efeea32c78664f69bbf09d)
set(ANIMECAM_NCNN_REPOSITORY https://github.com/Tencent/ncnn.git)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CheckCXXCompilerFlag)
include(CheckPIESupported)
check_pie_supported()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(TURBOJPEG REQUIRED IMPORTED_TARGET libturbojpeg)

# Resolve static libturbojpeg.a when enabled so the binary has zero non-glibc shared deps.
set(ANIMECAM_TURBOJPEG_TARGET PkgConfig::TURBOJPEG)
if(ANIMECAM_STATIC_TURBOJPEG)
    set(_turbojpeg_hints)
    if(TURBOJPEG_LIBDIR)
        list(APPEND _turbojpeg_hints "${TURBOJPEG_LIBDIR}")
    endif()
    if(TURBOJPEG_LIBRARY_DIRS)
        list(APPEND _turbojpeg_hints ${TURBOJPEG_LIBRARY_DIRS})
    endif()
    if(CMAKE_LIBRARY_ARCHITECTURE)
        list(APPEND _turbojpeg_hints "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}")
    endif()
    find_library(TURBOJPEG_STATIC_LIB
        NAMES libturbojpeg.a
        HINTS ${_turbojpeg_hints}
    )
    if(TURBOJPEG_STATIC_LIB)
        set(ANIMECAM_TURBOJPEG_INCLUDE_DIRS "${TURBOJPEG_INCLUDE_DIRS}")
        if(NOT ANIMECAM_TURBOJPEG_INCLUDE_DIRS AND TURBOJPEG_INCLUDEDIR)
            set(ANIMECAM_TURBOJPEG_INCLUDE_DIRS "${TURBOJPEG_INCLUDEDIR}")
        endif()
        add_library(animecam_turbojpeg STATIC IMPORTED)
        set_target_properties(animecam_turbojpeg PROPERTIES
            IMPORTED_LOCATION "${TURBOJPEG_STATIC_LIB}"
        )
        if(ANIMECAM_TURBOJPEG_INCLUDE_DIRS)
            set_target_properties(animecam_turbojpeg PROPERTIES
                INTERFACE_INCLUDE_DIRECTORIES "${ANIMECAM_TURBOJPEG_INCLUDE_DIRS}"
            )
        endif()
        set(ANIMECAM_TURBOJPEG_TARGET animecam_turbojpeg)
        message(STATUS "anime-cam: statically linking ${TURBOJPEG_STATIC_LIB}")
    elseif(ANIMECAM_REQUIRE_STATIC_TURBOJPEG)
        message(FATAL_ERROR "anime-cam: ANIMECAM_REQUIRE_STATIC_TURBOJPEG=ON, but libturbojpeg.a was not found")
    else()
        message(WARNING "anime-cam: libturbojpeg.a not found; falling back to dynamic libturbojpeg")
    endif()
endif()

# Configure static ncnn with Vulkan GPU compute (runtime libvulkan.so.1 via simplevk)
# and built-in pthread OpenMP (NCNN_SIMPLEOMP) to eliminate libgomp.so.1 dependency.
set(NCNN_VULKAN ON CACHE BOOL "" FORCE)
set(NCNN_SIMPLEVK ON CACHE BOOL "" FORCE)
set(NCNN_SIMPLEOMP ON CACHE BOOL "" FORCE)
set(NCNN_SYSTEM_GLSLANG OFF CACHE BOOL "" FORCE)
set(NCNN_SHARED_LIB OFF CACHE BOOL "" FORCE)
set(NCNN_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(NCNN_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(NCNN_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
set(NCNN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(NCNN_PYTHON OFF CACHE BOOL "" FORCE)
set(NCNN_DISABLE_RTTI OFF CACHE BOOL "" FORCE)
set(ENABLE_RTTI ON CACHE BOOL "" FORCE)
set(NCNN_DISABLE_EXCEPTION OFF CACHE BOOL "" FORCE)
set(NCNN_INSTALL_SDK OFF CACHE BOOL "" FORCE)
set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn/CMakeLists.txt")
    # Local checkout (gitignored): git clone ${ANIMECAM_NCNN_REPOSITORY} third_party/ncnn,
    # git checkout ${ANIMECAM_NCNN_COMMIT}, git submodule update --init glslang.
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn/glslang/CMakeLists.txt")
        message(FATAL_ERROR
            "anime-cam: third_party/ncnn is missing the glslang submodule (required by NCNN_SYSTEM_GLSLANG=OFF). "
            "Run: git -C third_party/ncnn submodule update --init --depth 1 glslang")
    endif()
    find_package(Git QUIET)
    if(GIT_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn/.git")
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" -C "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn" rev-parse HEAD
            OUTPUT_VARIABLE _ncnn_local_head
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
            RESULT_VARIABLE _ncnn_rev_parse_result
        )
        if(_ncnn_rev_parse_result EQUAL 0 AND NOT _ncnn_local_head STREQUAL ANIMECAM_NCNN_COMMIT)
            message(WARNING
                "anime-cam: third_party/ncnn is at ${_ncnn_local_head}, but the pinned commit is "
                "${ANIMECAM_NCNN_COMMIT}; stylizer output may differ or be broken on Vulkan")
        endif()
    endif()
    message(STATUS "anime-cam: using local ncnn checkout third_party/ncnn (pinned ${ANIMECAM_NCNN_COMMIT})")
    add_subdirectory(third_party/ncnn EXCLUDE_FROM_ALL)
else()
    include(FetchContent)
    set(_ncnn_fetch_args)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.28")
        list(APPEND _ncnn_fetch_args EXCLUDE_FROM_ALL)
    endif()
    message(STATUS "anime-cam: fetching ncnn ${ANIMECAM_NCNN_COMMIT} (third_party/ncnn not found)")
    FetchContent_Declare(
        ncnn
        GIT_REPOSITORY ${ANIMECAM_NCNN_REPOSITORY}
        GIT_TAG ${ANIMECAM_NCNN_COMMIT}
        GIT_SUBMODULES glslang
        GIT_SUBMODULES_RECURSE OFF
        GIT_PROGRESS ON
        ${_ncnn_fetch_args}
    )
    FetchContent_MakeAvailable(ncnn)
endif()

include(cmake/embed_models.cmake)

set(ANIMECAM_CXX_WARN_FLAGS
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall>"
    "$<$<COMPILE_LANGUAGE:CXX>:-Wextra>"
    "$<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>"
)

set(ANIMECAM_SAN_COMPILE_FLAGS
    "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>"
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>"
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-sanitize-recover=all>"
    "$<$<COMPILE_LANGUAGE:CXX>:-g1>"
    "$<$<COMPILE_LANGUAGE:CXX>:-D_GLIBCXX_ASSERTIONS>"
)
if(ANIMECAM_SANITIZERS)
    check_cxx_compiler_flag("-fsanitize=float-divide-by-zero" ANIMECAM_HAS_FLOAT_DIV_ZERO_SAN)
    if(ANIMECAM_HAS_FLOAT_DIV_ZERO_SAN)
        list(APPEND ANIMECAM_SAN_COMPILE_FLAGS
            "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=float-divide-by-zero>"
        )
    endif()
endif()

set(ANIMECAM_SAN_LINK_FLAGS
    -fsanitize=address,undefined
)

set(ANIMECAM_TSAN_COMPILE_FLAGS
    "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=thread>"
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>"
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-sanitize-recover=all>"
    "$<$<COMPILE_LANGUAGE:CXX>:-g1>"
    "$<$<COMPILE_LANGUAGE:CXX>:-D_GLIBCXX_ASSERTIONS>"
)

set(ANIMECAM_TSAN_LINK_FLAGS
    -fsanitize=thread
)

# Applies the project warning flags and the active sanitizer (if any) to one of
# our own targets. LINK_SCOPE is INTERFACE for static libraries (so the flags
# reach whatever links them) and PRIVATE for executables.
function(animecam_apply_build_flags target link_scope)
    target_compile_options(${target} PRIVATE ${ANIMECAM_CXX_WARN_FLAGS})
    if(ANIMECAM_SANITIZERS)
        target_compile_options(${target} PRIVATE ${ANIMECAM_SAN_COMPILE_FLAGS})
        target_link_options(${target} ${link_scope} ${ANIMECAM_SAN_LINK_FLAGS})
    elseif(ANIMECAM_TSAN)
        target_compile_options(${target} PRIVATE ${ANIMECAM_TSAN_COMPILE_FLAGS})
        target_link_options(${target} ${link_scope} ${ANIMECAM_TSAN_LINK_FLAGS})
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Libraries
# ---------------------------------------------------------------------------

add_library(animecam_core STATIC
    src/app_config.cpp
    src/server/socket_io.cpp
    src/server/http_protocol.cpp
    src/server/mjpeg_channel.cpp
    src/server/sse_channel.cpp
    src/server/stream_server.cpp
)
target_include_directories(animecam_core PUBLIC src)
target_link_libraries(animecam_core PUBLIC Threads::Threads)
# The one place the version string enters the code (acam::app_version()).
set_source_files_properties(src/app_config.cpp PROPERTIES
    COMPILE_DEFINITIONS "ANIMECAM_VERSION=\"${ANIMECAM_VERSION}\"")
animecam_apply_build_flags(animecam_core INTERFACE)

set(ANIMECAM_CAPTURE_SOURCES
    src/capture/v4l2_camera.cpp
    src/capture/jpeg_encoder.cpp
    src/capture/v4l2_output.cpp
)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/capture/jpeg_file.cpp")
    list(APPEND ANIMECAM_CAPTURE_SOURCES src/capture/jpeg_file.cpp)
endif()
add_library(animecam_capture STATIC ${ANIMECAM_CAPTURE_SOURCES})
target_include_directories(animecam_capture PUBLIC src)
target_link_libraries(animecam_capture PUBLIC Threads::Threads PRIVATE ${ANIMECAM_TURBOJPEG_TARGET})
animecam_apply_build_flags(animecam_capture INTERFACE)

add_library(animecam_vision STATIC
    src/vision/face_detector.cpp
    src/vision/stylizer.cpp
    src/vision/gpu_info.cpp
    src/vision/person_segmenter.cpp
)
target_include_directories(animecam_vision PUBLIC src)
# person_segmenter.cpp uses parallel_for and the image resizers of animecam_features
# (which needs nothing from here, so the static-library order has no cycle).
target_link_libraries(animecam_vision PUBLIC ncnn animecam_features Threads::Threads)
animecam_apply_build_flags(animecam_vision INTERFACE)

add_library(animecam_features STATIC
    src/features/style_registry.cpp
    src/features/face_align.cpp
    src/features/eye_region.cpp
    src/features/face_tracker.cpp
    src/features/parallel_for.cpp
    src/features/image_ops.cpp
    src/features/backdrop.cpp
    src/features/skin_smooth.cpp
)
target_include_directories(animecam_features PUBLIC src)
target_link_libraries(animecam_features PUBLIC Threads::Threads)
animecam_apply_build_flags(animecam_features INTERFACE)

# Frame pipeline (detect -> track -> stylize -> composite) and its live threads.
# References acam::find_embedded_model / find_embedded_asset, which the final
# binary provides through animecam_configure_embedded_models().
add_library(animecam_pipeline STATIC
    src/pipeline/model_store.cpp
    src/pipeline/frame_processor.cpp
    src/pipeline/live_pipeline.cpp
)
target_include_directories(animecam_pipeline PUBLIC src)
target_link_libraries(animecam_pipeline PUBLIC
    animecam_core
    animecam_capture
    animecam_vision
    animecam_features
    Threads::Threads
)
animecam_apply_build_flags(animecam_pipeline INTERFACE)

add_executable(anime-cam
    src/main.cpp
)
animecam_configure_embedded_models(anime-cam)
target_include_directories(anime-cam PRIVATE src)
target_link_libraries(anime-cam PRIVATE
    animecam_pipeline
    animecam_core
    animecam_capture
    animecam_vision
    animecam_features
    Threads::Threads
)
target_link_options(anime-cam PRIVATE
    -Wl,--as-needed
    -Wl,-z,relro,-z,now
    -Wl,-z,noexecstack
)
if(NOT ANIMECAM_SANITIZERS AND NOT ANIMECAM_TSAN)
    target_link_options(anime-cam PRIVATE
        -static-libstdc++
        -static-libgcc
    )
endif()
animecam_apply_build_flags(anime-cam PRIVATE)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

add_custom_target(tsan_safe_tests)

function(animecam_add_test name)
    cmake_parse_arguments(ARG "" "WORKING_DIRECTORY" "SOURCES;LIBS;DEFS;ARGS;DEPENDS;LABELS" ${ARGN})
    if(NOT ARG_SOURCES)
        set(ARG_SOURCES "tests/${name}.cpp")
    endif()
    add_executable(${name} ${ARG_SOURCES})
    target_include_directories(${name} PRIVATE src)
    if(ARG_LIBS)
        target_link_libraries(${name} PRIVATE ${ARG_LIBS})
    endif()
    if(ARG_DEFS)
        target_compile_definitions(${name} PRIVATE ${ARG_DEFS})
    endif()
    target_compile_options(${name} PRIVATE ${ANIMECAM_CXX_WARN_FLAGS})
    if(ARG_DEPENDS)
        add_dependencies(${name} ${ARG_DEPENDS})
    endif()
    if(ANIMECAM_SANITIZERS)
        target_compile_options(${name} PRIVATE ${ANIMECAM_SAN_COMPILE_FLAGS})
        target_link_options(${name} PRIVATE ${ANIMECAM_SAN_LINK_FLAGS})
    elseif(ANIMECAM_TSAN)
        target_compile_options(${name} PRIVATE ${ANIMECAM_TSAN_COMPILE_FLAGS})
        target_link_options(${name} PRIVATE ${ANIMECAM_TSAN_LINK_FLAGS})
    endif()
    add_test(NAME ${name} COMMAND ${name} ${ARG_ARGS})
    if(ARG_WORKING_DIRECTORY)
        set_tests_properties(${name} PROPERTIES WORKING_DIRECTORY "${ARG_WORKING_DIRECTORY}")
    endif()
    set_tests_properties(${name} PROPERTIES TIMEOUT 600)
    if(ANIMECAM_SANITIZERS)
        set_tests_properties(${name} PROPERTIES
            ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1:detect_stack_use_after_return=1:strict_string_checks=1;UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1"
        )
    elseif(ANIMECAM_TSAN)
        set_tests_properties(${name} PROPERTIES
            ENVIRONMENT "TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1"
        )
    endif()
    if(ARG_LABELS)
        set_tests_properties(${name} PROPERTIES LABELS "${ARG_LABELS}")
    endif()
    if("tsan_safe" IN_LIST ARG_LABELS)
        add_dependencies(tsan_safe_tests ${name})
    endif()
endfunction()

enable_testing()
animecam_add_test(app_config_test
    LIBS animecam_core
    LABELS core cli tsan_safe
)
animecam_add_test(latest_slot_test
    LIBS animecam_core
    LABELS core tsan_safe
)
animecam_add_test(server_unit_test
    LIBS animecam_core
    LABELS server unit tsan_safe
)
animecam_add_test(stream_server_test
    LIBS animecam_core
    LABELS server tsan_safe
)
animecam_add_test(capture_test
    LIBS animecam_core animecam_capture
    DEFS ANIMECAM_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models"
    LABELS capture tsan_safe
)
animecam_add_test(features_test
    LIBS animecam_features
    LABELS features tsan_safe
)
animecam_add_test(eye_region_test
    LIBS animecam_features
    LABELS features tsan_safe
)
animecam_add_test(backdrop_test
    LIBS animecam_features
    LABELS features tsan_safe
)
animecam_add_test(skin_smooth_test
    LIBS animecam_features
    LABELS features tsan_safe
)
animecam_add_test(person_segmenter_test
    LIBS animecam_vision animecam_features animecam_capture
    DEFS ANIMECAM_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models"
    LABELS vision
)
animecam_add_test(vision_test
    LIBS animecam_vision animecam_capture
    DEFS ANIMECAM_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models"
    LABELS vision
)
# Models are read from the source tree, never embedded (the test supplies the
# embedded-model lookups itself), so this also covers the --models-dir paths.
animecam_add_test(pipeline_test
    LIBS animecam_pipeline
    DEFS ANIMECAM_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models"
    LABELS pipeline
)
# Runs from the source tree: with ANIMECAM_EMBED_MODELS=OFF the binary finds
# ./models there, wherever the build directory is.
animecam_add_test(main_cli_test
    LIBS animecam_core animecam_capture
    DEFS ANIMECAM_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models"
    DEPENDS anime-cam
    ARGS $<TARGET_FILE:anime-cam>
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    LABELS cli
)
