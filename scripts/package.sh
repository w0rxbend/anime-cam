#!/usr/bin/env bash
set -euo pipefail
shopt -s inherit_errexit

usage() {
    cat <<'EOF'
Usage: scripts/package.sh [-h|--help]

Build, test, audit, and package self-contained Linux release artifacts.

Environment variables:
  TARGET_ARCH       Target architecture: amd64 or arm64 (default: host arch)
  ANIMECAM_VERSION  Release version string (default: project VERSION from CMakeLists.txt)
  BUILD_DIR         CMake build directory (default: <repo>/build)
  DIST_DIR          Output directory for release artifacts (default: <repo>/dist)
  GLIBC_CEILING     Fail if the binary needs a newer glibc than this (e.g. 2.35);
                    unset: no ceiling, the .deb simply depends on what was found

ncnn is taken from third_party/ncnn when present; otherwise CMake fetches the
pinned commit (ANIMECAM_NCNN_COMMIT in CMakeLists.txt) with its glslang submodule.

The binary runs on any distribution whose glibc is at least the build host's,
so releases are built on Ubuntu 22.04 (glibc 2.35). To do that from a newer
host, use a container that has build-essential cmake ninja-build git pkg-config
libturbojpeg0-dev dpkg-dev file, with the source mounted read-only and the
host uid so that nothing is written as root:

  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/work \
      -e BUILD_DIR=/work/build -e DIST_DIR=/work/dist -e GLIBC_CEILING=2.35 \
      -v "$PWD":/src:ro -v /some/scratch/dir:/work <ubuntu-22.04-builder-image> \
      bash /src/scripts/package.sh
EOF
}

if (( $# == 1 )) && [[ "$1" == "-h" || "$1" == "--help" ]]; then
    usage
    exit 0
elif (( $# > 0 )); then
    printf 'ERROR: Unrecognized argument(s): %s\n\n' "$*" >&2
    usage >&2
    exit 2
fi

CALLER_PWD="${PWD}"
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR-${ROOT_DIR}/build}"
DIST_DIR="${DIST_DIR-${ROOT_DIR}/dist}"

canonicalize_dir_var() {
    local var_name="$1"
    local var_value="$2"
    if [[ -z "${var_value}" || "${var_value}" == *$'\n'* ]]; then
        echo "ERROR: ${var_name} must be non-empty and contain no newlines" >&2
        return 1
    fi
    if [[ "${var_value}" != /* ]]; then
        var_value="${CALLER_PWD}/${var_value}"
    fi
    if command -v realpath >/dev/null 2>&1; then
        var_value="$(realpath -m -- "${var_value}")"
    fi
    while [[ "${var_value}" == */ && "${var_value}" != "/" ]]; do
        var_value="${var_value%/}"
    done
    if [[ -z "${var_value}" || "${var_value}" == "/" ]]; then
        echo "ERROR: ${var_name} must not resolve to '/'" >&2
        return 1
    fi
    printf '%s\n' "${var_value}"
}
BUILD_DIR="$(canonicalize_dir_var "BUILD_DIR" "${BUILD_DIR}")"
DIST_DIR="$(canonicalize_dir_var "DIST_DIR" "${DIST_DIR}")"

detect_arch() {
    local machine
    machine="$(uname -m)"
    case "${machine}" in
        x86_64|amd64)  echo "amd64" ;;
        aarch64|arm64) echo "arm64" ;;
        *)
            echo "Unsupported architecture: ${machine}" >&2
            exit 1
            ;;
    esac
}

if [[ -n "${TARGET_ARCH:-}" ]]; then
    ARCH="${TARGET_ARCH}"
else
    ARCH="$(detect_arch)"
fi
case "${ARCH}" in
    amd64)
        EXPECTED_ELF_MACHINE="Advanced Micro Devices X86-64"
        EXPECTED_DYNAMIC_LOADER="ld-linux-x86-64.so.2"
        ;;
    arm64)
        EXPECTED_ELF_MACHINE="AArch64"
        EXPECTED_DYNAMIC_LOADER="ld-linux-aarch64.so.1"
        ;;
    *)
        echo "ERROR: Unsupported architecture '${ARCH}' (expected amd64 or arm64)" >&2
        exit 1
        ;;
esac

if [[ -n "${ANIMECAM_VERSION:-}" ]]; then
    VERSION="${ANIMECAM_VERSION}"
else
    VERSION="$(awk -F'VERSION ' '/project\(anime-cam VERSION/ { split($2, a, " "); print a[1]; exit }' "${ROOT_DIR}/CMakeLists.txt")"
fi
VERSION="${VERSION#[vV]}"
VERSION_REGEX='^[0-9]+(\.[0-9]+)*(-[0-9A-Za-z]+(\.[0-9A-Za-z]+)*)?$'
if [[ ! "${VERSION}" =~ ${VERSION_REGEX} ]]; then
    echo "ERROR: Invalid version '${VERSION}' (must match ${VERSION_REGEX})" >&2
    exit 1
fi

PKG_BASE="anime-cam-linux-${ARCH}"
STANDALONE_BIN="${DIST_DIR}/${PKG_BASE}"
STAGE_DIR=""
DEB_ROOT=""
ARCHIVE="${DIST_DIR}/${PKG_BASE}.tar.gz"
DEB_PKG="${DIST_DIR}/anime-cam_${VERSION}_${ARCH}.deb"
CHECKSUMS_FILE="${DIST_DIR}/SHA256SUMS-${ARCH}.txt"

cleanup() {
    if [[ -n "${STAGE_DIR:-}" ]]; then
        rm -rf -- "${STAGE_DIR}"
        STAGE_DIR=""
    fi
    if [[ -n "${DEB_ROOT:-}" ]]; then
        rm -rf -- "${DEB_ROOT}"
        DEB_ROOT=""
    fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

cd -- "${ROOT_DIR}"

echo "==> Building anime-cam v${VERSION} (${ARCH}, self-contained)"
cmake -S . -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DANIMECAM_VERSION="${VERSION}" \
    -DANIMECAM_EMBED_MODELS=ON \
    -DANIMECAM_STATIC_TURBOJPEG=ON \
    -DANIMECAM_REQUIRE_STATIC_TURBOJPEG=ON \
    -DANIMECAM_SANITIZERS=OFF \
    -DANIMECAM_TSAN=OFF

JOBS="$(nproc)"
cmake --build "${BUILD_DIR}" -j"${JOBS}"
ctest --test-dir "${BUILD_DIR}" --output-on-failure --no-tests=error

mkdir -p -- "${DIST_DIR}"
rm -rf -- "${STANDALONE_BIN}" "${ARCHIVE}" "${CHECKSUMS_FILE}"
shopt -s nullglob
OLD_DEBS=("${DIST_DIR}/anime-cam_"*"_${ARCH}.deb")
shopt -u nullglob
if (( ${#OLD_DEBS[@]} > 0 )); then
    rm -rf -- "${OLD_DEBS[@]}"
fi

# 1. Stage and strip single-file binary before auditing or publishing to dist
STAGE_DIR="$(mktemp -d -- "${DIST_DIR}/${PKG_BASE}-stage.XXXXXX")"
mkdir -p -- "${STAGE_DIR}/${PKG_BASE}"
chmod 0755 -- "${STAGE_DIR}/${PKG_BASE}"
STAGED_BIN="${STAGE_DIR}/${PKG_BASE}/anime-cam"
cp -- "${BUILD_DIR}/anime-cam" "${STAGED_BIN}"
strip --strip-unneeded -- "${STAGED_BIN}"
chmod 0755 -- "${STAGED_BIN}"

# 2. Strict ELF architecture, DT_NEEDED, GLIBC symbol-version, hardening, and version audits on staged binary
echo "==> Auditing ELF Machine header (${STAGED_BIN})"
READELF_HEADER="$(LC_ALL=C readelf -h -- "${STAGED_BIN}")"
ELF_MACHINE="$(awk '/^[[:space:]]*Machine:/ { sub(/^[[:space:]]*Machine:[[:space:]]*/, ""); sub(/[[:space:]]+$/, ""); print; exit }' <<< "${READELF_HEADER}")"
echo "${ELF_MACHINE}"
if [[ "${ELF_MACHINE}" != "${EXPECTED_ELF_MACHINE}" ]]; then
    echo "ERROR: Expected ELF Machine '${EXPECTED_ELF_MACHINE}' for ARCH=${ARCH}, got '${ELF_MACHINE}'" >&2
    exit 1
fi

echo "==> Auditing ELF DT_NEEDED dependencies (${STAGED_BIN})"
READELF_DYNAMIC="$(LC_ALL=C readelf -W -d -- "${STAGED_BIN}")"
NEEDED="$(awk '$2 == "(NEEDED)" { gsub(/[][]/, "", $NF); print $NF }' <<< "${READELF_DYNAMIC}")"
if [[ -z "${NEEDED}" ]]; then
    echo "ERROR: Failed to parse any DT_NEEDED entries from ${STAGED_BIN}" >&2
    exit 1
fi
echo "${NEEDED}"
BAD_DEPS=()
while IFS= read -r lib; do
    [[ -z "${lib}" ]] && continue
    case "${lib}" in
        libc.so.6|libm.so.6|libmvec.so.1|libdl.so.2|libpthread.so.0|librt.so.1|"${EXPECTED_DYNAMIC_LOADER}")
            ;;
        *)
            BAD_DEPS+=("${lib}")
            ;;
    esac
done <<< "${NEEDED}"

if (( ${#BAD_DEPS[@]} > 0 )); then
    echo "ERROR: Non-base shared library dependencies found in self-contained binary:" >&2
    printf '  - %s\n' "${BAD_DEPS[@]}" >&2
    exit 1
fi
echo "==> Dependency audit passed: 100% self-contained (glibc base only)"

echo "==> Auditing ELF GLIBC symbol versions (${STAGED_BIN})"
READELF_VERINFO="$(LC_ALL=C readelf --version-info -- "${STAGED_BIN}")"
if [[ "${READELF_VERINFO}" == *GLIBC_PRIVATE* ]]; then
    echo "ERROR: Binary ${STAGED_BIN} references unsupported GLIBC_PRIVATE symbol version(s)" >&2
    exit 1
fi
GLIBC_VERSIONS="$(awk '
    {
        line = $0
        while (match(line, /GLIBC_[0-9]+(\.[0-9]+)+/)) {
            print substr(line, RSTART + 6, RLENGTH - 6)
            line = substr(line, RSTART + RLENGTH)
        }
    }
' <<< "${READELF_VERINFO}")"
if [[ -z "${GLIBC_VERSIONS}" ]]; then
    echo "ERROR: Failed to parse any GLIBC symbol versions from ${STAGED_BIN}" >&2
    exit 1
fi
GLIBC_SORTED="$(printf '%s\n' "${GLIBC_VERSIONS}" | awk '/^[0-9]+(\.[0-9]+)+$/' | sort -Vu)"
MAX_GLIBC_FOUND="$(tail -n 1 <<< "${GLIBC_SORTED}")"
if [[ -n "${GLIBC_CEILING:-}" ]]; then
    if [[ ! "${GLIBC_CEILING}" =~ ^[0-9]+(\.[0-9]+)+$ ]]; then
        echo "ERROR: Invalid GLIBC_CEILING '${GLIBC_CEILING}' (expected e.g. 2.35)" >&2
        exit 1
    fi
    HIGHEST="$(printf '%s\n%s\n' "${GLIBC_CEILING}" "${MAX_GLIBC_FOUND}" | sort -V | tail -n 1)"
    if [[ "${HIGHEST}" != "${GLIBC_CEILING}" ]]; then
        echo "ERROR: Binary needs GLIBC_${MAX_GLIBC_FOUND}, above GLIBC_CEILING=${GLIBC_CEILING}; build on an older distribution" >&2
        exit 1
    fi
fi
# The .deb never claims less than 2.35: older glibc is not tested.
MIN_GLIBC="$(printf '2.35\n%s\n' "${MAX_GLIBC_FOUND}" | sort -V | tail -n 1)"
echo "==> GLIBC symbol version audit passed: no GLIBC_PRIVATE, newest symbol GLIBC_${MAX_GLIBC_FOUND} (min libc6 >= ${MIN_GLIBC})"

echo "==> Auditing ELF hardening (GNU_STACK, PIE, Full RELRO, no RPATH/RUNPATH) (${STAGED_BIN})"
READELF_SEGMENTS="$(LC_ALL=C readelf -W -l -- "${STAGED_BIN}")"
STACK_FLAGS="$(awk '$1 == "GNU_STACK" { print $7 }' <<< "${READELF_SEGMENTS}")"
if [[ "${STACK_FLAGS}" != "RW" ]]; then
    echo "ERROR: Expected non-executable GNU_STACK flags 'RW', got '${STACK_FLAGS}'" >&2
    exit 1
fi

ELF_TYPE="$(awk '/^[[:space:]]*Type:/ { print $2; exit }' <<< "${READELF_HEADER}")"
HAS_PIE_FLAG="$(awk '
    $2 == "(FLAGS_1)" {
        for (i = 3; i <= NF; i++) {
            if ($i == "PIE") {
                print "1"
                exit
            }
        }
    }
' <<< "${READELF_DYNAMIC}")"
if [[ "${ELF_TYPE}" != "DYN" || "${HAS_PIE_FLAG}" != "1" ]]; then
    echo "ERROR: Expected PIE binary (ELF Type 'DYN' and FLAGS_1 'PIE'), got Type='${ELF_TYPE}' FLAGS_1_PIE='${HAS_PIE_FLAG:-0}'" >&2
    exit 1
fi

HAS_GNU_RELRO="$(awk '$1 == "GNU_RELRO" { print "1"; exit }' <<< "${READELF_SEGMENTS}")"
HAS_BIND_NOW="$(awk '
    $2 == "(BIND_NOW)" { print "1"; exit }
    $2 == "(FLAGS)" {
        for (i = 3; i <= NF; i++) {
            if ($i == "BIND_NOW") {
                print "1"
                exit
            }
        }
    }
    $2 == "(FLAGS_1)" {
        for (i = 3; i <= NF; i++) {
            if ($i == "NOW") {
                print "1"
                exit
            }
        }
    }
' <<< "${READELF_DYNAMIC}")"
if [[ "${HAS_GNU_RELRO}" != "1" || "${HAS_BIND_NOW}" != "1" ]]; then
    echo "ERROR: Expected Full RELRO (GNU_RELRO segment and BIND_NOW/NOW dynamic flag), got GNU_RELRO='${HAS_GNU_RELRO:-0}' BIND_NOW='${HAS_BIND_NOW:-0}'" >&2
    exit 1
fi

RPATH_ENTRIES="$(awk '$2 == "(RPATH)" || $2 == "(RUNPATH)" { print }' <<< "${READELF_DYNAMIC}")"
if [[ -n "${RPATH_ENTRIES}" ]]; then
    echo "ERROR: Unexpected RPATH/RUNPATH dynamic entries found in self-contained binary:" >&2
    printf '%s\n' "${RPATH_ENTRIES}" >&2
    exit 1
fi
echo "==> Hardening audit passed: NX GNU_STACK (RW), PIE, Full RELRO, no RPATH/RUNPATH"

echo "==> Auditing version & embedded models metadata (${STAGED_BIN})"
VER_OUT="$("${STAGED_BIN}" --version)"
echo "${VER_OUT}"
if [[ "${VER_OUT}" != "anime-cam ${VERSION} ("*"self-contained"* ]]; then
    echo "ERROR: Expected 'anime-cam ${VERSION} (*self-contained*' in --version output, got: ${VER_OUT}" >&2
    exit 1
fi

STYLES_OUT="$("${STAGED_BIN}" --list-styles)"
for style in anime 3d handdrawn sketch artstyle design illustration paint; do
    if ! grep -Eq "^  ${style} " <<< "${STYLES_OUT}"; then
        echo "ERROR: --list-styles does not list style '${style}'" >&2
        exit 1
    fi
done
if grep -q 'embedded: no' <<< "${STYLES_OUT}"; then
    echo "ERROR: --list-styles reports a style whose models are not embedded:" >&2
    printf '%s\n' "${STYLES_OUT}" >&2
    exit 1
fi
echo "==> Style audit passed: all 8 styles listed with embedded models"

# 3. Publish audited standalone single-file binary (zero external libs/models needed)
cp -- "${STAGED_BIN}" "${STANDALONE_BIN}"
chmod 0755 -- "${STANDALONE_BIN}"

# 4. Portable tarball (contains the audited single binary + docs + licences)
if [[ -f "${ROOT_DIR}/LICENSE" ]]; then
    cp -- "${ROOT_DIR}/LICENSE" "${STAGE_DIR}/${PKG_BASE}/LICENSE"
    chmod 0644 -- "${STAGE_DIR}/${PKG_BASE}/LICENSE"
fi

# The binary statically links ncnn, glslang and libjpeg-turbo and embeds the
# model weights: their notices and licence texts must travel with it.
write_third_party_notices() {
    local out="$1" name
    local -a texts=(ncnn-LICENSE.txt glslang-LICENSE.txt libjpeg-turbo-LICENSE.md
                    libjpeg-turbo-README.ijg Apache-2.0.txt animegan2-pytorch-LICENSE.txt)
    if [[ ! -s "${ROOT_DIR}/THIRD_PARTY_NOTICES.md" ]]; then
        echo "ERROR: THIRD_PARTY_NOTICES.md is missing; refusing to package without third-party notices" >&2
        exit 1
    fi
    for name in "${texts[@]}"; do
        if [[ ! -s "${ROOT_DIR}/licenses/${name}" ]]; then
            echo "ERROR: licenses/${name} is missing; refusing to package without third-party notices" >&2
            exit 1
        fi
    done
    {
        cat -- "${ROOT_DIR}/THIRD_PARTY_NOTICES.md"
        printf '\n%s\n' "The files named licenses/<name> above follow, each under its file name."
        for name in "${texts[@]}"; do
            printf '\n\n%s\n%s\n%s\n\n' \
                "================================================================================" \
                "${name}" \
                "================================================================================"
            cat -- "${ROOT_DIR}/licenses/${name}"
        done
    } > "${out}"
    chmod 0644 -- "${out}"
}
write_third_party_notices "${STAGE_DIR}/${PKG_BASE}/THIRD-PARTY-NOTICES.txt"

cat > "${STAGE_DIR}/${PKG_BASE}/README.txt" <<EOF
anime-cam v${VERSION} (Linux ${ARCH} self-contained single binary)
====================================================================
This single executable embeds its ncnn AI models (SCRFD face detector and the
anime stylizer networks) directly in read-only memory, plus static ncnn
(Vulkan GPU + CPU fallback), static libturbojpeg, and built-in pthread OpenMP.
Copy ./anime-cam anywhere (e.g. ~/.local/bin) and run.

Quick Start:
  1) List available cameras and built-in styles:
       ./anime-cam --list-devices
       ./anime-cam --list-styles

  2) Start interactively (lists cameras and prompts to select one):
       ./anime-cam

  3) Start headlessly with a defined camera:
       ./anime-cam --device 0 --quiet

  4) Add in OBS Studio:
       Sources -> '+' -> Browser
       Anime camera: http://127.0.0.1:8788/camera?mirror=1

  5) Optional v4l2loopback virtual camera (any app that reads a webcam):
       ./anime-cam --device 0 --loopback /dev/video10

  One-shot still image (no camera needed):
       ./anime-cam --image photo.jpg --out anime.jpg

  Replace only the eyes and keep the rest of the camera picture:
       ./anime-cam --device 0 --region eyes

  Full option list:
       ./anime-cam --help

Licences:
  The anime-cam source code is MIT (see LICENSE). The embedded model weights
  keep their authors' terms: DCT-Net stylizers (DAMO Academy / ModelScope) are
  Apache-2.0, the "paint" model (bryandlee/animegan2-pytorch) is MIT, and the
  SCRFD face detector weights (InsightFace) are for NON-COMMERCIAL RESEARCH
  USE ONLY. Details: https://github.com/w0rxbend/anime-cam/blob/main/models/README.md
  THIRD-PARTY-NOTICES.txt holds the notices and licence texts of the linked
  libraries (ncnn, glslang, libjpeg-turbo) and of the embedded weights.
  The optional "ghibli" style (AnimeGANv3, non-commercial) is NOT included;
  --list-styles says how to fetch it.
EOF
chmod 0644 -- "${STAGE_DIR}/${PKG_BASE}/README.txt"

tar --owner=0 --group=0 --numeric-owner --force-local -C "${STAGE_DIR}" -czf "${ARCHIVE}" -- "${PKG_BASE}"
rm -rf -- "${STAGE_DIR}"
STAGE_DIR=""

# 5. Debian / Ubuntu .deb package (when dpkg-deb is available)
if command -v dpkg-deb >/dev/null 2>&1; then
    DEB_ROOT="$(mktemp -d -- "${DIST_DIR}/deb-stage-${ARCH}.XXXXXX")"
    DEB_PKG_ROOT="${DEB_ROOT}/pkg"
    install -d -m 0755 -- \
        "${DEB_PKG_ROOT}" \
        "${DEB_PKG_ROOT}/DEBIAN" \
        "${DEB_PKG_ROOT}/usr" \
        "${DEB_PKG_ROOT}/usr/bin" \
        "${DEB_PKG_ROOT}/usr/share" \
        "${DEB_PKG_ROOT}/usr/share/doc" \
        "${DEB_PKG_ROOT}/usr/share/doc/anime-cam"

    cp -- "${STANDALONE_BIN}" "${DEB_PKG_ROOT}/usr/bin/anime-cam"
    chmod 0755 -- "${DEB_PKG_ROOT}/usr/bin/anime-cam"
    if [[ -f "${ROOT_DIR}/LICENSE" ]]; then
        cp -- "${ROOT_DIR}/LICENSE" "${DEB_PKG_ROOT}/usr/share/doc/anime-cam/copyright"
        cat >> "${DEB_PKG_ROOT}/usr/share/doc/anime-cam/copyright" <<'EOF'

Embedded model weights (not covered by the MIT licence above):
  DCT-Net stylizers (DAMO Academy / ModelScope): Apache-2.0
  face_paint_512_v2 (bryandlee/animegan2-pytorch): MIT
  SCRFD face detector (InsightFace model zoo): non-commercial research use only

EOF
        write_third_party_notices "${DEB_ROOT}/THIRD-PARTY-NOTICES.txt"
        cat -- "${DEB_ROOT}/THIRD-PARTY-NOTICES.txt" >> "${DEB_PKG_ROOT}/usr/share/doc/anime-cam/copyright"
        chmod 0644 -- "${DEB_PKG_ROOT}/usr/share/doc/anime-cam/copyright"
    fi

    DU_OUT="$(du -sk -- "${DEB_PKG_ROOT}/usr")"
    INSTALLED_KB="$(awk '{ print $1 }' <<< "${DU_OUT}")"
    # Debian treats '-' as a revision separator (0.1.0-rc1 > 0.1.0);
    # '~' sorts strictly before the final release (0.1.0~rc1 < 0.1.0).
    DEB_VERSION="${VERSION/-/\~}"

    cat > "${DEB_PKG_ROOT}/DEBIAN/control" <<EOF
Package: anime-cam
Version: ${DEB_VERSION}
Section: video
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_KB}
Depends: libc6 (>= ${MIN_GLIBC})
Maintainer: worxbend <https://github.com/w0rxbend/anime-cam>
Homepage: https://github.com/w0rxbend/anime-cam
Description: Real-time anime face stylizer webcam for OBS Studio
 Single self-contained C++20 binary that captures a V4L2 webcam, detects and
 aligns the face, redraws it and the background with DCT-Net on ncnn Vulkan
 (automatic CPU fallback), blends the result, and serves it as a local MJPEG
 OBS Browser Source and optionally a v4l2loopback virtual camera.
 The embedded SCRFD face detector weights are for non-commercial research use.
EOF
    chmod 0644 -- "${DEB_PKG_ROOT}/DEBIAN/control"

    dpkg-deb --build --root-owner-group "${DEB_PKG_ROOT}" "${DEB_PKG}"
    rm -rf -- "${DEB_ROOT}"
    DEB_ROOT=""
fi

# 6. Per-architecture SHA-256 checksums
(
    cd -- "${DIST_DIR}"
    FILES=("${PKG_BASE}" "${PKG_BASE}.tar.gz")
    DEB_BASENAME="$(basename -- "${DEB_PKG}")"
    if [[ -f "${DEB_BASENAME}" ]]; then
        FILES+=("${DEB_BASENAME}")
    fi
    sha256sum -- "${FILES[@]}" > "SHA256SUMS-${ARCH}.txt"
)

echo "==> Built release artifacts in ${DIST_DIR}:"
ls -lh -- "${DIST_DIR}"
cat -- "${DIST_DIR}/SHA256SUMS-${ARCH}.txt"
