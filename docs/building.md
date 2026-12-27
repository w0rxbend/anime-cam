# Building from source

How to compile anime-cam, run its tests, build with sanitizers and produce the release packages.

[Back to README](../README.md)

## Dependencies

- a C++20 compiler (GCC or Clang) with C and assembler support
- CMake 3.20 or newer and Ninja
- pkg-config
- libjpeg-turbo with the TurboJPEG API (headers and library)
- git (the first configure fetches ncnn)

```bash
# Arch / CachyOS / Manjaro
sudo pacman -S --needed base-devel cmake ninja pkgconf libjpeg-turbo git

# Debian / Ubuntu
sudo apt-get install build-essential cmake ninja-build pkg-config libturbojpeg0-dev git
```

On other distros install the equivalents of the list above; only these two were used.

No Vulkan SDK is needed to build. At run time a Vulkan driver (Mesa RADV / ANV, NVIDIA) is used
when present, otherwise inference falls back to the CPU, which is much slower.

## Build

```bash
git clone https://github.com/w0rxbend/anime-cam.git
cd anime-cam
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The first configure fetches ncnn at the commit pinned in `CMakeLists.txt`
(`ANIMECAM_NCNN_COMMIT`, with its glslang submodule) and builds it statically, so the first build
takes a few minutes.

To build offline or to reuse one checkout, put ncnn in `third_party/ncnn` (git-ignored); CMake
uses it instead of fetching and warns if it is not at the pinned commit:

```bash
git clone https://github.com/Tencent/ncnn.git third_party/ncnn
git -C third_party/ncnn checkout <ANIMECAM_NCNN_COMMIT from CMakeLists.txt>
git -C third_party/ncnn submodule update --init --depth 1 glslang
```

The pin matters: the stylizers depend on a Vulkan fix that is in no tagged ncnn release.

Run the result:

```bash
./build/anime-cam --list-devices        # which cameras exist
./build/anime-cam                       # asks which camera to use
./build/anime-cam -d 0 --style 3d       # or pick one directly
./build/anime-cam -d 0 --style 3d --region eyes      # only the eyes are redrawn
./build/anime-cam --image me.jpg --out me-anime.jpg --style 3d   # one photo, no camera
```

Everything in the other guides applies to `./build/anime-cam` as well.

## CMake options

| Option | Default | Effect |
|---|---|---|
| `ANIMECAM_EMBED_MODELS` | `ON` | Embed the ncnn models into the binary. With `OFF` the binary loads them from a `models/` directory next to it or its parent (as in a source checkout) or from `--models-dir` |
| `ANIMECAM_STATIC_TURBOJPEG` | `ON` | Link `libturbojpeg.a` statically when it is available; otherwise the shared library is used |
| `ANIMECAM_REQUIRE_STATIC_TURBOJPEG` | `OFF` | Fail the configure step when `libturbojpeg.a` is not found |
| `ANIMECAM_SANITIZERS` | `OFF` | AddressSanitizer + UndefinedBehaviorSanitizer on the libraries, the executable and the tests |
| `ANIMECAM_TSAN` | `OFF` | ThreadSanitizer on the same targets. Cannot be combined with `ANIMECAM_SANITIZERS` |
| `ANIMECAM_VERSION` | project version | Version string reported by `--version` |

The models that get embedded are the stems listed in `ANIMECAM_EMBED_MODEL_NAMES` in
`CMakeLists.txt`; each must exist in `models/` at configure time. See
[models/README.md](../models/README.md).

A normal build on Arch links `libturbojpeg.so` dynamically, because Arch's `libjpeg-turbo` does
not ship the static library; Debian / Ubuntu's `libturbojpeg0-dev` does.

## Tests

```bash
ctest --test-dir build --output-on-failure          # all tests
ctest --test-dir build -L server                    # one group
ctest --test-dir build -R backdrop_test             # one test
```

| Test | Labels | Covers |
|---|---|---|
| `app_config_test` | `core`, `cli`, `tsan_safe` | command-line parsing |
| `latest_slot_test` | `core`, `tsan_safe` | frame hand-over between threads |
| `server_unit_test` | `server`, `unit`, `tsan_safe` | HTTP parsing and helpers |
| `stream_server_test` | `server`, `tsan_safe` | the HTTP server over real sockets |
| `capture_test` | `capture`, `tsan_safe` | JPEG and V4L2 helpers |
| `features_test`, `eye_region_test`, `backdrop_test`, `skin_smooth_test` | `features`, `tsan_safe` | alignment, tracking, eye patches, backdrops, smoothing |
| `person_segmenter_test`, `vision_test` | `vision` | the networks, loaded from `models/` |
| `pipeline_test` | `pipeline` | the frame pipeline, with models from the source tree |
| `main_cli_test` | `cli` | the built `anime-cam` executable end to end |

The tests need no camera and no GPU. The `vision`, `pipeline` and `cli` tests run inference on
the CPU and take the longest.

## Sanitizer builds

ASan + UBSan, all tests:

```bash
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DANIMECAM_SANITIZERS=ON
cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure
```

ThreadSanitizer, the tests labelled `tsan_safe`:

```bash
cmake -S . -B build-tsan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DANIMECAM_TSAN=ON -DANIMECAM_EMBED_MODELS=OFF
cmake --build build-tsan -j --target tsan_safe_tests
setarch "$(uname -m)" -R ctest --test-dir build-tsan -L tsan_safe --output-on-failure
```

`setarch -R` turns off address-space randomisation for the run, which ThreadSanitizer needs on
some kernels. On Ubuntu 22.04 use GCC 12 for the TSan build
(`-DCMAKE_C_COMPILER=gcc-12 -DCMAKE_CXX_COMPILER=g++-12`): GCC 11's runtime has an interception
bug with glibc 2.35.

`build-*/` directories are git-ignored.

## Packaging with scripts/package.sh

```bash
./scripts/package.sh
```

builds, tests and audits the stripped self-contained binary and writes into `dist/`:

| File | Content |
|---|---|
| `anime-cam-linux-<arch>` | the bare executable |
| `anime-cam-linux-<arch>.tar.gz` | the executable with `README.txt`, `LICENSE` and `THIRD-PARTY-NOTICES.txt` |
| `anime-cam-linux-<arch>.AppImage` | AppImage with a static type-2 runtime |
| `anime-cam_<version>_<arch>.deb` | Debian package |
| `SHA256SUMS-<arch>.txt` | checksums of the above |

Requirements beyond the build dependencies:

- a static `libturbojpeg.a` (shipped by `libturbojpeg0-dev` on Debian / Ubuntu, not by Arch's
  `libjpeg-turbo`), so the script does not complete on Arch;
- `dpkg-dev` and `file`;
- for the AppImage `mksquashfs` (`squashfs-tools`) and `curl`: the script downloads the AppImage
  runtime, pinned by SHA-256. Without them, or without network, the AppImage is skipped with a
  warning unless `ANIMECAM_REQUIRE_APPIMAGE=1`.

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `TARGET_ARCH` | host architecture | `amd64` or `arm64` |
| `ANIMECAM_VERSION` | project version from `CMakeLists.txt` | release version string |
| `BUILD_DIR` | `<repo>/build` | CMake build directory |
| `DIST_DIR` | `<repo>/dist` | output directory |
| `GLIBC_CEILING` | unset | fail if the binary needs a newer glibc than this (e.g. `2.35`) |
| `APPIMAGE_RUNTIME` | unset | path of a type-2 AppImage runtime to use instead of downloading the pinned one (offline builds) |
| `ANIMECAM_REQUIRE_APPIMAGE` | unset | `1`: fail when the AppImage cannot be built |
| `SOURCE_DATE_EPOCH` | now | timestamp for the files inside the AppImage and its AppStream release date |

The result needs at least the glibc of the machine it was built on, so release builds are made on
Ubuntu 22.04 (glibc 2.35). `scripts/package.sh --help` shows how to do that from a newer host in a
container.

## Releases

Releases are built by GitHub Actions for `amd64` and `arm64` on Ubuntu 22.04 runners when a `v*`
tag is pushed: the same packaging script, the sanitizer test runs, a check that the binary runs
from an empty directory and inside stock distro containers, then the assets and a combined
`SHA256SUMS.txt` are published with build provenance attestations. The workflows are in
`.github/workflows/`:

| Workflow | Runs on | Does |
|---|---|---|
| `ci.yml` | pushes to `main` and pull requests (not for documentation-only changes) | lints the workflows and `scripts/package.sh`, then runs the build steps below; `arm64` only on pushes to `main` |
| `build.yml` | called by the other two | per architecture: packaging with all tests and checks, an ASan + UBSan test run and a TSan test run |
| `release.yml` | `v*` tags, or started by hand | builds both architectures, merges the checksums and writes the release notes; only a pushed tag is attested and published |

The version of a release comes from the tag (`v1.2.3` gives `1.2.3`) and is stamped into the
binary and the package names; the project `VERSION` in `CMakeLists.txt` is what a plain source
build reports, so raise it in the commit that gets tagged. The tagged commit must also have a
non-empty `## [<version>] - <date>` section in `CHANGELOG.md`: it becomes the "What's new" part
of the release notes, and the release run fails at its first job without it. Starting
`release.yml` by hand (optionally with a version) is a dry run that does everything except
attesting and publishing and shows the release notes in the run summary.

## Regenerating the models

The binary embeds 10 ncnn models (about 34 MB): the SCRFD 2.5g detector, five DCT-Net head
models, one DCT-Net background model, `face_paint_512_v2` and the two person-mask networks of the
virtual background (`matting_large`, `pphumanseg`), plus the DCT-Net blend mask. They live in
`models/`, with checksums in `models/SHA256SUMS`.

The model files are converted from the upstream weights by the scripts in `tools/convert/`:

```bash
tools/convert/convert_all.sh              # download, convert, compare against models/SHA256SUMS
PARITY=1 tools/convert/convert_all.sh     # also compare the fp16 output with an fp32 conversion
```

The script rewrites the files in `models/` in place (`OUT=<dir>` converts somewhere else) and then
checks them against `models/SHA256SUMS`. `PARITY=1` measures how far the new fp16 files are from an
fp32 conversion of the same upstream weights; it does not compare with the files that were in
`models/` before.

The DCT-Net conversion (`tools/convert/pb2ncnn.py`, TensorFlow `.pb` to ncnn) needs only numpy.
The `paint` model goes through torch, ONNX and pnnx, and the mask through OpenCV; the Python
packages and versions are listed in the header of `convert_all.sh`. `PARITY=1` additionally needs
the ncnn Python binding built from the pinned commit.

Provenance, checksums, tensor conventions and the parity measurements are in
[models/README.md](../models/README.md).
