# Contributing to anime-cam

Bug reports, fixes and small features are welcome. For anything larger than a fix (a new
style, a new output, a change to the HTTP API), please open an issue first so the approach
can be agreed before you spend time on it.

Security problems are reported privately: see [SECURITY.md](SECURITY.md).

## Build

Full instructions, including packaging, are in [docs/building.md](docs/building.md). In short:

```bash
# Arch / CachyOS / Manjaro
sudo pacman -S --needed base-devel cmake ninja pkgconf libjpeg-turbo git

# Debian / Ubuntu
sudo apt-get install build-essential cmake ninja-build pkg-config libturbojpeg0-dev git

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The first configure fetches ncnn at the commit pinned in `CMakeLists.txt` and builds it
statically, so the first build takes a few minutes. No Vulkan SDK is needed.

## Tests

```bash
ctest --test-dir build --output-on-failure
```

- Every test is a plain executable in `tests/` that uses the `CHECK` macro from
  `tests/test_macros.hpp` and is registered with `animecam_add_test()` in `CMakeLists.txt`.
  There is no external test framework.
- **Tests must not need a camera**, a display, a GPU or network access: CI runs them on hosted
  runners that have none of these. Use the files in `models/` and synthetic frames; the live
  pipeline can be driven with `--test-source <file.jpg>` and one picture with `--image`.
- Tests that start the HTTP server must not assume a fixed port is free; use
  `start_test_server()` from `tests/test_http_helpers.hpp`, which tries a range of ports.
- The model-heavy tests are slow on a CPU (each test has a 600 s timeout, set in
  `CMakeLists.txt`). Run a subset with
  labels, for example `ctest --test-dir build -L features --output-on-failure`. The labels
  are `core`, `cli`, `server`, `unit`, `capture`, `features`, `vision`, `pipeline` and
  `tsan_safe`.
- A change in behaviour needs a test that fails without it.

### Sanitizer builds

CI runs both of these; please run at least the first one for changes to parsing, image or
threading code. The two options are mutually exclusive, so each gets its own build directory.

```bash
# AddressSanitizer + UndefinedBehaviorSanitizer, all tests
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DANIMECAM_SANITIZERS=ON
cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure

# ThreadSanitizer, the tests labelled tsan_safe
cmake -S . -B build-tsan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DANIMECAM_TSAN=ON -DANIMECAM_EMBED_MODELS=OFF
cmake --build build-tsan -j --target tsan_safe_tests
setarch "$(uname -m)" -R ctest --test-dir build-tsan -L tsan_safe --output-on-failure
```

`setarch -R` switches address-space randomisation off for the test run, as CI does.

## Code style

There is no formatter configuration; match the code around your change. What the existing
code in `src/` does:

- C++20, compiled with `-Wall -Wextra -Wpedantic`. New code should not add warnings.
- 4 spaces, no tabs, opening brace on the same line, lines up to roughly 110 columns.
  `.editorconfig` covers indentation and line endings.
- Everything lives in `namespace acam`; file-local helpers go in an anonymous namespace.
  Headers start with `#pragma once`.
- Names: `snake_case` for functions and variables, `PascalCase` for types and enumerators,
  `kPascalCase` for constants, a trailing underscore for private members (`cfg_`).
- Fallible functions return `bool` (usually `[[nodiscard]]`) and report the reason through a
  `std::string& err` parameter, or return `std::optional`. Check the callers when you change
  a signature.
- Comments say why, state units and ranges, and name the invariant a piece of code protects.
  A header's opening comment explains what the module is for.
- User-visible limits and defaults appear in `--help` (`src/app_config.cpp`). If you change
  one, change the help text, the tests and the documentation in the same commit.
- No new runtime dependencies: the release binary is self-contained, and that is the point of
  the project.

Shell scripts use `bash` with 4-space indentation, YAML uses 2 spaces.

## Where things are

| Directory | Contents |
|---|---|
| `src/capture/` | V4L2 camera and v4l2loopback output, JPEG decode / encode |
| `src/vision/` | ncnn wrappers: face detector, stylizer, person segmenter, GPU info |
| `src/features/` | Face alignment and tracking, image operations, style registry, backdrops, skin smoothing, eyes-only region |
| `src/pipeline/` | Per-frame processing, the live pipeline threads, model loading |
| `src/server/` | HTTP server, MJPEG and Server-Sent-Events channels, the camera and help pages |
| `src/app_config.*`, `src/main.cpp` | Command line, help text, program entry |
| `tests/` | One executable per area |
| `models/` | ncnn model files, their provenance (`README.md`) and checksums (`SHA256SUMS`) |
| `tools/convert/` | Scripts that download and convert the upstream weights |
| `scripts/package.sh`, `packaging/` | Release packaging (tarball, AppImage, `.deb`) |

## Adding a style

A style is a row in the static table in `src/features/style_registry.cpp`; `StyleInfo` in
`style_registry.hpp` documents the fields (public name, head model stem, optional background
model stem, crop convention, colour order, value range, blend mask, licence).

1. Convert the weights to ncnn (`<stem>.ncnn.param` + `<stem>.ncnn.bin`) and put them in
   `models/`. Keep the conversion reproducible: add it to the scripts in `tools/convert/`.
2. Record the licence and checksums as described under [Model weights](#model-weights).
3. Add the stem to `ANIMECAM_EMBED_MODEL_NAMES` in `CMakeLists.txt` so it is embedded.
4. Add the `StyleInfo` entry. A DCT-Net model only needs a `dctnet(...)` line; a network with
   another crop, colour order or value range needs its own constructor like `face_paint()`.
5. Update what names the styles explicitly: the `--style` help text in `src/app_config.cpp`,
   the per-style loops in `scripts/package.sh` and the workflows in `.github/workflows/`,
   the tests that list or count styles, and the style tables in the documentation.

`--list-styles`, `/api/status`, `/help`, the `/camera/<style>` route and the `s` key read the
registry, so they pick the style up by themselves.

## Adding a backdrop preset

The animated presets are procedural: a pure function of preset, time, size and seed, drawn
on the CPU, looping every `kBackdropLoopSeconds` (120 s). No image files are involved.

1. Add an enumerator to `BackdropPreset` in `src/features/backdrop.hpp`.
2. Add the entry to `kRegistry` in `src/features/backdrop.cpp` (lower-case name, label,
   one-line description).
3. Write the `prepare_<name>()` and `row_<name>()` functions (and an optional `post_` hook
   drawn over the sprites) and add the `case` to `preset_ops()`.
4. Keep it deterministic and seamless across the loop: the same timestamp must give the same
   bytes. `tests/backdrop_test.cpp` checks the existing presets; extend it.
5. Update the preset list in the `--backdrop` help text in `src/app_config.cpp` and in the
   documentation.

`--list-backdrops`, `/api/status` and the `b` key read the registry.

## Model weights

The source code is MIT, the weights are not: each model keeps the terms of its authors. A
pull request that adds or replaces a file in `models/` must, in the same change:

- name the upstream project, the exact file and its licence in the table in
  [`models/README.md`](models/README.md), with the upstream checksum where one exists;
- add the sha256 of every new file to `models/SHA256SUMS`
  (`cd models && sha256sum -c SHA256SUMS` must pass);
- add the licence text to `licenses/` and an entry to `THIRD_PARTY_NOTICES.md` if the licence
  is not already there;
- say so clearly if the weights restrict use (non-commercial, research only). Weights whose
  licence does not allow redistribution cannot be added.

Do not add photographs of people as test or documentation images.

## Commits and pull requests

- Work on a branch and open a pull request against `main`. Keep one topic per pull request.
- Commit subjects are short, imperative and capitalised, without a trailing period
  ("Add AppImage packaging", "Fix MJPEG boundary on reconnect"). Use the body for the reason
  and for anything a reviewer would otherwise have to work out.
- Before opening the pull request: the build is warning-free, `ctest` passes, and the
  documentation and `--help` match the code.
- Add a line to the `[Unreleased]` section of [CHANGELOG.md](CHANGELOG.md) for anything a
  user would notice.
- CI must be green before a merge.

## Licence of contributions

anime-cam is released under the [MIT licence](LICENSE). By submitting a contribution you
agree that it is licensed under the same terms and that you have the right to submit it.
