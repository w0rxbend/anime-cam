# Changelog

All notable changes to anime-cam are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.1] - 2026-12-27

Documentation, CI and repository housekeeping only. The program behaves exactly as in 0.2.0.

### Added

- `CHANGELOG.md`, `CONTRIBUTING.md` and `SECURITY.md`.
- Issue forms for bug reports and feature requests, and a pull request template.
- `.editorconfig` and `.gitattributes`.
- Dependabot configuration that keeps the pinned GitHub Actions up to date.

### Changed

- The documentation is split up: the README is now an overview, and the installation,
  OBS setup, usage, troubleshooting and build guides live in `docs/`.
- Continuous integration runs in its own workflow on pushes and pull requests; the release
  workflow only builds, verifies and publishes the release assets.
- The notes of a GitHub release now include that version's section of this changelog.

## [0.2.0] - 2026-12-27

### Added

- Virtual backdrops (`--backdrop`, `backdrop=` over HTTP, key `b`): the real room blurred
  (`blur`, `blur:<0.1..4>`), one colour (`#rrggbb`, `green`, `blue`, `black`, `white`, `gray`),
  a JPEG picture (command line only) or one of seven animated presets: `aurora`, `sunset`,
  `sakura`, `starfield`, `speedlines`, `bokeh`, `sky`. The backdrop is put behind the person
  before the style runs, so the style redraws it too. `--list-backdrops` lists them and
  `--backdrop-time` picks the moment of an animated preset in `--image` mode.
- Two embedded person-mask networks for the backdrop, chosen with `--matting-model`:
  `matting_large` (the default on the GPU) and `pphumanseg` (the default with `--cpu`).
- Face smoothing (`--beauty`, `--beauty-detail`, `beauty=` and `beauty_detail=` over HTTP,
  key `g`): evens out skin while eyes, brows, lips, hair and beard stay sharp. It also works
  with `--no-stylize`.
- One page per style at `/camera/<style>`, and every runtime setting as a URL query parameter
  (`style`, `stylize`, `strength`, `mirror`, `background`, `region`, `backdrop`, `beauty`,
  `beauty_detail`, plus the page-only `fit`, `flip` and `debug`), so an OBS Browser Source
  configures itself from its URL. Values that are not accepted are ignored and named in the
  `?debug=1` overlay.
- `/help`: a page with the ready-to-copy URL of every style and the parameter table.
- `/api/status` reports `camera_urls`, `backdrops`, `matting` and `instance`.

### Changed

- `?mirror=1` on the camera page now mirrors the pipeline, like `mirror=1` of
  `POST /api/control` and `--mirror`: every viewer, `/video` and the virtual camera see it.
  The old page-only flip is `?flip=1`.
- Internal refactoring across all source areas with no change in behaviour; test helpers are
  shared between the test programs.

### Removed

- The styles `anime`, `design` and `ghibli`. Six styles remain: `3d`, `handdrawn`, `sketch`,
  `artstyle` (default), `illustration` and `paint`.
- The search paths for models that are not built in (`$ANIME_CAM_MODELS`, the XDG data
  directories and `<binary dir>/../share/anime-cam/models`), which only `ghibli` used.
  `--models-dir` is unchanged.
- The `kind` and `external` fields of the style entries in `/api/status`.
- The converter scripts `tools/convert/agv3_to_ncnn.py` and `tools/convert/fetch_ghibli.sh`.

## [0.1.0] - 2026-12-26

First release of the native program. It replaces the earlier Python / ONNX Runtime prototype,
which was never released.

### Added

- A single self-contained C++20 binary: statically linked ncnn with Vulkan inference and a CPU
  fallback (`--cpu`), TurboJPEG, and the models embedded in the executable.
- V4L2 webcam capture with camera selection by index, path or name (`--device`,
  `--list-devices`), plus `--test-source` to run the live pipeline on a still JPEG and
  `--image` / `--out` to convert one picture.
- SCRFD face detection with landmark smoothing, for up to four faces (`--max-faces`).
- Styles `artstyle` (default), `anime`, `3d`, `handdrawn`, `sketch`, `design`, `illustration`
  (DCT-Net) and `paint` (AnimeGANv2 face paint), with a stylized or original background
  (`--background`), and an optional full-frame `ghibli` style whose weights were fetched
  separately.
- Eyes-only mode (`--region eyes`) with per-eye colour matching.
- Built-in HTTP server: the `/camera` page for an OBS Browser Source, the `/video` MJPEG
  stream, `/snapshot.jpg`, `/api/status`, `/api/state`, `/api/events` and
  `POST /api/control`.
- Optional v4l2loopback output (`--loopback`) so other applications see a camera device.
- Release packaging for `amd64` and `arm64`, built on Ubuntu 22.04 (glibc 2.35 baseline):
  AppImage, `.tar.gz`, `.deb` and the bare binary, with `SHA256SUMS.txt`. The `arm64` builds
  are tested in CI on the CPU only.

[Unreleased]: https://github.com/w0rxbend/anime-cam/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/w0rxbend/anime-cam/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/w0rxbend/anime-cam/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/w0rxbend/anime-cam/releases/tag/v0.1.0
