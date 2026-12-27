# anime-cam

Real-time anime / cartoon webcam stylizer for OBS Studio on Linux: one self-contained binary that
redraws your face and background on the GPU and serves the result as an OBS Browser Source, an
MJPEG stream or a virtual camera.

[![CI](https://github.com/w0rxbend/anime-cam/actions/workflows/ci.yml/badge.svg)](https://github.com/w0rxbend/anime-cam/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/w0rxbend/anime-cam)](https://github.com/w0rxbend/anime-cam/releases/latest)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)
[![Platform: Linux amd64 | arm64](https://img.shields.io/badge/platform-Linux%20amd64%20%7C%20arm64-lightgrey)](docs/install.md)

## What it does

- **Six styles**: `3d`, `handdrawn`, `sketch`, `artstyle` (default), `illustration`, `paint`. The
  face is redrawn by a small GAN and, for five of them, the rest of the picture too.
- **Eyes-only mode** (`--region eyes`): only the eyes are redrawn and pasted, colour-matched, into
  the untouched camera picture.
- **Virtual backdrops**: blur, a solid colour, a JPEG of your own, nine animated scenes, or six
  motion-interactive scenes that leave trails, echoes, ripples, ink, fireflies or spirit flames
  behind movement. The backdrop goes in before the style, so the style redraws it too.
- **Face smoothing** (`--beauty`): evens out skin and leaves eyes, brows, lips, hair and beard
  sharp.
- **OBS Browser Source** with one URL per style (`/camera/artstyle`, `/camera/3d`, ...) and every
  runtime setting as a URL parameter.
- **Virtual camera** for browsers and meeting apps through v4l2loopback (`--loopback`).
- **One-shot image mode** (`--image in.jpg --out out.jpg`): stylize a photo and exit.
- **Vulkan GPU inference** (ncnn) with an automatic CPU fallback. About 30 FPS at 1280x720 on an
  AMD RX 580, about 50 FPS in eyes-only mode ([measurements](docs/performance.md)); the CPU path
  is far from real time.
- **One binary**: C++20, static ncnn, TurboJPEG, V4L2 and a built-in HTTP/MJPEG server, with all
  ten models embedded. No Python, no runtime downloads; it depends only on glibc.

![The seven animated backdrop presets](docs/images/backdrops.jpg)

## Install

Requirements: Linux on amd64 or arm64 with glibc 2.35 or newer (Ubuntu 22.04+, Debian 12+,
Fedora 36+, current Arch-based distros) and a V4L2 webcam. A Vulkan driver is optional but needed
for real-time video; without one everything runs on the CPU.

Pick one of the four packages. All hold the same executable; the links always point at the latest
release. For arm64 replace `amd64` with `arm64`.

```bash
# AppImage, any distro
curl -fLO https://github.com/w0rxbend/anime-cam/releases/latest/download/anime-cam-linux-amd64.AppImage
chmod +x anime-cam-linux-amd64.AppImage
./anime-cam-linux-amd64.AppImage --version

# tarball, any distro
curl -fLO https://github.com/w0rxbend/anime-cam/releases/latest/download/anime-cam-linux-amd64.tar.gz
tar -xzf anime-cam-linux-amd64.tar.gz
install -Dm755 anime-cam-linux-amd64/anime-cam ~/.local/bin/anime-cam

# bare executable
curl -fLO https://github.com/w0rxbend/anime-cam/releases/latest/download/anime-cam-linux-amd64
install -Dm755 anime-cam-linux-amd64 ~/.local/bin/anime-cam

# Debian / Ubuntu / Mint / Pop!_OS: the .deb file name contains the version, so resolve it first
curl -fLO "$(curl -fsSL https://api.github.com/repos/w0rxbend/anime-cam/releases/latest \
  | grep -o '"browser_download_url": *"[^"]*_amd64\.deb"' | cut -d'"' -f4)"
sudo apt install ./anime-cam_*_amd64.deb
```

With the GitHub CLI the `.deb` is `gh release download --repo w0rxbend/anime-cam --pattern
'anime-cam_*_amd64.deb'`; or take it from the
[Releases page](https://github.com/w0rxbend/anime-cam/releases/latest).

Verify a download against the release checksums:

```bash
curl -fLO https://github.com/w0rxbend/anime-cam/releases/latest/download/SHA256SUMS.txt
sha256sum -c --ignore-missing SHA256SUMS.txt
```

Vulkan driver packages per distro, the AppImage FUSE note, camera permissions, a systemd user unit
and uninstalling are covered in the [installation guide](docs/install.md).

## Quick start

1. Run it. In a terminal it asks which camera to use; `-d 0` picks one directly.

   ```bash
   anime-cam
   ```

2. In OBS: Sources -> `+` -> Browser, URL `http://127.0.0.1:8788/camera/artstyle`, width and
   height set to the capture size (1280x720 by default).

3. Change the style by changing the URL. Every style has its own address and every runtime
   setting is a query parameter:

   ```text
   http://127.0.0.1:8788/camera/<style>?name=value&name=value
   http://127.0.0.1:8788/camera/3d?backdrop=sakura&beauty=0.5&strength=0.8
   ```

   `http://127.0.0.1:8788/help` lists the address of every style of the running instance, ready
   to copy.

anime-cam must be the only program that opens the webcam: do not also add the physical camera to
OBS as a Video Capture Device.

Keys on the camera page (in OBS: right-click the source -> Interact):

| Key | Action |
|---|---|
| `s` | next style |
| `e` | region: whole face / eyes only |
| `o` | stylize on / off |
| `m` | mirror |
| `[` `]` | strength -0.1 / +0.1 |
| `b` | next backdrop (off, blur, the animated presets) |
| `g` | face smoothing: off / 0.3 / 0.6 / 1.0 |

## Styles

| Style | Look | Redraws the background |
|---|---|---|
| `3d` | smooth 3D animation-film character | yes |
| `handdrawn` | hand-drawn cartoon with soft outlines | yes |
| `sketch` | monochrome pencil sketch | yes |
| `artstyle` (default) | bold painted art-poster look | yes |
| `illustration` | detailed storybook illustration | yes |
| `paint` | painterly portrait, face only | no, the camera image is kept |

Select one with `--style <name>`, `/camera/<name>` or the `s` key. Details and limits:
[features guide](docs/features.md).

## Backdrops

| `--backdrop` / `backdrop=` | What is behind you |
|---|---|
| `off` | the real background (default) |
| `blur`, `blur:<0.1..4>` | the real room, blurred |
| `aurora`, `sunset`, `sakura`, `starfield`, `speedlines`, `bokeh`, `sky`, `neon`, `rain` | animated presets, looping every 120 s |
| `trails`, `echo`, `ripples`, `ink`, `fireflies`, `aura` | motion-interactive presets that react to your movement (trails, silhouette echoes, water ripples, sumi-e ink, fireflies, rising aura) |
| `#rrggbb`, `green`, `blue`, `black`, `white`, `gray` | one colour (in a URL the hex digits without the `#`: `backdrop=ff8800`) |
| `<file.jpg>` | your own picture; command line only, never over HTTP |

## URL parameters

The most useful ones; the full table with every allowed value is in the
[OBS guide](docs/obs-guide.md#url-parameters).

| Parameter | Values | Effect |
|---|---|---|
| `region` | `face`, `eyes` | whole head, or only the eyes |
| `strength` | `0`..`1` | how much of the style is blended over the camera picture |
| `stylize` | `1`, `0` | style on, or off (backdrop and smoothing only) |
| `backdrop` | see above | what replaces your room |
| `beauty` | `0`..`1` | face smoothing, `0` is off |
| `mirror` | `1`, `0` | flip the picture for every viewer |
| `fit` | `cover`, `contain` | this source only: fill and crop, or letterbox |
| `debug` | `1`, `0` | this source only: overlay with fps, timings and ignored URL values |

There is one camera and one pipeline, so these settings are shared by every viewer: with several
sources open, the one that loaded last wins.

## Documentation

| Guide | Contents |
|---|---|
| [Installation](docs/install.md) | all install methods, Vulkan drivers, camera access, start at login, uninstall |
| [OBS guide](docs/obs-guide.md) | Browser Source setup, per-style URLs, all URL parameters, keys, debug overlay, virtual camera |
| [Features](docs/features.md) | styles, eyes-only mode, virtual background, face smoothing, how it works, limitations |
| [CLI reference](docs/cli.md) | every command-line option |
| [HTTP API](docs/http-api.md) | endpoints, `/api/control`, telemetry fields |
| [Performance](docs/performance.md) | measurements and tuning |
| [Troubleshooting](docs/troubleshooting.md) | symptoms, causes, fixes |
| [Building](docs/building.md) | dependencies, CMake options, tests, sanitizers, packaging |
| [Models](models/README.md) | provenance, licences, conventions and conversion of the embedded networks |

## Build from source

```bash
sudo apt-get install build-essential cmake ninja-build pkg-config libturbojpeg0-dev git
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/anime-cam --list-styles
```

The first configure fetches the pinned ncnn commit and builds it statically, which takes a few
minutes. Other distros, CMake options, sanitizer builds and packaging:
[building guide](docs/building.md).

## Licences

The anime-cam source code is released under the [MIT License](LICENSE). The embedded model weights
keep their authors' terms:

| Component | Licence |
|---|---|
| DCT-Net stylizers (`dctnet_*`) | Apache-2.0 |
| AnimeGANv2 `face_paint_512_v2` | MIT |
| `matting_large` person matte (Longpipe) | MIT |
| `pphumanseg` person mask (PP-HumanSeg) | Apache-2.0 |
| SCRFD face detector (InsightFace) | **non-commercial research use only** |
| ncnn, libjpeg-turbo | BSD-3-Clause; IJG / BSD-3-Clause / zlib |

**The SCRFD weights are embedded in every binary, so a built anime-cam is not cleared for
commercial use as it stands.**

Sources, notices and full licence texts: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md),
[licenses/](licenses/README.md) and [models/README.md](models/README.md).

## Project

- [Changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
