# anime-cam

Real-time anime / cartoon webcam for OBS Studio on Linux. One native C++20 binary captures a V4L2
webcam, finds your face, redraws the face and the rest of the picture with a small GAN on the GPU
(ncnn + Vulkan), and serves the result to OBS as a Browser Source, an MJPEG stream, or a
v4l2loopback virtual camera.

No Python, no ONNX Runtime, no model downloads at run time: the networks are compiled into the
binary. It is a sibling of [obs-smartcam](https://github.com/w0rxbend/obs-smartcam) and uses the
same stack (CMake + Ninja, static ncnn with Vulkan, TurboJPEG, V4L2, a hand-written HTTP/MJPEG
server).

- Six built-in styles; the default is `artstyle`. Each has its own OBS address
  (`/camera/artstyle`, `/camera/3d`, ...) and [every setting is a URL parameter](#obs-browser-source-configure-everything-from-the-url).
  `s` on the camera page cycles through them.
- Whole face plus redrawn background, or only the eyes (`--region eyes`, key `e`).
- Optional [virtual background and face smoothing](#virtual-background-and-face-smoothing) before
  the style: `--backdrop sakura --beauty 0.5` (keys `b` and `g`).
- About 30 FPS at 1280x720 on an AMD RX 580, about 50 FPS in eyes-only mode
  ([measurements](#performance)).

## Run on any Linux distro with AMD graphics (Vulkan)

### What you need

- An x86_64 Linux with glibc 2.35 or newer: Ubuntu 22.04+, Debian 12+, Fedora 36+, openSUSE Leap
  15.6+ / Tumbleweed, any current Arch-based distro.
- A Vulkan 1.x driver for the GPU. For AMD that is Mesa RADV, which most desktop installs already
  have.
- A V4L2 webcam.

The release binary is self-contained: ncnn, the JPEG codec and the models are linked in, and it
depends only on glibc. It loads `libvulkan.so.1` at run time when that library exists and falls
back to the CPU when it does not. There is nothing else to install.

### Install

Releases are published on the
[Releases page](https://github.com/w0rxbend/anime-cam/releases) with these assets (an `arm64` set
with the same names is built too):

| Asset | Use |
|---|---|
| `SHA256SUMS.txt` | checksums of all of the above |

All four hold the same executable. Check a download with
`sha256sum -c --ignore-missing SHA256SUMS.txt`, then use one of:

```bash
# AppImage, any distro
chmod +x anime-cam-linux-amd64.AppImage
./anime-cam-linux-amd64.AppImage --list-styles

# tarball, any distro
tar -xzf anime-cam-linux-amd64.tar.gz
install -Dm755 anime-cam-linux-amd64/anime-cam ~/.local/bin/anime-cam

# Debian / Ubuntu / Mint / Pop!_OS
sudo apt install ./anime-cam_*_amd64.deb

# bare executable
install -Dm755 anime-cam-linux-amd64 ~/.local/bin/anime-cam
```

The AppImage takes the same options as `anime-cam` and can be renamed or moved (for example to
`~/.local/bin/anime-cam`). It mounts itself with FUSE (`fusermount` or `fusermount3` on the
`PATH`; no `libfuse` needed). Where FUSE is not available, such as in a container, put
`--appimage-extract-and-run` first or set `APPIMAGE_EXTRACT_AND_RUN=1`: it then unpacks to
`${TMPDIR:-/tmp}/appimage_extracted_<hash>` (about 60 MB, reused and left there) and runs from
that directory. If neither works, take the tarball.

Do not unpack the tarball next to the bare executable: it unpacks into a directory that is also
called `anime-cam-linux-amd64` and would replace the executable.

If the Releases page is empty, build from source ([below](#build-from-source)); the commands in
this section then apply to `./build/anime-cam`.

### Vulkan driver packages

| Distro | Driver and loader | `vulkaninfo` |
|---|---|---|
| Arch, CachyOS, Manjaro, EndeavourOS | `sudo pacman -S --needed vulkan-radeon vulkan-icd-loader` | `vulkan-tools` |
| Debian, Ubuntu, Mint, Pop!_OS | `sudo apt install mesa-vulkan-drivers libvulkan1` | `vulkan-tools` |
| Fedora | `sudo dnf install mesa-vulkan-drivers vulkan-loader` | `vulkan-tools` |
| openSUSE | `sudo zypper install libvulkan_radeon libvulkan1` | `vulkan-tools` |
| NixOS | `hardware.graphics.enable = true;` (RADV comes with it) | `vulkan-tools` |

Other distros: install Mesa's Vulkan drivers and the Vulkan loader, whatever the packages are
called there. Intel (Mesa ANV) and NVIDIA drivers expose the same Vulkan API and are expected to
work, but only AMD was tested.

### Check that Vulkan sees the card

```bash
vulkaninfo --summary        # should list your Radeon with driverName = radv
anime-cam --image some-photo.jpg --out /tmp/out.jpg
```

The last line of the second command, and the `Backend  :` line at every start, name the device
that does the work:

```text
Backend  : Vulkan fp16 (AMD Radeon RX 580 Series (RADV POLARIS10))
```

`Backend  : CPU 4T` together with `Warning: no Vulkan GPU found; running on the CPU` means the
driver or `libvulkan.so.1` is missing. There is no option that lists GPUs (`--list-devices` lists
cameras). At startup ncnn prints a few lines per Vulkan device on stderr, each starting with the
device index (`[0 AMD Radeon RX 580 Series (RADV POLARIS10)] ...`), and a wrong `--gpu` index
answers with the list of the devices that exist.

### Hardware notes

- **Old Radeon cards.** RADV needs the `amdgpu` kernel driver. GCN 1.0 / 1.1 cards (HD 7000,
  R7 / R9 200 and 300 series such as the R9 270, 280, 290, 390) were driven by the older `radeon`
  driver, which has no Vulkan, until kernel 6.19 made `amdgpu` their default. On older kernels boot
  with `radeon.si_support=0 amdgpu.si_support=1` (GCN 1.0) or
  `radeon.cik_support=0 amdgpu.cik_support=1` (GCN 1.1); see the
  [Arch wiki on AMDGPU](https://wiki.archlinux.org/title/AMDGPU). Cards older than GCN (HD 6000 and
  before) have no Vulkan driver at all: use `--cpu`. None of these cards was tested.
- **AMDVLK or RADV.** Any conformant Vulkan driver should do. RADV is what was tested; AMD stopped
  developing AMDVLK in September 2025 in favour of RADV, so there is no reason to install it.
- **Two GPUs (laptop iGPU + dGPU, or two cards).** All Vulkan devices are visible to the program,
  so `DRI_PRIME` is not needed. Without `--gpu` ncnn picks its default device; `--gpu <index>`
  selects another one, with the index from the startup lines. Software rasterizers such as llvmpipe
  are refused as a `--gpu` choice.
- **No usable GPU.** `--cpu` (or a missing driver) runs everything on the CPU. That is fine for
  `--image`, not for live video: on a Ryzen 7 5700X with the default 4 threads at 1280x720 the
  default style ran at about 1 FPS, `--background original` at about 3 FPS and `--region eyes` at
  about 4.5 FPS. These were measured while the machine was busy with other work, so an idle CPU
  will do somewhat better, but not by an order of magnitude.

### Camera access

```bash
anime-cam --list-devices     # index, path, name and formats of every capture device
anime-cam -d 0               # by index, by path (/dev/video2) or by part of the name (-d brio)
```

On a desktop session systemd-logind gives the logged-in user access to `/dev/video*`. Where it
does not (a bare TTY setup, a service outside the session), add the user to the `video` group:
`sudo usermod -aG video "$USER"`, then log in again.

V4L2 hands a camera to one program at a time. anime-cam must be the only one that opens it: remove
the physical webcam from OBS (Video Capture Device), and close browser tabs or meeting apps that
hold it, otherwise the one that starts second fails with "Device or resource busy". The camera
stays open, with its LED on, for as long as anime-cam runs.

### Into OBS (native or Flatpak)

Sources -> `+` -> Browser, URL `http://127.0.0.1:8788/camera/artstyle` (one address per style),
width and height set to the capture size (1280x720 by default). Flatpak OBS has network access, so
it reaches `127.0.0.1` on the host the same way; no Flatpak override is needed. URL parameters and
keys are listed under
[OBS Browser Source: configure everything from the URL](#obs-browser-source-configure-everything-from-the-url).

### Virtual camera for other applications (v4l2loopback)

| Distro | Package |
|---|---|
| Arch, CachyOS, Manjaro | `v4l2loopback-dkms` (plus the headers of your kernel, e.g. `linux-headers`) |
| Debian, Ubuntu, Mint, Pop!_OS | `v4l2loopback-dkms` |
| Fedora | `akmod-v4l2loopback` from [RPM Fusion Free](https://rpmfusion.org/Configuration); Fedora's own repositories do not carry it |
| openSUSE | `v4l2loopback-kmp-default` |

```bash
sudo modprobe v4l2loopback video_nr=10 card_label=anime-cam exclusive_caps=1
anime-cam --loopback /dev/video10        # add --no-server to run without HTTP
```

Then pick the `anime-cam` camera in the browser or meeting app. With Secure Boot the module has to
be signed, which is distro-specific. This output path is implemented and unit-tested, but it has
not been run against a real loopback device yet.

### Start at login

`~/.config/systemd/user/anime-cam.service`:

```ini
[Unit]
Description=anime-cam

[Service]
ExecStart=%h/.local/bin/anime-cam --device 0 --quiet
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now anime-cam.service
journalctl --user -u anime-cam.service -f     # startup lines and warnings
```

The service keeps the webcam open the whole time, but costs almost no CPU or GPU while OBS is not
showing the source: frames are stylized only when someone is watching.

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Warning: no Vulkan GPU found; running on the CPU` | No Vulkan driver or loader. Install the packages above and check `vulkaninfo --summary`. On an old Radeon see "Old Radeon cards" |
| `Backend` names `llvmpipe` | Only Mesa's software Vulkan driver is installed (`vulkan-swrast`, `libvulkan_lvp`, or the `lvp` part of `mesa-vulkan-drivers`) and the real one is missing or not loading. Fix the GPU driver, or use `--cpu`, which is the faster of the two software paths |
| `Error: --gpu N is not a usable Vulkan device (...)` | The message lists the valid indices; pick one of them or drop `--gpu` |
| "Device or resource busy" when opening the camera | Another program holds the webcam (OBS Video Capture Device, a browser, another anime-cam). Close it there |
| "Permission denied" on `/dev/videoN` | See "Camera access" |
| Black, blank or garbage face or picture on the GPU | Try `--fp32` (no half-float storage; about 2x slower). If that fixes it, the driver's fp16 path is at fault: update Mesa |
| Low FPS although `stylize_ms` is small | The camera is the limit. In dim light many webcams lengthen exposure and drop to 10-15 FPS: compare `capture_fps` with `fps` in `?debug=1` or `/api/state`, add light, or turn off the camera's automatic exposure priority (`v4l2-ctl -d /dev/video0 -L` lists the controls; the name varies by camera) |
| Low FPS and `stylize_ms` above 33 | The GPU is the limit, often because OBS or a game shares it. Use `--region eyes`, `--bg-width 480`, `--bg-every 2` or `--background original` |
| `bind(127.0.0.1:8788) failed: Address already in use` | Another anime-cam or another program has the port. Use `--port <n>` and the same port in the OBS URL |

### What was tested

- **Tested on real hardware:** one machine, an AMD Radeon RX 580 on an Arch-based distro (CachyOS)
  with Mesa RADV, using still images and a still image fed through the live pipeline
  (`--test-source`). All performance numbers in this README come from it.
- **Tested in CI, CPU only:** the release workflow runs the portable binary, the tarball and the
  `.deb` in stock `ubuntu:22.04`, `ubuntu:24.04`, `debian:12`, `fedora:latest` and
  `archlinux:latest` containers with nothing else installed. Those containers have no GPU, so this
  proves that the binary starts and stylizes a photo there, not that Vulkan works there.
- **Expected to work, not tested:** other AMD cards, Intel and NVIDIA GPUs, openSUSE, NixOS,
  Flatpak OBS, the v4l2loopback output, the systemd unit above, GCN 1.0 / 1.1 cards, multi-GPU
  selection, and the `arm64` build on any GPU.

## How it works

```mermaid
flowchart LR
    cam[V4L2 webcam<br/>MJPEG / YUYV] --> det[SCRFD face detector<br/>5 landmarks, CPU]
    det --> track[Landmark smoothing<br/>+ similarity alignment]
    track --> head[DCT-Net head model<br/>288x288 aligned crop, GPU]
    cam --> bg[DCT-Net background model<br/>frame downscaled to 640 px wide, GPU]
    head --> blend[Inverse warp + alpha blend<br/>head over upscaled background]
    bg --> blend
    blend --> jpeg[TurboJPEG]
    jpeg --> http[HTTP: /camera, /video, /snapshot.jpg]
    blend --> loop[v4l2loopback device]
```

- **Face**: SCRFD gives five landmarks; they are smoothed over time and used to cut the 288x288
  aligned crop the DCT-Net head model was trained on. The stylized crop is warped back and blended
  with the official DCT-Net alpha mask.
- **Background**: a second DCT-Net model redraws the whole frame at reduced resolution (640 px wide
  by default) and is upscaled. A stylized face on an untouched photo looks like a mask, so this is
  on by default (`--background original` turns it off).
- **Threads**: capture and control on the main thread, one vision thread, one JPEG / loopback sink
  thread, a helper thread for the background model and one for loading a style while the previous
  one keeps running.
- **Before the style** (optional): a person-matting network cuts you out and puts you in front of
  a chosen backdrop, and the skin of the tracked face is smoothed. Everything above then works on
  that picture. See [Virtual background and face smoothing](#virtual-background-and-face-smoothing).
- **Idle**: while nobody is watching (no HTTP viewer and no `--loopback`) nothing is stylized.

## Build from source

```bash
# Arch / CachyOS / Manjaro
sudo pacman -S --needed base-devel cmake ninja pkgconf libjpeg-turbo git

# Debian / Ubuntu
sudo apt-get install build-essential cmake ninja-build pkg-config libturbojpeg0-dev git

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The first configure fetches ncnn at the commit pinned in `CMakeLists.txt` (with its glslang
submodule) unless `third_party/ncnn` already exists, and builds it statically, so the first build
takes a few minutes. No Vulkan SDK is needed to build; at run time a Vulkan driver (Mesa RADV /
ANV, NVIDIA) is used when present, otherwise inference falls back to the CPU, which is much slower.

`./scripts/package.sh` builds the stripped self-contained binary, a `.tar.gz`, an AppImage (needs
`mksquashfs` and downloads the pinned AppImage runtime; skipped with a warning without them) and a
`.deb` into `dist/`. It requires a static `libturbojpeg.a` (shipped by `libturbojpeg0-dev` on Debian / Ubuntu,
not by Arch's `libjpeg-turbo`; a normal build on Arch links `libturbojpeg.so` dynamically instead).
The result needs at least the glibc of the machine it was built on, so release builds are made on
Ubuntu 22.04 (glibc 2.35); `scripts/package.sh --help` shows how to do that in a container.

Run it:

```bash
./build/anime-cam --list-devices        # which cameras exist
./build/anime-cam                       # asks which camera to use
./build/anime-cam -d 0 --style 3d       # or pick one directly
./build/anime-cam -d 0 --style 3d --region eyes      # only the eyes are redrawn
./build/anime-cam --image me.jpg --out me-anime.jpg --style 3d   # one photo, no camera
```

## OBS setup

**Browser Source (recommended).** Sources -> `+` -> Browser, URL
`http://127.0.0.1:8788/camera/artstyle`, width / height set to the capture size (1280x720 by
default). The style and every other setting come from the URL: see
[the next section](#obs-browser-source-configure-everything-from-the-url).

Keys on the page (in OBS: right-click the source -> Interact):

| Key | Action |
|---|---|
| `s` | next style |
| `e` | region: whole face / eyes only |
| `o` | stylize on / off |
| `m` | mirror |
| `[` `]` | strength -0.1 / +0.1 |
| `b` | next virtual background (off, blur, the animated presets) |
| `g` | face smoothing: off / 0.3 / 0.6 / 1.0 |

A Media Source pointed at `http://127.0.0.1:8788/video` (raw MJPEG) also works.

**Virtual camera (any application).** See
[Virtual camera for other applications](#virtual-camera-for-other-applications-v4l2loopback).

anime-cam owns the webcam. Do not also add the physical camera to OBS as a Video Capture Device
(see [Camera access](#camera-access)).

## OBS Browser Source: configure everything from the URL

Each style has its own page. Paste one of these into the URL field of a Browser Source and the
source switches anime-cam to that style when it loads:

| Style | Browser Source URL |
|---|---|
| `3d` | `http://127.0.0.1:8788/camera/3d` |
| `handdrawn` | `http://127.0.0.1:8788/camera/handdrawn` |
| `sketch` | `http://127.0.0.1:8788/camera/sketch` |
| `artstyle` | `http://127.0.0.1:8788/camera/artstyle` |
| `illustration` | `http://127.0.0.1:8788/camera/illustration` |
| `paint` | `http://127.0.0.1:8788/camera/paint` |
| whatever is active | `http://127.0.0.1:8788/camera` (changes nothing unless parameters are given) |

The names are exact: lower case, no trailing slash; anything else under `/camera/` is a `404`.
`http://127.0.0.1:8788/help` shows the same list with the host and port of the running instance,
ready to copy, and `GET /api/status` has it as `camera_urls`.

Every runtime setting is a query parameter of these pages, `?name=value&name=value`. The first
nine are the parameters of [`POST /api/control`](#http-api), with the same names and values:

| Parameter | Values | Effect |
|---|---|---|
| `style` | `3d`, `handdrawn`, `sketch`, `artstyle`, `illustration`, `paint` | Style to draw. `/camera/<style>` is the short form; if both are given the path wins |
| `region` | `face`, `eyes` | Redraw the whole head, or only the eyes |
| `strength` | `0`..`1` | How much of the style is blended over the camera picture (values outside are clamped) |
| `stylize` | `1`, `0` | Style on, or off (camera picture with backdrop and smoothing only) |
| `background` | `stylized`, `original` | Whether the style also redraws what is behind you |
| `backdrop` | `none` (or `off`), `blur`, `blur:<0.1..4>`, `aurora`, `sunset`, `sakura`, `starfield`, `speedlines`, `bokeh`, `sky`, `green`, `blue`, `black`, `white`, `gray`, a hex colour **without the `#`** (`ff8800` or `f80`), `image` | What replaces your room. `image` re-selects the picture given with `--backdrop <file>` on the command line; a file can never be named in a URL |
| `beauty` | `0`..`1` | Face smoothing, `0` is off |
| `beauty_detail` | `0`..`1` | Share of the finest skin texture that is kept; lower is smoother |
| `mirror` | `1`, `0` | Flip the picture in the pipeline: every viewer, `/video` and the virtual camera see it. Same switch as `--mirror` and the `m` key |
| `fit` | `cover` (default), `contain` | This source only: fill and crop, or letterbox |
| `flip` | `1`, `0` | This source only: flip the picture in the page with CSS. With `mirror=1` as well the two cancel out |
| `debug` | `1`, `0` | This source only: overlay with fps, timings, the live settings and every URL value that was ignored |

Booleans are `1` and `0` only. A `#` starts the fragment of a URL, so a colour is written as bare
hex digits, `backdrop=ff8800`; the percent-encoded `backdrop=%23ff8800` works as well. A parameter
that is left out is not touched.

Examples:

```text
# art style on the sakura backdrop, light smoothing, slightly blended
http://127.0.0.1:8788/camera/artstyle?backdrop=sakura&beauty=0.5&region=face&strength=0.8&fit=cover

# only the eyes are redrawn, flat orange behind you
http://127.0.0.1:8788/camera/3d?region=eyes&backdrop=ff8800

# no style at all: blurred room and strong, porcelain-like smoothing
http://127.0.0.1:8788/camera?stylize=0&backdrop=blur:2&beauty=0.6&beauty_detail=0.2

# mirrored sketch, letterboxed, with the overlay to check that every value was accepted
http://127.0.0.1:8788/camera/sketch?mirror=1&fit=contain&debug=1
```

How the settings are applied:

- **One pipeline, last one wins.** There is one camera and one set of models on the GPU, so
  `style`, `backdrop` and the other pipeline settings are shared by every viewer, `/video` and the
  virtual camera. With two sources that ask for different things, both show what the one that
  loaded last asked for. Only `fit`, `flip` and `debug` belong to a single source.
- **When.** The page sends its settings once when it loads and once more when it finds that
  anime-cam was restarted, so a source configures a fresh instance by itself. Nothing is re-sent
  on a timer and two sources never fight. To make a scene switch re-apply the settings of its
  source, tick "Refresh browser when scene becomes active" in the source's properties.
- **Afterwards.** Keys and `POST /api/control` change the live setting as before; the URL is not
  applied again until the page reloads or anime-cam restarts.
- **Bad values never break the picture.** A value that is not accepted (`strength=abc`,
  `backdrop=nosuch`, a misspelt parameter) is ignored, the rest of the URL still applies, and the
  `debug=1` overlay names it. An unknown style in the path (`/camera/nosuch`) is a `404`.
- **A style that is still loading.** The switch takes a moment on the GPU. The request is not
  repeated; the overlay reads `style <name> (loading)` until the new style is drawn.
- **`mirror`.** `?mirror=1` used to flip the picture in the page only. It now sets the pipeline
  mirror, like the same parameter of `/api/control`; the picture of an existing
  `/camera?mirror=1` source looks the same (except together with `--mirror`, where the two flips
  used to cancel out). The page-only flip is `flip=1`.

The page itself only ever issues the same `POST /api/control` requests shown under
[HTTP API](#http-api); opening a URL with `GET` alone changes nothing on the server.

## Styles

| `--style` | Look | Model | Background model | Weights licence |
|---|---|---|---|---|
| `3d` | smooth 3D animation-film character | DCT-Net | yes | Apache-2.0 |
| `handdrawn` | hand-drawn cartoon with soft outlines | DCT-Net | yes | Apache-2.0 |
| `sketch` | monochrome pencil sketch | DCT-Net | yes | Apache-2.0 |
| `artstyle` (default) | bold painted art-poster look | DCT-Net | yes | Apache-2.0 |
| `illustration` | detailed storybook illustration | DCT-Net | yes | Apache-2.0 |
| `paint` | painterly portrait, face only | AnimeGANv2 `face_paint_512_v2` | no, camera image is kept | MIT |

`handdrawn` has a dedicated background network; for the other four DCT-Net styles the official
background model is the same file as the head model, so that one is used for both. `./build/anime-cam --list-styles` prints this list from the binary.

### Eyes only: `--region eyes`

With `--region eyes` (key `e`, or `POST /api/control?region=eyes`) the head model still redraws the
aligned face crop, but only two feathered patches around the eyes are pasted into the otherwise
untouched camera picture. Each patch is colour-matched to the skin around that eye, follows the
detected eye positions, and fades out when the head turns so far that the eye is hidden. The
background model does not run at all, so `--background` is ignored in this mode and a frame costs
about 19 ms instead of 32 ms. It works with every style (`paint` included).

Limits: at a strong head turn the far eye is small and partly hidden, so its patch is weak or
fades out entirely. How well the patch sits in the photo depends on the style: on the test photo
`3d` and `paint` blended most naturally, and `artstyle` draws heavy dark eyes with a shadow under
them. Glasses were not tested.

## Virtual background and face smoothing

Two optional steps run on the camera picture **before** any style: the room behind you is replaced
by a backdrop, and the skin of your face is smoothed. Because they come first, the style redraws
the new background as well.

```bash
anime-cam --style 3d --backdrop sakura --beauty 0.5        # cherry-blossom scene, redrawn
anime-cam --style artstyle --backdrop blur                 # your room, blurred, then stylized
anime-cam --region eyes --beauty 0.6                       # anime eyes on a smoothed real face
anime-cam --no-stylize --backdrop '#204060' --beauty 0.6   # plain virtual background, no style
anime-cam --no-stylize --backdrop ~/Pictures/room.jpg      # a JPEG, scaled to cover the frame
anime-cam --image me.jpg --out out.jpg --style artstyle --backdrop sky --backdrop-time 12
anime-cam --list-backdrops
```

Order of operations:

```
camera -> mirror -> person matte (GPU) -> person over the backdrop -> skin smoothing -> style
          face detector (CPU), at the same time as the matte
```

- **Styles**: the head crop, the background model and the `--strength` blend all work on the
  pre-processed picture. With `--background original` the backdrop is shown as drawn.
- **`--region eyes`**: the pre-processed picture is the base the eye patches are pasted into.
- **`--no-stylize`** (or `o`): what is left is a plain virtual background with smoothing.

`--backdrop <what>` (key `b` cycles the named ones, `POST /api/control?backdrop=<what>`):

| Value | Backdrop |
|---|---|
| `off` | keep the real background (default) |
| `blur`, `blur:<0.1..4>` | the real room, blurred; the person is kept out of the blur so no halo forms |
| `aurora`, `sunset`, `sakura`, `starfield`, `speedlines`, `bokeh`, `sky` | animated scenes made of large soft shapes and few colours, so that a style pass does not make them flicker; they loop every 120 s |
| `#rrggbb`, `#rgb`, `green`, `blue`, `black`, `white`, `gray` | one colour (`backdrop=rrggbb`, without the `#`, in a URL) |
| `<file.jpg>` | a JPEG picture, centre-cropped to cover the frame. Command line only: the HTTP API never takes a file name, it can only switch back to this picture with `backdrop=image` |

`--backdrop` is not `--background`: `--backdrop` chooses what is behind you, `--background
stylized|original` says whether the style also redraws whatever is behind you.

`--beauty <0..1>` (key `g`: off, 0.3, 0.6, 1.0) evens out skin on the tracked faces. It is limited
to skin-coloured areas inside the face oval and leaves eyes, brows, lips, hair and beard texture
alone. `--beauty-detail <0..1>` is the share of the finest skin texture that is kept (default
0.35; 0 looks like porcelain).

The person matte comes from `matting_large` (Longpipe, MIT weights) on the GPU and from the
cheaper `pphumanseg` (PP-HumanSeg, Apache-2.0) with `--cpu`; `--matting-model` forces one. Both are
embedded. If the matte cannot be computed, the frame shows the backdrop alone (telemetry
`backdrop_only`) rather than your room.

Cost at 1280x720 on the RX 580, measured through the live pipeline with one MJPEG viewer while
the machine was busy (load average 11-15) and another Vulkan camera application shared the GPU, so
read the differences rather than the absolute numbers:

| Configuration | Output FPS | Matte | Backdrop + smoothing | Total per frame |
|---|---|---|---|---|
| `artstyle` | 22 | 0 | 0 | 45 ms |
| `artstyle --backdrop sakura --beauty 0.5` | 19 | 8.8 | 6.5 | 52 ms |
| `--no-stylize --backdrop blur --beauty 0.6` | 67 | 8.9 | 5.3 | 14.5 ms |

The matte runs while the face detector works, so a style pays about 7 ms for both steps
together.

Limits:

- **Mask edges.** The matte is computed at 640x400 for one frame at a time. Loose strands of hair
  come out as a soft blob that still carries the colour of the real room, thin objects in your hand
  may be cut off, and fast motion can leave a thin fringe. A dark room behind a bright backdrop
  shows it most.
- **Nobody in the picture.** Either network can take a poster, a flag or a face on a screen for a
  person. Nothing checks that somebody is there.
- **Smoothing is nearly invisible under the styles at full strength.** It shows with `--region eyes`, `--no-stylize`, `--background
  original` at reduced `--strength`, and mildly with `artstyle` and `3d`.
- **Blur keeps your room recognisable** at low strengths; use a preset or a colour for privacy.
- **Not tried on a live camera**: only on still frames fed through the live pipeline, so behaviour
  on real motion, in a real room and with a real beard is not verified.

## Performance

Measured on an AMD Radeon RX 580 (Mesa RADV, Vulkan with fp16 storage) at 1280x720, 300 frames per
run, fed from a still image through the full live pipeline (`--test-source`) while the machine was
under other load (load average 10-18). Times are milliseconds per frame; the background and face
paths run in parallel, so the total is less than the sum.

| Configuration | Output FPS | Detect | Background | Head | Composite | Total |
|---|---|---|---|---|---|---|
| `3d`, defaults | 30.0 | 8.0 | 24.2 | 21.6 | 2.2 | 31.7 |
| `handdrawn --background original --max-faces 2` | 49.3 | 8.4 | 0 | 9.2 | 2.6 | 20.2 |
| `paint` | 16.4 | 7.8 | 0 | 50.0 | 3.2 | 60.9 |
| `artstyle` (default), 120 FPS source | 30.8 | 9.1 | 25.4 | 22.7 | 0.7 | 32.5 |
| `artstyle --region eyes`, 120 FPS source | 53.3 | 8.6 | 0 | 9.2 | 0.9 | 18.7 |

The last two rows were measured later than the rest, over 400 frames on an otherwise idle machine.

The GPU is shared with whatever else draws on it. A later run on the same card, while another
Vulkan camera application was running, gave 24.0 FPS for `artstyle` (41.4 ms per frame) and 46.9 FPS
for `artstyle --region eyes` (21.8 ms). Expect numbers between
the two sets when OBS encodes on the same GPU.

On the CPU (`--cpu`, Ryzen 7 5700X, 4 threads, same 1280x720 source, machine under heavy other
load): `artstyle` 1.1 FPS (879 ms per frame), `artstyle --background original` 3.4 FPS (296 ms),
`artstyle --region eyes` 4.5 FPS (223 ms), `paint` 0.6 FPS (1622 ms).

JPEG encoding adds about 3.7 ms on its own thread. Switching style while running took about
0.75 s, with the old style still being served during the load. None of this has been
measured on other GPUs or against a live camera, where the camera's own frame rate is the ceiling; `--test-source <jpg> --max-frames 300 -v`
reproduces the measurement on your hardware.

## Limitations

- **You will not look like yourself.** Every style redraws the face; identity, age and fine
  expression are largely lost. `--strength` blends some of the original
  back in, and `--region eyes` keeps your own face apart from the eyes.
- **Beards and hard light.** The models were trained mostly on clean-shaven, evenly lit faces.
  `handdrawn` in particular tends to erase or smear a beard and to turn hard side light into
  patches; `artstyle`, the default, copes better. Hands or objects over
  the face and strong head turns can also break the stylized face or make it flicker.
- **Eyes-only is weak on the far eye.** At strong yaw the far eye's patch fades or disappears, and
  with `artstyle` the redrawn eyes are visibly a different medium than the photo.
- **Only the main face by default.** Other faces get just the background model, which flattens
  their features. `--max-faces 2..4` stylizes more at roughly 10-20 ms per extra face.
- **Face-only looks like a mask.** With `--background original` (and always with `paint`) the
  stylized face sits on an unmodified photo.
- **Frame rate is capped by the camera.** Output never exceeds what the webcam delivers, and many
  webcams fall to 10-15 FPS in dim light whatever the GPU does (see Troubleshooting).
- **`paint` is slow.** About 16 FPS at 720p on the RX 580; the DCT-Net styles reach 30.
- **One GPU, shared.** The head and background networks compete for the same GPU, and so do OBS's
  encoder and any game. The detector runs on the CPU by default to leave the GPU to the stylizer.
- **No camera sharing.** anime-cam must be the only program that opens the webcam.
- **Linux only**, V4L2 cameras only. CPU inference (`--cpu`, or no Vulkan driver) works but is far
  from real time (1-5 FPS at 720p, see Performance).
- **Not yet verified:** the `--loopback` output path and camera hot-unplug recovery have not been
  exercised on real devices, and face tracking was tuned on still images rather than live motion.
  One GPU model was tested (see [What was tested](#what-was-tested)).

## CLI reference

This is what `anime-cam --help` prints; `--help` is the authority if they ever differ.

### Camera

| Option | Default | Description |
|---|---|---|
| `-l`, `--list-devices` | | List V4L2 capture devices and exit |
| `-d`, `--device <sel>` | prompt | Camera by index (`0`), path (`/dev/video2`) or part of its name (`brio`). If omitted: prompts in a terminal, otherwise picks the first real (non-loopback) camera |
| `--width <px>` | `1280` | Capture width, 64..8192 |
| `--height <px>` | `720` | Capture height, 64..8192 |
| `--fps <n>` | `30` | Capture frame rate, 1..1000 |
| `--mirror` | off | Flip the output horizontally (selfie view) |
| `--test-source <file.jpg>` | | Run the live pipeline on a still JPEG instead of a camera (scaled to `--width` x `--height`, fed at `--fps`) |

### Anime style

| Option | Default | Description |
|---|---|---|
| `--list-styles` | | List available styles and exit |
| `--style <name>` | `artstyle` | `artstyle`, `3d`, `handdrawn`, `sketch`, `illustration` or `paint` |
| `--region <face\|eyes>` | `face` | What the style replaces: the whole head, or only the eyes (colour-matched and pasted into the untouched camera picture; no background model runs, so `--background` is ignored) |
| `--style-size <px>` | `0` | Face crop size fed to the stylizer, 128..1024; `0` = model default (288, `paint`: 384). Other sizes usually look worse |
| `--strength <0..1>` | `1.0` | Blend of stylized vs. original pixels |
| `--background <mode>` | `stylized` | `stylized` (redrawn by the style's background model; styles without one keep the camera image) or `original` |
| `--bg-width <px>` | `640` | Width the frame is scaled to for the background model, 256..1280; smaller is faster and softer |
| `--bg-every <n>` | `1` | Re-stylize the background every n-th frame, 1..10; higher is faster but the background lags on motion |
| `--no-stylize` | | Start in passthrough (toggle live with `o` or `/api/control`) |

### Virtual background and face smoothing

| Option | Default | Description |
|---|---|---|
| `--list-backdrops` | | List the virtual backgrounds and exit |
| `--backdrop <what>` | `off` | What is put behind you before the style runs: `off`, `blur` or `blur:<0.1..4>`, `#rrggbb` (also `green`, `blue`, `black`, `white`, `gray`), a preset (`aurora`, `sunset`, `sakura`, `starfield`, `speedlines`, `bokeh`, `sky`) or a JPEG file. Not the same as `--background` |
| `--backdrop-time <s>` | `0` | `--image` only: the moment of an animated backdrop that is drawn, 0..86400 s |
| `--beauty <0..1>` | `0` | Face smoothing strength; `0` = off |
| `--beauty-detail <0..1>` | `0.35` | Share of the finest skin texture that is kept; lower is smoother |
| `--matting-model <name>` | `auto` | `matting_large`, `pphumanseg`, or `auto` (`matting_large` on the GPU, `pphumanseg` with `--cpu` or when Vulkan is not usable) |

### Face tracking

| Option | Default | Description |
|---|---|---|
| `--face-model <name>` | `scrfd_2.5g_kps` | `scrfd_2.5g_kps` (fast, embedded) or `scrfd_10g_kps` (most accurate; not embedded: loaded from a `models/` directory next to the binary or its parent, as in a source checkout, or from `--models-dir`) |
| `--face-size <px>` | `320` | Detector input long edge, 160..960. Raise to 480 / 640 if you sit far from the camera |
| `--face-conf <f>` | `0.5` | Detection confidence threshold, 0.05..0.99 |
| `--detect-every <n>` | `1` | Run the detector every n-th frame, 1..10 |
| `--smoothing <f>` | `1.0` | Landmark smoothing strength, 0..4; 0 = raw landmarks, higher = steadier but laggier |
| `--max-faces <n>` | `1` | Stylize up to n faces, 1..4 |
| `--detect-gpu` | off | Run the face detector on the GPU instead of the CPU |

### Output

| Option | Default | Description |
|---|---|---|
| `--host <ip>` | `127.0.0.1` | HTTP bind IPv4 address |
| `-p`, `--port <port>` | `8788` | HTTP port, 1..65535 |
| `--jpeg-quality <n>` | `88` | MJPEG / snapshot / `--out` quality, 1..100 |
| `--loopback <dev>` | | Also write frames to a v4l2loopback device (`/dev/videoN`, or just `N`) |
| `--no-server` | | Do not start the HTTP server (requires `--loopback`) |

### One-shot image mode

| Option | Default | Description |
|---|---|---|
| `--image <file.jpg>` | | Stylize one JPEG instead of a camera, then exit |
| `--out <file.jpg>` | `anime-cam-out.jpg` | Where to write the result |

### Inference and runtime

| Option | Default | Description |
|---|---|---|
| `--models-dir <dir>` | | Load `.ncnn.param` / `.bin` files from `<dir>` instead of the models built into the binary. The DCT-Net blend mask `dctnet_alpha_288.gray` is also taken from `<dir>` when it is there, otherwise the built-in one is used. Styles whose files are missing from `<dir>` are left out of `/api/status`. |
| `--cpu` | | Force CPU inference (no Vulkan; much slower) |
| `--gpu <index>` | `-1` | Vulkan device index, 0..63; `-1` = ncnn default |
| `--fp32` | | Disable fp16 storage on the GPU (about 2x slower); try it if the picture has artifacts or is black |
| `--threads <n>` | `min(4, cores)` | CPU threads, 1..64 |
| `--max-frames <n>` | `0` | Stop after n processed frames (processes even when nobody is watching); 0 = run until Ctrl+C |
| `-q`, `--quiet` | | No live status line |
| `-v`, `--verbose` | | Extra diagnostics (timings, device and model details) |
| `-V`, `--version` | | Show version and exit |
| `-h`, `--help` | | Show help and exit |

Exit status: `0` success (including `--help`, `--version`, `--list-*` and a clean Ctrl+C), `1`
runtime failure (camera, models, GPU, server or loopback could not be used), `2` invalid command
line.

## HTTP API

All routes are on `http://<host>:<port>` (default `http://127.0.0.1:8788`). The server binds to
localhost by default and has no authentication; think before using `--host 0.0.0.0`.

| Method | Route | Description |
|---|---|---|
| GET | `/camera/<style>`, `/camera` (also `/`, `/camera.html`) | Browser-source page with a transparent background; one address per style and [every setting as a URL parameter](#obs-browser-source-configure-everything-from-the-url) |
| GET | `/help` | The Browser Source URL of every style, ready to copy, and the table of URL parameters |
| GET | `/video` (aliases `/stream`, `/camera.mjpg`) | MJPEG stream |
| GET | `/snapshot.jpg` | Latest frame as a single JPEG. Without a viewer the request itself starts a frame and waits up to 5 s for it (503 after that) |
| GET | `/api/status`, `/health` | Static info: name, version, backend, detector, source, size, fps, styles, `camera_urls` (style name -> `/camera/<style>`), regions, `backdrops` (the names `backdrop=` takes besides colours; off is listed as `none`, and `off` is accepted too), `matting`, `instance` (a token that differs in every run) |
| GET | `/api/state` | Latest telemetry as JSON |
| GET | `/api/events` | The same telemetry as Server-Sent Events, about 4 per second |
| POST | `/api/control` | Live control through query parameters (below) |

`POST /api/control` parameters, any combination:

| Parameter | Values |
|---|---|
| `style` | a style name from the table above |
| `stylize` | `0` or `1` |
| `strength` | `0`..`1` |
| `mirror` | `0` or `1` |
| `background` | `stylized` or `original` |
| `region` | `face` or `eyes` |
| `backdrop` | `off`, `blur`, `blur:<0.1..4>`, a preset name, a colour name, a hex colour as `rrggbb` / `rgb` (or `%23rrggbb`: a literal `#` cannot travel in a query), or `image` (the picture given with `--backdrop <file>`). Anything that looks like a file name is answered with `400` |
| `beauty` | `0`..`1` |
| `beauty_detail` | `0`..`1` |

```bash
curl -X POST 'http://127.0.0.1:8788/api/control?style=handdrawn&strength=0.8'
curl -X POST 'http://127.0.0.1:8788/api/control?backdrop=sakura&beauty=0.5'
curl -X POST 'http://127.0.0.1:8788/api/control?backdrop=204060'
curl -s http://127.0.0.1:8788/api/state
```

An unknown style, background, region or backdrop name, and a style whose model is not installed,
is ignored with a warning on stderr; the response is still `204`, the other values of the request
apply, and the telemetry counts it in `rejected` and explains the latest one in `rejected_note`
(shown by the `?debug=1` overlay). Telemetry fields include `fps`,
`stylize_ms`, `face`, `faces`, `style` (requested), `active_style`, `loading`, `backend`,
`strength`, `mirror`, `background`, `region`, `backdrop` (`none` when off, a preset name,
`#rrggbb`, `blur:<n>` or `image`), `backdrop_only` (no person matte: only the backdrop is shown), `beauty`,
`beauty_detail`, per-stage timings (`detect_ms`, `seg_ms` for the person matte, `pre_ms` for
backdrop compositing plus smoothing, `bg_ms`, `head_ms`, `composite_ms`, `encode_ms`), `capture_fps`, `idle`, `frames`
and `dropped`. `idle` is true while nothing consumes the output (no viewer, no pending snapshot, no
loopback), which is when frames are skipped before any inference.

If a network keeps failing at run time (GPU device lost, out of video memory), the affected part
of the picture stays the camera image, `backend` reads `... - inference failing`, and after three
such frames the style is reloaded, on the CPU if a reload on Vulkan does not help. Each step is
reported on stderr.

## Models

The binary embeds 10 ncnn models (about 34 MB): the SCRFD 2.5g detector, five DCT-Net head
models, one DCT-Net background model, `face_paint_512_v2` and the two person-mask networks of
the virtual background (`matting_large`, `pphumanseg`), plus the DCT-Net blend mask.
They live in `models/`, with checksums in `models/SHA256SUMS` and full provenance in
[models/README.md](models/README.md).

To regenerate them from the upstream files:

```bash
tools/convert/convert_all.sh              # download, convert, compare against models/SHA256SUMS
PARITY=1 tools/convert/convert_all.sh     # also compare the fp16 output with an fp32 conversion
```

The script rewrites the files in `models/` in place (`OUT=<dir>` converts somewhere else) and then
checks them against `models/SHA256SUMS`. `PARITY=1` measures how far the new fp16 files are from an
fp32 conversion of the same upstream weights, on `models/test.jpg`; it does not compare with the
files that were in `models/` before.

The DCT-Net conversion (`tools/convert/pb2ncnn.py`, TensorFlow `.pb` to ncnn) needs only numpy.
The `paint` model goes through torch, ONNX and pnnx, and the mask through OpenCV; the Python
packages and versions are listed in the header of `convert_all.sh`. `PARITY=1` additionally needs
the ncnn Python binding built from the pinned commit.

## Credits and licences

The anime-cam source code is released under the [MIT License](LICENSE). The model weights keep
their authors' terms:

| Component | Source | Licence |
|---|---|---|
| DCT-Net stylizers (`dctnet_*`) | [menyifang/DCT-Net](https://github.com/menyifang/DCT-Net) (Men et al., SIGGRAPH 2022), weights from DAMO Academy on ModelScope | Apache-2.0 |
| `face_paint_512_v2` | [bryandlee/animegan2-pytorch](https://github.com/bryandlee/animegan2-pytorch) | MIT |
| `matting_large` person matte | [sb2702/longpipe](https://github.com/sb2702/longpipe), converted with `tools/convert/convert_matting.py` | MIT |
| `pphumanseg` person mask | [PP-HumanSeg](https://github.com/PaddlePaddle/PaddleSeg/tree/release/2.9/contrib/PP-HumanSeg) via [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg) | Apache-2.0 |
| SCRFD face detector weights | [InsightFace SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd), ncnn files via [nihui/ncnn-android-scrfd](https://github.com/nihui/ncnn-android-scrfd) | **non-commercial research use only** (InsightFace model zoo terms) |
| Inference engine | [Tencent/ncnn](https://github.com/Tencent/ncnn) | BSD-3-Clause |
| JPEG codec | [libjpeg-turbo](https://libjpeg-turbo.org/) | IJG / BSD-3-Clause / zlib |

Because the SCRFD weights are embedded in every binary, a built anime-cam is not cleared for
commercial use as it stands.

The notices and licence texts of everything that ends up inside the binary are collected in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [licenses/](licenses/README.md); the release
tarball carries them as `THIRD-PARTY-NOTICES.txt` and the `.deb` in
`/usr/share/doc/anime-cam/copyright`.
