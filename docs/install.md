# Installation

How to install anime-cam from a release, get Vulkan working, give it the camera, start it at
login and remove it again. To compile it yourself see [building.md](building.md).

[Back to README](../README.md)

## Requirements

- Linux on amd64 (x86_64) or arm64 with glibc 2.35 or newer: Ubuntu 22.04+, Debian 12+,
  Fedora 36+, openSUSE Leap 15.6+ / Tumbleweed, any current Arch-based distro.
- A V4L2 webcam.
- Optional but needed for real-time video: a Vulkan 1.x driver for the GPU. For AMD that is Mesa
  RADV, which most desktop installs already have.

The release binary is self-contained: ncnn, the JPEG codec and the models are linked in, and it
depends only on glibc. It loads `libvulkan.so.1` at run time when that library exists and falls
back to the CPU when it does not. There is nothing else to install.

## Release assets

Releases are published on the [Releases page](https://github.com/w0rxbend/anime-cam/releases).
Each one carries these files for `amd64` and an `arm64` set with the same names:

| Asset | Use |
|---|---|
| `anime-cam-linux-amd64.AppImage` | one file for any distro: `chmod +x` and run it |
| `anime-cam-linux-amd64.tar.gz` | the executable as `anime-cam`, plus `README.txt`, `LICENSE` and `THIRD-PARTY-NOTICES.txt` |
| `anime-cam_<version>_amd64.deb` | Debian / Ubuntu package; installs `/usr/bin/anime-cam`, depends only on `libc6 (>= 2.35)` |
| `anime-cam-linux-amd64` | the bare executable; `chmod +x` and run it from anywhere |
| `SHA256SUMS.txt` | checksums of all of the above |

All four packages hold the same executable.

`https://github.com/w0rxbend/anime-cam/releases/latest/download/<asset>` always resolves to the
newest release, so the commands below do not need a version number. The exception is the `.deb`,
whose file name contains the version.

The arm64 build is produced and run in CI on the CPU only; it has not been tried on any arm64 GPU.

## Verify a download

```bash
curl -fLO https://github.com/w0rxbend/anime-cam/releases/latest/download/SHA256SUMS.txt
sha256sum -c --ignore-missing SHA256SUMS.txt
```

`--ignore-missing` checks only the files that are present in the current directory.

The release workflow also publishes a build provenance attestation for the assets. With the
GitHub CLI:

```bash
gh attestation verify anime-cam-linux-amd64.AppImage --repo w0rxbend/anime-cam
```

## AppImage (any distro)

```bash
curl -fLO https://github.com/w0rxbend/anime-cam/releases/latest/download/anime-cam-linux-amd64.AppImage
chmod +x anime-cam-linux-amd64.AppImage
./anime-cam-linux-amd64.AppImage --list-styles
```

The AppImage takes the same options as `anime-cam` and can be renamed or moved, for example to
`~/.local/bin/anime-cam`.

It mounts itself with FUSE: `fusermount` or `fusermount3` must be on the `PATH`; `libfuse` is not
needed. Where FUSE is not available, such as in a container, put `--appimage-extract-and-run`
first or set `APPIMAGE_EXTRACT_AND_RUN=1`. It then unpacks to
`${TMPDIR:-/tmp}/appimage_extracted_<hash>` (about 60 MB, reused and left there) and runs from
that directory. If neither works, take the tarball.

## Tarball (any distro)

```bash
curl -fLO https://github.com/w0rxbend/anime-cam/releases/latest/download/anime-cam-linux-amd64.tar.gz
tar -xzf anime-cam-linux-amd64.tar.gz
install -Dm755 anime-cam-linux-amd64/anime-cam ~/.local/bin/anime-cam
```

Do not unpack the tarball next to the bare executable: it unpacks into a directory that is also
called `anime-cam-linux-amd64` and would replace the executable.

## Debian package (Debian, Ubuntu, Mint, Pop!_OS)

The file name contains the version, so resolve the newest one first. Any of these works:

```bash
# curl only
curl -fLO "$(curl -fsSL https://api.github.com/repos/w0rxbend/anime-cam/releases/latest \
  | grep -o '"browser_download_url": *"[^"]*_amd64\.deb"' | cut -d'"' -f4)"

# GitHub CLI
gh release download --repo w0rxbend/anime-cam --pattern 'anime-cam_*_amd64.deb'
```

or download it from the
[latest release page](https://github.com/w0rxbend/anime-cam/releases/latest). Then:

```bash
sudo apt install ./anime-cam_*_amd64.deb
```

The package installs `/usr/bin/anime-cam` and the licence notices in
`/usr/share/doc/anime-cam/copyright`.

## Bare executable

```bash
curl -fLO https://github.com/w0rxbend/anime-cam/releases/latest/download/anime-cam-linux-amd64
install -Dm755 anime-cam-linux-amd64 ~/.local/bin/anime-cam
```

Make sure `~/.local/bin` is on your `PATH`.

## Vulkan driver packages

| Distro | Driver and loader | `vulkaninfo` |
|---|---|---|
| Arch, CachyOS, Manjaro, EndeavourOS | `sudo pacman -S --needed vulkan-radeon vulkan-icd-loader` | `vulkan-tools` |
| Debian, Ubuntu, Mint, Pop!_OS | `sudo apt install mesa-vulkan-drivers libvulkan1` | `vulkan-tools` |
| Fedora | `sudo dnf install mesa-vulkan-drivers vulkan-loader` | `vulkan-tools` |
| openSUSE | `sudo zypper install libvulkan_radeon libvulkan1` | `vulkan-tools` |
| NixOS | `hardware.graphics.enable = true;` (RADV comes with it) | `vulkan-tools` |

The commands are for AMD (Mesa RADV). Other distros: install Mesa's Vulkan drivers and the Vulkan
loader, whatever the packages are called there. Intel (Mesa ANV) and NVIDIA drivers expose the
same Vulkan API and are expected to work, but only AMD was tested.

## Check that Vulkan sees the card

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
driver or `libvulkan.so.1` is missing.

There is no option that lists GPUs (`--list-devices` lists cameras). At startup ncnn prints a few
lines per Vulkan device on stderr, each starting with the device index
(`[0 AMD Radeon RX 580 Series (RADV POLARIS10)] ...`), and a wrong `--gpu` index answers with the
list of the devices that exist.

## Hardware notes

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
  will do somewhat better, but not by an order of magnitude. See [performance.md](performance.md).

## Camera access

```bash
anime-cam --list-devices     # index, path, name and formats of every capture device
anime-cam -d 0               # by index, by path (/dev/video2) or by part of the name (-d brio)
```

Without `-d`, anime-cam asks which camera to use when it runs in a terminal; otherwise it picks
the first real (non-loopback) camera.

On a desktop session systemd-logind gives the logged-in user access to `/dev/video*`. Where it
does not (a bare TTY setup, a service outside the session), add the user to the `video` group:
`sudo usermod -aG video "$USER"`, then log in again.

V4L2 hands a camera to one program at a time. anime-cam must be the only one that opens it: remove
the physical webcam from OBS (Video Capture Device), and close browser tabs or meeting apps that
hold it, otherwise the one that starts second fails with "Device or resource busy". The camera
stays open, with its LED on, for as long as anime-cam runs.

## Start at login (systemd user unit)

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

Use `ExecStart=/usr/bin/anime-cam ...` if you installed the `.deb`.

```bash
systemctl --user daemon-reload
systemctl --user enable --now anime-cam.service
journalctl --user -u anime-cam.service -f     # startup lines and warnings
```

The service keeps the webcam open the whole time, but costs almost no CPU or GPU while OBS is not
showing the source: frames are stylized only when someone is watching. This unit has not been
tested.

## Uninstall

anime-cam writes no configuration files and no caches of its own. Remove what you installed:

```bash
# systemd user unit, if you created one
systemctl --user disable --now anime-cam.service
rm ~/.config/systemd/user/anime-cam.service
systemctl --user daemon-reload

# .deb
sudo apt remove anime-cam

# AppImage, tarball or bare executable: delete the file(s) you placed, for example
rm ~/.local/bin/anime-cam

# directory left behind by an AppImage run with --appimage-extract-and-run
rm -r "${TMPDIR:-/tmp}"/appimage_extracted_*
```

The last command removes the unpacked directory of every AppImage that was run that way, not only
anime-cam's; skip it if you use other AppImages in that mode.

## What was tested

- **Tested on real hardware:** one machine, an AMD Radeon RX 580 on an Arch-based distro (CachyOS)
  with Mesa RADV, using still images and a still image fed through the live pipeline
  (`--test-source`). All performance numbers in this documentation come from it.
- **Tested in CI, CPU only:** the release workflow runs the portable binary, the tarball and the
  `.deb` in stock `ubuntu:22.04`, `ubuntu:24.04`, `debian:12`, `fedora:latest` and
  `archlinux:latest` containers with nothing else installed. Those containers have no GPU, so this
  proves that the binary starts and stylizes a photo there, not that Vulkan works there.
- **Expected to work, not tested:** other AMD cards, Intel and NVIDIA GPUs, openSUSE, NixOS,
  Flatpak OBS, the v4l2loopback output, the systemd unit above, GCN 1.0 / 1.1 cards, multi-GPU
  selection, and the `arm64` build on any GPU.

## Next steps

- Add it to OBS: [obs-guide.md](obs-guide.md).
- Use it as a camera in other applications:
  [virtual camera](obs-guide.md#virtual-camera-for-other-applications-v4l2loopback).
- Something does not work: [troubleshooting.md](troubleshooting.md).
