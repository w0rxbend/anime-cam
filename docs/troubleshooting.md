# Troubleshooting

Symptoms, their causes and fixes, and how to see what anime-cam is doing.

[Back to README](../README.md)

## See what is going on first

- **Startup lines.** Every start prints the device that does the work
  (`Backend  : Vulkan fp16 (...)` or `Backend  : CPU 4T`), the camera, the style and the
  addresses it serves. Under systemd: `journalctl --user -u anime-cam.service -f`.
- **`-v`** adds the detector, the matting network, the stylizer, where the models come from, and
  timings.
- **Debug overlay.** Add `?debug=1` to the Browser Source URL: fps, per-frame time, backend, the
  live settings and every URL value that was ignored. See
  [debug overlay](obs-guide.md#debug-overlay).
- **Telemetry.** `curl -s http://127.0.0.1:8788/api/state` returns the same numbers as JSON
  ([fields](http-api.md#telemetry-fields)).
- **Without OBS.** Open `http://127.0.0.1:8788/camera/artstyle?debug=1` in a browser, or run
  `anime-cam --image some-photo.jpg --out /tmp/out.jpg` to test models and GPU without a camera.

## GPU and Vulkan

| Symptom | Cause and fix |
|---|---|
| `Warning: no Vulkan GPU found; running on the CPU` | No Vulkan driver or loader. Install the [driver packages](install.md#vulkan-driver-packages) and check `vulkaninfo --summary`. On an old Radeon see [hardware notes](install.md#hardware-notes) |
| `Backend` names `llvmpipe` | Only Mesa's software Vulkan driver is installed (`vulkan-swrast`, `libvulkan_lvp`, or the `lvp` part of `mesa-vulkan-drivers`) and the real one is missing or not loading. Fix the GPU driver, or use `--cpu`, which is the faster of the two software paths |
| `Error: --gpu N is not a usable Vulkan device (...)` | The message lists the valid indices; pick one of them or drop `--gpu` |
| Black, blank or garbage face or picture on the GPU | Try `--fp32` (no half-float storage; about 2x slower). If that fixes it, the driver's fp16 path is at fault: update Mesa |
| `backend` reads `... - inference failing` | A network keeps failing at run time (GPU device lost, out of video memory). The affected part of the picture stays the camera image; after three such frames the style is reloaded, on the CPU if a reload on Vulkan does not help. Each step is reported on stderr |

## Camera

| Symptom | Cause and fix |
|---|---|
| "Device or resource busy" when opening the camera | Another program holds the webcam (OBS Video Capture Device, a browser, another anime-cam). Close it there |
| "Permission denied" on `/dev/videoN` | See [camera access](install.md#camera-access): add the user to the `video` group and log in again |
| The wrong camera is used | `anime-cam --list-devices`, then `-d <index>`, `-d /dev/videoN` or `-d <part of the name>` |

## Frame rate

| Symptom | Cause and fix |
|---|---|
| Low FPS although `stylize_ms` is small | The camera is the limit. In dim light many webcams lengthen exposure and drop to 10-15 FPS: compare `capture_fps` with `fps` in `?debug=1` or `/api/state`, add light, or turn off the camera's automatic exposure priority (`v4l2-ctl -d /dev/video0 -L` lists the controls; the name varies by camera) |
| Low FPS and `stylize_ms` above 33 | The GPU is the limit, often because OBS or a game shares it. Use `--region eyes`, `--bg-width 480`, `--bg-every 2` or `--background original`. See [performance.md](performance.md#options-that-make-it-faster) |
| 1-5 FPS | Inference runs on the CPU: check the `Backend  :` line and the first table above |

## OBS and the server

| Symptom | Cause and fix |
|---|---|
| `bind(127.0.0.1:8788) failed: Address already in use` | Another anime-cam or another program has the port. Use `--port <n>` and the same port in the OBS URL |
| The Browser Source stays empty | Check that anime-cam is running and that the port in the URL matches; open the URL in a normal browser. A style name that does not exist (`/camera/nosuch`, a trailing slash, upper case) is a `404` |
| A URL parameter seems to have no effect | Add `debug=1`: the overlay names every value that was ignored. Booleans are `1` / `0` only, and a colour is written without the `#` (`backdrop=ff8800`) |
| Two sources show the same style although their URLs differ | There is one pipeline, so the source that loaded last wins. See [how the settings are applied](obs-guide.md#how-the-settings-are-applied) |
| A scene switch does not bring back the settings of its source | The URL is applied when the page loads. Tick "Refresh browser when scene becomes active" in the source's properties |
| The picture is mirrored twice, or not at all | `mirror=1` (pipeline) and `flip=1` (this page) cancel each other. See [mirror and flip](obs-guide.md#mirror-and-flip) |
| `/snapshot.jpg` answers `503` | No frame arrived within 5 s: the camera delivers nothing, or the pipeline is still starting |

## Picture quality

| Symptom | Cause and fix |
|---|---|
| The face is not found when you sit far from the camera | Raise `--face-size` to 480 or 640 |
| The stylized face jitters or lags | `--smoothing`: higher is steadier but laggier, `0` uses the raw landmarks |
| The backdrop shows with nobody cut out | The person matte could not be computed (telemetry `backdrop_only`, overlay `(no person mask)`) |
| Ragged edges, a fringe or room colour in the hair on a backdrop | A limit of the matte: see [limits](features.md#limits-of-the-virtual-background-and-smoothing). `--matting-model matting_large` gives the softer edges |
| Face smoothing is not visible | It is nearly invisible under a style at full strength; it shows with `--region eyes`, `--no-stylize` or reduced `--strength` |
| Beard erased, patches from hard side light | A limit of the style models: see [limitations](features.md#limitations). `artstyle` copes better than `handdrawn` |

## AppImage

| Symptom | Cause and fix |
|---|---|
| The AppImage does not start (no FUSE, e.g. in a container) | Put `--appimage-extract-and-run` first or set `APPIMAGE_EXTRACT_AND_RUN=1`, or use the tarball. See [AppImage](install.md#appimage-any-distro) |

## Still stuck

Open an issue at <https://github.com/w0rxbend/anime-cam/issues> with the output of
`anime-cam --version`, the startup lines of a run with `-v`, and the contents of `/api/state`.
