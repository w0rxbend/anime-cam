# CLI reference

Every command-line option of `anime-cam`, grouped as in `anime-cam --help`. This page was written
from the `--help` output of version 0.2.0; `--help` is the authority if they ever differ.

[Back to README](../README.md)

## Synopsis

```text
anime-cam [options]
anime-cam --image <in.jpg> [--out <out.jpg>] [options]
anime-cam --test-source <in.jpg> [options]
```

- Without `--image`, anime-cam opens a camera, starts the HTTP server and runs until Ctrl+C.
- `--image` stylizes one JPEG and exits.
- `--test-source` runs the live pipeline on a still JPEG instead of a camera.

The AppImage takes the same options.

## Camera

| Option | Default | Description |
|---|---|---|
| `-l`, `--list-devices` | | List V4L2 video capture devices and exit |
| `-d`, `--device <sel>` | prompt | Camera by index (`0`, `1`, ...), path (`/dev/video2`) or part of its name (`brio`). If omitted: prompts in a terminal, otherwise picks the first real (non-loopback) camera |
| `--width <px>` | `1280` | Capture width, 64..8192 |
| `--height <px>` | `720` | Capture height, 64..8192 |
| `--fps <n>` | `30` | Capture frame rate, 1..1000 |
| `--mirror` | off | Flip the output horizontally (selfie view) |
| `--test-source <file.jpg>` | | Run the live pipeline on a still JPEG instead of a camera (scaled to `--width` x `--height`, fed at `--fps`); for demos and benchmarks without a webcam |

## Anime style

| Option | Default | Description |
|---|---|---|
| `--list-styles` | | List available styles and exit |
| `--style <name>` | `artstyle` | `artstyle`, `3d`, `handdrawn`, `sketch`, `illustration` or `paint` |
| `--region <face\|eyes>` | `face` | What the style replaces: `face` = the whole head, `eyes` = only the eyes, colour-matched and pasted into the untouched camera picture (no background model runs, so `--background` is ignored and it is faster) |
| `--style-size <px>` | `0` | Face crop size fed to the stylizer, 128..1024; `0` = model default (288, `paint`: 384). The models are tuned for their default; other sizes usually look worse |
| `--strength <0..1>` | `1.0` | Blend of stylized vs. original pixels |
| `--background <mode>` | `stylized` | Everything outside the face: `stylized` (redrawn by the style's background model; styles without one keep the camera image) or `original` |
| `--bg-width <px>` | `640` | Width the frame is scaled to for the background model, 256..1280; smaller is faster and softer |
| `--bg-every <n>` | `1` | Re-stylize the background every n-th frame, 1..10; higher is faster but the background lags on motion |
| `--no-stylize` | | Start in passthrough (toggle live with `o` or `/api/control`) |

## Virtual background and face smoothing

Both are applied to the camera picture before the style, so the style redraws the new background
too; both also work with `--no-stylize`.

| Option | Default | Description |
|---|---|---|
| `--list-backdrops` | | List the virtual backgrounds and exit |
| `--backdrop <what>` | `off` | What is put behind you instead of your room (values below) |
| `--backdrop-time <s>` | `0` | `--image` only: the moment of an animated backdrop that is drawn, 0..86400 s (presets loop every 120 s) |
| `--beauty <0..1>` | `0` | Face smoothing: evens out skin while eyes, brows, lips, hair and beard stay sharp; `0` = off. Clearest with `--region eyes` or `--no-stylize` |
| `--beauty-detail <0..1>` | `0.35` | Share of the finest skin texture that is kept; lower is smoother, `0` looks like porcelain |
| `--matting-model <name>` | `auto` | Network that finds you in the picture: `matting_large` (soft hair and edges), `pphumanseg` (coarser, 3x cheaper on a CPU), or `auto` = `matting_large` on the GPU, `pphumanseg` with `--cpu` or when Vulkan is not usable |

`--backdrop` values:

| Value | Backdrop |
|---|---|
| `off` | keep the real background (default) |
| `blur[:n]` | the real room, blurred (`n` = 0.1..4, default 1) |
| `#rrggbb` | one colour; also `green`, `blue`, `black`, `white`, `gray`. Quote the `#` in a shell: `--backdrop '#204060'` |
| `<preset>` | animated: `aurora`, `sunset`, `sakura`, `starfield`, `speedlines`, `bokeh`, `sky`, `neon`, `rain`; interactive (react to movement): `trails`, `echo`, `ripples`, `ink`, `fireflies`, `aura` |
| `<file.jpg>` | a picture, scaled to cover the frame (command line only, never over HTTP) |

`--backdrop` is not the same as `--background`: `--backdrop` replaces what is behind you,
`--background` says whether the style also redraws whatever is behind you (your room or the
backdrop).

## Face tracking

| Option | Default | Description |
|---|---|---|
| `--face-model <name>` | `scrfd_2.5g_kps` | `scrfd_2.5g_kps` (fast, embedded) or `scrfd_10g_kps` (most accurate; not embedded: loaded from a `models/` directory next to the binary or its parent, as in a source checkout, or from `--models-dir`) |
| `--face-size <px>` | `320` | Detector input long edge, 160..960. Raise to 480 / 640 if you sit far from the camera |
| `--face-conf <f>` | `0.5` | Detection confidence threshold, 0.05..0.99 |
| `--detect-every <n>` | `1` | Run the detector every n-th frame, 1..10 |
| `--smoothing <f>` | `1.0` | Landmark smoothing strength, 0..4; `0` = raw landmarks, higher = steadier but laggier |
| `--max-faces <n>` | `1` | Stylize up to n faces, 1..4 (1 = the main face) |
| `--detect-gpu` | off | Run the face detector on the GPU instead of the CPU (the CPU default keeps the GPU free for the stylizer) |

## Output

| Option | Default | Description |
|---|---|---|
| `--host <ip>` | `127.0.0.1` | HTTP bind IPv4 address. There is no login: a non-loopback address lets anyone who can reach the port watch the camera and use the controls |
| `-p`, `--port <port>` | `8788` | HTTP port, 1..65535 |
| `--jpeg-quality <n>` | `88` | MJPEG / snapshot / `--out` quality, 1..100 |
| `--loopback <dev>` | | Also write frames to a v4l2loopback device (`/dev/videoN`, or just `N`) |
| `--no-server` | | Do not start the HTTP server (requires `--loopback`) |

## One-shot image mode

| Option | Default | Description |
|---|---|---|
| `--image <file.jpg>` | | Stylize one JPEG instead of a camera, then exit |
| `--out <file.jpg>` | `anime-cam-out.jpg` | Where to write the result |

## Inference and runtime

| Option | Default | Description |
|---|---|---|
| `--models-dir <dir>` | | Load `.ncnn.param` / `.bin` files from `<dir>` instead of the models built into the binary. The DCT-Net blend mask `dctnet_alpha_288.gray` is also taken from `<dir>` when it is there, otherwise the built-in one is used. Styles whose files are missing from `<dir>` are left out of `/api/status` |
| `--cpu` | | Force CPU inference (no Vulkan; much slower) |
| `--gpu <index>` | `-1` | Vulkan device index, 0..63; `-1` = ncnn default |
| `--fp32` | | Disable fp16 storage on the GPU (about 2x slower); try it if the picture has artifacts or is black |
| `--threads <n>` | `min(4, cores)` | CPU threads, 1..64 |
| `--max-frames <n>` | `0` | Stop after n processed frames (processes even when nobody is watching); `0` = run until Ctrl+C |
| `-q`, `--quiet` | | No live status line |
| `-v`, `--verbose` | | Extra diagnostics (timings, device and model details) |
| `-V`, `--version` | | Show version and exit |
| `-h`, `--help` | | Show help and exit |

## Examples

```bash
anime-cam -d 0 --style handdrawn --strength 0.85
anime-cam -d brio --width 1920 --height 1080 --face-size 480
anime-cam --loopback 10 --no-server -q
anime-cam --image me.jpg --out me-anime.jpg --style 3d
anime-cam -d 0 --style artstyle --region eyes
anime-cam --style 3d --backdrop sakura --beauty 0.5
anime-cam --no-stylize --backdrop blur --beauty 0.6
anime-cam --test-source me.jpg --max-frames 300 -v
```

## Exit status

| Code | Meaning |
|---|---|
| `0` | success (including `--help`, `--version`, `--list-*`, and a clean Ctrl+C) |
| `1` | runtime failure (camera, models, GPU, server or loopback could not be used) |
| `2` | invalid command line |

## See also

- Settings that can be changed while running: [OBS guide](obs-guide.md#url-parameters) and
  [HTTP API](http-api.md#post-apicontrol).
- What the options do to the picture: [features.md](features.md).
