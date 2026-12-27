# Performance

Measured frame rates and per-stage times, what they depend on, and which options trade quality
for speed. All numbers come from one machine; treat them as an indication, not a promise.

[Back to README](../README.md)

## Test machine and method

- AMD Radeon RX 580 (Mesa RADV, Vulkan with fp16 storage), Ryzen 7 5700X, an Arch-based distro.
- 1280x720, 300 frames per run, fed from a still image through the full live pipeline
  (`--test-source`), not from a live camera.
- The machine was under other load during most runs (load average 10-18).

Nothing here has been measured on other GPUs or against a live camera, where the camera's own
frame rate is the ceiling.

## GPU (Vulkan)

Times are milliseconds per frame; the background and face paths run in parallel, so the total is
less than the sum.

| Configuration | Output FPS | Detect | Background | Head | Composite | Total |
|---|---|---|---|---|---|---|
| `3d`, defaults | 30.0 | 8.0 | 24.2 | 21.6 | 2.2 | 31.7 |
| `handdrawn --background original --max-faces 2` | 49.3 | 8.4 | 0 | 9.2 | 2.6 | 20.2 |
| `paint` | 16.4 | 7.8 | 0 | 50.0 | 3.2 | 60.9 |
| `artstyle` (default), 120 FPS source | 30.8 | 9.1 | 25.4 | 22.7 | 0.7 | 32.5 |
| `artstyle --region eyes`, 120 FPS source | 53.3 | 8.6 | 0 | 9.2 | 0.9 | 18.7 |

The last two rows were measured later than the rest, over 400 frames on an otherwise idle machine.

The GPU is shared with whatever else draws on it. A later run on the same card, while another
Vulkan camera application was running, gave 24.0 FPS for `artstyle` (41.4 ms per frame) and
46.9 FPS for `artstyle --region eyes` (21.8 ms). Expect numbers between the two sets when OBS
encodes on the same GPU.

JPEG encoding adds about 3.7 ms on its own thread. Switching style while running took about
0.75 s, with the old style still being served during the load.

## Virtual background and face smoothing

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

## CPU

With `--cpu` (Ryzen 7 5700X, 4 threads, same 1280x720 source, machine under heavy other load):

| Configuration | Output FPS | Per frame |
|---|---|---|
| `artstyle` | 1.1 | 879 ms |
| `artstyle --background original` | 3.4 | 296 ms |
| `artstyle --region eyes` | 4.5 | 223 ms |
| `paint` | 0.6 | 1622 ms |

An idle CPU will do somewhat better, but not by an order of magnitude. The CPU path is fine for
`--image`, not for live video.

## Measure it on your hardware

```bash
anime-cam --test-source some-photo.jpg --max-frames 300 -v
```

`--max-frames` makes the pipeline process frames even when nobody is watching and stops after
that many; `-v` prints the timings. On a running instance the same numbers are in the `?debug=1`
overlay and in `/api/state` (`fps`, `capture_fps`, `stylize_ms` and the per-stage times, see
[telemetry](http-api.md#telemetry-fields)).

## What limits the frame rate

- **The camera.** Output never exceeds what the webcam delivers. In dim light many webcams
  lengthen exposure and drop to 10-15 FPS whatever the GPU does: compare `capture_fps` with `fps`.
- **The GPU.** If `stylize_ms` is above 33, a 30 FPS camera cannot be kept up with. OBS's encoder
  and games compete for the same GPU.
- **Idle.** While nothing consumes the output (no viewer, no pending snapshot, no `--loopback`)
  frames are skipped before any inference, so an unused instance costs almost nothing.

## Options that make it faster

| Option | Effect | Cost |
|---|---|---|
| `--region eyes` | no background model; about 19 ms instead of 32 ms per frame | only the eyes are stylized |
| `--background original` | no background model | the stylized face sits on an unmodified picture |
| `--bg-width 480` (256..1280, default 640) | smaller input for the background model | softer background |
| `--bg-every 2` (1..10) | background redrawn every n-th frame | the background lags on motion |
| a DCT-Net style instead of `paint` | `paint` reaches about 16 FPS at 720p, the DCT-Net styles 30 | |
| `--backdrop off`, `--beauty 0` | no matte, no compositing | |

Options that make it slower: `--fp32` (about 2x; only for driver problems), `--max-faces 2..4`
(roughly 10-20 ms per extra face) and `--cpu`.

`--detect-gpu` moves the face detector to the GPU. The default is the CPU, which keeps the GPU
free for the stylizer; whether the GPU detector helps on a given machine was not measured.
