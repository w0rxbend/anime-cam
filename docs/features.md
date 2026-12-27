# Features

What anime-cam does to the picture: the styles, the eyes-only mode, the virtual background, face
smoothing, the networks behind them, and where each of them falls short.

[Back to README](../README.md)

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
- **Before the style** (optional): a person-matting network cuts you out and puts you in front of
  a chosen backdrop, and the skin of the tracked face is smoothed. Everything above then works on
  that picture. See [Virtual background and face smoothing](#virtual-background-and-face-smoothing).
- **Threads**: capture and control on the main thread, one vision thread, one JPEG / loopback sink
  thread, a helper thread for the background model and one for loading a style while the previous
  one keeps running.
- **Idle**: while nobody is watching (no HTTP viewer and no `--loopback`) nothing is stylized.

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
background model is the same file as the head model, so that one is used for both.
`anime-cam --list-styles` prints this list from the binary.

Ways to select a style:

| Where | How |
|---|---|
| Command line | `--style <name>` |
| OBS Browser Source | `/camera/<name>` (see the [OBS guide](obs-guide.md#one-url-per-style)) |
| Camera page | key `s` cycles through them |
| HTTP | `POST /api/control?style=<name>` |

Switching while running took about 0.75 s on the test machine; the old style keeps being served
during the load.

Related options:

- `--strength <0..1>` blends the stylized picture with the original (default 1.0; keys `[` `]`).
- `--background stylized|original` says whether the style also redraws everything outside the
  face. Styles without a background model (`paint`) always keep the camera image.
- `--no-stylize` starts in passthrough; key `o` or `stylize=0|1` toggles it live.
- `--max-faces <1..4>` stylizes more than the main face.

## Eyes only: `--region eyes`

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

```text
camera -> mirror -> person matte (GPU) -> person over the backdrop -> skin smoothing -> style
          face detector (CPU), at the same time as the matte
```

- **Styles**: the head crop, the background model and the `--strength` blend all work on the
  pre-processed picture. With `--background original` the backdrop is shown as drawn.
- **`--region eyes`**: the pre-processed picture is the base the eye patches are pasted into.
- **`--no-stylize`** (or `o`): what is left is a plain virtual background with smoothing.

### Backdrops

`--backdrop <what>` (key `b` cycles the named ones, `POST /api/control?backdrop=<what>`):

| Value | Backdrop |
|---|---|
| `off` | keep the real background (default) |
| `blur`, `blur:<0.1..4>` | the real room, blurred; the person is kept out of the blur so no halo forms. `blur` is `blur:1` |
| `aurora`, `sunset`, `sakura`, `starfield`, `speedlines`, `bokeh`, `sky`, `neon`, `rain` | animated scenes made of large soft shapes and few colours, so that a style pass does not make them flicker; they loop every 120 s |
| `trails`, `echo`, `ripples`, `ink`, `fireflies`, `aura` | motion-interactive animated scenes that track changes in the person mask across live frames and leave traces behind your movement (base scene loops every 120 s) |
| `#rrggbb`, `#rgb`, `green`, `blue`, `black`, `white`, `gray` | one colour (`backdrop=rrggbb`, without the `#`, in a URL) |
| `<file.jpg>` | a JPEG picture, centre-cropped to cover the frame. Command line only: the HTTP API never takes a file name, it can only switch back to this picture with `backdrop=image` |

The animated presets, rendered without a style and with nobody in the frame:

![The seven animated backdrop presets](images/backdrops.jpg)

| Preset | Scene |
|---|---|
| `aurora` | night sky with slowly flowing green and violet aurora curtains |
| `sunset` | evening sky over the sea with a low sun and drifting clouds |
| `sakura` | soft pink sky, cherry blossom and slowly falling petals |
| `starfield` | deep night sky with twinkling stars drifting in parallax |
| `speedlines` | anime action burst: radial speed lines around the centre |
| `bokeh` | dark evening backdrop with large drifting discs of light |
| `sky` | summer sky with big drifting cumulus clouds over green hills |
| `neon` | synthwave sunset with a sliced sun, mountains and a scrolling neon grid |
| `rain` | rainy night city with warm streetlight bokeh and falling rain streaks |
| `trails` | *(interactive)* neon ribbons that glow and shift cyan -> magenta -> violet behind movement |
| `echo` | *(interactive)* vibrant multi-colour anime silhouette afterimages trailing behind movement |
| `ripples` | *(interactive)* moonlit water with 2D physical ripples radiating from movement |
| `ink` | *(interactive)* dark sumi-e ink and subtle vermilion wash blooming on warm paper |
| `fireflies` | *(interactive)* twilight forest where movement scatters and spawns glowing fireflies |
| `aura` | *(interactive)* anime spirit flames rising around your outline, flaring gold on movement |

`--backdrop-time <s>` picks the moment of an animated backdrop that `--image` draws (0..86400 s,
default 0).

`--backdrop` is not `--background`: `--backdrop` chooses what is behind you, `--background
stylized|original` says whether the style also redraws whatever is behind you.

### Face smoothing

`--beauty <0..1>` (key `g`: off, 0.3, 0.6, 1.0) evens out skin on the tracked faces. It is limited
to skin-coloured areas inside the face oval and leaves eyes, brows, lips, hair and beard texture
alone. `--beauty-detail <0..1>` is the share of the finest skin texture that is kept (default
0.35; 0 looks like porcelain).

### Matting models

The backdrop needs to know which pixels are the person. Two networks are embedded:

| `--matting-model` | Source | Character |
|---|---|---|
| `matting_large` | Longpipe, MIT weights | soft hair and edges; the default on the GPU |
| `pphumanseg` | PP-HumanSeg, Apache-2.0 | coarser, about 3x cheaper on a CPU; the default with `--cpu` or when Vulkan is not usable |
| `auto` (default) | | picks between the two as described |

If the matte cannot be computed, the frame shows the backdrop alone (telemetry `backdrop_only`)
rather than your room. Input sizes, conversion and measured cost of both networks are in
[models/README.md](../models/README.md#person-segmentation-virtual-background).

### Cost

The matte runs while the face detector works, so a style pays about 7 ms for both steps
together. The measured table is in [performance.md](performance.md#virtual-background-and-face-smoothing).

### Limits of the virtual background and smoothing

- **Mask edges.** The matte is computed at 640x400 for one frame at a time. Loose strands of hair
  come out as a soft blob that still carries the colour of the real room, thin objects in your hand
  may be cut off, and fast motion can leave a thin fringe. A dark room behind a bright backdrop
  shows it most.
- **Nobody in the picture.** Either network can take a poster, a flag or a face on a screen for a
  person. Nothing checks that somebody is there.
- **Smoothing is nearly invisible under the styles at full strength.** It shows with
  `--region eyes`, `--no-stylize`, `--background original` at reduced `--strength`, and mildly with
  `artstyle` and `3d`.
- **Blur keeps your room recognisable** at low strengths; use a preset or a colour for privacy.
- **Not tried on a live camera**: only on still frames fed through the live pipeline, so behaviour
  on real motion, in a real room and with a real beard is not verified.

## One-shot image mode

`--image <file.jpg>` stylizes one JPEG with the same pipeline and exits; `--out` names the result
(default `anime-cam-out.jpg`). No camera is opened and no server is started.

```bash
anime-cam --image me.jpg --out me-anime.jpg --style 3d
```

`--test-source <file.jpg>` is different: it runs the live pipeline, server included, on a still
JPEG instead of a camera, for demos and benchmarks without a webcam.

## Limitations

- **You will not look like yourself.** Every style redraws the face; identity, age and fine
  expression are largely lost. `--strength` blends some of the original back in, and
  `--region eyes` keeps your own face apart from the eyes.
- **Beards and hard light.** The models were trained mostly on clean-shaven, evenly lit faces.
  `handdrawn` in particular tends to erase or smear a beard and to turn hard side light into
  patches; `artstyle`, the default, copes better. Hands or objects over the face and strong head
  turns can also break the stylized face or make it flicker.
- **Eyes-only is weak on the far eye.** At strong yaw the far eye's patch fades or disappears, and
  with `artstyle` the redrawn eyes are visibly a different medium than the photo.
- **Only the main face by default.** Other faces get just the background model, which flattens
  their features. `--max-faces 2..4` stylizes more at roughly 10-20 ms per extra face.
- **Face-only looks like a mask.** With `--background original` (and always with `paint`) the
  stylized face sits on an unmodified photo.
- **Frame rate is capped by the camera.** Output never exceeds what the webcam delivers, and many
  webcams fall to 10-15 FPS in dim light whatever the GPU does (see
  [troubleshooting.md](troubleshooting.md)).
- **`paint` is slow.** About 16 FPS at 720p on the RX 580; the DCT-Net styles reach 30.
- **One GPU, shared.** The head and background networks compete for the same GPU, and so do OBS's
  encoder and any game. The detector runs on the CPU by default to leave the GPU to the stylizer.
- **No camera sharing.** anime-cam must be the only program that opens the webcam.
- **Linux only**, V4L2 cameras only. CPU inference (`--cpu`, or no Vulkan driver) works but is far
  from real time (1-5 FPS at 720p, see [performance.md](performance.md)).
- **Not yet verified:** the `--loopback` output path and camera hot-unplug recovery have not been
  exercised on real devices, and face tracking was tuned on still images rather than live motion.
  One GPU model was tested (see [what was tested](install.md#what-was-tested)).
