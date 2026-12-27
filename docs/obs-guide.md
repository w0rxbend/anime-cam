# OBS guide

How to get the anime-cam picture into OBS Studio and configure it entirely from the Browser Source
URL, plus the virtual camera for applications other than OBS.

[Back to README](../README.md)

## Browser Source setup

1. Start anime-cam (`anime-cam`, or `anime-cam -d 0` to pick the camera directly). It prints the
   addresses it serves.
2. In OBS: Sources -> `+` -> Browser.
3. URL: `http://127.0.0.1:8788/camera/artstyle` (one address per style, see below).
4. Width and height: the capture size, 1280x720 by default (`--width`, `--height`).

The page has a transparent background and fills the source with the video.

**Flatpak OBS** has network access, so it reaches `127.0.0.1` on the host the same way; no Flatpak
override is needed. This was not tested.

**Do not add the physical webcam to OBS as well.** anime-cam owns the camera; a Video Capture
Device on the same camera makes whichever starts second fail with "Device or resource busy" (see
[camera access](install.md#camera-access)).

**Other port or host.** With `--port <n>` use the same port in the URL. The server binds to
`127.0.0.1` by default; `--host` changes that, and anything other than a loopback address lets
everyone who can reach the port watch the camera and use the controls, because there is no login.

**Media Source instead.** A Media Source pointed at `http://127.0.0.1:8788/video` (raw MJPEG) also
works. It has no keys, no URL parameters and no transparent page; control it with
[`POST /api/control`](http-api.md#post-apicontrol).

**Idle cost.** Nothing is stylized while no viewer and no `--loopback` is attached, so an
anime-cam that OBS is not showing costs almost nothing.

## One URL per style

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

## The /help page

`http://127.0.0.1:8788/help` shows the same list with the host and port of the running instance,
ready to copy, together with the parameter table and examples. `GET /api/status` has the list as
`camera_urls`.

## URL parameters

Every runtime setting is a query parameter of the camera pages, `?name=value&name=value`. The
first nine are the parameters of [`POST /api/control`](http-api.md#post-apicontrol), with the same
names and values; the last three belong to the page.

| Parameter | Values | Effect |
|---|---|---|
| `style` | `3d`, `handdrawn`, `sketch`, `artstyle`, `illustration`, `paint` | Style to draw. `/camera/<style>` is the short form; if both are given the path wins |
| `region` | `face`, `eyes` | Redraw the whole head, or only the eyes |
| `strength` | `0`..`1` | How much of the style is blended over the camera picture (values outside are clamped) |
| `stylize` | `1`, `0` | Style on, or off (camera picture with backdrop and smoothing only) |
| `background` | `stylized`, `original` | Whether the style also redraws what is behind you |
| `backdrop` | `none` (or `off`), `blur`, `blur:<0.1..4>`, `aurora`, `sunset`, `sakura`, `starfield`, `speedlines`, `bokeh`, `sky`, `neon`, `rain`, `trails`, `echo`, `ripples`, `ink`, `fireflies`, `aura`, `green`, `blue`, `black`, `white`, `gray`, a hex colour **without the `#`** (`ff8800` or `f80`), `image` | What replaces your room. `image` re-selects the picture given with `--backdrop <file>` on the command line; a file can never be named in a URL |
| `beauty` | `0`..`1` | Face smoothing, `0` is off |
| `beauty_detail` | `0`..`1` | Share of the finest skin texture that is kept; lower is smoother |
| `mirror` | `1`, `0` | Flip the picture in the pipeline: every viewer, `/video` and the virtual camera see it. Same switch as `--mirror` and the `m` key |
| `fit` | `cover` (default), `contain` | This source only: fill and crop, or letterbox |
| `flip` | `1`, `0` | This source only: flip the picture in the page with CSS |
| `debug` | `1`, `0` | This source only: overlay with fps, timings, the live settings and every URL value that was ignored |

Booleans are `1` and `0` only. A `#` starts the fragment of a URL, so a colour is written as bare
hex digits, `backdrop=ff8800`; the percent-encoded `backdrop=%23ff8800` works as well.

Settings that have no URL parameter (capture size, frame rate, face tracking, `--bg-width`,
the JPEG file of `--backdrop`, the GPU) are fixed when anime-cam starts: see the
[CLI reference](cli.md).

## Examples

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

## How the settings are applied

- **One pipeline, last one wins.** There is one camera and one set of models on the GPU, so
  `style`, `backdrop` and the other pipeline settings are shared by every viewer, `/video` and the
  virtual camera. With two sources that ask for different things, both show what the one that
  loaded last asked for. Only `fit`, `flip` and `debug` belong to a single source.
- **A parameter that is left out is not touched.** `/camera/3d` changes the style and nothing
  else; a backdrop set earlier stays. To get a known state from a URL, spell out every setting
  you care about (for example `backdrop=none&beauty=0`).
- **When.** The page sends its settings once when it loads and once more when it finds that
  anime-cam was restarted, so a source configures a fresh instance by itself. Nothing is re-sent
  on a timer and two sources never fight. To make a scene switch re-apply the settings of its
  source, tick "Refresh browser when scene becomes active" in the source's properties.
- **Afterwards.** Keys and `POST /api/control` change the live setting; the URL is not applied
  again until the page reloads or anime-cam restarts.
- **Bad values never break the picture.** A value that is not accepted (`strength=abc`,
  `backdrop=nosuch`, a misspelt parameter) is ignored, the rest of the URL still applies, and the
  `debug=1` overlay names it. An unknown style in the path (`/camera/nosuch`) is a `404`.
- **A style that is still loading.** The switch takes a moment on the GPU. The request is not
  repeated; the overlay reads `style <name> (loading)` until the new style is drawn.
- **Opening a URL changes nothing by itself.** The page only ever issues the `POST /api/control`
  requests described in the [HTTP API](http-api.md); a plain `GET` of a camera URL (for example
  with `curl`) leaves the server as it was.

## Mirror and flip

| | `mirror=1` | `flip=1` |
|---|---|---|
| Where | in the pipeline | in this page, with CSS |
| Who sees it | every viewer, `/video`, `/snapshot.jpg` and the virtual camera | this Browser Source only |
| Same as | `--mirror`, the `m` key, `/api/control?mirror=1` | nothing else |

With `mirror=1` and `flip=1` together the two cancel out in that source.

`?mirror=1` used to flip the picture in the page only. It now sets the pipeline mirror, like the
same parameter of `/api/control`; the picture of an existing `/camera?mirror=1` source looks the
same (except together with `--mirror`, where the two flips used to cancel out). The page-only flip
is `flip=1`.

## Debug overlay

Add `debug=1` to the URL of a source:

```text
http://127.0.0.1:8788/camera/artstyle?debug=1
```

The overlay shows, updated live:

- output fps, stylize time per frame and whether a face is tracked;
- the style (with `(loading)` while it is being switched), region, style on/off, strength, mirror
  and the inference backend (`Vulkan fp16 (...)` or `CPU ...`);
- the backdrop (with `(no person mask)` when only the backdrop can be shown), the smoothing
  strength, and the time of the person mask and of backdrop compositing plus smoothing;
- the state of the video and telemetry connections;
- one `url:` line for every URL value that was ignored and a `server:` line when the pipeline
  rejected a value (an unknown name, a style whose model is not installed);
- the key list.

Remove the parameter, or set `debug=0`, to hide it. The same numbers are available as JSON from
`/api/state`: see [telemetry](http-api.md#telemetry-fields). On the command line, `-v` prints
extra diagnostics (timings, device and model details) and the live status line is shown unless
`-q` is given.

## Keys

The keys work on the camera page. In OBS: right-click the source -> Interact, then type in the
window that opens.

| Key | Action |
|---|---|
| `s` | next style |
| `e` | region: whole face / eyes only |
| `o` | stylize on / off |
| `m` | mirror |
| `[` `]` | strength -0.1 / +0.1 |
| `b` | next virtual background (off, blur, the animated presets) |
| `g` | face smoothing: off / 0.3 / 0.6 / 1.0 |

A key changes the shared pipeline, so every viewer sees the result.

## Virtual camera for other applications (v4l2loopback)

For browsers and meeting apps that want a camera device, anime-cam can write its output to a
v4l2loopback device. Install the kernel module:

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

`--loopback 10` is the short form of the device path. Then pick the `anime-cam` camera in the
browser or meeting app. The HTTP server keeps running next to the loopback output unless
`--no-server` is given, so the keys, URL parameters and `/api/control` still steer the picture.
While `--loopback` is active every frame is processed, viewer or not.

With Secure Boot the module has to be signed, which is distro-specific. This output path is
implemented and unit-tested, but it has not been run against a real loopback device yet.
