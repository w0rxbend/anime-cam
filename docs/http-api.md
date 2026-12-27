# HTTP API

The built-in server delivers the picture (camera page, MJPEG, snapshot), reports telemetry and
accepts live control. The OBS camera page uses nothing but this API.

[Back to README](../README.md)

## Basics

- All routes are on `http://<host>:<port>`, by default `http://127.0.0.1:8788` (`--host`,
  `--port`). `--no-server` turns the server off.
- The server binds to localhost by default and has **no authentication**. With a non-loopback
  `--host` (for example `0.0.0.0`) anyone who can reach the port can watch the camera and use the
  controls; anime-cam prints a warning at startup in that case.
- Requests that a browser sends from a page of another origin are refused with `403` and
  `{"ok":false,"error":"cross_origin_forbidden"}` on the video, snapshot, state, events and control
  routes. Requests without an `Origin` header (curl, OBS Media Source) are accepted.
- A request with the wrong method gets `405`. `HEAD` is accepted on the pages, `/snapshot.jpg`,
  `/api/status` and `/api/state`.

## Endpoints

| Method | Route | Description |
|---|---|---|
| GET | `/camera/<style>`, `/camera` (also `/`, `/camera.html`) | Browser-source page with a transparent background; one address per style and every setting as a URL parameter (see the [OBS guide](obs-guide.md#url-parameters)). An unknown style is a `404` |
| GET | `/help` | The Browser Source URL of every style, ready to copy, and the table of URL parameters |
| GET | `/video` (aliases `/stream`, `/camera.mjpg`) | MJPEG stream. `503` when too many video clients are attached |
| GET | `/snapshot.jpg` | Latest frame as a single JPEG. Without a viewer the request itself starts a frame and waits up to 5 s for it (`503` after that) |
| GET | `/api/status`, `/health` | Static info about the running instance (fields below) |
| GET | `/api/state` | Latest telemetry as JSON |
| GET | `/api/events` | The same telemetry as Server-Sent Events, about 4 per second |
| POST | `/api/control` | Live control through query parameters (below) |

Nothing is stylized while no viewer, no pending snapshot and no `--loopback` is attached.

## POST /api/control

Parameters go in the query string, in any combination; the request has no body. A parameter that
is left out keeps its current value.

| Parameter | Values |
|---|---|
| `style` | `3d`, `handdrawn`, `sketch`, `artstyle`, `illustration`, `paint` |
| `stylize` | `0` or `1` |
| `strength` | `0`..`1` (a plain decimal number; values outside the range are clamped) |
| `mirror` | `0` or `1` |
| `background` | `stylized` or `original` |
| `region` | `face` or `eyes` |
| `backdrop` | `off` (or `none`), `blur`, `blur:<0.1..4>`, a preset name (`aurora`, `sunset`, `sakura`, `starfield`, `speedlines`, `bokeh`, `sky`, `neon`, `rain`, `trails`, `echo`, `ripples`, `ink`, `fireflies`, `aura`), a colour name (`green`, `blue`, `black`, `white`, `gray`), a hex colour as `rrggbb` / `rgb` (or `%23rrggbb`: a literal `#` cannot travel in a query), or `image` (the picture given with `--backdrop <file>`) |
| `beauty` | `0`..`1` |
| `beauty_detail` | `0`..`1` |

```bash
curl -X POST 'http://127.0.0.1:8788/api/control?style=handdrawn&strength=0.8'
curl -X POST 'http://127.0.0.1:8788/api/control?backdrop=sakura&beauty=0.5'
curl -X POST 'http://127.0.0.1:8788/api/control?backdrop=204060'
curl -s http://127.0.0.1:8788/api/state
```

Responses:

| Status | When |
|---|---|
| `204 No Content` | The request was well-formed and has been queued for the pipeline |
| `400 Bad Request`, `{"ok":false,"error":"invalid_control_params"}` | The query is malformed, and then none of it is applied: no parameter at all, an unknown parameter name, the same parameter twice, a boolean other than `0` / `1`, a number that is not a plain decimal (`strength=abc`), or a `backdrop` value that could name a file (anything with `/` or `.` that is not `blur:<n>`) |
| `403 Forbidden` | Cross-origin request from a browser |
| `405 Method Not Allowed` | Anything but `POST` |

`204` does not mean that every value took effect. A well-formed but unknown style, background,
region or backdrop name, and a style whose model is not installed, is ignored with a warning on
stderr; the other values of the request apply, and the telemetry counts it in `rejected` and
explains the latest one in `rejected_note` (shown by the `?debug=1` overlay).

Settings are shared: there is one pipeline, so a change is seen by every viewer, `/video` and the
virtual camera. A style switch takes a moment; `loading` is true and `active_style` keeps the old
name until the new style is drawn.

## Status fields

`GET /api/status` (and `/health`) returns one JSON object that does not change while the instance
runs:

| Field | Content |
|---|---|
| `ok` | `true` |
| `name`, `version` | program name and version |
| `instance` | a token that differs in every run; the camera page uses it to notice a restart |
| `backend` | inference backend, e.g. `Vulkan fp16 (<device>)` or `CPU 4T` |
| `detector` | face detector in use |
| `source` | the camera or test source |
| `width`, `height`, `fps` | capture size and frame rate |
| `loopback` | the `--loopback` value, empty when none |
| `embedded_models` | number of models built into the binary |
| `styles` | names of the styles that can be switched to |
| `camera_urls` | object: style name -> `/camera/<style>` |
| `backgrounds` | `["stylized","original"]` |
| `regions` | `["face","eyes"]` |
| `backdrops` | the names `backdrop=` takes besides colours; off is listed as `none`, and `off` is accepted too. Empty when the person segmenter could not be loaded |
| `matting` | the person-mask network in use |
| `style_info` | array with the details of every style |

## Telemetry fields

`GET /api/state` returns the latest telemetry object; `/api/events` sends the same object as
Server-Sent Events.

| Field | Content |
|---|---|
| `fps` | output frames per second |
| `capture_fps` | frames per second delivered by the camera |
| `stylize_ms` | total processing time per frame |
| `detect_ms`, `seg_ms`, `pre_ms`, `bg_ms`, `head_ms`, `composite_ms`, `encode_ms` | per-stage times: face detector, person matte, backdrop compositing plus smoothing, background model, head model, composite, JPEG encoding |
| `face`, `faces` | whether a face is tracked, and how many |
| `style` | requested style |
| `active_style` | style that is being drawn |
| `loading` | a style switch is in progress |
| `backend` | inference backend; reads `... - inference failing` when a network keeps failing |
| `stylize` | style on / off |
| `strength`, `mirror`, `background`, `region` | the live settings |
| `backdrop` | `none` when off, a preset name, `#rrggbb`, `blur:<n>` or `image` |
| `backdrop_only` | no person matte could be computed: only the backdrop is shown |
| `beauty`, `beauty_detail` | the live smoothing settings |
| `idle` | true while nothing consumes the output (no viewer, no pending snapshot, no loopback), which is when frames are skipped before any inference |
| `frames`, `dropped` | frame counters |
| `rejected`, `rejected_note` | number of control values the pipeline ignored, and the reason for the latest one |

```bash
curl -s http://127.0.0.1:8788/api/state
curl -sN http://127.0.0.1:8788/api/events      # stream, Ctrl+C to stop
curl -s -o frame.jpg http://127.0.0.1:8788/snapshot.jpg
```

## Inference failures

If a network keeps failing at run time (GPU device lost, out of video memory), the affected part
of the picture stays the camera image, `backend` reads `... - inference failing`, and after three
such frames the style is reloaded, on the CPU if a reload on Vulkan does not help. Each step is
reported on stderr.
