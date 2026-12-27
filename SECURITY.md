# Security policy

## Supported versions

Only the [latest release](https://github.com/w0rxbend/anime-cam/releases/latest) receives
fixes. There are no maintenance branches for older versions; a fix ships in the next release.

## Reporting a vulnerability

Please report privately, not in a public issue:

1. Open the repository's [Security tab](https://github.com/w0rxbend/anime-cam/security).
2. Choose **Report a vulnerability** (GitHub private vulnerability reporting, under
   Security advisories).
3. Include the output of `anime-cam --version`, the exact command line, how the program was
   installed (AppImage, tarball, `.deb`, bare binary or built from source) and the steps to
   reproduce.

This is a hobby project maintained in spare time, so there is no guaranteed response time.
Reports are handled on a best-effort basis and the reporter is credited in the release notes
unless they ask not to be.

## What to keep in mind when running anime-cam

- **The HTTP server binds to loopback by default.** `--host` defaults to `127.0.0.1` and
  takes one IPv4 address; `--port` defaults to `8788`. With the defaults only programs on the
  same machine can reach it.
- **There is no authentication and no TLS.** Anyone who can reach the port can watch the
  camera picture (`/camera`, `/video`, `/snapshot.jpg`), read the telemetry and change the
  live settings with `POST /api/control`. The server checks the `Host` and `Origin` headers
  of a request, but that is not access control for network clients.
- **Binding to another address is at your own risk.** `--host 0.0.0.0`, or the address of a
  network interface, exposes the camera stream and the control endpoint to everything that
  can reach that address. Do this only on a network you trust, or put a firewall or an
  authenticating reverse proxy in front of it.
- **Files are read from the command line only.** A picture backdrop (`--backdrop <file.jpg>`)
  can be given on the command line but never over HTTP.
- `--no-server` together with `--loopback` runs without the HTTP server at all.

## Scope

In scope: memory-safety and parsing bugs in the capture, JPEG, HTTP and model-loading code,
and anything that lets a web page or network client do more than the documented HTTP API
allows.

Out of scope: consequences of deliberately exposing the server with `--host`, issues that
need local access to the user's account or to the files given with `--models-dir`, and bugs
in the Vulkan driver, ncnn or libjpeg-turbo themselves (please report those upstream; an
issue here is still welcome if anime-cam should work around them).
