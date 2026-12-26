#pragma once

#include <string_view>

namespace acam {

// OBS Browser Source page for the stylized camera output (/, /camera, /camera.html).
//
// URL parameters:
//   ?fit=contain   letterbox instead of the default object-fit: cover
//   ?mirror=1      flip the picture horizontally in the page (CSS only; independent of the
//                  pipeline-side mirror toggled with the 'm' key)
//   ?debug=1       show a HUD fed by /api/events
//
// Keyboard controls (OBS "Interact" window), all sent as POST /api/control:
//   s  cycle style (names come from the "styles" array of GET /api/status)
//   e  toggle the region (face <-> eyes)
//   m  toggle pipeline mirror
//   o  toggle stylization on/off
//   [ ]  strength -/+ 0.1
//
// Telemetry fields read from the /api/events JSON (all optional, unknown fields are ignored):
//   fps (number), stylize_ms (number), face (bool), style (string), backend (string),
//   stylize (bool), strength (number 0..1), mirror (bool), region ("face" | "eyes")
//
// The page must satisfy kPageSecurityHeaders: inline script/style only, images and
// fetch/EventSource from 'self' only, no external resources.
inline constexpr std::string_view kCameraPageHtml = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>anime-cam</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: transparent !important;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    user-select: none;
  }
  #cam {
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
    object-fit: cover;
    object-position: center center;
    background: transparent;
    border: 0;
    outline: 0;
  }
  #cam.contain { object-fit: contain; }
  #cam.mirror { transform: scaleX(-1); }
  #cam:not([src]) { visibility: hidden; }
  #hud {
    position: fixed;
    left: 12px;
    bottom: 12px;
    max-width: calc(100% - 24px);
    padding: 8px 12px;
    border-radius: 8px;
    background: rgba(12, 14, 20, 0.78);
    color: #e8ecf4;
    font: 12px/1.5 ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    white-space: pre-wrap;
    pointer-events: none;
    display: none;
  }
  #hud.show { display: block; }
</style>
</head>
<body>
<img id="cam" alt="" draggable="false" />
<div id="hud"></div>
<script>
(() => {
  const params = new URLSearchParams(window.location.search);
  const debugMode = params.get("debug") === "1";
  const cam = document.getElementById("cam");
  const hud = document.getElementById("hud");
  const NAME_RE = /^[A-Za-z0-9_.-]{1,64}$/;

  if (params.get("fit") === "contain") cam.classList.add("contain");
  if (params.get("mirror") === "1") cam.classList.add("mirror");

  function clamp(v, lo, hi) {
    if (typeof v !== "number" || Number.isNaN(v)) return lo;
    return v < lo ? lo : v > hi ? hi : v;
  }

  // Last known pipeline control state. Seeded with the CLI defaults and kept in sync from
  // /api/events; key presses update it optimistically so rapid repeats step correctly.
  const ctl = { style: "", stylize: true, strength: 1, mirror: false, region: "face" };
  let ctlHoldUntil = 0;
  let styles = [];
  let stylesLoading = false;
  let lastState = null;
  let streamStatus = "connecting";
  let sseStatus = "connecting";

  function renderHud() {
    if (!debugMode) return;
    const st = lastState || {};
    const num = (v, digits) => (typeof v === "number" && Number.isFinite(v)) ? v.toFixed(digits) : "-";
    const faceTxt = typeof st.face === "boolean" ? (st.face ? "yes" : "no") : "-";
    const backendTxt = typeof st.backend === "string" && st.backend !== "" ? st.backend : "-";
    hud.textContent =
      `fps ${num(st.fps, 1)} | stylize ${num(st.stylize_ms, 1)} ms | face ${faceTxt}\n` +
      `style ${ctl.style || "-"} | region ${ctl.region} | ${ctl.stylize ? "on" : "off"}` +
      ` | strength ${ctl.strength.toFixed(1)}` +
      ` | mirror ${ctl.mirror ? "on" : "off"} | backend ${backendTxt}\n` +
      `video ${streamStatus} | events ${sseStatus}\n` +
      `keys: s style · e face/eyes · o on/off · [ ] strength · m mirror`;
  }

  if (debugMode) {
    hud.classList.add("show");
    renderHud();
  }

  let destroyed = false;
  let streamTimer = null;
  let streamDelayMs = 500;
  let streamActive = false;
  let streamGen = 0;
  let expectedSrc = "";

  let es = null;
  let connGen = 0;
  let sseRetryTimer = null;
  let sseDelayMs = 500;
  let sseHadError = false;

  function stopStream() {
    streamGen += 1;
    expectedSrc = "";
    if (streamTimer !== null) {
      clearTimeout(streamTimer);
      streamTimer = null;
    }
    streamActive = false;
    cam.onload = null;
    cam.onerror = null;
    cam.onabort = null;
    cam.src = "";
    cam.removeAttribute("src");
  }

  function scheduleStreamRetry(myGen) {
    if (destroyed || document.hidden || myGen !== streamGen || cam.getAttribute("src") !== expectedSrc) return;
    streamActive = false;
    streamStatus = "retrying";
    renderHud();
    if (streamTimer !== null) return;
    const delay = streamDelayMs;
    streamDelayMs = Math.min(3000, streamDelayMs * 2);
    streamTimer = setTimeout(() => {
      streamTimer = null;
      if (myGen !== streamGen || destroyed || document.hidden) return;
      startStream();
    }, delay);
  }

  function startStream(forceRestart = false) {
    if (destroyed || document.hidden) return;
    if (streamActive && !forceRestart) return;
    if (forceRestart) {
      stopStream();
    } else if (streamTimer !== null) {
      clearTimeout(streamTimer);
      streamTimer = null;
    }
    streamGen += 1;
    const myGen = streamGen;
    const nextSrc = "/video?t=" + Date.now() + "-" + myGen;
    expectedSrc = nextSrc;
    streamActive = true;
    streamStatus = "connecting";
    cam.onload = () => {
      if (destroyed || document.hidden || myGen !== streamGen || cam.getAttribute("src") !== expectedSrc) return;
      streamDelayMs = 500;
      if (streamStatus !== "live") {
        streamStatus = "live";
        renderHud();
      }
    };
    const onStreamFail = () => scheduleStreamRetry(myGen);
    cam.onerror = onStreamFail;
    cam.onabort = onStreamFail;
    cam.src = nextSrc;
    renderHud();
  }

  window.addEventListener("online", () => {
    if (destroyed || document.hidden) return;
    streamDelayMs = 500;
    startStream(true);
    sseHadError = false;
    if (!es) {
      sseDelayMs = 500;
      connectSse();
    }
  });

  function applyState(st) {
    lastState = st;
    if (Date.now() >= ctlHoldUntil) {
      if (typeof st.style === "string" && NAME_RE.test(st.style)) ctl.style = st.style;
      if (typeof st.stylize === "boolean") ctl.stylize = st.stylize;
      if (typeof st.strength === "number" && Number.isFinite(st.strength)) ctl.strength = clamp(st.strength, 0, 1);
      if (typeof st.mirror === "boolean") ctl.mirror = st.mirror;
      if (st.region === "face" || st.region === "eyes") ctl.region = st.region;
    }
    renderHud();
  }

  function disconnectSse() {
    connGen += 1;
    if (sseRetryTimer !== null) {
      clearTimeout(sseRetryTimer);
      sseRetryTimer = null;
    }
    if (es) {
      es.close();
      es = null;
    }
  }

  function connectSse() {
    if (destroyed || document.hidden) return;
    disconnectSse();
    const myGen = connGen;

    const src = new EventSource("/api/events");
    es = src;
    sseStatus = "connecting";
    src.onopen = () => {
      if (myGen !== connGen || destroyed || es !== src) { src.close(); return; }
      sseDelayMs = 500;
      sseStatus = "live";
      if (sseHadError) {
        // The server went away and came back: the old MJPEG response is dead too.
        sseHadError = false;
        streamDelayMs = 500;
        startStream(true);
        loadStyles(true);
      }
      renderHud();
    };
    src.onmessage = (ev) => {
      if (myGen !== connGen || destroyed || es !== src) return;
      try {
        const st = JSON.parse(ev.data);
        if (!st || typeof st !== "object" || Array.isArray(st)) return;
        applyState(st);
      } catch {}
    };
    src.onerror = () => {
      if (myGen !== connGen || destroyed || es !== src) return;
      src.close();
      es = null;
      sseHadError = true;
      sseStatus = "retrying";
      renderHud();
      if (sseRetryTimer !== null) {
        clearTimeout(sseRetryTimer);
        sseRetryTimer = null;
      }
      const delay = sseDelayMs;
      sseDelayMs = Math.min(5000, sseDelayMs * 2);
      sseRetryTimer = setTimeout(() => { sseRetryTimer = null; connectSse(); }, delay);
    };
  }

  function loadStyles(force = false) {
    if (destroyed || stylesLoading) return Promise.resolve();
    if (styles.length > 0 && !force) return Promise.resolve();
    stylesLoading = true;
    return fetch("/api/status", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((info) => {
        if (!info || !Array.isArray(info.styles)) return;
        const next = [];
        for (const s of info.styles) {
          if (typeof s === "string" && NAME_RE.test(s) && !next.includes(s)) next.push(s);
        }
        styles = next;
      })
      .catch(() => {})
      .finally(() => { stylesLoading = false; });
  }

  function sendControl(key, value) {
    ctlHoldUntil = Date.now() + 800;
    renderHud();
    fetch("/api/control?" + key + "=" + encodeURIComponent(value), { method: "POST", cache: "no-store" })
      .catch(() => {});
  }

  function cycleStyle() {
    if (styles.length === 0) return;
    const next = styles[(styles.indexOf(ctl.style) + 1) % styles.length];
    ctl.style = next;
    sendControl("style", next);
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      sseHadError = false;
      stopStream();
      disconnectSse();
    } else {
      streamDelayMs = 500;
      sseDelayMs = 500;
      startStream();
      connectSse();
    }
  });

  window.addEventListener("pagehide", (ev) => {
    if (!ev || !ev.persisted) destroyed = true;
    sseHadError = false;
    stopStream();
    disconnectSse();
  });
  window.addEventListener("pageshow", (ev) => {
    if (ev && ev.persisted && !destroyed && !document.hidden) {
      streamDelayMs = 500;
      sseDelayMs = 500;
      startStream();
      connectSse();
    }
  });

  window.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || destroyed) return;
    if (e.key === "s" || e.key === "S") {
      if (e.repeat) return;
      if (styles.length === 0) {
        loadStyles().then(cycleStyle);
      } else {
        cycleStyle();
      }
    } else if (e.key === "e" || e.key === "E") {
      if (e.repeat) return;
      ctl.region = ctl.region === "eyes" ? "face" : "eyes";
      sendControl("region", ctl.region);
    } else if (e.key === "m" || e.key === "M") {
      if (e.repeat) return;
      ctl.mirror = !ctl.mirror;
      sendControl("mirror", ctl.mirror ? "1" : "0");
    } else if (e.key === "o" || e.key === "O") {
      if (e.repeat) return;
      ctl.stylize = !ctl.stylize;
      sendControl("stylize", ctl.stylize ? "1" : "0");
    } else if (e.key === "[" || e.key === "]") {
      const step = e.key === "]" ? 0.1 : -0.1;
      ctl.strength = clamp(Math.round((ctl.strength + step) * 10) / 10, 0, 1);
      sendControl("strength", ctl.strength.toFixed(1));
    }
  });

  startStream();
  connectSse();
  loadStyles();
})();
</script>
</body>
</html>
)HTML";

} // namespace acam
