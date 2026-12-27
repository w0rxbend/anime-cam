#pragma once

#include <string_view>

namespace acam {

// OBS Browser Source page for the stylized camera output: /, /camera, /camera.html and
// /camera/<style>. One document for all of them: the page reads its settings from its own
// address, nothing from the URL is ever written into the HTML by the server.
//
// Page-only URL parameters (this browser source only):
//   ?fit=cover|contain  fill and crop (default) or letterbox
//   ?flip=1             flip the picture horizontally with CSS
//   ?debug=1            show a HUD fed by /api/events, including every URL value that was
//                       not accepted
//
// Pipeline URL parameters: style, region, strength, stylize, background, backdrop, beauty,
// beauty_detail, mirror. Same names and values as POST /api/control, to which they are sent
// unchanged (the server is the only validator); /camera/<style> is short for ?style=<style>
// and wins over it. They are sent once per server run: when the page loads, and again when
// the "instance" of GET /api/status changes (the server was restarted). The pipeline is
// shared, so the source that loaded last wins; nothing is re-sent periodically, and a key
// press afterwards simply changes the live setting.
// ?mirror=0|1 sets the pipeline mirror like the 'm' key (it used to be the CSS flip, which is
// now ?flip=1).
//
// Keyboard controls (OBS "Interact" window), all sent as POST /api/control:
//   s  cycle style (names come from the "styles" array of GET /api/status)
//   e  toggle the region (face <-> eyes)
//   m  toggle pipeline mirror
//   o  toggle stylization on/off
//   b  cycle the virtual background (names come from the "backdrops" array of GET /api/status)
//   g  cycle face smoothing: off -> 0.3 -> 0.6 -> 1.0 -> off
//   [ ]  strength -/+ 0.1
//
// Telemetry fields read from the /api/events JSON (all optional, unknown fields are ignored):
//   fps (number), stylize_ms (number), face (bool), style (string), backend (string),
//   stylize (bool), strength (number 0..1), mirror (bool), region ("face" | "eyes"),
//   backdrop (string), backdrop_only (bool), beauty (number 0..1), seg_ms, pre_ms (numbers),
//   loading (bool), rejected (number), rejected_note (string)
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
  #cam.flip { transform: scaleX(-1); }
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
  if (params.get("flip") === "1") cam.classList.add("flip");

  // What this page's address asks for. Pipeline settings keep their raw text: they go to
  // POST /api/control as they are and the server decides what is valid.
  const CONTROL_KEYS = ["style", "region", "strength", "stylize", "background", "backdrop",
                        "beauty", "beauty_detail", "mirror"];
  const PAGE_KEYS = new Map([["fit", ["cover", "contain"]], ["flip", ["0", "1"]], ["debug", ["0", "1"]]]);
  const urlSettings = new Map();
  const urlNotes = [];
  const shown = (text) => (text.length > 40 ? text.slice(0, 40) + "..." : text);
  for (const [key, value] of params) {
    if (CONTROL_KEYS.includes(key)) {
      if (urlSettings.has(key)) urlNotes.push(`${key} is given twice: using ${shown(urlSettings.get(key))}`);
      else urlSettings.set(key, value);
    } else if (!PAGE_KEYS.has(key)) {
      urlNotes.push(`unknown parameter ${shown(key)}`);
    } else if (!PAGE_KEYS.get(key).includes(value)) {
      urlNotes.push(`${key}=${shown(value)} ignored (expected ${PAGE_KEYS.get(key).join(" or ")})`);
    }
  }
  const pathStyle = /^\/camera\/([A-Za-z0-9_.-]{1,64})$/.exec(window.location.pathname);
  if (pathStyle) {
    if (urlSettings.has("style") && urlSettings.get("style") !== pathStyle[1]) {
      urlNotes.push(`style=${shown(urlSettings.get("style"))} ignored: the address says ${pathStyle[1]}`);
    }
    urlSettings.set("style", pathStyle[1]);
  }

  function clamp(v, lo, hi) {
    if (typeof v !== "number" || Number.isNaN(v)) return lo;
    return v < lo ? lo : v > hi ? hi : v;
  }

  // Last known pipeline control state. Seeded with the CLI defaults and kept in sync from
  // /api/events; key presses update it optimistically so rapid repeats step correctly.
  const ctl = { style: "", stylize: true, strength: 1, mirror: false, region: "face",
                backdrop: "none", beauty: 0 };
  const BACKDROP_RE = /^(#[0-9A-Fa-f]{3}|#[0-9A-Fa-f]{6}|[A-Za-z0-9_-]{1,32}|blur:[0-9.]{1,8})$/;
  const BEAUTY_STEPS = [0, 0.3, 0.6, 1];
  let backdrops = [];
  let ctlHoldUntil = 0;
  let styles = [];
  let stylesLoading = false;
  let lastState = null;
  let appliedInstance = null;  // "instance" of /api/status the URL settings were last sent to
  let urlRejected = [];        // URL settings the server refused as malformed
  let rejectedSeen = null;     // "rejected" counter of the telemetry already accounted for
  let serverNote = "";         // why the pipeline ignored a value after that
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
      `style ${ctl.style || "-"}${st.loading === true ? " (loading)" : ""}` +
      ` | region ${ctl.region} | ${ctl.stylize ? "on" : "off"}` +
      ` | strength ${ctl.strength.toFixed(1)}` +
      ` | mirror ${ctl.mirror ? "on" : "off"} | backend ${backendTxt}\n` +
      `backdrop ${ctl.backdrop}${st.backdrop_only === true ? " (no person mask)" : ""}` +
      ` | smoothing ${ctl.beauty > 0 ? ctl.beauty.toFixed(1) : "off"}` +
      ` | mask ${num(st.seg_ms, 1)} ms | pre ${num(st.pre_ms, 1)} ms\n` +
      `video ${streamStatus} | events ${sseStatus}\n` +
      urlNotes.map((note) => `url: ${note}\n`).join("") +
      urlRejected.map((pair) => `url: ${pair} ignored (invalid value)\n`).join("") +
      (serverNote !== "" ? `server: ${serverNote}\n` : "") +
      `keys: s style · e face/eyes · o on/off · [ ] strength · m mirror · b backdrop · g smoothing`;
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
    if (typeof st.rejected === "number") {
      // The first telemetry only sets the baseline; a smaller count means a new server run.
      if (rejectedSeen !== null && st.rejected > rejectedSeen && typeof st.rejected_note === "string") {
        serverNote = st.rejected_note;
      }
      rejectedSeen = st.rejected;
    }
    if (Date.now() >= ctlHoldUntil) {
      if (typeof st.style === "string" && NAME_RE.test(st.style)) ctl.style = st.style;
      if (typeof st.stylize === "boolean") ctl.stylize = st.stylize;
      if (typeof st.strength === "number" && Number.isFinite(st.strength)) ctl.strength = clamp(st.strength, 0, 1);
      if (typeof st.mirror === "boolean") ctl.mirror = st.mirror;
      if (st.region === "face" || st.region === "eyes") ctl.region = st.region;
      if (typeof st.backdrop === "string" && BACKDROP_RE.test(st.backdrop)) ctl.backdrop = st.backdrop;
      if (typeof st.beauty === "number" && Number.isFinite(st.beauty)) ctl.beauty = clamp(st.beauty, 0, 1);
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
      }
      // A restarted server has a new "instance": the URL settings are sent to it again.
      loadStyles(true);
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
        const drops = [];
        if (Array.isArray(info.backdrops)) {
          for (const b of info.backdrops) {
            if (typeof b === "string" && /^[A-Za-z0-9_-]{1,32}$/.test(b) && !drops.includes(b)) drops.push(b);
          }
        }
        backdrops = drops;
        const instance = typeof info.instance === "string" ? info.instance : "";
        if (instance === appliedInstance) return;
        appliedInstance = instance;
        return applyUrlSettings().then((sent) => { if (!sent) appliedInstance = null; });
      })
      .catch(() => {})
      .finally(() => { stylesLoading = false; });
  }

  // Resolves to the HTTP status, 0 when the request did not get through.
  function postControl(pairs) {
    // ':' (blur:2) is legal in a query and the server does not percent-decode it.
    const query = pairs.map(([key, value]) => key + "=" + encodeURIComponent(value).replace(/%3A/g, ":"));
    return fetch("/api/control?" + query.join("&"), { method: "POST", cache: "no-store" })
      .then((r) => r.status, () => 0);
  }

  function sendControl(key, value) {
    ctlHoldUntil = Date.now() + 800;
    renderHud();
    postControl([[key, value]]);
  }

  // Sends the settings of this page's address to the pipeline. Resolves to false when the
  // server could not be reached, so that the next reconnect tries again.
  function applyUrlSettings() {
    const pairs = Array.from(urlSettings);
    if (pairs.length === 0) return Promise.resolve(true);
    return fetch("/api/state", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .catch(() => null)
      .then((st) => {
        // Whatever the pipeline ignores from here on is reported in the HUD.
        rejectedSeen = st && typeof st.rejected === "number" ? st.rejected : 0;
        serverNote = "";
        ctlHoldUntil = Date.now() + 800;
        return postControl(pairs);
      })
      .then((status) => {
        if (status !== 400) return { sent: status === 204, bad: [] };
        // One malformed value fails the whole request: send the values one by one so that
        // the good ones still apply, and keep the bad ones for the HUD.
        let chain = Promise.resolve({ sent: true, bad: [] });
        for (const pair of pairs) {
          chain = chain.then((sum) => postControl([pair]).then((one) => ({
            sent: sum.sent && (one === 204 || one === 400),
            bad: one === 400 ? sum.bad.concat([pair]) : sum.bad,
          })));
        }
        return chain;
      })
      .then((result) => {
        urlRejected = result.bad.map(([key, value]) => `${key}=${shown(value)}`);
        renderHud();
        return result.sent;
      });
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
    } else if (e.key === "b" || e.key === "B") {
      if (e.repeat || backdrops.length === 0) return;
      // A colour or blur strength set over the API is not in the list: start over.
      ctl.backdrop = backdrops[(backdrops.indexOf(ctl.backdrop) + 1) % backdrops.length];
      sendControl("backdrop", ctl.backdrop);
    } else if (e.key === "g" || e.key === "G") {
      if (e.repeat) return;
      let next = 0;
      for (const step of BEAUTY_STEPS) {
        if (step > ctl.beauty + 0.05) { next = step; break; }
      }
      ctl.beauty = next;
      sendControl("beauty", next.toFixed(1));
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
