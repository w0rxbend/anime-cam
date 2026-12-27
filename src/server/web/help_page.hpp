#pragma once

#include <string_view>

namespace acam {

// GET /help: the ready-to-copy OBS Browser Source address of every style and the table of
// URL parameters the camera page (server/web/camera_page.hpp) understands.
//
// The document is static. The style and backdrop names come from GET /api/status and are
// inserted as text nodes only; the addresses are built from the origin the page was opened
// with, so they are right for any --host / --port.
//
// The page must satisfy kPageSecurityHeaders: inline script/style only, fetch from 'self'
// only, no external resources.
inline constexpr std::string_view kHelpPageHtml = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>anime-cam: OBS Browser Source addresses</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0 auto;
    padding: 24px 20px 48px;
    max-width: 960px;
    background: #12141a;
    color: #e8ecf4;
    font: 15px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }
  h1 { font-size: 22px; margin: 0 0 4px; }
  h2 { font-size: 17px; margin: 32px 0 8px; }
  p { margin: 8px 0; color: #b6bdcb; }
  code, input { font: 13px/1.4 ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
  code { background: #1e222c; padding: 1px 5px; border-radius: 4px; color: #e8ecf4; }
  table { width: 100%; border-collapse: collapse; margin: 8px 0; }
  th, td { text-align: left; vertical-align: top; padding: 6px 10px 6px 0; border-bottom: 1px solid #262b37; }
  th { color: #8e97a8; font-weight: 600; font-size: 13px; }
  td.name { white-space: nowrap; }
  input {
    width: 100%;
    padding: 5px 8px;
    border: 1px solid #2f3545;
    border-radius: 5px;
    background: #1a1d26;
    color: #e8ecf4;
  }
  #status { color: #e0a458; }
</style>
</head>
<body>
<h1>anime-cam</h1>
<p>Add one of these addresses to OBS as a Browser Source (Sources, +, Browser) and set its
width and height to the capture size. Click an address to select it.</p>

<h2>One address per style</h2>
<table>
  <thead><tr><th>Style</th><th>Browser Source URL</th></tr></thead>
  <tbody id="styles"></tbody>
</table>
<p id="status">Loading the style list...</p>

<h2>URL parameters</h2>
<p>Append them to any address above: <code>?name=value&amp;name=value</code>. The source
configures itself when it loads and again after anime-cam was restarted. There is one camera
and one pipeline, so these settings are shared by every viewer: with several sources open,
the one that loaded last wins. A value that is not accepted is ignored and named in the
<code>debug=1</code> overlay; the picture keeps running.</p>
<table>
  <thead><tr><th>Parameter</th><th>Values</th><th>Effect</th></tr></thead>
  <tbody>
    <tr><td class="name"><code>style</code></td><td id="style-values">a style name</td>
      <td>Style to draw. <code>/camera/&lt;style&gt;</code> is the short form and wins over it.</td></tr>
    <tr><td class="name"><code>region</code></td><td><code>face</code> <code>eyes</code></td>
      <td>Redraw the whole head, or only the eyes.</td></tr>
    <tr><td class="name"><code>strength</code></td><td><code>0</code> .. <code>1</code></td>
      <td>How much of the style is blended over the camera picture.</td></tr>
    <tr><td class="name"><code>stylize</code></td><td><code>1</code> <code>0</code></td>
      <td>Style on, or off (camera picture with backdrop and smoothing only).</td></tr>
    <tr><td class="name"><code>background</code></td><td><code>stylized</code> <code>original</code></td>
      <td>Whether the style also redraws what is behind you.</td></tr>
    <tr><td class="name"><code>backdrop</code></td>
      <td><span id="backdrop-values"><code>none</code> <code>blur</code> or a preset name</span>,
        <code>blur:&lt;0.1..4&gt;</code>,
        <code>green</code> <code>blue</code> <code>black</code> <code>white</code> <code>gray</code>,
        a hex colour without the # (<code>ff8800</code> or <code>f80</code>)</td>
      <td>What replaces your room. <code>image</code> selects the picture given with
        <code>--backdrop &lt;file&gt;</code> on the command line; a file can never be named here.</td></tr>
    <tr><td class="name"><code>beauty</code></td><td><code>0</code> .. <code>1</code></td>
      <td>Face smoothing, 0 is off.</td></tr>
    <tr><td class="name"><code>beauty_detail</code></td><td><code>0</code> .. <code>1</code></td>
      <td>Share of the finest skin texture that is kept; lower is smoother.</td></tr>
    <tr><td class="name"><code>mirror</code></td><td><code>1</code> <code>0</code></td>
      <td>Flip the picture in the pipeline: every viewer and the virtual camera see it.</td></tr>
    <tr><td class="name"><code>fit</code></td><td><code>cover</code> <code>contain</code></td>
      <td>This source only: fill and crop (default), or letterbox.</td></tr>
    <tr><td class="name"><code>flip</code></td><td><code>1</code> <code>0</code></td>
      <td>This source only: flip the picture in the page.</td></tr>
    <tr><td class="name"><code>debug</code></td><td><code>1</code> <code>0</code></td>
      <td>This source only: overlay with fps, timings, the live settings and ignored URL values.</td></tr>
  </tbody>
</table>

<h2>Examples</h2>
<table>
  <tbody id="examples"></tbody>
</table>

<script>
(() => {
  const NAME_RE = /^[A-Za-z0-9_.-]{1,64}$/;
  const origin = window.location.origin;

  function names(list) {
    const out = [];
    if (!Array.isArray(list)) return out;
    for (const item of list) {
      if (typeof item === "string" && NAME_RE.test(item) && !out.includes(item)) out.push(item);
    }
    return out;
  }

  function urlField(url) {
    const input = document.createElement("input");
    input.readOnly = true;
    input.value = url;
    input.addEventListener("focus", () => input.select());
    return input;
  }

  function addRow(body, label, url) {
    const row = body.insertRow();
    const name = row.insertCell();
    name.className = "name";
    name.textContent = label;
    row.insertCell().appendChild(urlField(url));
  }

  function showCodes(target, values) {
    if (values.length === 0) return;
    target.textContent = "";
    for (const value of values) {
      const code = document.createElement("code");
      code.textContent = value;
      target.appendChild(code);
      target.appendChild(document.createTextNode(" "));
    }
  }

  fetch("/api/status", { cache: "no-store" })
    .then((r) => (r.ok ? r.json() : null))
    .then((info) => {
      const styles = names(info && info.styles);
      const status = document.getElementById("status");
      if (styles.length === 0) {
        status.textContent = "No style list yet: reload this page once anime-cam is running.";
        return;
      }
      status.textContent = "";
      const body = document.getElementById("styles");
      for (const style of styles) addRow(body, style, origin + "/camera/" + style);
      addRow(body, "(keep the current style)", origin + "/camera");
      showCodes(document.getElementById("style-values"), styles);
      showCodes(document.getElementById("backdrop-values"), names(info.backdrops));

      const first = styles[0];
      const last = styles[styles.length - 1];
      const examples = document.getElementById("examples");
      addRow(examples, "Style, backdrop and smoothing",
             origin + "/camera/" + first + "?backdrop=sakura&beauty=0.5&region=face&strength=0.8&fit=cover");
      addRow(examples, "Eyes only on an orange backdrop",
             origin + "/camera/" + last + "?region=eyes&backdrop=ff8800");
      addRow(examples, "No style: blurred room and smoothing",
             origin + "/camera?stylize=0&backdrop=blur:2&beauty=0.6&beauty_detail=0.2");
      addRow(examples, "Mirrored, letterboxed, with the overlay",
             origin + "/camera/" + first + "?mirror=1&fit=contain&debug=1");
    })
    .catch(() => {
      document.getElementById("status").textContent = "Could not read /api/status.";
    });
})();
</script>
</body>
</html>
)HTML";

} // namespace acam
