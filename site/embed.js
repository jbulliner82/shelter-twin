/* Shelter Twin add-on. One script tag puts the look-alike box on any page:

     <div id="shelter-twin"></div>
     <script src="https://YOUR-HOST/embed.js" data-target="#shelter-twin" async></script>

   It adds an iframe that shows this site in its compact layout, so the host page's styles and scripts and the
   add-on cannot interfere with each other, and the visitor's photo still never leaves the device. */
(function () {
  "use strict";
  var script = document.currentScript;
  if (!script) { return; }
  var base = new URL(".", script.src).href;
  var target = document.querySelector(script.getAttribute("data-target") || "#shelter-twin");
  if (!target) { return; }
  var frame = document.createElement("iframe");
  frame.src = base + "index.html?embed=1";
  frame.title = "Shelter Twin: find rescue animals that look like your pet";
  frame.loading = "lazy";
  frame.style.cssText = "width:100%;border:0;display:block;min-height:420px;";
  frame.setAttribute("allow", "clipboard-write; web-share");
  target.appendChild(frame);
  window.addEventListener("message", function (e) {
    if (e.source !== frame.contentWindow || e.origin !== new URL(base).origin) { return; }   // only our own frame
    var d = e.data;
    if (d && d.type === "shelter-twin-height" && typeof d.height === "number" && d.height > 0 && d.height < 20000) {
      frame.style.height = Math.ceil(d.height) + "px";
    }
  });
})();
