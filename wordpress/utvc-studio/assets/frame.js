/* The sandboxed app has an opaque origin. Match the exact window and accept
 * only its bounded numeric size. Case inputs and results stay inside it. */
(() => {
  "use strict";
  const frames = Array.from(document.querySelectorAll("iframe.utvc-studio-frame"));
  if (!frames.length) return;
  window.addEventListener("message", (event) => {
    const data = event.data;
    if (event.origin !== "null" || data?.type !== "utvc-studio:height" ||
        !Number.isInteger(data.px) || data.px < 300 || data.px > 12000) return;
    const frame = frames.find((item) => item.contentWindow === event.source);
    if (frame) frame.style.height = data.px + "px";
  });
  for (const frame of frames) {
    const request = () => frame.contentWindow?.postMessage({type: "utvc-studio:measure"}, "*");
    frame.addEventListener("load", request);
    request();
  }
})();
