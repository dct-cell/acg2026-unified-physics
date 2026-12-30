// Show a clean poster with one play button; the browser's own controls appear once a clip has started.
for (const video of document.querySelectorAll("video")) {
  const frame = document.createElement("div");
  frame.className = "frame";
  video.replaceWith(frame);
  const button = document.createElement("button");
  button.type = "button";
  button.setAttribute("aria-label", "Play " + video.dataset.name);
  frame.append(video, button);
  video.controls = false;
  const start = () => { video.controls = true; button.remove(); video.play(); video.focus(); };
  button.addEventListener("click", start);
}
