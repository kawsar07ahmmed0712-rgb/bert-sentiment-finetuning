"use strict";

const $ = selector => document.querySelector(selector);
const input = $("#text");
const analyze = $("#analyze");
const copy = $("#copy");
const message = $("#message");
const dialog = $("dialog");
const iconPath = "/static/icons.svg#";
const styles = {
  joy: ["#16b382", "sun"],
  love: ["#ed6195", "heart"],
  fear: ["#9370e9", "wind"],
  surprise: ["#f6a62e", "zap"],
  anger: ["#f1655b", "flame"],
  sadness: ["#528ef1", "cloud-rain"],
};
let model;
let request;
let copyTimer;
let clipboardText;

function title(label) {
  return label.charAt(0).toUpperCase() + label.slice(1);
}

function percent(score) {
  if (score > 0 && score < 0.0001) return "<0.01%";
  if (score < 1 && score > 0.9999) return ">99.99%";
  return (score * 100).toFixed(2) + "%";
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function buttonText(button, label, icon) {
  button.querySelector("use").setAttribute("href", iconPath + icon);
  button.replaceChildren(button.querySelector("svg"), document.createTextNode(label));
}

function connection(state, text) {
  $("#status").dataset.state = state;
  $("#status").textContent = text;
}

function showMessage(icon, heading, description = "") {
  $("#report").hidden = copy.hidden = true;
  $("#announcement").textContent = "";
  message.hidden = false;
  message.dataset.icon = icon;
  message.querySelector("use").setAttribute("href", iconPath + icon);
  message.querySelector("svg").classList.toggle("spin", icon === "loader-circle");
  message.replaceChildren(message.querySelector("svg"), element("strong", heading));
  if (description) message.append(element("p", description));
}

function updateEditor() {
  const length = Array.from(input.value).length;
  const tooLong = model && length > model.max_chars;
  $("#count").textContent = length.toLocaleString("en-US") + (length === 1 ? " character" : " characters");
  $("#count").classList.toggle("invalid", !!tooLong);
  $("#clear").disabled = !length;
  analyze.disabled = !!request || !input.value.trim() || !!tooLong;
  analyze.classList.toggle("busy", !!request);
  analyze.firstChild.textContent = request ? "Analyzing…" : "Analyze text";
  analyze.querySelector("use").setAttribute("href", iconPath + (request ? "loader-circle" : "arrow-right"));
  if (tooLong) {
    $("#count").textContent += " · " + model.max_chars.toLocaleString("en-US") + " maximum";
    showMessage("circle-alert", "Text too long", "Use at most " + model.max_chars.toLocaleString("en-US") + " characters.");
  }
}

function edit() {
  request?.abort();
  request = null;
  if (!model) connection("idle", "Ready to connect");
  showMessage("chart-pie", "No results yet", "Analyze your text or choose an example.");
  updateEditor();
}

function drawChart(entries) {
  const ring = $("#ring");
  const bars = $("#bars");
  ring.replaceChildren();
  bars.replaceChildren();
  let offset = 0;
  for (const [index, [label, score]] of entries.entries()) {
    const color = styles[label.toLowerCase()]?.[0] ?? `hsl(${index * 137} 60% 55%)`;
    const segment = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    // Measure each arc as a fraction of a full turn, starting at twelve o'clock.
    for (const [name, value] of Object.entries({
      cx: 60, cy: 60, r: 52, pathLength: 1, stroke: color,
      "stroke-dasharray": `${score} 1`, "stroke-dashoffset": -offset,
    })) segment.setAttribute(name, value);
    ring.append(segment);
    offset += score;

    const row = element("li");
    row.style.setProperty("--color", color);
    const track = element("div", "", "track");
    const fill = element("div");
    fill.style.width = score * 100 + "%";
    track.append(fill);
    row.append(element("span", title(label)), track, element("span", percent(score)));
    bars.append(row);
  }
}

function render(result) {
  const { prediction, probabilities, truncated } = result;
  const entries = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
  const confidence = percent(probabilities[prediction]);
  const [color, icon] = styles[prediction.toLowerCase()] ?? ["#554ce3", "circle-dot"];
  $(".emotion-icon").style.color = color;
  $(".emotion-icon use").setAttribute("href", iconPath + icon);
  $("#emotion").textContent = title(prediction);
  $("#confidence").textContent = confidence;
  drawChart(entries);
  const warning = truncated ? `Text shortened to the model's ${model.max_tokens}-token limit.` : "";
  $("#warning").textContent = warning;
  $("#warning").hidden = !truncated;
  const summary = `${title(prediction)} · ${confidence} confidence`;
  clipboardText = [summary, "", ...entries.map(([name, score]) => title(name) + ": " + percent(score)), warning].join("\n").trim();
  clearTimeout(copyTimer);
  buttonText(copy, "Copy results", "copy");
  message.hidden = true;
  $("#report").hidden = copy.hidden = false;
  $("#announcement").textContent = summary + " " + warning;
}

async function getJSON(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Please try again.");
  return data;
}

async function run(reveal = true) {
  if (!input.value.trim() || request || (model && Array.from(input.value).length > model.max_chars)) return;
  const controller = new AbortController();
  request = controller;
  const { signal } = controller;
  const timeout = setTimeout(() => controller.abort(), 30000);
  showMessage("loader-circle", "Analyzing text…");
  updateEditor();
  try {
    if (!model) {
      model = await getJSON("/api/model", { signal });
      connection("ready", "Model ready");
      populateInfo();
      if (Array.from(input.value).length > model.max_chars) return;
    }
    const result = await getJSON("/api/analyze", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: input.value }), signal,
    });
    if (request !== controller) return;
    connection("ready", "Model ready");
    render(result);
  } catch (error) {
    if (request !== controller) return;
    connection("error", "Analysis unavailable");
    const detail = signal.aborted ? "Request timed out. Try again." :
      error instanceof TypeError || error instanceof SyntaxError ?
        "Check the local server and try again." : error.message;
    showMessage("circle-alert", "Couldn’t analyze text", detail);
  } finally {
    clearTimeout(timeout);
    if (request === controller) {
      request = null;
      updateEditor();
      if (reveal && matchMedia("(max-width: 759px)").matches) {
        $(".results").scrollIntoView({ block: "nearest" });
      }
    }
  }
}

function populateInfo() {
  const meta = $("#metadata");
  meta.replaceChildren();
  if (!model) {
    meta.textContent = "Model details are unavailable.";
    return;
  }
  const rows = {
    "Base model": "bert-base-uncased",
    "Architecture": model.architecture,
    "Parameters": model.parameters.toLocaleString("en-US"),
    "Emotions": model.labels.map(title).join(", "),
    "Input limit": model.max_tokens + " tokens including special tokens",
    "Inference": "Local · " + model.device,
  };
  for (const [name, value] of Object.entries(rows)) {
    meta.append(element("dt", name), element("dd", value));
  }
}

input.addEventListener("input", edit);
input.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    run();
  }
});
$("#editor").onsubmit = event => {
  event.preventDefault();
  run();
};
$("#clear").onclick = () => {
  input.value = "";
  edit();
  input.focus();
};
for (const sample of document.querySelectorAll("#samples button")) {
  sample.onclick = () => {
    input.value = sample.textContent.trim();
    edit();
    run();
  };
}
$("#details").onclick = () => {
  populateInfo();
  dialog.showModal();
};
dialog.onclick = event => {
  const { left, right, top, bottom } = dialog.getBoundingClientRect();
  if (event.target === dialog && (event.clientX < left || event.clientX > right ||
      event.clientY < top || event.clientY > bottom)) dialog.close();
};
copy.onclick = async () => {
  clearTimeout(copyTimer);
  try {
    await navigator.clipboard.writeText(clipboardText);
    buttonText(copy, "Copied", "check");
  } catch {
    buttonText(copy, "Copy failed", "circle-alert");
  }
  $("#announcement").textContent = copy.textContent;
  copyTimer = setTimeout(() => buttonText(copy, "Copy results", "copy"), 2000);
};
if (/Mac|iPhone|iPad/.test(navigator.platform)) $("#modifier").textContent = "⌘";
run(false);
