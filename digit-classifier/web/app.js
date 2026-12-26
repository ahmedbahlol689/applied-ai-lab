const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const clearBtn = document.getElementById("clearBtn");
const predictBtn = document.getElementById("predictBtn");
const prediction = document.getElementById("prediction");
const confidence = document.getElementById("confidence");
const confidenceBadge = document.getElementById("confidenceBadge");
const bars = document.getElementById("bars");
const brushSize = document.getElementById("brushSize");
const brushValue = document.getElementById("brushValue");
const accuracyMetric = document.getElementById("accuracyMetric");
const samplesMetric = document.getElementById("samplesMetric");
const epochsMetric = document.getElementById("epochsMetric");

let drawing = false;

function resetCanvas() {
  ctx.fillStyle = "#05070c";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = Number(brushSize.value);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#ffffff";
}

function pointerPosition(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) / rect.width) * canvas.width,
    y: ((event.clientY - rect.top) / rect.height) * canvas.height,
  };
}

function startDrawing(event) {
  canvas.setPointerCapture(event.pointerId);
  drawing = true;
  ctx.lineWidth = Number(brushSize.value);
  const pos = pointerPosition(event);
  ctx.beginPath();
  ctx.moveTo(pos.x, pos.y);
}

function draw(event) {
  if (!drawing) return;
  const pos = pointerPosition(event);
  ctx.lineTo(pos.x, pos.y);
  ctx.stroke();
}

function stopDrawing() {
  drawing = false;
}

function renderBars(probabilities = Array(10).fill(0)) {
  bars.innerHTML = "";
  const winner = probabilities.indexOf(Math.max(...probabilities));
  probabilities.forEach((value, digit) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <strong>${digit}</strong>
      <div class="track"><div class="fill" style="width: ${(value * 100).toFixed(1)}%; ${digit === winner && value > 0 ? "" : "opacity: .55"}"></div></div>
      <span>${(value * 100).toFixed(0)}%</span>
    `;
    bars.appendChild(row);
  });
}

async function predict() {
  predictBtn.disabled = true;
  confidenceBadge.textContent = "Running";
  confidence.textContent = "Preprocessing the drawing and running the local model...";
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: canvas.toDataURL("image/png") }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Prediction failed");
    prediction.textContent = result.prediction;
    confidence.textContent = `The network classified this drawing as ${result.prediction}.`;
    confidenceBadge.textContent = `${(result.confidence * 100).toFixed(1)}% confidence`;
    renderBars(result.probabilities);
  } catch (error) {
    prediction.textContent = "!";
    confidenceBadge.textContent = "Error";
    confidence.textContent = error.message;
  } finally {
    predictBtn.disabled = false;
  }
}

async function loadMetrics() {
  try {
    const response = await fetch("/metrics");
    if (!response.ok) return;
    const metrics = await response.json();
    accuracyMetric.textContent = `${(metrics.test_accuracy * 100).toFixed(1)}%`;
    samplesMetric.textContent = metrics.samples.toLocaleString();
    epochsMetric.textContent = metrics.epochs;
  } catch {
    accuracyMetric.textContent = "--";
  }
}

canvas.addEventListener("pointerdown", startDrawing);
canvas.addEventListener("pointermove", draw);
window.addEventListener("pointerup", stopDrawing);
brushSize.addEventListener("input", () => {
  brushValue.textContent = `${brushSize.value}px`;
  ctx.lineWidth = Number(brushSize.value);
});
clearBtn.addEventListener("click", () => {
  resetCanvas();
  prediction.textContent = "?";
  confidenceBadge.textContent = "Waiting";
  confidence.textContent = "Draw a clear digit, then run prediction.";
  renderBars();
});
predictBtn.addEventListener("click", predict);

resetCanvas();
renderBars();
loadMetrics();
