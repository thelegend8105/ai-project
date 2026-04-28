/**
 * app.js
 * ======
 * Frontend logic for SkyCast AI Weather Dashboard.
 * Communicates with the Flask backend running at API_BASE.
 */

// ─── REST API (Flask) ─────────────────────────────────────────────────────────
// When the UI is served by Flask at :5000, use same-origin (empty string).
// Opening index.html as file:// → call the API on localhost explicitly.
const API_BASE =
  typeof window !== "undefined" && window.location.protocol === "file:"
    ? "http://127.0.0.1:5000"
    : "";
// Endpoints: GET /fetch-data?city=  POST /train  GET /predict?city=  GET /status?city=

// ─── State ────────────────────────────────────────────────────────────────────
let currentCity      = "";
let tempChartInst    = null;
let lossChartInst    = null;
let trainResult      = null;

// ─── DOM references ───────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);

// ─── Utility helpers ──────────────────────────────────────────────────────────

function showLoading(msg = "Working…") {
  $("loadingMsg").textContent = msg;
  $("loadingOverlay").classList.remove("hidden");
}
function hideLoading() {
  $("loadingOverlay").classList.add("hidden");
}

/** Show a coloured toast message at the bottom of the controls card. */
function toast(msg, type = "info") {
  const el = $("toast");
  el.textContent = msg;
  el.className = `toast ${type}`;
  // Auto-hide after 5 s
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => { el.className = "toast hidden"; }, 5000);
}

/** Mark a pipeline step as done / active / pending. */
function setStep(stepId, state) {
  // state: 'done' | 'active' | ''
  const el = $(stepId);
  el.classList.remove("done", "active");
  if (state) el.classList.add(state);
}

/** Format a date string "YYYY-MM-DD" → "Mon 12 Apr" */
function fmtDate(dateStr) {
  const d = new Date(dateStr + "T12:00:00");
  return d.toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short" });
}

/** Pick a weather icon based on temperature */
function tempIcon(t) {
  if (t >= 35) return "🔥";
  if (t >= 28) return "☀️";
  if (t >= 20) return "⛅";
  if (t >= 10) return "🌥️";
  if (t >=  0) return "❄️";
  return "🥶";
}

// ─── Shared Chart.js defaults ────────────────────────────────────────────────
Chart.defaults.color          = "#8899c4";
Chart.defaults.borderColor    = "rgba(56,232,255,.08)";
Chart.defaults.font.family    = "'DM Mono', monospace";
Chart.defaults.font.size      = 11;

function makeGradient(ctx, color) {
  const g = ctx.createLinearGradient(0, 0, 0, 220);
  g.addColorStop(0,   color.replace(")", ", .35)").replace("rgb", "rgba"));
  g.addColorStop(1,   color.replace(")", ", 0)").replace("rgb", "rgba"));
  return g;
}

// ─── STEP 1 — Fetch Data ──────────────────────────────────────────────────────
async function handleFetch() {
  const city = $("cityInput").value.trim();
  if (!city) { toast("Please enter a city name.", "error"); return; }

  currentCity = city;
  showLoading("🌍  Fetching weather data…");
  setStep("step-fetch", "active");

  try {
    const res  = await fetch(`${API_BASE}/fetch-data?city=${encodeURIComponent(city)}`);
    const data = await res.json();

    if (!res.ok) { throw new Error(data.error || "Fetch failed"); }

    // Store the resolved city name (may differ in capitalisation)
    currentCity = data.city;
    $("cityInput").value = data.city;

    // Render the initial temperature chart with historical data
    renderTempChart(data.data, []);

    // Show chart section
    $("chartSection").classList.remove("hidden");

    // Enable Train button
    $("btnTrain").disabled = false;
    $("btnPredict").disabled = true;

    setStep("step-fetch", "done");
    setStep("step-train", "");
    toast(`✔  Loaded ${data.total_records} days of data for ${data.city}, ${data.country}`, "success");

    // Check if a pre-trained model already exists
    const statusRes  = await fetch(`${API_BASE}/status?city=${encodeURIComponent(data.city)}`);
    const statusData = await statusRes.json();
    if (statusData.has_model) {
      setStep("step-train", "done");
      $("btnPredict").disabled = false;
      toast("ℹ  A trained model already exists for this city. You can predict now!", "info");
    }

  } catch (err) {
    toast(`Error: ${err.message}`, "error");
    setStep("step-fetch", "");
  } finally {
    hideLoading();
  }
}

// ─── STEP 2 — Train Model ─────────────────────────────────────────────────────
async function handleTrain() {
  if (!currentCity) { toast("Fetch data first.", "error"); return; }

  showLoading("🧠  Training LSTM model… (this may take 1–3 minutes)");
  setStep("step-train", "active");

  try {
    const res  = await fetch(`${API_BASE}/train`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ city: currentCity }),
    });
    const data = await res.json();

    if (!res.ok) { throw new Error(data.error || "Training failed"); }

    trainResult = data;

    // Render loss chart
    renderLossChart(data.train_losses, data.val_losses);

    // Show training report
    renderTrainingLog(data);

    $("btnPredict").disabled = false;
    setStep("step-train", "done");
    toast(`✔  Training complete — MAE ${data.test_mae_celsius}°C over ${data.epochs_trained} epochs`, "success");

  } catch (err) {
    toast(`Error: ${err.message}`, "error");
    setStep("step-train", "");
  } finally {
    hideLoading();
  }
}

// ─── STEP 3 — Predict ─────────────────────────────────────────────────────────
async function handlePredict() {
  if (!currentCity) { toast("Fetch data first.", "error"); return; }

  showLoading("🔮  Generating predictions…");
  setStep("step-predict", "active");

  try {
    const res  = await fetch(`${API_BASE}/predict?city=${encodeURIComponent(currentCity)}`);
    const data = await res.json();

    if (!res.ok) { throw new Error(data.error || "Prediction failed"); }

    // ── Current conditions ──────────────────────────────────────────────────
    const cur = data.current;
    $("currentCity").textContent  = data.city;
    $("currentDate").textContent  = fmtDate(cur.date);
    $("currentTemp").textContent  = `${cur.temp_max}°`;
    $("currentRange").textContent = `High ${cur.temp_max}°C  ·  Low ${cur.temp_min}°C`;
    $("statPrecip").textContent   = cur.precipitation;
    $("statWind").textContent     = cur.windspeed;
    $("statMAE").textContent      = trainResult ? trainResult.test_mae_celsius : "—";

    $("currentSection").classList.remove("hidden");

    // ── Forecast cards ──────────────────────────────────────────────────────
    const grid = $("forecastGrid");
    grid.innerHTML = "";

    data.predictions.forEach((p, i) => {
      const card = document.createElement("div");
      card.className = "forecast-card card";
      card.style.animationDelay = `${i * 0.1}s`;
      card.innerHTML = `
        <div class="fc-day">${fmtDate(p.date).split(" ")[0]}</div>
        <div class="fc-date">${fmtDate(p.date)}</div>
        <div class="fc-icon">${tempIcon(p.predicted_temp)}</div>
        <div class="fc-temp">${p.predicted_temp}°</div>
        <div class="fc-label">Predicted Max (°C)</div>
        <div class="fc-badge">AI Forecast</div>
      `;
      grid.appendChild(card);
    });

    $("forecastSection").classList.remove("hidden");

    // ── Update temperature chart with forecast overlay ──────────────────────
    renderTempChart(data.historical, data.predictions);

    $("chartSection").classList.remove("hidden");

    setStep("step-predict", "done");
    toast("✔  Predictions ready!", "success");

  } catch (err) {
    toast(`Error: ${err.message}`, "error");
    setStep("step-predict", "");
  } finally {
    hideLoading();
  }
}

// ─── Chart: Temperature History + Forecast ────────────────────────────────────
function renderTempChart(historical, predictions) {
  const labels   = historical.map(d => fmtDate(d.date));
  const maxTemps = historical.map(d => d.temp_max);
  const minTemps = historical.map(d => d.temp_min);

  // Forecast: append prediction dots after the historical series
  const forecastLabels = predictions.map(p => fmtDate(p.date));
  const forecastTemps  = predictions.map(p => p.predicted_temp);

  // Pad the historical arrays so the forecast dots align to the right
  const padLen        = historical.length;
  const paddedForecast = [
    ...Array(padLen - 1).fill(null),
    // Bridge point: last historical max
    historical.length ? historical[historical.length - 1].temp_max : null,
    ...forecastTemps,
  ];
  const allLabels = [
    ...labels,
    ...forecastLabels,
  ];

  if (tempChartInst) { tempChartInst.destroy(); tempChartInst = null; }

  const ctx = $("tempChart").getContext("2d");

  tempChartInst = new Chart(ctx, {
    type: "line",
    data: {
      labels: allLabels,
      datasets: [
        {
          label: "Max Temp",
          data: [...maxTemps, ...Array(forecastLabels.length).fill(null)],
          borderColor: "#38e8ff",
          backgroundColor: ctx => {
            const g = ctx.chart.ctx.createLinearGradient(0, 0, 0, 220);
            g.addColorStop(0, "rgba(56,232,255,.25)");
            g.addColorStop(1, "rgba(56,232,255,0)");
            return g;
          },
          fill: true,
          tension: 0.4,
          pointRadius: 0,
          borderWidth: 2,
        },
        {
          label: "Min Temp",
          data: [...minTemps, ...Array(forecastLabels.length).fill(null)],
          borderColor: "#7b5cff",
          backgroundColor: "transparent",
          tension: 0.4,
          pointRadius: 0,
          borderWidth: 1.5,
          borderDash: [4, 4],
        },
        {
          label: "AI Forecast",
          data: paddedForecast,
          borderColor: "#ffd166",
          backgroundColor: "rgba(255,209,102,.15)",
          fill: false,
          tension: 0.3,
          pointRadius: ctx => {
            const idx = ctx.dataIndex;
            return idx >= padLen - 1 ? 5 : 0;
          },
          pointBackgroundColor: "#ffd166",
          borderWidth: 2.5,
          borderDash: [6, 3],
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          labels: {
            boxWidth: 12,
            padding: 16,
            font: { family: "'DM Mono', monospace", size: 11 },
          },
        },
        tooltip: {
          backgroundColor: "rgba(12,20,40,.92)",
          borderColor: "rgba(56,232,255,.2)",
          borderWidth: 1,
          padding: 10,
          callbacks: {
            label: ctx => ` ${ctx.dataset.label}: ${ctx.parsed.y !== null ? ctx.parsed.y + "°C" : "—"}`,
          },
        },
      },
      scales: {
        x: {
          grid: { color: "rgba(56,232,255,.05)" },
          ticks: {
            maxTicksLimit: 8,
            maxRotation: 0,
          },
        },
        y: {
          grid: { color: "rgba(56,232,255,.05)" },
          ticks: {
            callback: v => v + "°",
          },
        },
      },
    },
  });
}

// ─── Chart: Training Loss ─────────────────────────────────────────────────────
function renderLossChart(trainLoss, valLoss) {
  if (lossChartInst) { lossChartInst.destroy(); lossChartInst = null; }

  const epochLabels = trainLoss.map((_, i) => `Ep ${i + 1}`);
  const ctx = $("lossChart").getContext("2d");

  lossChartInst = new Chart(ctx, {
    type: "line",
    data: {
      labels: epochLabels,
      datasets: [
        {
          label: "Train Loss",
          data: trainLoss,
          borderColor: "#38e8ff",
          backgroundColor: "transparent",
          tension: 0.4,
          pointRadius: 3,
          borderWidth: 2,
        },
        {
          label: "Val Loss",
          data: valLoss,
          borderColor: "#ffd166",
          backgroundColor: "transparent",
          tension: 0.4,
          pointRadius: 3,
          borderWidth: 2,
          borderDash: [4, 3],
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          labels: {
            boxWidth: 12,
            padding: 16,
            font: { family: "'DM Mono', monospace", size: 11 },
          },
        },
        tooltip: {
          backgroundColor: "rgba(12,20,40,.92)",
          borderColor: "rgba(56,232,255,.2)",
          borderWidth: 1,
        },
      },
      scales: {
        x: { grid: { color: "rgba(56,232,255,.05)" } },
        y: {
          grid: { color: "rgba(56,232,255,.05)" },
          ticks: { callback: v => v.toExponential(1) },
        },
      },
    },
  });
}

// ─── Training report card ─────────────────────────────────────────────────────
function renderTrainingLog(d) {
  const items = [
    { key: "City",          val: d.city,                    cls: "" },
    { key: "Epochs",        val: d.epochs_trained,          cls: "" },
    { key: "Train samples", val: d.train_samples,           cls: "" },
    { key: "Test samples",  val: d.test_samples,            cls: "" },
    { key: "Test MAE",      val: d.test_mae_celsius + " °C",cls: d.test_mae_celsius < 2 ? "good" : d.test_mae_celsius < 4 ? "" : "warn" },
    { key: "Test loss",     val: d.test_loss,               cls: "" },
  ];

  $("logContent").innerHTML = items
    .map(
      it => `<div class="log-item">
        <div class="log-key">${it.key}</div>
        <div class="log-val ${it.cls}">${it.val}</div>
      </div>`
    )
    .join("");

  $("logSection").classList.remove("hidden");
}

// ─── Enter key on search input ─────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  $("cityInput").addEventListener("keydown", e => {
    if (e.key === "Enter") handleFetch();
  });
});
