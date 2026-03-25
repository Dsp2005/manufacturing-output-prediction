const form = document.getElementById("predictionForm");
const healthStatus = document.getElementById("healthStatus");
const healthMeta = document.getElementById("healthMeta");
const predictionValue = document.getElementById("predictionValue");
const predictionContext = document.getElementById("predictionContext");
const modelVersion = document.getElementById("modelVersion");
const recommendationText = document.getElementById("recommendationText");
const errorBanner = document.getElementById("errorBanner");
const submitButton = document.getElementById("submitButton");
const loadSampleButton = document.getElementById("loadSample");
const resetButton = document.getElementById("resetForm");

const sampleInput = {
  Injection_Temperature: 221.0,
  Injection_Pressure: 136.0,
  Cycle_Time: 28.7,
  Cooling_Time: 13.6,
  Material_Viscosity: 375.5,
  Ambient_Temperature: 28.0,
  Machine_Age: 3.8,
  Operator_Experience: 11.2,
  Maintenance_Hours: 64,
  Shift: "Evening",
  Machine_Type: "Type_B",
  Material_Grade: "Economy",
  Day_of_Week: "Thursday",
  Efficiency_Score: 0.063,
  Machine_Utilization: 0.51,
};

function setError(message = "") {
  if (!message) {
    errorBanner.classList.add("hidden");
    errorBanner.textContent = "";
    return;
  }

  errorBanner.textContent = message;
  errorBanner.classList.remove("hidden");
}

function updateDerivedFields() {
  const temperature = Number(form.elements["Injection_Temperature"].value);
  const pressure = Number(form.elements["Injection_Pressure"].value);
  const cycle = Number(form.elements["Cycle_Time"].value);
  const cooling = Number(form.elements["Cooling_Time"].value);

  if (temperature && pressure) {
    form.elements["Temperature_Pressure_Ratio"].value = (temperature / pressure).toFixed(3);
  } else {
    form.elements["Temperature_Pressure_Ratio"].value = "";
  }

  if (Number.isFinite(cycle) && Number.isFinite(cooling)) {
    form.elements["Total_Cycle_Time"].value = (cycle + cooling).toFixed(3);
  } else {
    form.elements["Total_Cycle_Time"].value = "";
  }
}

function setSampleInput() {
  Object.entries(sampleInput).forEach(([key, value]) => {
    form.elements[key].value = value;
  });
  updateDerivedFields();
  setError();
}

function resetResults() {
  predictionValue.textContent = "--";
  predictionContext.textContent = "Submit a machine profile to see the estimated output rate.";
  recommendationText.textContent = "Start with a sample input or enter a fresh machine profile.";
  setError();
}

async function fetchHealth() {
  try {
    const response = await fetch("/health");
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Health check failed.");
    }

    healthStatus.textContent = "Ready";
    healthStatus.style.color = "#12715c";
    healthMeta.textContent = `Model version ${data.model_version} is loaded and ready for predictions.`;
    modelVersion.textContent = data.model_version;
  } catch (error) {
    healthStatus.textContent = "Unavailable";
    healthStatus.style.color = "#8e2d1f";
    healthMeta.textContent = error.message;
    modelVersion.textContent = "--";
  }
}

function getPayload() {
  const payload = {};
  const formData = new FormData(form);

  for (const [key, value] of formData.entries()) {
    if (["Shift", "Machine_Type", "Material_Grade", "Day_of_Week"].includes(key)) {
      payload[key] = value;
    } else {
      payload[key] = Number(value);
    }
  }

  payload.Temperature_Pressure_Ratio = Number(form.elements["Temperature_Pressure_Ratio"].value);
  payload.Total_Cycle_Time = Number(form.elements["Total_Cycle_Time"].value);
  return payload;
}

function buildRecommendation(prediction) {
  if (prediction >= 40) {
    return "Output looks strong. Use this configuration as a candidate production baseline.";
  }
  if (prediction >= 32) {
    return "Output is stable but could improve. Review efficiency score and utilization for further gains.";
  }
  return "Predicted output is on the lower side. Check cycle timing, maintenance load, and operator conditions.";
}

form.addEventListener("input", updateDerivedFields);

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  setError();

  submitButton.disabled = true;
  submitButton.textContent = "Calculating...";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getPayload()),
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Prediction failed.");
    }

    predictionValue.textContent = data.predicted_parts_per_hour.toFixed(2);
    predictionContext.textContent = "Estimated parts produced per hour for the entered machine configuration.";
    modelVersion.textContent = data.model_version;
    recommendationText.textContent = buildRecommendation(data.predicted_parts_per_hour);
  } catch (error) {
    resetResults();
    setError(error.message);
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "Predict Parts Per Hour";
  }
});

loadSampleButton.addEventListener("click", () => {
  setSampleInput();
  resetResults();
});

resetButton.addEventListener("click", () => {
  form.reset();
  updateDerivedFields();
  resetResults();
});

updateDerivedFields();
fetchHealth();
