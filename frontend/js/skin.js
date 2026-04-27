// Skin Prediction
async function uploadSkinImage(file) {
    const resultContainer = document.getElementById("prediction-result");
    if (!resultContainer) { console.error("Container not found"); return; }
    resultContainer.innerHTML = "<div class=\"loading-indicator\"><i class=\"fas fa-spinner fa-spin\"></i><p>Analyzing...</p></div>";
    const formData = new FormData();
    formData.append("image", file);
    try {
        const response = await fetch("http://localhost:8000/predict/skin/", { method: "POST", body: formData });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Prediction failed");
        displaySkinPrediction(resultContainer, result);
    } catch (error) {
        resultContainer.innerHTML = "<div class=\"message error\"><i class=\"fas fa-exclamation-circle\"></i><strong>Error:</strong> " + (error.message || "Failed") + "</div>";
    }
}
function displaySkinPrediction(container, result) {
    if (result.error) { container.innerHTML = "<div class=\"message error\">" + result.error + "</div>"; return; }
    const confidencePct = (result.confidence * 100).toFixed(2);
    let html = "<div class=\"result-box skin-prediction\"><h3><i class=\"fas fa-check-circle\"></i> Analysis Complete</h3>";
    html += "<div class=\"result-item\"><div class=\"result-label\">Predicted Class</div><div class=\"result-value predicted-class\">" + result.predicted_class + "</div></div>";
    html += "<div class=\"result-item\"><div class=\"result-label\">Confidence</div><div class=\"result-value confidence\">" + confidencePct + "%</div></div>";
    if (result.all_probabilities) {
        const sorted = Object.entries(result.all_probabilities).sort((a,b) => b[1]-a[1]);
        html += "<div class=\"result-item\"><div class=\"result-label\">All Probabilities</div><div class=\"probability-bars\">";
        sorted.forEach(([cls, prob]) => {
            html += "<div class=\"prob-bar-item\"><span class=\"prob-label\">" + cls + "</span><div class=\"prob-bar\"><div class=\"prob-fill\" style=\"width: " + (prob*100) + "%\"></div></div><span class=\"prob-value\">" + (prob*100).toFixed(1) + "%</span></div>";
        });
        html += "</div></div>";
    }
    html += "</div>";
    container.innerHTML = html;
}
console.log("Skin prediction functions loaded");
