const form = document.getElementById("classifier");
const question = document.getElementById("question");
const button = form.querySelector("button");
const message = document.getElementById("message");
const result = document.getElementById("result");

function showMessage(text) {
  message.textContent = text;
  message.hidden = !text;
}

question.addEventListener("input", () => {
  question.setCustomValidity("");
  result.hidden = true;
  showMessage("");
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (button.disabled) return;
  const text = question.value.trim();
  result.hidden = true;
  if (!text) {
    question.setCustomValidity("Enter a travel question.");
    question.reportValidity();
    return;
  }

  button.disabled = true;
  question.readOnly = true;
  showMessage("Classifying your question…");
  try {
    const response = await fetch(form.action, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!response.ok) throw new Error("Prediction failed");
    const { intent, confidence } = await response.json();
    document.getElementById("intent").textContent = intent;
    document.getElementById("confidence").textContent = (confidence * 100).toFixed(2) + "%";
    showMessage("");
    result.hidden = false;
  } catch {
    showMessage("Could not classify your question. Please try again.");
  } finally {
    question.readOnly = false;
    button.disabled = false;
  }
});
