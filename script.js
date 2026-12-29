const form = document.getElementById("chatForm");
const input = document.getElementById("questionInput");
const sendButton = document.getElementById("sendButton");
const messages = document.getElementById("messages");
const welcome = document.getElementById("welcome");
const fileInput = document.getElementById("fileInput");
const uploadStatus = document.getElementById("uploadStatus");
const uploadedFiles = document.getElementById("uploadedFiles");
const documentIds = [];

function el(tag, className = "", text = undefined) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function safeHttpUrl(value) {
  try {
    const url = new URL(value);
    return ["http:", "https:"].includes(url.protocol) ? url.href : null;
  } catch (_) { return null; }
}

function unwrapResponse(payload) {
  let data = payload || {};
  for (let i = 0; i < 3; i++) {
    const nested = data.verified_response || data.result || data.data;
    if (!nested || typeof nested !== "object") break;
    data = nested;
  }
  return data;
}

function getConfidence(data) {
  const raw = data.confidence_percentage ?? data.confidence_score ?? data.confidence ?? data.final_confidence;
  if (raw === null || raw === undefined || raw === "") return null;
  let number = Number(raw);
  if (!Number.isFinite(number)) return null;
  // Support a 0..1 score if the backend sends a fractional value.
  if (number > 0 && number <= 1) number *= 100;
  return Math.max(0, Math.min(100, number));
}

function renderResponse(payload) {
  const data = unwrapResponse(payload);
  const card = el("article", "answer-card");

  // 1. ANSWER
  const answerSection = el("section", "result-section");
  answerSection.appendChild(el("h3", "", "1. Answer"));
  const answer = data.display_answer ?? data.answer ?? data.final_answer ?? "No answer was returned.";
  answerSection.appendChild(el("div", "answer-body", String(answer).trim()));
  card.appendChild(answerSection);

  // 2. CONFIDENCE SCORE
  const confidenceSection = el("section", "confidence-section");
  confidenceSection.appendChild(el("div", "confidence-heading", "2. Confidence Score"));
  const confidence = getConfidence(data);
  if (confidence === null) {
    confidenceSection.appendChild(el("div", "confidence-value", "Not available"));
  } else {
    const level = confidence >= 80 ? "High" : confidence >= 50 ? "Medium" : "Low";
    const tone = level.toLowerCase();
    confidenceSection.appendChild(el("div", `confidence-value ${tone}`, `${confidence.toFixed(0)}%`));
    const track = el("div", "confidence-track");
    const fill = el("div", `confidence-fill ${tone}`);
    fill.style.width = `${confidence}%`;
    track.appendChild(fill);
    confidenceSection.appendChild(track);
    confidenceSection.appendChild(el("div", "confidence-label", `${level} confidence`));
  }
  card.appendChild(confidenceSection);

  // 3. SOURCE LINKS
  const sourceSection = el("section", "result-section");
  sourceSection.appendChild(el("h3", "", "3. Source Links"));
  const sources = Array.isArray(data.sources) ? data.sources : Array.isArray(data.citations) ? data.citations : Array.isArray(data.evidence) ? data.evidence : [];
  if (!sources.length) {
    sourceSection.appendChild(el("div", "no-sources", "No source links were returned."));
  } else {
    const list = el("div", "source-list");
    sources.forEach((source, index) => {
      if (typeof source === "string") source = { source, url: source };
      const item = el("div", "source-item");
      const name = source.source || source.title || source.name || `Source ${index + 1}`;
      item.appendChild(el("strong", "", `${index + 1}. ${name}`));
      const url = safeHttpUrl(source.url || source.link || source.source_url || "");
      if (url) {
        const link = el("a", "", "Open source");
        link.href = url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        item.appendChild(link);
      }
      list.appendChild(item);
    });
    sourceSection.appendChild(list);
  }
  card.appendChild(sourceSection);

  messages.appendChild(el("div", "message")).appendChild(card);
  messages.scrollTop = messages.scrollHeight;
}

function addUserMessage(text) {
  messages.appendChild(el("div", "message user", text));
  messages.scrollTop = messages.scrollHeight;
}
function addError(text) {
  messages.appendChild(el("div", "message error", text));
  messages.scrollTop = messages.scrollHeight;
}

async function sendQuestion(question) {
  question = String(question || "").trim();
  if (!question) return;
  welcome.hidden = true;
  addUserMessage(question);
  input.value = "";
  sendButton.disabled = true;
  sendButton.querySelector("span").textContent = "Working";
  const loading = el("div", "loading", "Running the six-agent verification process...");
  messages.appendChild(loading);
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: question, document_ids: documentIds })
    });
    const payload = await response.json();
    if (!response.ok || payload.status === "error") throw new Error(payload.error || payload.message || "Request failed.");
    loading.remove();
    renderResponse(payload);
  } catch (error) {
    loading.remove();
    addError(error.message || "Something went wrong. Check the Flask terminal.");
  } finally {
    sendButton.disabled = false;
    sendButton.querySelector("span").textContent = "Send";
    input.focus();
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  sendQuestion(input.value);
});

document.querySelectorAll(".suggestion").forEach(button => {
  button.addEventListener("click", () => sendQuestion(button.textContent));
});

fileInput.addEventListener("change", async () => {
  const file = fileInput.files[0];
  if (!file) return;
  const extension = file.name.split(".").pop().toLowerCase();
  if (!["pdf", "txt"].includes(extension)) {
    uploadStatus.textContent = "Only PDF and TXT files are supported.";
    fileInput.value = "";
    return;
  }
  const formData = new FormData();
  formData.append("file", file);
  uploadStatus.textContent = `Uploading ${file.name}...`;
  try {
    const response = await fetch("/api/upload", { method: "POST", body: formData });
    const payload = await response.json();
    if (!response.ok || payload.status === "error") throw new Error(payload.error || payload.message || "Upload failed.");
    if (payload.document_id && !documentIds.includes(payload.document_id)) documentIds.push(payload.document_id);
    uploadStatus.textContent = payload.message || "Document uploaded successfully.";
    uploadedFiles.appendChild(el("div", "", `✓ ${payload.filename || file.name}`));
  } catch (error) {
    uploadStatus.textContent = error.message || "Document upload failed.";
  } finally {
    fileInput.value = "";
  }
});
