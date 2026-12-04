const input = document.getElementById("file-input");
const preview = document.getElementById("preview");
const dropText = document.getElementById("drop-text");
const dropzone = document.getElementById("dropzone");
const btn = document.getElementById("predict-btn");
const result = document.getElementById("result");
const title = document.getElementById("result-title");
const conf = document.getElementById("result-conf");
const bars = document.getElementById("bars");

let selectedFile = null;

function showFile(file) {
  if (!file) return;
  selectedFile = file;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  dropText.hidden = true;
  btn.disabled = false;
  result.hidden = true;
}

input.addEventListener("change", () => showFile(input.files[0]));

dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("over"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("over"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("over");
  showFile(e.dataTransfer.files[0]);
});

btn.addEventListener("click", async () => {
  if (!selectedFile) return;
  btn.disabled = true;
  btn.textContent = "Analyzing...";

  const form = new FormData();
  form.append("image", selectedFile);

  try {
    const res = await fetch("/predict", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Something went wrong.");

    result.hidden = false;
    if (data.has_tumor) {
      title.textContent = "Tumor detected: " + data.label;
      title.className = "bad";
    } else {
      title.textContent = "No tumor detected";
      title.className = "good";
    }
    conf.textContent = "Confidence: " + (data.confidence * 100).toFixed(1) + "%";

    bars.innerHTML = "";
    for (const [name, p] of Object.entries(data.probabilities)) {
      bars.innerHTML += `
        <div class="row">
          <span class="name">${name}</span>
          <div class="track"><div class="fill" style="width:${(p * 100).toFixed(1)}%"></div></div>
          <span>${(p * 100).toFixed(1)}%</span>
        </div>`;
    }
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze image";
  }
});