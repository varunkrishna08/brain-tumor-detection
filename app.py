"""
Flask backend for the brain tumor detection demo.

- Serves the frontend from the fe/ folder at http://127.0.0.1:5000
- POST /predict  (multipart form, image in field "file" or "image")
  returns JSON with the predicted class and confidence.

Run:  python app.py
"""

import io
import os

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from keras.models import load_model
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FE_DIR = os.path.join(BASE_DIR, "fe")
MODEL_PATH = os.path.join(BASE_DIR, "output", "brain_tumor_model.keras")

IMG_SIZE = (224, 224)
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]  # same order as training

app = Flask(__name__, static_folder=FE_DIR, static_url_path="")

print("Loading model from", MODEL_PATH)
model = load_model(MODEL_PATH)
print("Model loaded.")


@app.route("/")
def index():
    return send_from_directory(FE_DIR, "demo.html")


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("file") or request.files.get("image")
    if file is None or file.filename == "":
        return jsonify({"error": "No image uploaded."}), 400

    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB").resize(IMG_SIZE)
    except Exception:
        return jsonify({"error": "Could not read the file as an image."}), 400

    # EfficientNet expects raw 0-255 pixels (no /255), same as in train.py
    x = np.expand_dims(np.array(img, dtype="float32"), axis=0)
    probs = model.predict(x, verbose=0)[0]

    idx = int(np.argmax(probs))
    label = CLASS_NAMES[idx]

    return jsonify({
        "label": label,
        "prediction": label,
        "confidence": float(probs[idx]),
        "has_tumor": label != "notumor",
        "probabilities": {c: float(p) for c, p in zip(CLASS_NAMES, probs)},
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
