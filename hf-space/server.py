"""
YOLO PCB Detection API — hosted on Hugging Face Spaces.
Accepts image uploads, returns detections + annotated image.
"""

import base64
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import cv2
import numpy as np

app = Flask(__name__)
CORS(app)

MODEL_PATH = "best-4.pt"
model = None


def get_model():
    global model
    if model is None:
        print(f"Loading model from {MODEL_PATH}...")
        model = YOLO(MODEL_PATH)
        print("Model loaded.")
    return model


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    img_bytes = file.read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({"error": "Invalid image"}), 400

    # Resize if too large to prevent OOM
    max_dim = 3000
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    m = get_model()
    results = m.predict(img, conf=0.25, imgsz=1024, verbose=False)
    result = results[0]

    # Build detections list
    detections = []
    h, w = img.shape[:2]
    boxes = result.boxes
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
        cls_name = result.names[int(boxes.cls[i])]
        conf = float(boxes.conf[i])
        cx = round(((x1 + x2) / 2) / w * 100, 1)
        cy = round(((y1 + y2) / 2) / h * 100, 1)
        detections.append({
            "cls": cls_name,
            "conf": round(conf, 4),
            "cx": cx,
            "cy": cy,
            "x": round(x1 / w * 100, 1),
            "y": round(y1 / h * 100, 1),
            "w": round((x2 - x1) / w * 100, 1),
            "h": round((y2 - y1) / h * 100, 1),
        })

    detections.sort(key=lambda d: d["conf"], reverse=True)

    # Generate annotated image using YOLO's native plotting
    annotated = result.plot()
    _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    annotated_b64 = base64.b64encode(buf).decode("utf-8")

    return jsonify({
        "detections": detections,
        "count": len(detections),
        "annotated_image": annotated_b64,
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/", methods=["GET"])
def index():
    return "<h1>PCB Detection API</h1><p>POST an image to /predict</p>"


if __name__ == "__main__":
    get_model()  # pre-load
    port = int(os.environ.get("PORT", 7860))
    print(f"Inference server running on http://0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port)
