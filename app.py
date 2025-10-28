from flask import Flask, request, jsonify
from ultralytics import YOLO
from PIL import Image
from io import BytesIO
import requests
import os
import uuid
import shutil

app = Flask(__name__)
model = YOLO("models/yolo_sensitive_cls/run1/weights/best.pt")

UPLOAD_DIR = "uploads"
TRAIN_DIR = "data/train"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(TRAIN_DIR, exist_ok=True)


@app.route("/predict", methods=["POST"])
def predict():
    img_paths = []

    # --- Trường hợp upload nhiều file ---
    if "file" in request.files:
        files = request.files.getlist("file")
        for file in files:
            filename = f"{uuid.uuid4().hex}_{file.filename}"
            img_path = os.path.join(UPLOAD_DIR, filename)
            file.save(img_path)
            img_paths.append(img_path)

    # --- Trường hợp gửi danh sách URL ---
    elif request.is_json and "urls" in request.json:
        urls = request.json["urls"]
        if not isinstance(urls, list):
            return jsonify({"error": "'urls' phải là danh sách các URL"}), 400

        for url in urls:
            try:
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                filename = f"{uuid.uuid4().hex}.jpg"
                img_path = os.path.join(UPLOAD_DIR, filename)
                Image.open(BytesIO(response.content)).save(img_path)
                img_paths.append(img_path)
            except Exception as e:
                img_paths.append({"error": f"Lỗi tải {url}: {str(e)}"})

    else:
        return jsonify({"error": "Không có ảnh được gửi."}), 400

    # --- Dự đoán từng ảnh ---
    results_all = []
    for path in img_paths:
        if isinstance(path, dict):  # trường hợp lỗi khi tải ảnh từ URL
            results_all.append(path)
            continue
        try:
            results = model.predict(source=path, save=False, verbose=False)
            probs = results[0].probs.data.cpu().numpy()
            names = model.names
            pred = names[int(probs.argmax())]
            confidence = float(probs.max())
            results_all.append({
                "prediction": pred,
                "confidence": confidence,
                "file_path": path
            })
        except Exception as e:
            results_all.append({"error": str(e), "file_path": path})

    return jsonify(results_all)



@app.route("/feedback", methods=["POST"])
def feedback():
    data = request.get_json()
    if not data or "file_path" not in data or "correct_label" not in data:
        return jsonify({"error": "Thiếu thông tin file_path hoặc correct_label"}), 400

    file_path = data["file_path"]
    correct_label = data["correct_label"].lower().strip()

    if correct_label not in ["safe", "sensitive"]:
        return jsonify({"error": "correct_label phải là 'safe' hoặc 'sensitive'"}), 400

    dest_dir = os.path.join(TRAIN_DIR, correct_label)
    os.makedirs(dest_dir, exist_ok=True)

    if not os.path.exists(file_path):
        return jsonify({"error": "File không tồn tại (có thể đã bị xóa)"}), 404

    new_path = os.path.join(dest_dir, os.path.basename(file_path))
    shutil.move(file_path, new_path)

    return jsonify({
        "message": f"✅ Ảnh đã được lưu vào {correct_label} để huấn luyện lại.",
        "saved_path": new_path
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
