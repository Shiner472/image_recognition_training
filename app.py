from flask import Flask, request, jsonify
from ultralytics import YOLO
from PIL import Image
from io import BytesIO
import requests
import yaml, os, torch, random, numpy as np
import uuid
import shutil
from flask_cors import CORS
from datetime import datetime
from scripts.augment import run_augment
from scripts.train_cls import main

app = Flask(__name__)
CORS(app)
model = YOLO("models/yolo_sensitive_cls/run/weights/best.pt")

UPLOAD_DIR = "uploads"
TRAIN_DIR = "data/train"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(TRAIN_DIR, exist_ok=True)


BASE_DIR = r"D:\python\flask_api_demo"
PARAMS_PATH = os.path.join(BASE_DIR, "configs", "train_params.yaml")
OUTPUT_LOG_DIR = os.path.join(BASE_DIR, "outputs", "logs")


def setup_environment():
    """Cấu hình môi trường để train ổn định hơn với GPU."""
    # Kiểm tra GPU
    if torch.cuda.is_available():
        print(f"✅ GPU đang sử dụng: {torch.cuda.get_device_name(0)}")
        print(
            f"🧠 VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB"
        )
        torch.backends.cudnn.benchmark = True  # tối ưu tốc độ
    else:
        print("⚠️ Không phát hiện GPU — đang chạy bằng CPU!")

    # Giữ kết quả ổn định (seed)
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


@app.route("/predict", methods=["POST"])
def predict():
    print("Received prediction request")
    img_paths = []

    # --- Trường hợp upload nhiều file ---
    if "file" in request.files:
        files = request.files.getlist("file")
        for file in files:
            filename = f"{uuid.uuid4().hex}_{file.filename}"
            img_path = os.path.join(UPLOAD_DIR, filename)
            file.save(img_path)
            img_paths.append(
                {"local_path": img_path, "source_url": None}  # không có URL gốc
            )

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
                img_paths.append(
                    {"local_path": img_path, "source_url": url}  # lưu lại URL gốc
                )
            except Exception as e:
                img_paths.append({"error": f"Lỗi tải {url}: {str(e)}"})

    else:
        return jsonify({"error": "Không có ảnh được gửi."}), 400

    print("Received image paths:", img_paths)

    # --- Dự đoán từng ảnh ---
    results_all = []
    for item in img_paths:
        if isinstance(item, dict) and "error" in item:
            results_all.append(item)
            continue

        local_path = item["local_path"]
        source_url = item.get("source_url")

        try:
            results = model.predict(source=local_path, save=False, verbose=False)
            probs = results[0].probs.data.cpu().numpy()
            names = model.names
            pred = names[int(probs.argmax())]
            confidence = float(probs.max())

            results_all.append(
                {
                    "prediction": pred,
                    "confidence": confidence,
                    # ✅ Nếu có link gốc thì trả về link gốc, không dùng file_path
                    "image_url": (
                        source_url
                        if source_url
                        else f"/{local_path.replace(os.sep, '/')}"
                    ),
                }
            )
        except Exception as e:
            results_all.append(
                {
                    "error": str(e),
                    "image_url": (
                        source_url
                        if source_url
                        else f"/{local_path.replace(os.sep, '/')}"
                    ),
                }
            )

    print("Prediction results:", results_all)
    return jsonify(results_all)


@app.route("/train", methods=["POST"])
def train():
    try:

        aug_result = run_augment()

        train_result = main()

        return (
            jsonify(
                {"status": "success", "augment": aug_result, "train": train_result}
            ),
            200,
        )

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/feedback", methods=["POST"])
def feedback():
    img_paths = []

    # --- Trường hợp upload nhiều file ---
    if request.is_json and "urls" in request.json:
        urls = request.json["urls"]
        print(urls)

        if not isinstance(urls, list):
            return jsonify({"error": "'urls' phải là danh sách các URL"}), 400

        for item in urls:
            image_url = item.get("url")
            image_type = item.get("type")  # "safe" hoặc "sensitive"

            # Validate type
            if image_type not in ["safe", "sensitive"]:
                img_paths.append({"error": "type phải là safe hoặc sensitive"})
                continue

            if not image_url:
                img_paths.append({"error": "Thiếu trường 'url'"})
                continue

            try:
                response = requests.get(image_url, timeout=10)
                response.raise_for_status()

                # Tạo thư mục data/train/{type}
                dest_dir = os.path.join("data/train", image_type)
                os.makedirs(dest_dir, exist_ok=True)

                filename = f"{uuid.uuid4().hex}.jpg"
                img_path = os.path.join(dest_dir, filename)

                Image.open(BytesIO(response.content)).save(img_path)

                img_paths.append(
                    {
                        "saved_path": img_path,
                        "source_url": image_url,
                        "type": image_type,
                    }
                )

            except Exception as e:
                img_paths.append(
                    {"error": f"Lỗi tải {image_url}: {str(e)}", "type": image_type}
                )
    return jsonify(img_paths)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
