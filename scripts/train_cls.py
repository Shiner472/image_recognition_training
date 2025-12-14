from ultralytics import YOLO
import yaml, os, torch, random, numpy as np
import shutil
from datetime import datetime

# =========================
# ⚙️ Cấu hình
# =========================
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


def main():
    setup_environment()

    with open(PARAMS_PATH, "r") as f:
        params = yaml.safe_load(f)

    # Load YOLOv8n model (classification)
    model = YOLO("yolov8s-cls.pt")

    # Ghi log tên run
    run_name = params.get("name", "run")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(OUTPUT_LOG_DIR, f"{run_name}_{timestamp}.log")
    os.makedirs(OUTPUT_LOG_DIR, exist_ok=True)

    # Bắt đầu log
    with open(log_file, "w", encoding="utf-8") as f:
        f.write(f"🔹 Training started at {timestamp}\n")
        f.write(f"Parameters: {params}\n\n")

    # ⚙️ Huấn luyện với GPU
    results = model.train(
        data=os.path.join(BASE_DIR, "data", "train_aug"),
        epochs=params.get("epochs", 50),
        batch=min(params.get("batch", 16), 8),  # ⚠️ RTX3050 chỉ 4–8GB, nên giữ batch nhỏ
        imgsz=params.get("img_size", 224),
        optimizer=params.get("optimizer", "Adam"),
        lr0=params.get("lr0", 0.001),
        project=os.path.join(BASE_DIR, "models", "yolo_sensitive_cls"),
        name=params.get("name", "run"),
        exist_ok=params.get("exist_ok", True),
        device=0,  # GPU:0
        workers=0,  # ⚠️ Tránh lỗi multiprocessing trên Windows
        cache=False,  # Tránh chiếm VRAM
        verbose=True,
        freeze=0,  # không đóng băng layer nào
    )

    # Ghi log kết quả
    with open(log_file, "a", encoding="utf-8") as f:
        f.write("\n✅ Training completed!\n")
        f.write(str(results))

    # Sao chép weight cuối cùng vào thư mục logs
    weights_path = os.path.join(
        BASE_DIR, "models", "yolo_sensitive_cls", run_name, "weights", "best.pt"
    )
    if os.path.exists(weights_path):
        shutil.copy(weights_path, os.path.join(OUTPUT_LOG_DIR, f"{run_name}_best.pt"))
        print(f"📦 Đã sao chép best.pt vào {OUTPUT_LOG_DIR}")

    return {"message": "Train success"}


if __name__ == "__main__":
    main()
