from ultralytics import YOLO
from tkinter import Tk, filedialog
from datetime import datetime
import numpy as np
import os
import shutil
from PIL import Image, ImageEnhance
import random
from dotenv import load_dotenv

load_dotenv()

# =============================
# ⚙️ Cấu hình
# =============================
BASE_DIR = os.getenv("BASE_DIR")
MODEL_PATH = os.path.join(
    BASE_DIR, "models", "yolo_sensitive_cls", "run", "weights", "best.pt"
)
TRAIN_DIR = os.path.join(BASE_DIR, "data", "train")
AUG_DIR = os.path.join(BASE_DIR, "data", "augmented")
PREDICTION_DIR = os.path.join(BASE_DIR, "outputs", "predictions")
os.makedirs(PREDICTION_DIR, exist_ok=True)


# =============================
# 🔄 Hàm augment cơ bản
# =============================
def augment_image(image_path, save_dir):
    img = Image.open(image_path).convert("RGB")
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    enhancers = [
        ("bright", ImageEnhance.Brightness(img).enhance(random.uniform(0.7, 1.3))),
        ("contrast", ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.4))),
        ("flip", img.transpose(Image.FLIP_LEFT_RIGHT)),
    ]

    os.makedirs(save_dir, exist_ok=True)
    for suffix, im in enhancers:
        im.save(os.path.join(save_dir, f"{base_name}_{suffix}.jpg"))


# =============================
# 🧩 Main Script
# =============================
def main():
    # Ẩn cửa sổ Tkinter chính
    Tk().withdraw()

    # Mở hộp thoại chọn ảnh
    img_path = filedialog.askopenfilename(
        title="🖼️ Chọn ảnh để test", filetypes=[("Image files", "*.jpg *.jpeg *.png")]
    )

    if not img_path:
        print("❌ Không có ảnh nào được chọn.")
        return

    # Load model
    model = YOLO(MODEL_PATH)

    # Dự đoán
    results = model.predict(source=img_path, save=False, verbose=False)
    probs = results[0].probs.data.cpu().numpy()
    names = model.names

    # print(f"\n🧠 Ảnh: {os.path.basename(img_path)}")
    # for i, name in names.items():
    #     print(f"{name}: {probs[i]:.2f}")

    pred_idx = int(probs.argmax())
    pred_label = names[pred_idx]
    confidence = probs[pred_idx]

    print(f"\n✅ Dự đoán cuối cùng: {pred_label} ({confidence:.2f})")

    # =============================
    # 🧾 Ghi kết quả ra file
    # =============================
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = os.path.join(PREDICTION_DIR, f"predict_{timestamp}.txt")
    with open(result_file, "w", encoding="utf-8") as f:
        f.write(f"Ảnh: {os.path.basename(img_path)}\n")
        f.write(f"Kết quả dự đoán: {pred_label} ({confidence:.2f})\n\n")
        for i, name in names.items():
            f.write(f"{name}: {probs[i]:.2f}\n")

    print(f"📝 Đã lưu kết quả vào: {result_file}")

    # =============================
    # ⚡ Xác nhận người dùng
    # =============================
    confirm = input("👉 Dự đoán đúng không? (y/n): ").strip().lower()

    # ========== Nếu người dùng xác nhận đúng ==========
    if confirm == "y":
        # Trường hợp đúng nhưng confidence thấp
        if pred_label == "sensitive" and confidence < 0.7:
            print(
                f"⚠️ Dù dự đoán đúng, nhưng độ tự tin thấp ({confidence:.2f}) → thêm lại để train."
            )
            target_dir = os.path.join(TRAIN_DIR, "sensitive")
            os.makedirs(target_dir, exist_ok=True)
            shutil.copy(img_path, target_dir)
            # Augment nhẹ để đa dạng hóa
            augment_image(img_path, target_dir)
            print(f"📁 Đã thêm và augment ảnh vào: {target_dir}")
        else:
            print("👌 Dự đoán đúng và độ tự tin đủ cao — không cần thêm lại.")
        return

    # ========== Nếu người dùng xác nhận sai ==========
    true_label = input("➡️  Nhập nhãn đúng (safe/sensitive): ").strip().lower()
    if true_label not in ["safe", "sensitive"]:
        print("❌ Nhãn không hợp lệ, bỏ qua.")
        return

    # =============================
    # 📂 Di chuyển ảnh vào thư mục train
    # =============================
    target_dir = os.path.join(TRAIN_DIR, true_label)
    os.makedirs(target_dir, exist_ok=True)
    target_path = os.path.join(target_dir, os.path.basename(img_path))
    shutil.copy(img_path, target_path)
    augment_image(img_path, target_dir)

    print(f"📁 Đã thêm và augment ảnh vào tập train: {target_path}")


# =============================
if __name__ == "__main__":
    main()
