# balanced_augment.py
import os, random
from PIL import Image, ImageEnhance, ImageOps, ImageFilter
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.getenv("BASE_DIR")
TRAIN_DIR = os.path.join(BASE_DIR, "data", "train")
AUG_DIR = os.path.join(BASE_DIR, "data", "train_aug")
TARGET_SIZE = (224, 224)

os.makedirs(AUG_DIR, exist_ok=True)
for cls in ("safe", "sensitive"):
    os.makedirs(os.path.join(AUG_DIR, cls), exist_ok=True)


def basic_augment(img):
    # Một augment nhẹ-chung (có thể mở rộng)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if random.random() < 0.5:
        img = ImageOps.mirror(img)
    if random.random() < 0.3:
        img = ImageOps.flip(img)
    if random.random() < 0.6:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.7, 1.3))
    if random.random() < 0.6:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.7, 1.4))
    if random.random() < 0.4:
        img = img.rotate(random.choice([-12, -8, -5, 5, 8, 12]), expand=True)
    img = img.resize(TARGET_SIZE)
    return img


def count_images(folder):
    return len(
        [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    )


def run_augment():
    safe_cnt = count_images(os.path.join(TRAIN_DIR, "safe"))
    sens_cnt = count_images(os.path.join(TRAIN_DIR, "sensitive"))
    print(f"safe: {safe_cnt}, sensitive: {sens_cnt}")

    # copy gốc vào train_aug
    for cls in ("safe", "sensitive"):
        src = os.path.join(TRAIN_DIR, cls)
        dst = os.path.join(AUG_DIR, cls)
        for f in tqdm(os.listdir(src), desc=f"copy {cls}"):
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img = Image.open(os.path.join(src, f)).convert("RGB").resize(TARGET_SIZE)
            img.save(os.path.join(dst, f), quality=95)

    # Nếu sensitive ít hơn safe: augment thêm
    if sens_cnt < safe_cnt:
        needed = safe_cnt - sens_cnt
        print(f"Augment thêm {needed} ảnh cho sensitive")
        src_files = [
            f
            for f in os.listdir(os.path.join(TRAIN_DIR, "sensitive"))
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        i = 0
        while needed > 0:
            base = random.choice(src_files)
            img = Image.open(os.path.join(TRAIN_DIR, "sensitive", base)).convert("RGB")
            aug = basic_augment(img)
            out_name = f"{os.path.splitext(base)[0]}_balaug{i}.jpg"
            aug.save(os.path.join(AUG_DIR, "sensitive", out_name), quality=95)
            needed -= 1
            i += 1

    print("Hoàn tất cân bằng dữ liệu.")
    return {"safe": safe_cnt, "sensitive": sens_cnt, "status": "done"}
