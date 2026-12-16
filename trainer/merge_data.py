import os
import shutil
from pathlib import Path

SRC_DIR = "num_test_images"
DST_DIR = "num_captchas"


def merge_data():
    if not os.path.exists(SRC_DIR):
        print(f"Source directory '{SRC_DIR}' does not exist.")
        return

    if not os.path.exists(DST_DIR):
        os.makedirs(DST_DIR)
        print(f"Created destination directory '{DST_DIR}'.")

    files = list(Path(SRC_DIR).glob("*.jpeg")) + list(Path(SRC_DIR).glob("*.png"))

    if not files:
        print(f"No images found in '{SRC_DIR}'.")
        return

    print(f"Found {len(files)} images in '{SRC_DIR}'. Merging into '{DST_DIR}'...")

    moved_count = 0
    for src_path in files:
        filename = src_path.name
        dst_path = os.path.join(DST_DIR, filename)

        # 处理文件名冲突
        if os.path.exists(dst_path):
            base_full = filename
            # 检查文件名是否已经带有扩展名
            base, ext = os.path.splitext(base_full)

            # 如果主文件名已经以 _数字 结尾，我们也许可以递增这个数字
            # 但更简单的逻辑是：直接追加 _counter

            counter = 1
            while os.path.exists(dst_path):
                # 如果可能，尝试保留 8-5_1.jpeg -> 8-5_2.jpeg 这样的格式？
                # 或者直接生成 8-5_1_1.jpeg

                # 检查是否以 _数字 结尾
                import re

                match = re.search(r"_(\d+)$", base)
                if match:
                    # 它带有数字后缀，检查是否可以将其递增
                    # 但更简单、更安全的做法是直接追加新后缀，避免逻辑过于复杂
                    # 生成 8-5_1_1.jpeg 也没问题
                    new_filename = f"{base}_{counter}{ext}"
                else:
                    new_filename = f"{base}_{counter}{ext}"

                dst_path = os.path.join(DST_DIR, new_filename)
                counter += 1

        try:
            shutil.move(str(src_path), dst_path)
            moved_count += 1
        except Exception as e:
            print(f"Error moving {src_path}: {e}")

    print("-" * 30)
    print(f"Successfully moved {moved_count} images.")
    print("-" * 30)


if __name__ == "__main__":
    merge_data()
