import os
import numpy as np

# 获取当前脚本所在文件夹绝对路径
script_path = os.path.abspath(__file__)
script_dir = os.path.dirname(script_path)
# 项目根目录：code/mae → code → 项目根目录
project_root = os.path.normpath(os.path.join(script_dir, '../../'))

# 正确数据路径
data_root = os.path.join(project_root, "data", "processed")
train_win_dir = os.path.join(data_root, "peak_dataset", "train", "windows")
val_win_dir = os.path.join(data_root, "peak_dataset", "val", "windows")

def check_dir(path):
    print(f"\n检查路径：{os.path.abspath(path)}")
    if not os.path.exists(path):
        print("❌ 目录不存在！")
        return False
    files = [f for f in os.listdir(path) if f.endswith(".npy")]
    print(f"目录内npy文件数量：{len(files)}")
    total_window = 0
    empty_file = 0
    for fname in files[:5]:  # 只看前5个文件
        arr = np.load(os.path.join(path, fname))
        cnt = len(arr)
        total_window += cnt
        if cnt == 0:
            empty_file += 1
        print(f"  {fname}: 窗口数={cnt}")
    print(f"前5个文件总窗口数：{total_window}，空文件数：{empty_file}")
    return len(files) > 0 and total_window > 0

print("===== Train集窗口目录校验 =====")
train_ok = check_dir(train_win_dir)
print("===== Val集窗口目录校验 =====")
val_ok = check_dir(val_win_dir)

if train_ok and val_ok:
    print("\n✅ 数据目录存在有效窗口，可以运行训练")
else:
    print("\n❌ 缺少窗口数据，请先运行peak_extraction.py生成窗口npy文件")