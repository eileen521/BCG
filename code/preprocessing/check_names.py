import os

script_dir = os.path.dirname(os.path.abspath(__file__))
peak_dataset_root = os.path.normpath(os.path.join(script_dir, "../../data/processed/peak_dataset"))

# 打印train集peaks目录前10个文件名
peaks_dir = os.path.join(peak_dataset_root, "train", "peaks")
peak_files = sorted(os.listdir(peaks_dir))[:10]
print("=== peaks目录前10个文件名 ===")
for f in peak_files:
    print(f)

# 请把下面的路径改成你实际存放原始30s BCG片段的目录
# 比如你之前峰值提取的输入目录，大概率在 data/processed/segments/train 之类的
bcg_dir = os.path.normpath(os.path.join(script_dir, "../../data/processed/npy_segments"))
if os.path.exists(bcg_dir):
    bcg_files = sorted(os.listdir(bcg_dir))[:10]
    print("\n=== 原始BCG片段目录前10个文件名 ===")
    for f in bcg_files:
        print(f)
else:
    print(f"\n⚠️  原始BCG目录不存在：{bcg_dir}")
    print("请找到你峰值提取脚本的输入数据目录，替换掉代码里的bcg_dir路径")