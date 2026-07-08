import os
import pandas as pd

# 自动适配项目路径
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
meta_path = os.path.join(project_root, "data", "processed", "dataset_meta.csv")
output_path = os.path.join(project_root, "results", "sample_subjects.txt")

os.makedirs(os.path.dirname(output_path), exist_ok=True)

# 读取元数据
meta = pd.read_csv(meta_path)

# ---------------------- 1. 常规分层抽样（15个受试者） ----------------------
# 按 split(数据集划分) 分层，每层至少抽1个（移除不存在的disease_type字段以解决报错）
sample_normal = meta.groupby(["split"], group_keys=False).apply(
    lambda x: x.sample(n=1, random_state=42)
)
# 补充抽样到15个，优先从训练集补充
remain = meta[~meta["subject_id"].isin(sample_normal["subject_id"])]
extra_num = 15 - len(sample_normal)
if extra_num > 0:
    train_remain = remain[remain["split"] == "train"]
    if len(train_remain) >= extra_num:
        extra = train_remain.sample(n=extra_num, random_state=42)
    else:
        extra = remain.sample(n=extra_num, random_state=42)
    sample_normal = pd.concat([sample_normal, extra], ignore_index=True)

# ---------------------- 输出结果 ----------------------
all_sample = sample_normal.drop_duplicates(subset="subject_id")

with open(output_path, "w", encoding="utf-8") as f:
    f.write("=== 常规分层抽样受试者 ===\n")
    f.write("\n".join(all_sample["subject_id"].tolist()) + "\n\n")
    f.write(f"总计抽样受试者：{len(all_sample)} 个\n")

print(f"抽样完成，结果已保存到 {output_path}")
print("常规抽样受试者：", all_sample["subject_id"].tolist())