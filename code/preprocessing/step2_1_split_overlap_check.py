import os
import pandas as pd

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
meta_path = os.path.join(project_root, "data", "processed", "dataset_meta.csv")
output_path = os.path.join(project_root, "results", "split_overlap_report.txt")

meta = pd.read_csv(meta_path)

# 按分组提取受试者ID
train_subs = set(meta[meta["split"] == "train"]["subject_id"])
val_subs = set(meta[meta["split"] == "val"]["subject_id"])
test_subs = set(meta[meta["split"] == "test"]["subject_id"])

# 计算交集
train_val_overlap = train_subs & val_subs
train_test_overlap = train_subs & test_subs
val_test_overlap = val_subs & test_subs
all_overlap = train_val_overlap | train_test_overlap | val_test_overlap

# 输出报告
with open(output_path, "w", encoding="utf-8") as f:
    f.write("=== 数据集分组受试者重叠校验报告 ===\n")
    f.write(f"训练集受试者数：{len(train_subs)}\n")
    f.write(f"验证集受试者数：{len(val_subs)}\n")
    f.write(f"测试集受试者数：{len(test_subs)}\n\n")
    
    if len(all_overlap) == 0:
        f.write("✅ 校验通过：三组无受试者重叠，无数据泄露风险\n")
    else:
        f.write("❌ 校验不通过：存在受试者重叠\n")
        f.write(f"训练-验证重叠：{train_val_overlap}\n")
        f.write(f"训练-测试重叠：{train_test_overlap}\n")
        f.write(f"验证-测试重叠：{val_test_overlap}\n")

with open(output_path, "r", encoding="utf-8") as f:
    print(f.read())
print(f"报告已保存到 {output_path}")