import os
import pandas as pd

# 自动适配项目路径
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
meta_path = os.path.join(project_root, "data", "processed", "dataset_meta.csv")
diagnosis_path = os.path.join(project_root, "data", "raw_dataset", "Overall_info.xlsx")

output_csv = os.path.join(project_root, "results", "dataset_distribution_stats.csv")
output_txt = os.path.join(project_root, "results", "distribution_report.txt")

# ========== 配置项 ==========
split_col = "split"
splits = ["train", "val", "test"]

# 片段级统计字段（dataset_meta.csv内）
seg_cont_cols = ["mean_hr_bpm", "normal_beat_ratio", "duration_sec", "total_beats"]
seg_cat_cols = ["has_envelope"]

# ID列配置
meta_id_col = "subject_id"    # 元表的ID列名（字符串格式 SubXX）
diag_id_col = "Idx"           # 诊断表原始数字ID列名

# 受试者级统计字段（诊断表内）
sub_cont_cols = ["Age"]
sub_cat_cols = ["Sex", "Atrial Fibrillation"]
# ==================================================

os.makedirs(os.path.dirname(output_txt), exist_ok=True)

# 1. 读取片段元数据
meta = pd.read_csv(meta_path)
print(f"✅ 成功读取元数据表：{len(meta)} 条片段数据")

# 2. 读取诊断表 + 【核心修复】统一ID格式
meta_full = meta.copy()
enable_subject_stats = False

if os.path.exists(diagnosis_path):
    diagnosis_df = pd.read_excel(diagnosis_path)
    print(f"✅ 成功读取诊断表：{len(diagnosis_df)} 条受试者数据")
    
    # ========== 核心修复：数字ID转成和元表一致的 SubXX 字符串格式 ==========
    # 整数 1 → 字符串 "Sub01"，自动补零对齐文件名格式
    diagnosis_df["subject_id"] = "Sub" + diagnosis_df[diag_id_col].astype(str).str.zfill(2)
    
    # 强制两边ID都转为字符串，彻底避免类型不匹配
    meta_full[meta_id_col] = meta_full[meta_id_col].astype(str)
    diagnosis_df["subject_id"] = diagnosis_df["subject_id"].astype(str)
    
    enable_subject_stats = True
else:
    print(f"⚠️ 未找到诊断表，仅统计片段信息")

# 3. 合并两张表（现在两边subject_id都是字符串格式，完全匹配）
if enable_subject_stats:
    meta_full = meta_full.merge(
        diagnosis_df,
        on="subject_id",  # 两边列名一致，直接用on参数
        how="left"
    )
    print("✅ 诊断表与元数据表合并成功")

# 关闭受试者统计时清空对应列表
if not enable_subject_stats:
    sub_cont_cols = []
    sub_cat_cols = []

# ---------------------- 片段级连续变量统计 ----------------------
seg_cont_stats = pd.DataFrame()
valid_seg_cont = []
for col in seg_cont_cols:
    if col not in meta_full.columns:
        print(f"⚠️ 跳过不存在的片段字段：{col}")
        continue
    valid_seg_cont.append(col)
    for split in splits:
        split_data = meta_full[meta_full[split_col] == split][col]
        if len(split_data) == 0:
            seg_cont_stats.loc[split, f"{col}_mean"] = None
            seg_cont_stats.loc[split, f"{col}_std"] = None
            continue
        seg_cont_stats.loc[split, f"{col}_mean"] = round(split_data.mean(), 2)
        seg_cont_stats.loc[split, f"{col}_std"] = round(split_data.std(), 2)

# ---------------------- 片段级分类变量统计 ----------------------
seg_cat_result = {}
for col in seg_cat_cols:
    if col not in meta_full.columns:
        print(f"⚠️ 跳过不存在的片段字段：{col}")
        continue
    count_df = pd.crosstab(meta_full[split_col], meta_full[col])
    pct_df = pd.crosstab(meta_full[split_col], meta_full[col], normalize="index").round(3) * 100
    seg_cat_result[col] = {"count": count_df, "pct": pct_df}

# ---------------------- 受试者级统计（按ID去重，避免重复计数） ----------------------
subject_df = meta_full.drop_duplicates(subset=meta_id_col).reset_index(drop=True)

sub_cont_stats = pd.DataFrame()
valid_sub_cont = []
for col in sub_cont_cols:
    if col not in subject_df.columns:
        print(f"⚠️ 跳过不存在的受试者字段：{col}")
        continue
    valid_sub_cont.append(col)
    for split in splits:
        split_data = subject_df[subject_df[split_col] == split][col]
        if len(split_data) == 0:
            sub_cont_stats.loc[split, f"{col}_mean"] = None
            sub_cont_stats.loc[split, f"{col}_std"] = None
            continue
        sub_cont_stats.loc[split, f"{col}_mean"] = round(split_data.mean(), 2)
        sub_cont_stats.loc[split, f"{col}_std"] = round(split_data.std(), 2)

sub_cat_result = {}
for col in sub_cat_cols:
    if col not in subject_df.columns:
        print(f"⚠️ 跳过不存在的受试者字段：{col}")
        continue
    count_df = pd.crosstab(subject_df[split_col], subject_df[col])
    pct_df = pd.crosstab(subject_df[split_col], subject_df[col], normalize="index").round(3) * 100
    sub_cat_result[col] = {"count": count_df, "pct": pct_df}

# ---------------------- 生成文本报告 ----------------------
with open(output_txt, "w", encoding="utf-8") as f:
    f.write("=== 数据集分布均衡性校验报告 ===\n\n")
    total_subjects = len(subject_df)
    total_segments = len(meta_full)
    f.write(f"总受试者数：{total_subjects} 名\n")
    f.write(f"总BCG片段数：{total_segments} 个\n\n")
    f.write("各划分样本量：\n")
    f.write("-" * 40 + "\n")
    for split in splits:
        sub_cnt = len(subject_df[subject_df[split_col] == split])
        seg_cnt = len(meta_full[meta_full[split_col] == split])
        f.write(f"{split}：{sub_cnt} 名受试者 / {seg_cnt} 个BCG片段\n")

    # 受试者人口学分布
    if valid_sub_cont or sub_cat_result:
        f.write("\n\n==================== 受试者人口学分布 ====================\n")
        if valid_sub_cont:
            f.write("\n1. 连续指标（均值 ± 标准差）\n")
            f.write("-" * 40 + "\n")
            for col in valid_sub_cont:
                f.write(f"\n{col}：\n")
                for split in splits:
                    mean_val = sub_cont_stats.loc[split, f"{col}_mean"]
                    std_val = sub_cont_stats.loc[split, f"{col}_std"]
                    if pd.isna(mean_val):
                        f.write(f"  {split}: 无数据\n")
                    else:
                        f.write(f"  {split}: {mean_val} ± {std_val}\n")
        if sub_cat_result:
            f.write("\n\n2. 分类指标（人数 / 占比）\n")
            f.write("-" * 40 + "\n")
            for col, res in sub_cat_result.items():
                f.write(f"\n【{col}】\n")
                count_df = res["count"]
                pct_df = res["pct"]
                for split in splits:
                    f.write(f"\n  {split}：\n")
                    if split not in count_df.index:
                        f.write("    无数据\n")
                        continue
                    for cat_val in count_df.columns:
                        cnt = count_df.loc[split, cat_val]
                        pct = pct_df.loc[split, cat_val]
                        f.write(f"    {cat_val}: {cnt} 人 ({pct}%)\n")

    # 片段级信号分布
    f.write("\n\n==================== BCG片段信号分布 ====================\n")
    if valid_seg_cont:
        f.write("\n3. 信号连续指标（均值 ± 标准差）\n")
        f.write("-" * 40 + "\n")
        for col in valid_seg_cont:
            f.write(f"\n{col}：\n")
            for split in splits:
                mean_val = seg_cont_stats.loc[split, f"{col}_mean"]
                std_val = seg_cont_stats.loc[split, f"{col}_std"]
                if pd.isna(mean_val):
                    f.write(f"  {split}: 无数据\n")
                else:
                    f.write(f"  {split}: {mean_val} ± {std_val}\n")
    if seg_cat_result:
        f.write("\n\n4. 信号分类指标（数量 / 占比）\n")
        f.write("-" * 40 + "\n")
        for col, res in seg_cat_result.items():
            f.write(f"\n【{col}】\n")
            count_df = res["count"]
            pct_df = res["pct"]
            for split in splits:
                f.write(f"\n  {split}：\n")
                if split not in count_df.index:
                    f.write("    无数据\n")
                    continue
                for cat_val in count_df.columns:
                    cnt = count_df.loc[split, cat_val]
                    pct = pct_df.loc[split, cat_val]
                    f.write(f"    {cat_val}: {cnt} 个片段 ({pct}%)\n")

# 保存统计表格
all_stats = pd.concat([sub_cont_stats, seg_cont_stats], axis=1)
all_stats.to_csv(output_csv, encoding="utf-8-sig")

# 打印报告
with open(output_txt, "r", encoding="utf-8") as f:
    print(f.read())

print(f"\n✅ 报告已保存：")
print(f"文本报告：{output_txt}")
print(f"统计表格：{output_csv}")