import os
import shutil
import hashlib
import pandas as pd
from datetime import datetime

# ===================== 全局配置 =====================
VERSION = "v1.0"
# 自动适配项目根路径（脚本位于 code/preprocessing/，往上两级为项目根目录）
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

# ---------- 源文件路径 ----------
# 预处理后的切片目录
SOURCE_NPY_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "npy_segments")
# 片段级元数据表
SOURCE_META_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "dataset_meta.csv")
# 受试者诊断与人口学信息表
SOURCE_DIAGNOSIS_PATH = os.path.join(PROJECT_ROOT, "data", "raw_dataset", "Overall_info.xlsx")
# 分布均衡性报告
SOURCE_DIST_REPORT = os.path.join(PROJECT_ROOT, "results", "distribution_report.txt")
SOURCE_DIST_CSV = os.path.join(PROJECT_ROOT, "results", "dataset_distribution_stats.csv")
# 质量检查可视化图
SOURCE_QUALITY_FIGS = os.path.join(PROJECT_ROOT, "results", "quality_check_figs")

# ---------- 归档输出路径 ----------
ARCHIVE_ROOT = os.path.join(PROJECT_ROOT, "data", f"dataset_{VERSION}")
# ====================================================

def init_archive_dirs():
    """初始化归档完整目录结构"""
    dir_list = [
        os.path.join(ARCHIVE_ROOT, "npy_segments"),
        os.path.join(ARCHIVE_ROOT, "metadata"),
        os.path.join(ARCHIVE_ROOT, "quality_report", "quality_check_figs"),
        os.path.join(ARCHIVE_ROOT, "docs"),
        os.path.join(ARCHIVE_ROOT, "checksum"),
    ]
    for dir_path in dir_list:
        os.makedirs(dir_path, exist_ok=True)
    print(f"✅ 归档目录初始化完成：{ARCHIVE_ROOT}")


def check_source_integrity():
    """前置校验所有源文件/目录是否存在，缺失直接抛出异常终止"""
    check_items = [
        ("切片数据目录", SOURCE_NPY_DIR, True),
        ("片段元数据表", SOURCE_META_PATH, False),
        ("受试者诊断表", SOURCE_DIAGNOSIS_PATH, False),
        ("分布报告文本", SOURCE_DIST_REPORT, False),
        ("分布统计表格", SOURCE_DIST_CSV, False),
        ("质检配图目录", SOURCE_QUALITY_FIGS, True),
    ]
    all_valid = True
    for name, path, is_dir in check_items:
        if is_dir:
            exist = os.path.isdir(path) and len(os.listdir(path)) > 0
        else:
            exist = os.path.isfile(path)
        if not exist:
            print(f"❌ 缺失源文件：{name} -> {path}")
            all_valid = False
    if not all_valid:
        raise FileNotFoundError("源文件校验不通过，请检查所有预处理结果是否完整生成")
    print("✅ 所有源文件校验通过")


def calc_file_md5(file_path):
    """分块计算文件MD5哈希，适配大npy文件不爆内存"""
    md5_hash = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            md5_hash.update(chunk)
    return md5_hash.hexdigest()


def copy_archive_files():
    """复制全部数据集文件并收集MD5清单，返回(npy总数, md5列表)"""
    md5_records = []
    # 1. 复制所有 .npy 切片（bcg/ecg/beat）
    npy_files = [f for f in os.listdir(SOURCE_NPY_DIR) if f.endswith(".npy")]
    print(f"📦 正在复制 {len(npy_files)} 个切片文件...")
    for file_name in npy_files:
        src = os.path.join(SOURCE_NPY_DIR, file_name)
        dst = os.path.join(ARCHIVE_ROOT, "npy_segments", file_name)
        shutil.copy2(src, dst)
        md5_records.append((calc_file_md5(dst), f"npy_segments/{file_name}"))

    # 2. 复制元数据表格
    meta_dst = os.path.join(ARCHIVE_ROOT, "metadata", "dataset_meta.csv")
    shutil.copy2(SOURCE_META_PATH, meta_dst)
    md5_records.append((calc_file_md5(meta_dst), "metadata/dataset_meta.csv"))

    diag_dst = os.path.join(ARCHIVE_ROOT, "metadata", "Overall_info.xlsx")
    shutil.copy2(SOURCE_DIAGNOSIS_PATH, diag_dst)
    md5_records.append((calc_file_md5(diag_dst), "metadata/Overall_info.xlsx"))

    # 3. 复制分布统计报告
    report_txt_dst = os.path.join(ARCHIVE_ROOT, "quality_report", "distribution_report.txt")
    shutil.copy2(SOURCE_DIST_REPORT, report_txt_dst)
    # 修复：使用正确变量 report_txt_dst
    md5_records.append((calc_file_md5(report_txt_dst), "quality_report/distribution_report.txt"))

    report_csv_dst = os.path.join(ARCHIVE_ROOT, "quality_report", "dataset_distribution_stats.csv")
    shutil.copy2(SOURCE_DIST_CSV, report_csv_dst)
    md5_records.append((calc_file_md5(report_csv_dst), "quality_report/dataset_distribution_stats.csv"))

    # 4. 复制质检图片
    fig_list = [f for f in os.listdir(SOURCE_QUALITY_FIGS) if f.lower().endswith(".png")]
    for fig_name in fig_list:
        src_fig = os.path.join(SOURCE_QUALITY_FIGS, fig_name)
        dst_fig = os.path.join(ARCHIVE_ROOT, "quality_report", "quality_check_figs", fig_name)
        shutil.copy2(src_fig, dst_fig)
        md5_records.append((calc_file_md5(dst_fig), f"quality_report/quality_check_figs/{fig_name}"))

    # 5. 生成md5校验文件
    md5_txt_path = os.path.join(ARCHIVE_ROOT, "checksum", "md5_checksum.txt")
    with open(md5_txt_path, "w", encoding="utf-8") as f:
        f.write(f"# BCG-HRV Dataset {VERSION} MD5 校验清单\n")
        f.write(f"# 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("# Linux/mac校验命令：md5sum -c md5_checksum.txt\n")
        f.write("# Windows校验：Get-FileHash -Algorithm MD5 文件路径\n\n")
        for hash_val, rel_path in md5_records:
            f.write(f"{hash_val}  {rel_path}\n")
    print("✅ 文件复制完成，MD5校验清单已生成")
    return len(npy_files), md5_records


def generate_readme(npy_total):
    """自动生成完整数据集README说明文档"""
    meta_df = pd.read_csv(os.path.join(ARCHIVE_ROOT, "metadata", "dataset_meta.csv"))
    subject_total = meta_df["subject_id"].nunique()
    train_num = len(meta_df[meta_df["split"] == "train"])
    val_num = len(meta_df[meta_df["split"] == "val"])
    test_num = len(meta_df[meta_df["split"] == "test"])
    # ========== 下面这段长字符串单独复制替换函数内readme_content ==========
    readme_content = """# 这里替换第二段的长文本"""
    readme_path = os.path.join(ARCHIVE_ROOT, "docs", f"README_{VERSION}.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)
    print("✅ 数据集README文档生成完成")


def main():
    print("="*70)
    print(f"        BCG-HRV 数据集 {VERSION} 固化归档工具")
    print("="*70)

    # 步骤1：创建目录树
    init_archive_dirs()
    print("-"*70)

    # 步骤2：校验所有前置文件是否存在
    check_source_integrity()
    print("-"*70)

    # 步骤3：复制文件+生成MD5
    total_npy, _ = copy_archive_files()
    print("-"*70)

    # 步骤4：生成说明文档
    generate_readme(total_npy)
    print("-"*70)

    # 输出汇总信息
    meta_df = pd.read_csv(os.path.join(ARCHIVE_ROOT, "metadata", "dataset_meta.csv"))
    train_cnt = len(meta_df[meta_df["split"] == "train"])
    val_cnt = len(meta_df[meta_df["split"] == "val"])
    test_cnt = len(meta_df[meta_df["split"] == "test"])
    print("\n🎉 数据集 v1.0 归档全部完成！")
    print(f"归档路径：{ARCHIVE_ROOT}")
    print(f"受试者总数：{meta_df['subject_id'].nunique()} 人")
    print(f"切片总套数：{total_npy} 套")
    print(f"划分统计 Train:{train_cnt} Val:{val_cnt} Test:{test_cnt}")
    print("\n💡 操作建议：将归档文件夹设为只读，备份压缩包保存")
    print("="*70)


if __name__ == "__main__":
    main()