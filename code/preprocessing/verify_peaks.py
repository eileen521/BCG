import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------- 配置项 --------------------------
DATA_SUBSET = "train"               # 验证哪个子集
SAMPLING_RATE = 125                 # 采样率，和peak_extraction.py保持一致
HEART_RATE_RANGE = (60, 120)       # 正常心率范围（次/分），用于计算合理峰值数
PEAK_FILE_SUFFIX = "_peaks"
DISPLAY_DURATION = 10                # 绘图显示时长（秒）
# -------------------------------------------------------------------

# 修复matplotlib中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 路径计算逻辑和peak_extraction.py完全对齐
script_dir = os.path.dirname(os.path.abspath(__file__))
base_data_dir = os.path.normpath(os.path.join(script_dir, '../../data/processed'))
meta_csv_path = os.path.join(base_data_dir, 'dataset_meta.csv')
peak_dataset_root = os.path.join(base_data_dir, 'peak_dataset')

project_root = os.path.normpath(os.path.join(script_dir, '../../'))
save_fig_dir = os.path.join(project_root, 'results', 'peak_check_figs')
os.makedirs(save_fig_dir, exist_ok=True)

peaks_dir = os.path.join(peak_dataset_root, DATA_SUBSET, 'peaks')


def load_npy(file_path):
    return np.load(file_path)


if __name__ == "__main__":
    # 1. 校验基础文件/目录
    if not os.path.exists(meta_csv_path):
        raise FileNotFoundError(f"元数据表不存在：{meta_csv_path}")
    if not os.path.exists(peaks_dir):
        raise FileNotFoundError(f"峰值目录不存在：{peaks_dir}")
    
    # 2. 读取元数据表，筛选当前子集
    meta_df = pd.read_csv(meta_csv_path)
    split_df = meta_df[meta_df['split'] == DATA_SUBSET].reset_index(drop=True)
    if len(split_df) == 0:
        raise ValueError(f"{DATA_SUBSET}集没有找到样本")
    print(f"✅ 元数据表中 {DATA_SUBSET}集共 {len(split_df)} 个样本")
    
    # 3. 校验峰值文件存在性
    valid_samples = []
    missing_count = 0
    for _, row in split_df.iterrows():
        sample_id = row['sample_id']
        peak_file = f"{sample_id}{PEAK_FILE_SUFFIX}.npy"
        peak_path = os.path.join(peaks_dir, peak_file)
        
        if os.path.exists(peak_path):
            valid_samples.append({
                "sample_id": sample_id,
                "bcg_path": row['bcg_path'],
                "peak_path": peak_path
            })
        else:
            missing_count += 1
    
    print(f"✅ 找到对应峰值文件的有效样本：{len(valid_samples)} 个")
    if missing_count > 0:
        print(f"⚠️  缺失峰值文件的样本：{missing_count} 个")
    if len(valid_samples) < 3:
        raise ValueError(f"有效样本不足3个，无法随机抽查")
    
    # 4. 随机抽取3个样本，核查峰值数量（按样本实际时长计算合理范围）
    random.seed(42)
    selected_samples = random.sample(valid_samples, 3)
    
    print(f"\n=== 随机抽取3个片段 - 峰值数量核查（{DATA_SUBSET}集） ===")
    for i, sample in enumerate(selected_samples, 1):
        # 读取BCG信号获取样本时长
        bcg_full_path = os.path.join(base_data_dir, sample["bcg_path"])
        bcg_signal = load_npy(bcg_full_path)
        sample_duration = len(bcg_signal) / SAMPLING_RATE  # 样本总时长（秒）
        
        # 计算合理峰值范围
        min_peak = int(HEART_RATE_RANGE[0] * sample_duration / 60)
        max_peak = int(HEART_RATE_RANGE[1] * sample_duration / 60)
        
        peaks = load_npy(sample["peak_path"]).astype(int)
        peak_count = len(peaks)
        status = "✅ 正常" if min_peak <= peak_count <= max_peak else "⚠️ 异常"
        print(f"[{i}] 样本 {sample['sample_id']}：时长={sample_duration:.1f}s，峰值数={peak_count}，合理范围[{min_peak}, {max_peak}] {status}")
    
    # 5. 绘制第一个样本的 BCG波形+峰值标记（截取前30秒）
    plot_sample = selected_samples[0]
    bcg_path = os.path.join(base_data_dir, plot_sample["bcg_path"])
    bcg_signal = load_npy(bcg_path)
    peak_indices = load_npy(plot_sample["peak_path"]).astype(int)
    
    # 防止峰值索引越界
    peak_indices = peak_indices[peak_indices < len(bcg_signal)]
    time_axis = np.arange(len(bcg_signal)) / SAMPLING_RATE
    
    # 截取前30秒波形用于绘图
    display_points = int(SAMPLING_RATE * DISPLAY_DURATION)
    bcg_display = bcg_signal[:display_points]
    time_display = time_axis[:display_points]
    peaks_display = peak_indices[peak_indices < display_points]
    
    # 绘图
    plt.figure(figsize=(16, 6))
    plt.plot(time_display, bcg_display, label="BCG波形", linewidth=0.8, color="#1f77b4")
    plt.scatter(
        peaks_display / SAMPLING_RATE,
        bcg_display[peaks_display],
        color="red",
        s=50,
        zorder=5,
        edgecolors="black",
        linewidth=0.5,
        label="检测峰值"
    )
    
    plt.title(f"BCG峰值检测验证 - 样本 {plot_sample['sample_id']}（{DATA_SUBSET}集，前30s）", fontsize=14)
    plt.xlabel("时间 (秒)", fontsize=12)
    plt.ylabel("BCG幅值", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    
    save_img_name = f"peak_check_{DATA_SUBSET}_{plot_sample['sample_id']}_30s.png"
    save_img_path = os.path.join(save_fig_dir, save_img_name)
    plt.savefig(save_img_path, dpi=150)
    print(f"\n🖼️  验证图已保存到：{save_img_path}")
    plt.show()