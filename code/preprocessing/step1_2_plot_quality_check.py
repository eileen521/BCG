import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ===================== 新增：中文显示配置 =====================
# 设置支持中文的字体，按优先级匹配系统自带字体
rcParams['font.sans-serif'] = [
    'SimHei',          # Windows 黑体（绝大多数 Windows 自带）
    'Microsoft YaHei', # Windows 微软雅黑
    'Arial Unicode MS',# macOS 自带
    'WenQuanYi Micro Hei', # Linux 文泉驿微米黑
    'PingFang SC'      # macOS 苹方
]
# 修复坐标轴负号显示为方块的问题
rcParams['axes.unicode_minus'] = False
# 统一设置字体大小，可选
rcParams['font.size'] = 10
# ==============================================================

# 自动适配项目路径
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
npy_dir = os.path.join(project_root, "data", "processed", "npy_segments")
meta_path = os.path.join(project_root, "data", "processed", "dataset_meta.csv")
save_dir = os.path.join(project_root, "results", "quality_check_figs")
sample_list_path = os.path.join(project_root, "results", "sample_subjects.txt")

# ========== 可修改参数 ==========
FS = 125                    # BCG信号采样率
FS_ECG = 200                # ECG信号采样率
ECG_LEAD_INDEX = 1          # 绘制的ECG导联索引，c1=0, c2=1, c3=2
SEGS_PER_SUB = 1            # 每个受试者抽几个片段验证
ZOOM_DURATION = 10          # 局部放大时长（秒）
# ================================

os.makedirs(save_dir, exist_ok=True)
meta = pd.read_csv(meta_path)


# 读取抽样列表
def load_sample_subjects():
    with open(sample_list_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    subjects = []
    for line in lines:
        line = line.strip()
        if line.startswith("Sub"):
            subjects.append(line)
    return subjects


# 获取受试者的所有BCG片段文件（仅匹配_bcg.npy，自动排除ECG、beat文件）
def get_seg_files(subject_id):
    files = [f for f in os.listdir(npy_dir)
             if f.startswith(subject_id) and f.endswith("_bcg.npy")]
    files.sort()
    return files[:SEGS_PER_SUB]


# 绘图函数：支持BCG+beat基础模式，兼容ECG同步绘制
def plot_bcg_ecg_beat(signal, beat_idx, sub_id, seg_name, sub_meta,
                       ecg_signal=None, ecg_t=None):
    t_total = len(signal) / FS
    t = np.arange(len(signal)) / FS
    avg_hr = len(beat_idx) / t_total * 60
    beat_t = beat_idx / FS  # 心跳点统一用秒级时间轴，保证多模态对齐

    # 自动判断是否有ECG，动态调整子图布局
    has_ecg = ecg_signal is not None and ecg_t is not None
    if has_ecg:
        fig, axes = plt.subplots(4, 1, figsize=(14, 12),
                                  gridspec_kw={'height_ratios': [1, 1, 2, 2]})
        ax_bcg_full, ax_ecg_full, ax_bcg_zoom, ax_ecg_zoom = axes
    else:
        fig, axes = plt.subplots(2, 1, figsize=(14, 7),
                                  gridspec_kw={'height_ratios': [1, 2]})
        ax_bcg_full, ax_bcg_zoom = axes

    # ===================== 子图1：BCG 全段总览 =====================
    ax_bcg_full.plot(t, signal, linewidth=0.8, color="#1f77b4", label="BCG信号")
    ax_bcg_full.scatter(beat_t, signal[beat_idx], color="#d62728", s=15, zorder=5, label="心跳标注")
    title = f"{sub_id} - {seg_name} | 平均心率: {avg_hr:.1f} bpm | 正常心跳占比: {sub_meta['normal_beat_ratio']:.2f}"
    ax_bcg_full.set_title(title)
    ax_bcg_full.set_ylabel("BCG 幅值")
    ax_bcg_full.legend(loc="upper right")
    ax_bcg_full.grid(alpha=0.3)
    ax_bcg_full.set_xlim(0, t_total)

    # ===================== 子图2：ECG 全段总览（可选） =====================
    if has_ecg:
        ax_ecg_full.plot(ecg_t, ecg_signal, linewidth=0.8, color="#2ca02c", label="ECG信号")
        # 插值获取心跳点对应的ECG幅值，适配不同采样率
        beat_ecg_val = np.interp(beat_t, ecg_t, ecg_signal)
        ax_ecg_full.scatter(beat_t, beat_ecg_val, color="#d62728", s=15, zorder=5, label="心跳标注")
        ax_ecg_full.set_ylabel("ECG 幅值")
        ax_ecg_full.legend(loc="upper right")
        ax_ecg_full.grid(alpha=0.3)
        ax_ecg_full.set_xlim(0, t_total)  # 与BCG严格对齐时间轴

    # ===================== 计算局部放大时间窗口 =====================
    mid_start = t_total / 2 - ZOOM_DURATION / 2
    mid_end = mid_start + ZOOM_DURATION

    # 筛选区间内的心跳点
    beat_zoom_mask = (beat_t >= mid_start) & (beat_t <= mid_end)
    beat_t_zoom = beat_t[beat_zoom_mask]
    beat_idx_zoom = beat_idx[beat_zoom_mask]

    # ===================== 子图3：BCG 局部放大 =====================
    mask_bcg = (t >= mid_start) & (t <= mid_end)
    t_zoom = t[mask_bcg]
    sig_zoom = signal[mask_bcg]

    ax_bcg_zoom.plot(t_zoom, sig_zoom, linewidth=1.2, color="#1f77b4")
    ax_bcg_zoom.scatter(beat_t_zoom, signal[beat_idx_zoom],
                        color="#d62728", s=30, zorder=5)
    ax_bcg_zoom.set_title(f"局部放大 ({mid_start:.1f}~{mid_end:.1f}s)")
    ax_bcg_zoom.set_ylabel("BCG 幅值")
    ax_bcg_zoom.grid(alpha=0.3)
    ax_bcg_zoom.set_xlim(mid_start, mid_end)

    # ===================== 子图4：ECG 局部放大（可选） =====================
    if has_ecg:
        mask_ecg = (ecg_t >= mid_start) & (ecg_t <= mid_end)
        t_ecg_zoom = ecg_t[mask_ecg]
        sig_ecg_zoom = ecg_signal[mask_ecg]

        beat_ecg_zoom_val = np.interp(beat_t_zoom, ecg_t, ecg_signal)
        ax_ecg_zoom.plot(t_ecg_zoom, sig_ecg_zoom, linewidth=1.2, color="#2ca02c")
        ax_ecg_zoom.scatter(beat_t_zoom, beat_ecg_zoom_val,
                            color="#d62728", s=30, zorder=5)
        ax_ecg_zoom.set_ylabel("ECG 幅值")
        ax_ecg_zoom.set_xlabel("时间 (s)")
        ax_ecg_zoom.grid(alpha=0.3)
        ax_ecg_zoom.set_xlim(mid_start, mid_end)  # 与BCG局部严格对齐
    else:
        # 无ECG时，BCG局部图补充x轴标签
        ax_bcg_zoom.set_xlabel("时间 (s)")

    plt.tight_layout()
    # 保存文件，区分单模态/双模态
    if has_ecg:
        save_path = os.path.join(save_dir, f"{sub_id}_{seg_name}_bcg_ecg.png")
    else:
        save_path = os.path.join(save_dir, f"{sub_id}_{seg_name}.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"已保存：{save_path}")


# 主流程
if __name__ == "__main__":
    sample_subjects = load_sample_subjects()
    print(f"共加载 {len(sample_subjects)} 个受试者进行质检")

    for sub_id in sample_subjects:
        sub_meta_row = meta[meta["subject_id"] == sub_id]
        if len(sub_meta_row) == 0:
            print(f"警告：元数据表中未找到 {sub_id}，跳过")
            continue
        sub_meta = sub_meta_row.iloc[0].to_dict()

        seg_files = get_seg_files(sub_id)
        if len(seg_files) == 0:
            print(f"警告：{sub_id} 未找到有效BCG片段，跳过")
            continue

        for seg_file in seg_files:
            # 提取基础片段名（如 Sub01_seg000）
            base_seg_name = seg_file.replace("_bcg.npy", "")

            # 加载BCG信号
            signal = np.load(os.path.join(npy_dir, seg_file))

            # 加载心跳标注（匹配 _bcg_beat.npy 命名）
            beat_file = f"{base_seg_name}_bcg_beat.npy"
            beat_path = os.path.join(npy_dir, beat_file)
            if not os.path.exists(beat_path):
                print(f"警告：{base_seg_name} 无对应心跳标注，跳过绘图")
                continue
            beat_idx = np.load(beat_path).astype(int)

            # 尝试加载对应ECG片段（匹配 _ecg.npy 命名）
            ecg_file = f"{base_seg_name}_ecg.npy"
            ecg_path = os.path.join(npy_dir, ecg_file)
            ecg_signal = None
            ecg_t = None
            if os.path.exists(ecg_path):
                ecg_data = np.load(ecg_path)
                ecg_signal = ecg_data[:, ECG_LEAD_INDEX]  # 提取指定导联
                ecg_t = np.arange(len(ecg_signal)) / FS_ECG
            else:
                print(f"提示：{base_seg_name} 未找到ECG片段，仅绘制BCG")

            # 执行绘图
            plot_bcg_ecg_beat(signal, beat_idx, sub_id, base_seg_name, sub_meta,
                              ecg_signal=ecg_signal, ecg_t=ecg_t)

    print(f"\n全部绘图完成！图片已保存到 {save_dir}，请逐张核验。")