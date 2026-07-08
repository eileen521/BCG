import os
import numpy as np
import pandas as pd
from datetime import datetime

# 自动适配项目路径
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
raw_beat_dir = os.path.join(project_root, "data", "raw_dataset", "Heartbeat")
npy_dir = os.path.join(project_root, "data", "processed", "npy_segments")

# ========== 可修改参数 ==========
FS = 125                  # 你的BCG信号采样率，按实际修改
WINDOW_DURATION = 300     # 窗口时长（秒），5分钟=300秒
SLIDE_STEP = 60           # 滑动步长（秒）
# =================================

# 遍历所有片段文件
for seg_file in os.listdir(npy_dir):
    # 跳过心跳标注文件和非npy文件
    if "beat" in seg_file or "ecg" in seg_file or not seg_file.endswith(".npy"):
        continue
    
    seg_name = seg_file.replace(".npy", "")
    # 从文件名解析受试者ID和片段序号（格式：SubXX_segXXX）
    try:
        subject_id = seg_name.split("_")[0]
        seg_idx = int(seg_name.split("_")[1].replace("seg", ""))
    except:
        print(f"警告：文件名格式错误，跳过 {seg_file}")
        continue
    
    # 加载片段信号，确认时长
    signal = np.load(os.path.join(npy_dir, seg_file))
    seg_length = len(signal)
    seg_duration = seg_length / FS
    print(f"处理片段：{seg_name} | 时长：{seg_duration:.1f}秒 | 采样点数：{seg_length}")
    
    # 计算该片段的时间范围（相对起始时间，秒）
    seg_start_sec = seg_idx * SLIDE_STEP
    seg_end_sec = seg_start_sec + seg_duration
    
    # 加载原始心跳文件
    beat_file = os.path.join(raw_beat_dir, f"{subject_id}_heartbeat.csv")
    if not os.path.exists(beat_file):
        print(f"警告：未找到 {subject_id} 的心跳文件，跳过\n")
        continue
    
    # 读取心跳数据，过滤无效行
    beat_df = pd.read_csv(beat_file)
    # 过滤掉心跳类型为X、RR间隔无效的行
    valid_beat_df = beat_df[
        (beat_df["Beat Symbol"] != "X") & 
        (beat_df["RR Interval(ms)"] != "-")
    ].copy()
    if len(valid_beat_df) == 0:
        print(f"警告：{subject_id} 无有效心跳数据，跳过\n")
        continue
    
    # 解析时间列，转换为datetime对象
    valid_beat_df["Time_dt"] = pd.to_datetime(valid_beat_df["Time"], format="mixed")
    # 计算每个心跳相对于该受试者最早心跳的秒数
    start_time = valid_beat_df["Time_dt"].min()
    valid_beat_df["relative_sec"] = (valid_beat_df["Time_dt"] - start_time).dt.total_seconds()
    
    # 筛选当前片段时间范围内的心跳
    in_seg_mask = (valid_beat_df["relative_sec"] >= seg_start_sec) & (valid_beat_df["relative_sec"] < seg_end_sec)
    seg_beat_df = valid_beat_df[in_seg_mask]
    if len(seg_beat_df) == 0:
        print(f"警告：{seg_name} 范围内无有效心跳，跳过\n")
        continue
    
    # 转换为片段内的样本索引
    seg_beat_times = seg_beat_df["relative_sec"].values
    seg_beat_idx = ((seg_beat_times - seg_start_sec) * FS).astype(int)
    # 过滤超出片段范围的索引（防止浮点误差）
    seg_beat_idx = seg_beat_idx[(seg_beat_idx >= 0) & (seg_beat_idx < seg_length)]
    
    # 保存心跳标注
    save_path = os.path.join(npy_dir, f"{seg_name}_beat.npy")
    np.save(save_path, seg_beat_idx)
    print(f"已生成：{seg_name}_beat.npy | 有效心跳数：{len(seg_beat_idx)}\n")

print("✅ 所有片段心跳标注提取完成！")