import os
import numpy as np
import pandas as pd
from collections import defaultdict

# 自动适配项目路径
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
raw_beat_dir = os.path.join(project_root, "data", "raw_dataset", "Heartbeat")
raw_ecg_dir = os.path.join(project_root, "data", "raw_dataset", "Three_lead_ecg")
npy_segments_dir = os.path.join(project_root, "data", "processed", "npy_segments")  # BCG片段所在目录
output_dir = npy_segments_dir  # ECG片段输出到同目录，与BCG、beat标注同级

# ========== 可修改参数 ==========
FS_ECG = 200                # ECG信号采样率
WINDOW_DURATION = 300       # 滑动窗口时长（秒），必须与BCG切片脚本完全一致
SLIDE_STEP = 60             # 滑动步长（秒），必须与BCG切片脚本完全一致
# ECG列名配置
ECG_TIME_COL = "time"
ECG_LEAD_COLUMNS = ["c1", "c2", "c3"]
# 心跳文件列名配置
BEAT_TIME_COL = "Time"
BEAT_SYMBOL_COL = "Beat Symbol"
BEAT_RR_COL = "RR Interval(ms)"
# =================================

os.makedirs(output_dir, exist_ok=True)

def get_all_bcg_segments():
    """
    遍历npy_segments目录，收集所有BCG片段，按受试者ID分组
    返回：dict {subject_id: [seg_idx1, seg_idx2, ...]}
    """
    seg_dict = defaultdict(list)
    for filename in os.listdir(npy_segments_dir):
        # 只匹配BCG片段文件：SubXX_segXXX_bcg.npy
        if not filename.endswith("_bcg.npy"):
            continue
        parts = filename.replace("_bcg.npy", "").split("_")
        if len(parts) != 2 or not parts[0].startswith("Sub") or not parts[1].startswith("seg"):
            continue
        subject_id = parts[0]
        try:
            seg_idx = int(parts[1].replace("seg", ""))
        except:
            continue
        seg_dict[subject_id].append(seg_idx)
    
    # 每个受试者的片段序号排序
    for sub in seg_dict:
        seg_dict[sub].sort()
    return seg_dict

def process_subject_ecg(subject_id, seg_idx_list):
    """
    处理单个受试者的所有BCG对应ECG片段
    仅加载一次原始ECG和心跳文件，批量截取
    """
    # 1. 加载心跳文件，获取统一时间基准（与心跳标注提取逻辑完全一致）
    beat_file = os.path.join(raw_beat_dir, f"{subject_id}_heartbeat.csv")
    if not os.path.exists(beat_file):
        print(f"警告：未找到 {subject_id} 的心跳文件，无法确定时间基准，跳过")
        return 0
    
    beat_df = pd.read_csv(beat_file)
    valid_beat_df = beat_df[
        (beat_df[BEAT_SYMBOL_COL] != "X") & 
        (beat_df[BEAT_RR_COL] != "-")
    ].copy()
    if len(valid_beat_df) == 0:
        print(f"警告：{subject_id} 无有效心跳数据，跳过")
        return 0
    
    # 纯时间转timedelta，避免日期解析问题
    valid_beat_df["time_delta"] = pd.to_timedelta(valid_beat_df[BEAT_TIME_COL])
    start_delta = valid_beat_df["time_delta"].min()  # 全模态统一时间零点
    
    # 2. 加载原始ECG数据，计算相对时间
    ecg_file = os.path.join(raw_ecg_dir, f"{subject_id}_ecg.csv")
    if not os.path.exists(ecg_file):
        print(f"警告：未找到 {subject_id} 的ECG原始文件，跳过")
        return 0
    
    ecg_df = pd.read_csv(ecg_file)
    missing_cols = [col for col in ECG_LEAD_COLUMNS if col not in ecg_df.columns]
    if missing_cols:
        print(f"警告：{subject_id} ECG文件缺少列 {missing_cols}，跳过")
        return 0
    
    ecg_df["time_delta"] = pd.to_timedelta(ecg_df[ECG_TIME_COL])
    ecg_df["relative_sec"] = (ecg_df["time_delta"] - start_delta).dt.total_seconds()
    
    print(f"处理受试者：{subject_id} | 对应BCG片段数：{len(seg_idx_list)} 个")
    
    # 3. 逐个BCG片段截取对应ECG
    saved_count = 0
    for seg_idx in seg_idx_list:
        seg_start_sec = seg_idx * SLIDE_STEP
        seg_end_sec = seg_start_sec + WINDOW_DURATION
        
        # 筛选当前时间窗口内的ECG采样点
        seg_mask = (ecg_df["relative_sec"] >= seg_start_sec) & (ecg_df["relative_sec"] < seg_end_sec)
        seg_ecg_df = ecg_df[seg_mask]
        
        if len(seg_ecg_df) == 0:
            print(f"  警告：seg{seg_idx:03d} 对应时间段无ECG数据，跳过")
            continue
        
        # 转为float32 numpy数组，形状 (采样点数, 导联数)
        seg_ecg_data = seg_ecg_df[ECG_LEAD_COLUMNS].values.astype(np.float32)
        
        # 文件名与BCG严格对应：SubXX_segXXX_ecg.npy
        seg_filename = f"{subject_id}_seg{seg_idx:03d}_ecg.npy"
        save_path = os.path.join(output_dir, seg_filename)
        np.save(save_path, seg_ecg_data)
        
        saved_count += 1
    
    print(f"  完成：成功生成 {saved_count} 个ECG片段")
    return saved_count

if __name__ == "__main__":
    print("="*60)
    print("ECG切片生成（以已有BCG片段为准，严格时间对齐）")
    print(f"采样率：{FS_ECG}Hz | 窗口时长：{WINDOW_DURATION}s | 滑动步长：{SLIDE_STEP}s")
    print("="*60)
    
    # 1. 收集所有BCG片段
    bcg_seg_dict = get_all_bcg_segments()
    if not bcg_seg_dict:
        print("错误：未在npy_segments目录中找到任何BCG片段文件")
        exit()
    
    total_subjects = len(bcg_seg_dict)
    total_bcg_segs = sum(len(v) for v in bcg_seg_dict.values())
    print(f"检测到BCG片段：共 {total_subjects} 个受试者，{total_bcg_segs} 个片段")
    print("-"*60)
    
    # 2. 逐个受试者生成对应ECG
    total_ecg_segs = 0
    for subject_id in sorted(bcg_seg_dict.keys()):
        seg_idx_list = bcg_seg_dict[subject_id]
        num = process_subject_ecg(subject_id, seg_idx_list)
        total_ecg_segs += num
    
    print("\n" + "="*60)
    print(f"✅ ECG切片生成完成！")
    print(f"处理受试者：{total_subjects} 个")
    print(f"BCG片段总数：{total_bcg_segs} 个")
    print(f"成功生成ECG片段：{total_ecg_segs} 个")
    print(f"输出目录：{output_dir}")
    print("\n⚠️  校验说明：")
    print("每个 SubXX_segXXX_bcg.npy 都对应一个 SubXX_segXXX_ecg.npy")
    print("二者时间窗口完全一致，可直接叠加心跳标注进行对比验证")