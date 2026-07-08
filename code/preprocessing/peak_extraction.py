import os
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from tqdm import tqdm

# ===================== 峰值检测核心参数 =====================
FS = 125                    # 采样率
PEAK_DISTANCE = 80          # 两峰最小间隔80点 = 0.64s，最高心率≈187次/分
PEAK_PROMINENCE = 40.0      # 高突出度，只保留主J峰
MIN_PEAK_HEIGHT = 15.0      # 过滤基线微小噪声峰
WINDOW_LENGTH = 125          # 每个峰值对应1s窗口
# ==============================================================================

def extract_single_peak_info(bcg_signal):
    """
    从已滤波完成的BCG信号中提取峰值索引和对应的1s窗口
    Args:
        bcg_signal: 1维数组，**已提前滤波**的BCG信号
    Returns:
        peaks: 峰值索引数组
        peak_windows: (N, 125) 二维数组，每个峰值的1s窗口
    """
    # 直接使用输入信号，不再额外滤波
    peaks, _ = find_peaks(
        bcg_signal,
        height=MIN_PEAK_HEIGHT,
        distance=PEAK_DISTANCE,
        prominence=PEAK_PROMINENCE
    )
    
    # 截取每个峰值的1s中心窗口，边界边缘填充
    half_win = WINDOW_LENGTH // 2
    peak_windows = []
    for p in peaks:
        start = p - half_win
        end = p + half_win
        if start < 0:
            window = np.pad(bcg_signal[0:end], (abs(start), 0), mode='edge')
        elif end > len(bcg_signal):
            window = np.pad(bcg_signal[start:], (0, end - len(bcg_signal)), mode='edge')
        else:
            window = bcg_signal[start:end]
        peak_windows.append(window.astype(np.float32))
    
    return peaks, np.array(peak_windows)

def batch_extract_by_split(meta_df, split, base_data_dir, output_dir):
    """按split批量处理数据"""
    split_df = meta_df[meta_df['split'] == split].reset_index(drop=True)
    if len(split_df) == 0:
        print(f"警告：{split}集没有找到样本")
        return
    
    split_output_dir = os.path.join(output_dir, split)
    os.makedirs(os.path.join(split_output_dir, 'peaks'), exist_ok=True)
    os.makedirs(os.path.join(split_output_dir, 'windows'), exist_ok=True)
    
    for _, row in tqdm(split_df.iterrows(), desc=f'提取{split}集峰值', total=len(split_df)):
        sample_id = row['sample_id']
        bcg_file_path = os.path.join(base_data_dir, row['bcg_path'])
        
        if not os.path.exists(bcg_file_path):
            print(f"警告：文件不存在，跳过 {bcg_file_path}")
            continue
        
        bcg = np.load(bcg_file_path)
        peaks, windows = extract_single_peak_info(bcg)
        
        np.save(os.path.join(split_output_dir, 'peaks', f'{sample_id}_peaks.npy'), peaks)
        np.save(os.path.join(split_output_dir, 'windows', f'{sample_id}_windows.npy'), windows)

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_data_dir = os.path.normpath(os.path.join(script_dir, '../../data/processed'))
    meta_csv_path = os.path.join(base_data_dir, 'dataset_meta.csv')
    output_base_dir = os.path.join(base_data_dir, 'peak_dataset')
    
    if not os.path.exists(meta_csv_path):
        raise FileNotFoundError(f"元数据表不存在：{meta_csv_path}")
    meta_df = pd.read_csv(meta_csv_path)
    
    required_cols = ['sample_id', 'split', 'bcg_path']
    if not all(col in meta_df.columns for col in required_cols):
        raise ValueError(f"元数据表缺少必要字段，需要包含：{required_cols}")
    
    for split in ['train', 'val', 'test']:
        batch_extract_by_split(meta_df, split, base_data_dir, output_base_dir)
    
    print(f"所有峰值提取完成，结果已保存至 {output_base_dir}")