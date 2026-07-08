"""
BCG-HRV 数据集过滤与预处理流水线（修复跨天时间对齐版）
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict

# ===================== 配置项 =====================
DEBUG_MODE = False  # 调试模式：打印详细中间信息

# 将当前目录加入系统路径
CURRENT_DIR = Path(__file__).resolve().parent
sys.path.append(str(CURRENT_DIR))

# 复用现有工具模块
try:
    from Preprocessing import (
        zero_phase_butter_worth_filter,
        rms_filter,
        discard_near_threshold,
        cal_valid_segment_coverage
    )
    from HRExtraction import (
        extract_temporal_domain_envelope,
        extract_spectral_domain_envelope,
        calculate_fusion_envelope
    )
except ImportError as e:
    print(f"工具模块导入失败: {e}")
    raise


# ===================== 全局常量 =====================
DAY_SECONDS = 86400  # 一天的总秒数


# ===================== 全局配置参数 =====================
class FilterConfig:
    # ---------- 路径配置 ----------
    RAW_DATA_ROOT = CURRENT_DIR.parent.parent / "data" / "raw_dataset"
    BCG_DIR = RAW_DATA_ROOT / "Bcg"
    ECG_DIR = RAW_DATA_ROOT / "Three_lead_ecg"
    HEARTBEAT_DIR = RAW_DATA_ROOT / "Heartbeat"
    DIAGNOSIS_FILE = RAW_DATA_ROOT / "Diagnosis_info" / "Overall_info.xlsx"
    
    PROCESSED_ROOT = CURRENT_DIR.parent.parent / "data" / "processed"
    NPY_SAVE_DIR = PROCESSED_ROOT / "npy_segments"
    META_SAVE_PATH = PROCESSED_ROOT / "dataset_meta.csv"
    REPORT_SAVE_DIR = PROCESSED_ROOT / "filter_report"

    # ---------- 信号参数 ----------
    BCG_LOW_CUT = 3.0    # 带通低频截止 Hz
    BCG_HIGH_CUT = 12.0  # 带通高频截止 Hz
    BCG_FS = 125          # 采样率 Hz
    FILTER_ORDER = 4      # 巴特沃斯阶数

    # ---------- RMS质控参数 ----------
    RMS_WINDOW_SIZE = 200  # RMS滑动窗口大小（采样点）
    DISCARD_BUFFER_SEC = 5  # 阈值前后缓冲丢弃时长（秒）
    TAU1_COEFF = 0.25       # 下限系数：tau1 = 系数 * 全局RMS中位数
    TAU2_COEFF = 2.0        # 上限系数：tau2 = 系数 * 全局RMS中位数

    # ---------- 分段与数据增强 ----------
    MIN_SEG_DURATION_MIN = 5  # 最小有效片段时长（分钟）
    ENABLE_SLIDE_AUG = True    # 是否开启滑动窗口增强
    SLIDE_STEP_SEC = 60        # 滑动步长（秒）

    # ---------- 片段级心跳质量过滤 ----------
    MIN_NORMAL_BEAT_RATIO = 0.9  # 正常窦性心跳(N)最低占比（先放宽跑通，后续收紧）
    HR_LOW_LIMIT = 40             # 心率下限 bpm（先放宽）
    HR_HIGH_LIMIT = 120           # 心率上限 bpm（先放宽）
    MIN_BEATS_PER_SEG = 5         # 片段最少心跳数

    # ---------- 数据集划分 ----------
    SPLIT_BY_SUBJECT = True
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    RANDOM_SEED = 42

    # ---------- 导出配置 ----------
    EXPORT_ENVELOPE_FEAT = False  # 调试阶段先关闭，减少报错点
    GENERATE_REPORT = True
    LOAD_DIAGNOSIS_META = True


# ===================== 工具函数 =====================
def time_str_to_seconds(time_str) -> float:
    """增强版时间转秒，兼容纯数字、HH:MM:SS等格式"""
    if pd.isna(time_str):
        return 0.0
    time_str = str(time_str).strip()
    
    # 情况1：纯数字（直接是秒数）
    try:
        return float(time_str)
    except ValueError:
        pass
    
    # 情况2：HH:MM:SS 格式
    try:
        parts = time_str.split(":")
        if len(parts) == 3:
            h, m, s = parts
            return int(h) * 3600 + int(m) * 60 + float(s)
        elif len(parts) == 2:
            m, s = parts
            return int(m) * 60 + float(s)
    except:
        pass
    
    return 0.0


def get_all_valid_subjects(config: FilterConfig) -> List[str]:
    """扫描所有有完整数据的受试者"""
    if not config.BCG_DIR.exists():
        raise FileNotFoundError(f"BCG目录不存在: {config.BCG_DIR}")
    
    all_bcg_files = list(config.BCG_DIR.glob("Sub*_bcg.csv"))
    subject_ids = []
    
    for file in all_bcg_files:
        sub_id = file.name.replace("_bcg.csv", "")
        ecg_ok = (config.ECG_DIR / f"{sub_id}_ecg.csv").exists()
        hb_ok = (config.HEARTBEAT_DIR / f"{sub_id}_heartbeat.csv").exists()
        if ecg_ok and hb_ok:
            subject_ids.append(sub_id)
    
    subject_ids.sort()
    print(f"[受试者扫描] 共找到 {len(subject_ids)} 个有完整数据的受试者")
    return subject_ids


def load_diagnosis_meta(config: FilterConfig) -> pd.DataFrame:
    """加载诊断信息作为元数据"""
    if not config.DIAGNOSIS_FILE.exists() or not config.LOAD_DIAGNOSIS_META:
        return pd.DataFrame()
    
    df = pd.read_excel(config.DIAGNOSIS_FILE)
    df["subject_id"] = df["Idx"].apply(lambda x: f"Sub{int(x):02d}")
    return df


def compute_rms_threshold(rms_signal: np.ndarray, config: FilterConfig) -> Tuple[float, float]:
    """基于全局RMS中位数计算上下阈值，避免离床平段干扰"""
    # 去除NaN和0值
    valid_rms = rms_signal[(~np.isnan(rms_signal)) & (rms_signal > 1e-6)]
    if len(valid_rms) == 0:
        return 0.0, 0.0
    
    # 全局中位数作为基准
    med_rms = np.median(valid_rms)
    
    # 按系数生成上下阈值
    tau1 = config.TAU1_COEFF * med_rms
    tau2 = config.TAU2_COEFF * med_rms
    
    return tau1, tau2


def extract_continuous_valid_segments(discard_mask: np.ndarray, min_duration_points: int) -> List[Tuple[int, int]]:
    """根据丢弃掩码切割连续有效片段"""
    valid_mask = ~discard_mask & (~np.isnan(discard_mask))
    diff = np.diff(np.concatenate([[0], valid_mask.astype(int), [0]]))
    start_indices = np.where(diff == 1)[0]
    end_indices = np.where(diff == -1)[0]
    
    valid_segments = []
    for s, e in zip(start_indices, end_indices):
        if e - s >= min_duration_points:
            valid_segments.append((int(s), int(e)))
    
    return valid_segments


def slide_window_split(seg_start: int, seg_end: int, window_points: int, step_points: int) -> List[Tuple[int, int]]:
    """滑动窗口切分"""
    windows = []
    current_start = seg_start
    while current_start + window_points <= seg_end:
        windows.append((current_start, current_start + window_points))
        current_start += step_points
    return windows


def check_segment_beat_quality(
    heartbeat_df: pd.DataFrame,
    start_time: float,
    end_time: float,
    config: FilterConfig,
    debug: bool = False
) -> Tuple[bool, float, float, int]:
    """
    检查片段心跳质量，修复跨天时间对齐问题
    支持BCG连续时间与心跳当天秒数的匹配
    """
    # ========== 核心修复：跨天时间转换 ==========
    # 将BCG连续时间转换为当天秒数，处理跨零点
    start_mod = start_time % DAY_SECONDS
    end_mod = end_time % DAY_SECONDS
    
    # 筛选时间段内的心跳（处理跨天情况）
    if start_mod < end_mod:
        # 同一天内，正常筛选
        mask = (heartbeat_df["time_sec"] >= start_mod) & (heartbeat_df["time_sec"] < end_mod)
    else:
        # 跨零点，拆分两个时间段合并
        mask = (heartbeat_df["time_sec"] >= start_mod) | (heartbeat_df["time_sec"] < end_mod)
    
    seg_beats = heartbeat_df[mask]
    total_beats = len(seg_beats)
    
    if debug:
        print(f"    窗口原始时间: [{start_time:.1f}, {end_time:.1f}] 秒")
        print(f"    转换后当天时间: [{start_mod:.1f}, {end_mod:.1f}] 秒 (跨天: {start_mod > end_mod})")
        print(f"    匹配心跳数: {total_beats}")
    
    if total_beats < config.MIN_BEATS_PER_SEG:
        if debug:
            print(f"    心跳数不足：{total_beats} < {config.MIN_BEATS_PER_SEG}")
        return False, 0.0, 0.0, total_beats
    
    # 统计正常窦性心跳(N)
    normal_mask = seg_beats["Beat Symbol"].str.strip().str.upper().isin(["N", "NORMAL", "SINUS"])
    normal_count = int(normal_mask.sum())
    normal_ratio = normal_count / total_beats
    
    if normal_ratio < config.MIN_NORMAL_BEAT_RATIO:
        if debug:
            print(f"    正常心跳占比不足：{normal_ratio:.2%} < {config.MIN_NORMAL_BEAT_RATIO:.2%}")
        return False, 0.0, normal_ratio, total_beats
    
    # 计算平均心率（自动适配RR单位）
    rr_values = seg_beats.loc[normal_mask, "RR Interval"].dropna().values
    if len(rr_values) < 3:
        # RR数据不足，用心跳数估算
        duration_min = (end_time - start_time) / 60
        mean_hr = normal_count / duration_min
    else:
        mean_rr = np.mean(rr_values)
        # 自动判断单位：平均RR > 10 则为毫秒，否则为秒
        if mean_rr > 10:
            mean_hr = 60 * 1000 / mean_rr
        else:
            mean_hr = 60 / mean_rr
    
    # 心率范围校验
    if mean_hr < config.HR_LOW_LIMIT or mean_hr > config.HR_HIGH_LIMIT:
        if debug:
            print(f"    心率异常：{mean_hr:.1f} bpm，超出范围[{config.HR_LOW_LIMIT}, {config.HR_HIGH_LIMIT}]")
        return False, mean_hr, normal_ratio, total_beats
    
    if debug:
        print(f"    校验通过：平均心率 {mean_hr:.1f} bpm，正常心跳占比 {normal_ratio:.2%}")
    
    return True, float(mean_hr), float(normal_ratio), total_beats


def split_dataset_by_subject(subject_ids: List[str], config: FilterConfig) -> Dict[str, List[str]]:
    """按受试者划分数据集，避免数据泄露"""
    np.random.seed(config.RANDOM_SEED)
    ids_shuffled = np.random.permutation(subject_ids)
    
    n_total = len(ids_shuffled)
    n_train = int(n_total * config.TRAIN_RATIO)
    n_val = int(n_total * config.VAL_RATIO)
    
    split_result = {
        "train": list(ids_shuffled[:n_train]),
        "val": list(ids_shuffled[n_train:n_train+n_val]),
        "test": list(ids_shuffled[n_train+n_val:])
    }
    
    print(f"\n[数据集划分] 训练集:{len(split_result['train'])}人 | 验证集:{len(split_result['val'])}人 | 测试集:{len(split_result['test'])}人")
    return split_result


# ===================== 核心处理流水线 =====================
def process_single_subject(
    subject_id: str,
    subject_split: str,
    config: FilterConfig,
    diagnosis_df: pd.DataFrame
) -> Tuple[List[Dict], Dict]:
    """处理单个受试者的完整流程"""
    stats = {
        "subject_id": subject_id,
        "split": subject_split,
        "diagnosis": "",
        "total_duration_min": 0.0,
        "valid_coverage": 0.0,
        "raw_valid_segments": 0,
        "total_slide_windows": 0,
        "final_valid_samples": 0,
        "filter_fail_reason": ""
    }
    sample_list = []
    
    # 补充诊断信息
    if not diagnosis_df.empty and subject_id in diagnosis_df["subject_id"].values:
        sub_diag = diagnosis_df[diagnosis_df["subject_id"] == subject_id].iloc[0]
        stats["diagnosis"] = str(sub_diag.get("Conclusion", ""))[:200]
    
    # ========== 1. 读取BCG数据 ==========
    bcg_file = config.BCG_DIR / f"{subject_id}_bcg.csv"
    try:
        # 先读取前5行判断是否有表头
        test_df = pd.read_csv(bcg_file, nrows=5, header=None, low_memory=False)
        has_header = False
        try:
            float(test_df.iloc[0, 1])
        except (ValueError, TypeError):
            has_header = True
        
        if has_header:
            bcg_raw_df = pd.read_csv(bcg_file, low_memory=False)
            time_col = bcg_raw_df.columns[0]
            signal_col = bcg_raw_df.columns[1]
        else:
            bcg_raw_df = pd.read_csv(bcg_file, header=None, low_memory=False)
            time_col = 0
            signal_col = 1
        
        # 强制转换信号为浮点型，异常值设为NaN
        bcg_signal = pd.to_numeric(bcg_raw_df[signal_col], errors="coerce").values
        bcg_time_str = bcg_raw_df[time_col].astype(str).values
        
        # 去除全空行
        valid_mask = ~np.isnan(bcg_signal)
        bcg_signal = bcg_signal[valid_mask]
        bcg_time_str = bcg_time_str[valid_mask]
        
        if len(bcg_signal) == 0:
            stats["filter_fail_reason"] = "BCG信号全为空"
            return sample_list, stats
        
        # 计算起始时间和总时长
        bcg_start_time = time_str_to_seconds(bcg_time_str[0])
        total_duration = len(bcg_signal) / config.BCG_FS
        stats["total_duration_min"] = round(total_duration / 60, 2)
        
        if DEBUG_MODE:
            print(f"  [调试] BCG读取成功：{len(bcg_signal)}点 | 时长{total_duration/60:.1f}分钟 | 起始时间{bcg_start_time:.1f}秒")
            print(f"  [调试] 信号范围：[{np.nanmin(bcg_signal):.1f}, {np.nanmax(bcg_signal):.1f}] | 中位数{np.nanmedian(bcg_signal):.1f}")
    
    except Exception as e:
        stats["filter_fail_reason"] = f"BCG读取失败: {str(e)}"
        if DEBUG_MODE:
            print(f"  [调试] BCG读取报错：{e}")
        return sample_list, stats
    
    # ========== 2. 带通滤波 ==========
    try:
        bcg_filtered = zero_phase_butter_worth_filter(
            bcg_signal,
            low_cut=config.BCG_LOW_CUT,
            high_cut=config.BCG_HIGH_CUT,
            fs=config.BCG_FS,
            order=config.FILTER_ORDER
        )
    except Exception as e:
        stats["filter_fail_reason"] = f"滤波失败: {str(e)}"
        if DEBUG_MODE:
            print(f"  [调试] 滤波报错：{e}")
        return sample_list, stats
    
    # ========== 3. RMS质控 ==========
    try:
        rms_signal = rms_filter(bcg_filtered, window_size=config.RMS_WINDOW_SIZE)
        tau1, tau2 = compute_rms_threshold(rms_signal, config)
        
        if DEBUG_MODE:
            print(f"  [调试] RMS中位数：{np.nanmedian(rms_signal):.4f} | 阈值范围：[{tau1:.4f}, {tau2:.4f}]")
        
        discard_mask = discard_near_threshold(
            rms_signal,
            thresholds=(tau1, tau2),
            discard_seconds=config.DISCARD_BUFFER_SEC,
            fs=config.BCG_FS
        )
        
        valid_coverage = cal_valid_segment_coverage(rms_signal, (tau1, tau2))
        stats["valid_coverage"] = round(valid_coverage, 4)
        
        if DEBUG_MODE:
            print(f"  [调试] 有效信号占比：{valid_coverage:.2%}")
    
    except Exception as e:
        stats["filter_fail_reason"] = f"RMS质控失败: {str(e)}"
        if DEBUG_MODE:
            print(f"  [调试] RMS质控报错：{e}")
        return sample_list, stats
    
    # ========== 4. 切割连续有效片段 ==========
    min_seg_points = int(config.MIN_SEG_DURATION_MIN * 60 * config.BCG_FS)
    valid_segments = extract_continuous_valid_segments(discard_mask, min_seg_points)
    stats["raw_valid_segments"] = len(valid_segments)
    
    if DEBUG_MODE:
        print(f"  [调试] 满足长度的有效片段数：{len(valid_segments)}")
    
    if len(valid_segments) == 0:
        stats["filter_fail_reason"] = "无满足长度要求的有效信号片段"
        return sample_list, stats
    
    # ========== 5. 读取心跳标签 ==========
    heartbeat_file = config.HEARTBEAT_DIR / f"{subject_id}_heartbeat.csv"
    try:
        # 自动判断表头
        hb_test = pd.read_csv(heartbeat_file, nrows=5, header=None, low_memory=False)
        hb_has_header = False
        try:
            float(hb_test.iloc[0, 0])
        except (ValueError, TypeError):
            hb_has_header = True
        
        if hb_has_header:
            heartbeat_df = pd.read_csv(heartbeat_file, low_memory=False)
        else:
            heartbeat_df = pd.read_csv(heartbeat_file, header=None, low_memory=False)
            # 默认列顺序：时间、心跳类型、RR间期
            col_map = {0: "time", 1: "Beat Symbol", 2: "RR Interval"}
            heartbeat_df = heartbeat_df.rename(columns=col_map)
        
        # 标准化列名
        heartbeat_df.columns = [c.strip() for c in heartbeat_df.columns]
        
        # 匹配时间列
        time_col = next((c for c in heartbeat_df.columns if "time" in c.lower() or "时间" in c.lower()), heartbeat_df.columns[0])
        heartbeat_df["time_sec"] = heartbeat_df[time_col].apply(time_str_to_seconds)
        
        # 匹配心跳标签列
        symbol_col = next((c for c in heartbeat_df.columns if "beat" in c.lower() or "symbol" in c.lower() or "label" in c.lower()), heartbeat_df.columns[1])
        heartbeat_df["Beat Symbol"] = heartbeat_df[symbol_col].astype(str)
        
        # 匹配RR间期列
        rr_col = None
        for c in heartbeat_df.columns:
            if "rr" in c.lower() or "interval" in c.lower() or "间期" in c.lower():
                rr_col = c
                break
        
        if rr_col is not None:
            heartbeat_df["RR Interval"] = pd.to_numeric(heartbeat_df[rr_col], errors="coerce")
        else:
            # 无RR列则用时间差计算
            heartbeat_df = heartbeat_df.sort_values("time_sec").reset_index(drop=True)
            heartbeat_df["RR Interval"] = heartbeat_df["time_sec"].diff()  # 单位：秒
        
        if DEBUG_MODE:
            print(f"  [调试] 心跳读取成功：共{len(heartbeat_df)}个心跳")
            print(f"  [调试] 标签分布：{heartbeat_df['Beat Symbol'].value_counts().head(5).to_dict()}")
            print(f"  [调试] 时间范围：[{heartbeat_df['time_sec'].min():.1f}, {heartbeat_df['time_sec'].max():.1f}]秒")
            # 打印RR均值辅助判断单位
            valid_rr = heartbeat_df["RR Interval"].dropna()
            if len(valid_rr) > 0:
                print(f"  [调试] RR均值：{np.mean(valid_rr):.3f} | 自动识别单位：{'毫秒' if np.mean(valid_rr) > 10 else '秒'}")
    
    except Exception as e:
        stats["filter_fail_reason"] = f"心跳标签读取失败: {str(e)}"
        if DEBUG_MODE:
            print(f"  [调试] 心跳读取报错：{e}")
        return sample_list, stats
    
    # ========== 6. 滑动窗口切分 + 心跳质量过滤 ==========
    window_points = int(config.MIN_SEG_DURATION_MIN * 60 * config.BCG_FS)
    step_points = int(config.SLIDE_STEP_SEC * config.BCG_FS) if config.ENABLE_SLIDE_AUG else window_points
    
    total_windows = 0
    sample_idx = 0
    print_debug = DEBUG_MODE and len(valid_segments) > 0  # 只打印第一个片段的前3个窗口
    
    for seg_idx, (seg_start, seg_end) in enumerate(valid_segments):
        windows = slide_window_split(seg_start, seg_end, window_points, step_points)
        total_windows += len(windows)
        
        for win_idx, (win_start, win_end) in enumerate(windows):
            win_start_time = bcg_start_time + win_start / config.BCG_FS
            win_end_time = bcg_start_time + win_end / config.BCG_FS
            
            # 只打印前3个窗口的调试信息
            debug_flag = print_debug and seg_idx == 0 and win_idx < 3
            
            is_valid, mean_hr, normal_ratio, total_beats = check_segment_beat_quality(
                heartbeat_df, win_start_time, win_end_time, config, debug=debug_flag
            )
            
            if not is_valid:
                continue
            
            # 提取BCG片段
            seg_bcg = bcg_filtered[win_start:win_end].copy()
            
            # 计算包络特征（可选）
            envelope_data = None
            if config.EXPORT_ENVELOPE_FEAT:
                try:
                    temporal_env = extract_temporal_domain_envelope(seg_bcg, fs=config.BCG_FS)
                    spectral_env = extract_spectral_domain_envelope(seg_bcg, fs=config.BCG_FS)
                    fusion_env = calculate_fusion_envelope(temporal_env, spectral_env)
                    envelope_data = np.vstack([temporal_env, spectral_env, fusion_env])
                except Exception as e:
                    if debug_flag:
                        print(f"    包络计算报错：{e}")
            
            # 保存npy
            sample_id = f"{subject_id}_seg{sample_idx:03d}"
            bcg_save_path = config.NPY_SAVE_DIR / f"{sample_id}_bcg.npy"
            np.save(bcg_save_path, seg_bcg)
            
            envelope_save_path = ""
            if envelope_data is not None:
                envelope_save_path = config.NPY_SAVE_DIR / f"{sample_id}_envelope.npy"
                np.save(envelope_save_path, envelope_data)
            
            # 记录元信息
            sample_info = {
                "sample_id": sample_id,
                "subject_id": subject_id,
                "split": subject_split,
                "bcg_path": str(bcg_save_path.relative_to(config.PROCESSED_ROOT)),
                "envelope_path": str(envelope_save_path.relative_to(config.PROCESSED_ROOT)) if envelope_save_path else "",
                "start_sample_idx": win_start,
                "end_sample_idx": win_end,
                "duration_sec": round((win_end - win_start) / config.BCG_FS, 2),
                "mean_hr_bpm": round(mean_hr, 2),
                "normal_beat_ratio": round(normal_ratio, 4),
                "total_beats": total_beats,
                "has_envelope": config.EXPORT_ENVELOPE_FEAT
            }
            sample_list.append(sample_info)
            sample_idx += 1
    
    stats["total_slide_windows"] = total_windows
    stats["final_valid_samples"] = len(sample_list)
    
    if len(sample_list) == 0:
        stats["filter_fail_reason"] = "所有滑动窗口未通过心跳质量校验"
    
    return sample_list, stats


# ===================== 报告生成 =====================
def generate_filter_report(all_stats: List[Dict], all_samples: List[Dict], config: FilterConfig):
    report_dir = config.REPORT_SAVE_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    
    total_subjects = len(all_stats)
    valid_subjects = sum(1 for s in all_stats if s["final_valid_samples"] > 0)
    total_samples = len(all_samples)
    
    split_count = {"train": 0, "val": 0, "test": 0}
    for s in all_samples:
        split_count[s["split"]] += 1
    
    all_hr = [s["mean_hr_bpm"] for s in all_samples if s["mean_hr_bpm"] > 0]
    all_ratio = [s["normal_beat_ratio"] for s in all_samples]
    
    overall_stats = {
        "total_subjects": total_subjects,
        "valid_subjects": valid_subjects,
        "total_valid_samples": total_samples,
        "train_samples": split_count["train"],
        "val_samples": split_count["val"],
        "test_samples": split_count["test"],
        "avg_heart_rate_bpm": round(float(np.mean(all_hr)), 2) if all_hr else 0,
        "avg_normal_beat_ratio": round(float(np.mean(all_ratio)), 4) if all_ratio else 0,
    }
    
    full_report = {"overall_statistics": overall_stats, "subject_details": all_stats}
    with open(report_dir / "filter_report_full.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2)
    
    pd.DataFrame(all_stats).to_csv(report_dir / "subject_filter_details.csv", index=False, encoding="utf-8-sig")
    
    print("\n" + "="*60)
    print("✅ 处理完成统计")
    print(f"  总受试者数：{total_subjects}")
    print(f"  有效受试者数：{valid_subjects}")
    print(f"  总有效片段数：{total_samples}")
    if all_ratio:
        print(f"  平均正常心跳占比：{np.mean(all_ratio):.2%}")
    if all_hr:
        print(f"  平均心率：{np.mean(all_hr):.1f} bpm")
    print(f"  结果保存路径：{config.PROCESSED_ROOT}")
    print("="*60)


# ===================== 主入口 =====================
def main():
    config = FilterConfig()
    
    # 创建输出目录
    config.NPY_SAVE_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORT_SAVE_DIR.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("BCG数据集过滤与预处理流水线（修复跨天对齐版）")
    print("="*60)
    
    # 1. 获取受试者列表
    subject_ids = get_all_valid_subjects(config)
    
    # 2. 加载诊断元数据
    diagnosis_df = load_diagnosis_meta(config)
    
    # 3. 划分数据集
    split_dict = split_dataset_by_subject(subject_ids, config)
    sub_to_split = {}
    for split_name, ids in split_dict.items():
        for sid in ids:
            sub_to_split[sid] = split_name
    
    # 4. 批量处理
    all_samples = []
    all_stats = []
    
    # 调试模式先处理前2个
    process_num = 2 if DEBUG_MODE else len(subject_ids)
    print(f"\n调试模式：处理前{process_num}个受试者\n")
    
    for idx in range(process_num):
        sub_id = subject_ids[idx]
        print(f"[{idx+1}/{process_num}] 处理受试者：{sub_id}")
        samples, stats = process_single_subject(sub_id, sub_to_split[sub_id], config, diagnosis_df)
        all_samples.extend(samples)
        all_stats.append(stats)
        print(f"  ✅ 有效片段数：{len(samples)} 个")
        if stats["filter_fail_reason"] and len(samples) == 0:
            print(f"  ❌ 过滤原因：{stats['filter_fail_reason']}")
        print("-"*50)
    
    # 5. 保存元数据表
    if all_samples:
        meta_df = pd.DataFrame(all_samples)
        meta_df.to_csv(config.META_SAVE_PATH, index=False, encoding="utf-8-sig")
    
    # 6. 生成报告
    if config.GENERATE_REPORT:
        generate_filter_report(all_stats, all_samples, config)


if __name__ == "__main__":
    main()