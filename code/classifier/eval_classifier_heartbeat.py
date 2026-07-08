import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
import sys
import torch
import torch.nn as nn

# ===================== 全局配置（与训练完全对齐） =====================
# 自动定位项目根目录
ROOT = Path(__file__).parents[2]
# 采样率：与训练窗口长度对应（1s=125点）
FS = 125
# 峰值匹配容差：100ms
TOL_MS = 500
TOL_SAMPLES = int(FS * TOL_MS / 1000)
# 分类类别数
NUM_CLASSES = 2
# 主心跳峰对应的类别标签（与训练伪标签定义一致）
MAIN_PEAK_LABEL = 1

# 路径配置（严格匹配项目结构）
DATA_PROCESS = ROOT / "data" / "processed"
NPY_SEGMENTS = DATA_PROCESS / "npy_segments"
PEAK_DATASET = DATA_PROCESS / "peak_dataset"
META_CSV = DATA_PROCESS / "dataset_meta.csv"
CLASSIFIER_MODEL_PATH = ROOT / "models" / "classifier" / "peak_classifier_v1.pth"

# 输出路径
FIG_SAVE_DIR = ROOT / "results" / "peak_check_figs" / "classifier_eval"
REPORT_CSV = DATA_PROCESS / "filter_report" / "classifier_heartbeat_eval.csv"
REPORT_JSON = DATA_PROCESS / "filter_report" / "classifier_heartbeat_summary.json"

# 数据集划分
SPLITS = ["train", "val", "test"]

# 创建输出目录
for dir_path in [FIG_SAVE_DIR, REPORT_CSV.parent]:
    dir_path.mkdir(exist_ok=True, parents=True)

# ===================== 导入模型 =====================
sys.path.append(str(ROOT / "code" / "classifier"))
from model import MultiScaleClassifier

def load_classifier_model(model_path: Path, device: torch.device):
    """加载训练好的分类器，与训练参数完全一致"""
    ckpt = torch.load(model_path, map_location=device)
    model = MultiScaleClassifier(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(ckpt)
    model.eval()
    return model

# ===================== 工具函数（与训练脚本100%一致） =====================
def _crop_window(signal: np.ndarray, center: int, length: int) -> np.ndarray:
    """
    以center为中心裁剪指定长度的窗口，边界越界用边缘值填充
    完全复制训练脚本中的实现，保证预处理一致
    """
    left_half = length // 2
    right_half = length - left_half
    start = center - left_half
    end = center + right_half

    if start < 0:
        pad_width = abs(start)
        return np.pad(signal[0:end], (pad_width, 0), mode='edge').astype(np.float32)
    elif end > len(signal):
        pad_width = end - len(signal)
        return np.pad(signal[start:], (0, pad_width), mode='edge').astype(np.float32)
    else:
        return signal[start:end].astype(np.float32)

def generate_multi_scale_inputs(bcg_signal: np.ndarray, peak_positions: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    为所有峰值批量生成3个通道的输入，与训练__getitem__逻辑完全一致
    返回: ch1 (N,1,125), ch2 (N,1,80), ch3 (N,1,250)
    """
    n_peaks = len(peak_positions)
    # 预分配数组
    ch1_all = np.zeros((n_peaks, 125), dtype=np.float32)
    ch3_all = np.zeros((n_peaks, 250), dtype=np.float32)

    # 第一步：生成所有峰值的ch1和ch3
    for i, peak_pos in enumerate(peak_positions):
        # 通道1：峰值中心1s窗口 + 一阶差分
        win1 = _crop_window(bcg_signal, peak_pos, 125)
        ch1_all[i] = np.diff(win1, prepend=win1[0])

        # 通道3：峰值前2s历史窗口 + 一阶差分
        win3_center = peak_pos - 125
        win3 = _crop_window(bcg_signal, win3_center, 250)
        ch3_all[i] = np.diff(win3, prepend=win3[0])

    # 第二步：生成ch2（相邻峰值差分 + 插值到80点）
    ch2_all = np.zeros((n_peaks, 80), dtype=np.float32)
    x_interp = np.linspace(0, 124, 80)
    x_origin = np.arange(125)
    for i in range(n_peaks):
        if i == 0:
            # 第一个峰值无前序，用全零
            diff_win = np.zeros(125, dtype=np.float32)
        else:
            diff_win = ch1_all[i] - ch1_all[i-1]
        # 插值到80点
        ch2_all[i] = np.interp(x_interp, x_origin, diff_win).astype(np.float32)

    # 增加通道维度，转为张量
    ch1_tensor = torch.from_numpy(ch1_all).unsqueeze(1)
    ch2_tensor = torch.from_numpy(ch2_all).unsqueeze(1)
    ch3_tensor = torch.from_numpy(ch3_all).unsqueeze(1)

    return ch1_tensor, ch2_tensor, ch3_tensor

# ===================== 核心功能函数 =====================
def get_main_heart_peaks(bcg_signal: np.ndarray, peak_positions: np.ndarray, model: nn.Module, device: torch.device) -> np.ndarray:
    """
    对所有峰值做分类筛选，返回主心跳峰的位置
    """
    if len(peak_positions) == 0:
        return np.array([], dtype=int)

    # 生成多尺度输入
    ch1, ch2, ch3 = generate_multi_scale_inputs(bcg_signal, peak_positions)
    ch1, ch2, ch3 = ch1.to(device), ch2.to(device), ch3.to(device)

    # 模型推理
    with torch.no_grad():
        logits = model(ch1, ch2, ch3)
        pred_labels = torch.argmax(logits, dim=1).cpu().numpy()

    # 筛选主心跳峰
    main_mask = pred_labels == MAIN_PEAK_LABEL
    main_peaks = peak_positions[main_mask]
    return np.sort(main_peaks)

def load_ground_truth_peaks(seg_name: str) -> np.ndarray:
    """加载真值心跳标注（来自心跳标注文件）"""
    beat_file = NPY_SEGMENTS / f"{seg_name}_bcg_beat.npy"
    if not beat_file.exists():
        return np.array([], dtype=int)
    gt_peaks = np.load(beat_file)
    # 过滤越界点
    bcg_len = len(np.load(NPY_SEGMENTS / f"{seg_name}_bcg.npy"))
    gt_peaks = gt_peaks[(gt_peaks >= 0) & (gt_peaks < bcg_len)]
    return np.sort(gt_peaks)

def calculate_detection_metrics(pred_peaks: np.ndarray, gt_peaks: np.ndarray, tol: int) -> Dict:
    """计算检测指标：Precision、Recall、F1、TP/FP/FN"""
    if len(pred_peaks) == 0 and len(gt_peaks) == 0:
        return {
            "TP": 0, "FP": 0, "FN": 0,
            "precision": 1.0, "recall": 1.0, "f1": 1.0,
            "pred_count": 0, "gt_count": 0,
            "matched_pred_idx": [], "matched_gt_idx": []
        }

    tp = 0
    matched_pred = set()
    matched_gt = set()

    # 贪心匹配：每个真值峰找最近的预测峰
    for g_idx, g_pos in enumerate(gt_peaks):
        min_dist = tol + 1
        best_p_idx = -1
        for p_idx, p_pos in enumerate(pred_peaks):
            if p_idx in matched_pred:
                continue
            dist = abs(p_pos - g_pos)
            if dist < min_dist:
                min_dist = dist
                best_p_idx = p_idx
        if best_p_idx != -1 and min_dist <= tol:
            tp += 1
            matched_pred.add(best_p_idx)
            matched_gt.add(g_idx)

    fp = len(pred_peaks) - tp
    fn = len(gt_peaks) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "TP": tp, "FP": fp, "FN": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "pred_count": len(pred_peaks),
        "gt_count": len(gt_peaks),
        "matched_pred": [pred_peaks[i] for i in matched_pred],
        "matched_gt": [gt_peaks[i] for i in matched_gt]
    }

def calculate_ibi_metrics(pred_peaks: np.ndarray, gt_peaks: np.ndarray, tol: int) -> Dict:
    """计算IBI间期误差：MAE、RMSE（单位：采样点）"""
    det_res = calculate_detection_metrics(pred_peaks, gt_peaks, tol)
    matched_pred = np.sort(det_res["matched_pred"])
    matched_gt = np.sort(det_res["matched_gt"])

    if len(matched_pred) < 2 or len(matched_gt) < 2:
        return {"ibi_mae": np.nan, "ibi_rmse": np.nan, "valid_ibi_pairs": 0}

    pred_ibi = np.diff(matched_pred)
    gt_ibi = np.diff(matched_gt)
    min_len = min(len(pred_ibi), len(gt_ibi))
    pred_ibi = pred_ibi[:min_len]
    gt_ibi = gt_ibi[:min_len]

    err = np.abs(pred_ibi - gt_ibi)
    mae = np.mean(err)
    rmse = np.sqrt(np.mean(err ** 2))

    return {
        "ibi_mae": round(float(mae), 2),
        "ibi_rmse": round(float(rmse), 2),
        "valid_ibi_pairs": min_len
    }

def plot_comparison(split: str, seg_name: str, bcg_signal: np.ndarray, pred_main_peaks: np.ndarray, gt_peaks: np.ndarray):
    """绘制对比图：BCG信号 + 分类后主峰 + 真值标注"""
    plt.figure(figsize=(16, 4))
    x = np.arange(len(bcg_signal))
    plt.plot(x, bcg_signal, c="#666666", linewidth=0.8, label="BCG Signal")
    plt.scatter(pred_main_peaks, bcg_signal[pred_main_peaks], c="#ff3333", s=25, zorder=5, label="Classifier Main Peak")
    plt.scatter(gt_peaks, bcg_signal[gt_peaks], c="#0066ff", marker="D", s=22, zorder=4, label="Ground Truth")
    plt.title(f"Heartbeat Detection Eval | {split} | {seg_name}")
    plt.xlabel("Sample Index")
    plt.ylabel("Amplitude")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    save_path = FIG_SAVE_DIR / split
    save_path.mkdir(exist_ok=True)
    plt.savefig(save_path / f"{seg_name}_eval.png", dpi=150, bbox_inches="tight")
    plt.close()

# ===================== 主评估流程 =====================
def run_full_evaluation(draw_sample_num: int = 10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 心跳检测评估启动 ===")
    print(f"设备: {device} | 采样率: {FS}Hz | 匹配容差: {TOL_MS}ms ({TOL_SAMPLES}采样点)")
    print(f"模型路径: {CLASSIFIER_MODEL_PATH.resolve()}")

    # 1. 加载模型
    if not CLASSIFIER_MODEL_PATH.exists():
        raise FileNotFoundError(f"模型文件不存在，请先训练分类器: {CLASSIFIER_MODEL_PATH}")
    model = load_classifier_model(CLASSIFIER_MODEL_PATH, device)
    print("✅ 分类器加载成功\n")

    all_records = []
    split_summary = {}

    for split in SPLITS:
        peak_dir = PEAK_DATASET / split / "peaks"
        if not peak_dir.exists():
            print(f"⚠️  跳过 {split} 集：目录不存在 {peak_dir}")
            continue

        peak_files = list(peak_dir.glob("*_peaks.npy"))
        if len(peak_files) == 0:
            print(f"⚠️  跳过 {split} 集：无峰值文件")
            continue

        seg_names = [f.stem.replace("_peaks", "") for f in peak_files]
        print(f"\n===== 处理 {split} 集 | 共 {len(seg_names)} 个分段 =====")

        # 遍历所有分段
        for seg_name in tqdm(seg_names, desc=f"{split} 评估中"):
            # 加载数据
            bcg_path = NPY_SEGMENTS / f"{seg_name}_bcg.npy"
            peak_path = peak_dir / f"{seg_name}_peaks.npy"
            if not bcg_path.exists() or not peak_path.exists():
                continue

            bcg_signal = np.load(bcg_path)
            all_peaks = np.load(peak_path)

            # 分类筛选主心跳峰
            main_peaks = get_main_heart_peaks(bcg_signal, all_peaks, model, device)
            # 加载真值
            gt_peaks = load_ground_truth_peaks(seg_name)

            # 计算检测指标
            det_metrics = calculate_detection_metrics(main_peaks, gt_peaks, TOL_SAMPLES)
            # 计算IBI指标
            ibi_metrics = calculate_ibi_metrics(main_peaks, gt_peaks, TOL_SAMPLES)

            # 记录单条结果
            record = {
                "split": split,
                "segment_name": seg_name,
                "tol_ms": TOL_MS,
                "TP": det_metrics["TP"],
                "FP": det_metrics["FP"],
                "FN": det_metrics["FN"],
                "precision": det_metrics["precision"],
                "recall": det_metrics["recall"],
                "f1": det_metrics["f1"],
                "pred_beat_count": det_metrics["pred_count"],
                "gt_beat_count": det_metrics["gt_count"],
                "ibi_mae_sample": ibi_metrics["ibi_mae"],
                "ibi_rmse_sample": ibi_metrics["ibi_rmse"],
                "valid_ibi_pairs": ibi_metrics["valid_ibi_pairs"]
            }
            all_records.append(record)

        # 抽样绘图
        sample_segs = np.random.choice(seg_names, min(draw_sample_num, len(seg_names)), replace=False)
        print(f"绘制 {split} 集 {len(sample_segs)} 张示例图...")
        for seg_name in tqdm(sample_segs, desc=f"{split} 绘图"):
            bcg_signal = np.load(NPY_SEGMENTS / f"{seg_name}_bcg.npy")
            all_peaks = np.load(peak_dir / f"{seg_name}_peaks.npy")
            main_peaks = get_main_heart_peaks(bcg_signal, all_peaks, model, device)
            gt_peaks = load_ground_truth_peaks(seg_name)
            plot_comparison(split, seg_name, bcg_signal, main_peaks, gt_peaks)

        # 计算该划分的汇总指标
        if len(all_records) == 0:
            split_summary[split] = {"valid": False}
            continue

        split_records = [r for r in all_records if r["split"] == split]
        macro_prec = round(np.mean([r["precision"] for r in split_records]), 4)
        macro_recall = round(np.mean([r["recall"] for r in split_records]), 4)
        macro_f1 = round(np.mean([r["f1"] for r in split_records]), 4)

        # IBI平均误差（排除空值）
        ibi_mae_list = [r["ibi_mae_sample"] for r in split_records if not np.isnan(r["ibi_mae_sample"])]
        ibi_rmse_list = [r["ibi_rmse_sample"] for r in split_records if not np.isnan(r["ibi_rmse_sample"])]
        avg_ibi_mae = round(np.mean(ibi_mae_list), 2) if len(ibi_mae_list) > 0 else np.nan
        avg_ibi_rmse = round(np.mean(ibi_rmse_list), 2) if len(ibi_rmse_list) > 0 else np.nan

        total_tp = sum([r["TP"] for r in split_records])
        total_fp = sum([r["FP"] for r in split_records])
        total_fn = sum([r["FN"] for r in split_records])

        split_summary[split] = {
            "segment_count": len(split_records),
            "total_TP": total_tp,
            "total_FP": total_fp,
            "total_FN": total_fn,
            "macro_precision": macro_prec,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "avg_ibi_mae_sample": avg_ibi_mae,
            "avg_ibi_rmse_sample": avg_ibi_rmse,
            "avg_ibi_mae_ms": round(avg_ibi_mae / FS * 1000, 2) if not np.isnan(avg_ibi_mae) else np.nan,
            "avg_ibi_rmse_ms": round(avg_ibi_rmse / FS * 1000, 2) if not np.isnan(avg_ibi_rmse) else np.nan
        }

    # 3. 保存结果
    df = pd.DataFrame(all_records)
    df.to_csv(REPORT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n✅ 明细指标已保存: {REPORT_CSV.resolve()}")

    full_report = {
        "config": {
            "sampling_rate_hz": FS,
            "match_tolerance_ms": TOL_MS,
            "match_tolerance_samples": TOL_SAMPLES,
            "num_classes": NUM_CLASSES,
            "main_peak_label": MAIN_PEAK_LABEL
        },
        "split_summary": split_summary,
        "total_evaluated_segments": len(all_records)
    }
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)
    print(f"✅ 汇总报告已保存: {REPORT_JSON.resolve()}")

    # 控制台打印最终结果
    print("\n" + "="*60)
    print("📊 最终评估结果汇总")
    print("="*60)
    for split, res in split_summary.items():
        if not res.get("valid", True):
            print(f"\n{split}: 无有效数据")
            continue
        print(f"\n【{split}集】  有效分段: {res['segment_count']}")
        print(f"  检测指标:  Precision={res['macro_precision']}  Recall={res['macro_recall']}  F1={res['macro_f1']}")
        print(f"  统计总量:  TP={res['total_TP']}  FP={res['total_FP']}  FN={res['total_FN']}")
        print(f"  IBI误差:   MAE={res['avg_ibi_mae_ms']}ms  RMSE={res['avg_ibi_rmse_ms']}ms")
    print("="*60)

if __name__ == "__main__":
    run_full_evaluation(draw_sample_num=10)