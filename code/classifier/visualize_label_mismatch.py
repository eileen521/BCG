# 保存为: code/classifier/visualize_label_mismatch.py
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data" / "processed"
PEAK_DATASET_ROOT = DATA_ROOT / "peak_dataset"
PSEUDO_LABEL_ROOT = DATA_ROOT / "pseudo_labels"
NPY_SEGMENTS_ROOT = DATA_ROOT / "npy_segments"
OUT_DIR = ROOT / "results" / "pseudo_label_vis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 125
TOL_MS = 100
TOL_SAMPLES = int(FS * TOL_MS / 1000)

# 默认要检查的分段（(split, segment_name)）
SEGMENTS_TO_INSPECT = [
    ("train", "Sub05_seg000"),
    ("val",   "Sub03_seg153"),
    ("train", "Sub07_seg100"),
]

def detection_match(pred_peaks, gt_peaks, tol):
    matched_pred = set()
    matched_gt = set()
    for g_idx, g in enumerate(gt_peaks):
        best_idx, best_dist = -1, tol + 1
        for p_idx, p in enumerate(pred_peaks):
            if p_idx in matched_pred: continue
            d = abs(int(p) - int(g))
            if d < best_dist:
                best_dist, best_idx = d, p_idx
        if best_idx != -1 and best_dist <= tol:
            matched_pred.add(best_idx); matched_gt.add(g_idx)
    tp = len(matched_pred)
    fp = len(pred_peaks) - tp
    fn = len(gt_peaks) - tp
    precision = tp / (tp + fp) if (tp+fp)>0 else 0.0
    recall = tp / (tp + fn) if (tp+fn)>0 else 0.0
    f1 = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "matched_pred_idx": matched_pred, "matched_gt_idx": matched_gt
    }

def plot_segment(split, seg_name, save_dir):
    # 文件路径
    peak_file = PEAK_DATASET_ROOT / split / "peaks" / f"{seg_name}_peaks.npy"
    label_file = PSEUDO_LABEL_ROOT / split / f"{seg_name}_windows.npy"
    bcg_file = NPY_SEGMENTS_ROOT / f"{seg_name}_bcg.npy"
    gt_file = NPY_SEGMENTS_ROOT / f"{seg_name}_bcg_beat.npy"

    if not peak_file.exists() or not label_file.exists() or not bcg_file.exists():
        print("missing file for", split, seg_name)
        return None

    peaks = np.load(peak_file)
    labels = np.load(label_file)
    bcg = np.load(bcg_file)
    gt = np.load(gt_file) if gt_file.exists() else np.array([], dtype=int)

    if len(peaks) != len(labels):
        print("len mismatch:", split, seg_name, len(peaks), len(labels))
        return None

    pred_main = peaks[labels == 1]

    metrics = detection_match(pred_main, gt, TOL_SAMPLES)

    # compute TP/FP/FN arrays for plotting
    tp_indices = np.array([pred_main[i] for i in metrics["matched_pred_idx"]]) if metrics["matched_pred_idx"] else np.array([],dtype=int)
    fp_indices = np.setdiff1d(pred_main, tp_indices)
    matched_gt_positions = np.array([gt[i] for i in metrics["matched_gt_idx"]]) if metrics["matched_gt_idx"] else np.array([],dtype=int)
    fn_indices = np.setdiff1d(gt, matched_gt_positions)

    # plot
    fig, ax = plt.subplots(figsize=(14,3))
    x = np.arange(len(bcg))
    ax.plot(x, bcg, color="#777777", linewidth=0.8)
    ax.scatter(peaks, bcg[peaks], s=12, color="#999999", alpha=0.6, label="candidate peaks")
    if len(pred_main)>0:
        ax.scatter(pred_main, bcg[pred_main], s=28, facecolors='none', edgecolors='red', linewidths=1.2, label="pred main (label=1)")
    if len(gt)>0:
        ax.scatter(gt, bcg[gt], marker='D', s=28, color='blue', label="ground truth")
    if len(tp_indices)>0:
        ax.scatter(tp_indices, bcg[tp_indices], s=38, color='green', marker='o', label='TP')
    if len(fp_indices)>0:
        ax.scatter(fp_indices, bcg[fp_indices], s=28, color='red', marker='x', label='FP')
    if len(fn_indices)>0:
        ax.scatter(fn_indices, bcg[fn_indices], s=28, color='blue', marker='x', label='FN')

    ax.set_title(f"{split}/{seg_name}  P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1']:.3f} | gt={len(gt)} pred_main={len(pred_main)} label1_ratio={labels.mean():.3f}")
    ax.set_xlim(0, len(bcg)-1)
    ax.legend(loc='upper right', fontsize='small')
    ax.grid(alpha=0.2)
    plt.tight_layout()

    save_path = save_dir / f"{split}_{seg_name}_vis.png"
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    return {
        "split": split,
        "segment": seg_name,
        "gt_count": int(len(gt)),
        "pred_main_count": int(len(pred_main)),
        "label1_ratio": float(labels.mean()) if len(labels)>0 else 0.0,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "tp": metrics["tp"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "image_path": str(save_path)
    }

def main(segments=None):
    segments = segments or SEGMENTS_TO_INSPECT
    rows = []
    vis_dir = OUT_DIR / "segments"
    vis_dir.mkdir(parents=True, exist_ok=True)
    for split, seg in segments:
        print("Processing", split, seg)
        r = plot_segment(split, seg, vis_dir)
        if r:
            rows.append(r)
    if rows:
        df = pd.DataFrame(rows)
        out_csv = OUT_DIR / "pseudo_label_vis_summary.csv"
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print("Saved summary:", out_csv)
        print("Saved images to:", vis_dir)
    else:
        print("No results generated.")

if __name__ == "__main__":
    main()