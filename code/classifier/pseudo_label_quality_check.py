import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data" / "processed"
PEAK_DATASET_ROOT = DATA_ROOT / "peak_dataset"
PSEUDO_LABEL_ROOT = DATA_ROOT / "pseudo_labels"
NPY_SEGMENTS_ROOT = DATA_ROOT / "npy_segments"
OUTPUT_CSV = DATA_ROOT / "filter_report" / "pseudo_label_quality_report.csv"

TOL_MS = 100
FS = 125
TOL_SAMPLES = int(FS * TOL_MS / 1000)

SPLITS = ["train", "val", "test"]


def calculate_detection_metrics(pred_peaks, gt_peaks, tol):
    if len(pred_peaks) == 0 and len(gt_peaks) == 0:
        return 0, 0, 0, 1.0, 1.0, 1.0

    tp = 0
    matched_pred = set()
    matched_gt = set()

    for g_idx, g_pos in enumerate(gt_peaks):
        best_idx = -1
        best_dist = tol + 1
        for p_idx, p_pos in enumerate(pred_peaks):
            if p_idx in matched_pred:
                continue
            dist = abs(int(p_pos) - int(g_pos))
            if dist < best_dist:
                best_dist = dist
                best_idx = p_idx
        if best_idx != -1 and best_dist <= tol:
            tp += 1
            matched_pred.add(best_idx)
            matched_gt.add(g_idx)

    fp = len(pred_peaks) - tp
    fn = len(gt_peaks) - tp
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    return tp, fp, fn, precision, recall, f1


def inspect_split(split):
    results = []
    peak_dir = PEAK_DATASET_ROOT / split / "peaks"
    label_dir = PSEUDO_LABEL_ROOT / split

    if not peak_dir.exists():
        print(f"skip missing split: {split}")
        return results

    for peak_file in sorted(peak_dir.glob("*_peaks.npy")):
        seg_name = peak_file.stem.replace("_peaks", "")
        label_file = label_dir / f"{seg_name}_windows.npy"
        gt_file = NPY_SEGMENTS_ROOT / f"{seg_name}_bcg_beat.npy"

        if not label_file.exists():
            continue
        if not gt_file.exists():
            continue

        peaks = np.load(peak_file)
        labels = np.load(label_file)
        if len(peaks) != len(labels):
            results.append({
                "split": split,
                "segment": seg_name,
                "issue": "len_mismatch",
                "peak_count": len(peaks),
                "label_count": len(labels),
            })
            continue

        gt_peaks = np.load(gt_file)
        pred_main_peaks = peaks[labels == 1]

        tp, fp, fn, precision, recall, f1 = calculate_detection_metrics(
            pred_main_peaks, gt_peaks, TOL_SAMPLES
        )

        results.append({
            "split": split,
            "segment": seg_name,
            "peak_count": len(peaks),
            "label1_count": int(np.sum(labels == 1)),
            "label1_ratio": float(np.mean(labels == 1)) if len(labels) > 0 else 0.0,
            "gt_count": len(gt_peaks),
            "pred_main_count": len(pred_main_peaks),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    return results


def main():
    all_results = []
    for split in SPLITS:
        all_results.extend(inspect_split(split))

    if not os.path.exists(OUTPUT_CSV.parent):
        OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(all_results)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved report to: {OUTPUT_CSV}")

    if df.empty:
        print("No valid records found.")
        return

    print("\nWorst segments by F1:")
    print(df.sort_values(["f1", "tp", "precision"], ascending=[True, False, False]).head(20)[
        ["split", "segment", "f1", "precision", "recall", "gt_count", "pred_main_count", "label1_ratio"]
    ].to_string(index=False))

    print("\nSegments with highest false negative count:")
    print(df.sort_values("fn", ascending=False).head(20)[
        ["split", "segment", "fn", "gt_count", "pred_main_count", "label1_ratio"]
    ].to_string(index=False))

    print("\nSegments with highest false positive count:")
    print(df.sort_values("fp", ascending=False).head(20)[
        ["split", "segment", "fp", "pred_main_count", "gt_count", "label1_ratio"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()