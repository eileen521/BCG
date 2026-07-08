import numpy as np

print("main_peak_class:", np.load("data/processed/pseudo_labels/main_peak_class.npy"))
arr = np.load("data/processed/pseudo_labels/train/Sub01_seg000_windows.npy")
print("unique labels:", np.unique(arr))
print("shape:", arr.shape)