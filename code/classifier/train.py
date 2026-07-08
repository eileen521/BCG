import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from model import MultiScaleClassifier

# ===================== 训练超参数 =====================
EPOCHS = 150
LR = 1e-3
BATCH_SIZE = 64
NUM_CLASSES = 2
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# ======================================================


class PeakMultiScaleDataset(Dataset):
    """多尺度峰值分类数据集
    命名规则匹配：
        峰值文件: {prefix}_peaks.npy
        BCG文件:  {prefix}_bcg.npy
        标签文件:  {prefix}_windows.npy
    """
    def __init__(self, bcg_root, peaks_dir, labels_dir):
        # 路径存在性校验，输出绝对路径方便定位
        for dir_path, name in zip([bcg_root, peaks_dir, labels_dir], ["BCG根目录", "峰值目录", "伪标签目录"]):
            if not os.path.isdir(dir_path):
                raise FileNotFoundError(f"{name}不存在：{os.path.abspath(dir_path)}")

        # 遍历峰值目录，获取所有npy文件
        peak_files = sorted([f for f in os.listdir(peaks_dir) if f.endswith('.npy')])
        print(f"[Dataset] 峰值目录路径：{os.path.abspath(peaks_dir)}")
        print(f"[Dataset] 找到峰值npy文件：{len(peak_files)} 个")

        if len(peak_files) == 0:
            raise ValueError(f"峰值目录内没有任何.npy文件，请检查数据生成是否正确！")

        self.samples = []
        # 各类异常计数
        count_miss_bcg = 0
        count_miss_label = 0
        count_empty_peak = 0
        count_len_mismatch = 0
        count_name_invalid = 0
        count_success = 0

        for file_name in peak_files:
            # 提取文件名公共前缀 SubXX_segXXX
            if not file_name.endswith("_peaks.npy"):
                count_name_invalid += 1
                continue
            prefix = file_name[:-len("_peaks.npy")]

            # 按命名规则拼接对应BCG和标签文件
            bcg_file = f"{prefix}_bcg.npy"
            label_file = f"{prefix}_windows.npy"

            bcg_path = os.path.join(bcg_root, bcg_file)
            peak_path = os.path.join(peaks_dir, file_name)
            label_path = os.path.join(labels_dir, label_file)

            # 缺失BCG文件
            if not os.path.exists(bcg_path):
                count_miss_bcg += 1
                continue
            # 缺失伪标签文件
            if not os.path.exists(label_path):
                count_miss_label += 1
                continue

            # 加载数据并校验
            bcg = np.load(bcg_path)
            peaks = np.load(peak_path)
            labels = np.load(label_path)

            # 峰值数量与标签数量不匹配
            if len(peaks) != len(labels):
                count_len_mismatch += 1
                continue
            # 空峰值文件
            if len(peaks) == 0:
                count_empty_peak += 1
                continue

            # 展开为单个峰值样本
            for i in range(len(peaks)):
                self.samples.append((bcg, peaks[i], labels[i], i))
            
            count_success += 1

        # 打印详细统计结果
        print("="*55)
        print(f"[Dataset] 文件匹配统计：")
        print(f"  成功匹配分段：{count_success} 个")
        print(f"  命名不符合_peaks.npy格式：{count_name_invalid} 个")
        print(f"  缺失对应BCG文件：{count_miss_bcg} 个")
        print(f"  缺失对应伪标签文件：{count_miss_label} 个")
        print(f"  峰值与标签数量不匹配：{count_len_mismatch} 个")
        print(f"  空峰值文件：{count_empty_peak} 个")
        print(f"  最终有效峰值样本总数：{len(self.samples)}")
        print("="*55)

        if len(self.samples) == 0:
            raise ValueError(f"无有效样本！请根据上方统计排查对应问题。")

    def __len__(self):
        return len(self.samples)

    def _crop_window(self, signal, center, length):
        # 修复：左右半长分开计算，保证总长度严格等于length，兼容奇偶长度
        left_half = length // 2
        right_half = length - left_half
        start = center - left_half
        end = center + right_half

        if start < 0:
            # 左边界越界，左侧填充边缘值
            pad_width = abs(start)
            return np.pad(signal[0:end], (pad_width, 0), mode='edge').astype(np.float32)
        elif end > len(signal):
            # 右边界越界，右侧填充边缘值
            pad_width = end - len(signal)
            return np.pad(signal[start:], (0, pad_width), mode='edge').astype(np.float32)
        else:
            # 正常裁剪
            return signal[start:end].astype(np.float32)

    def __getitem__(self, idx):
        bcg, peak_pos, label, peak_idx = self.samples[idx]

        # 通道1：峰值点为中心的1s窗口（125个采样点），一阶差分消基线
        ch1 = self._crop_window(bcg, peak_pos, 125)
        ch1 = np.diff(ch1, prepend=ch1[0])

        # 通道2：与前一个峰值窗口的差值，插值压缩到80个点
        if peak_idx > 0:
            prev_peak = self.samples[idx-1][1]
            prev_win = self._crop_window(bcg, prev_peak, 125)
            prev_win_diff = np.diff(prev_win, prepend=prev_win[0])
            diff_win = ch1 - prev_win_diff
        else:
            diff_win = np.zeros(125, dtype=np.float32)
        # 插值到80点
        ch2 = np.interp(np.linspace(0, 124, 80), np.arange(125), diff_win).astype(np.float32)

        # 通道3：峰值前2s历史窗口（250个采样点），一阶差分
        ch3 = self._crop_window(bcg, peak_pos - 125, 250)
        ch3 = np.diff(ch3, prepend=ch3[0])

        # 增加通道维度并转为张量
        ch1 = torch.from_numpy(ch1).unsqueeze(0)
        ch2 = torch.from_numpy(ch2).unsqueeze(0)
        ch3 = torch.from_numpy(ch3).unsqueeze(0)
        label = torch.tensor(label, dtype=torch.long)

        return ch1, ch2, ch3, label


def train_classifier():
    # 自动计算项目根路径，与MAE代码逻辑完全一致
    script_path = os.path.abspath(__file__)
    script_dir = os.path.dirname(script_path)
    project_root = os.path.normpath(os.path.join(script_dir, '../../'))
    data_processed = os.path.join(project_root, "data", "processed")

    # 统一构建各数据根路径
    bcg_root = os.path.join(data_processed, "npy_segments")
    peak_dataset_root = os.path.join(data_processed, "peak_dataset")
    pseudo_labels_root = os.path.join(data_processed, "pseudo_labels")

    # 训练集与验证集路径
    train_peaks_path = os.path.join(peak_dataset_root, "train", "peaks")
    train_labels_path = os.path.join(pseudo_labels_root, "train")
    val_peaks_path = os.path.join(peak_dataset_root, "val", "peaks")
    val_labels_path = os.path.join(pseudo_labels_root, "val")

    # 模型保存路径
    model_save_path = os.path.join(project_root, "models", "classifier", "peak_classifier_v1.pth")
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    # 加载训练集
    print("===== 加载Train数据集 =====")
    train_dataset = PeakMultiScaleDataset(
        bcg_root=bcg_root,
        peaks_dir=train_peaks_path,
        labels_dir=train_labels_path
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    # 加载验证集
    print("\n===== 加载Val数据集 =====")
    val_dataset = PeakMultiScaleDataset(
        bcg_root=bcg_root,
        peaks_dir=val_peaks_path,
        labels_dir=val_labels_path
    )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 初始化模型与训练组件
    model = MultiScaleClassifier(num_classes=NUM_CLASSES).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    print(f"\n开始训练，模型保存路径：{os.path.abspath(model_save_path)}")

    for epoch in range(EPOCHS):
        # 训练阶段
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for ch1, ch2, ch3, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS} 训练'):
            ch1, ch2, ch3, labels = ch1.to(DEVICE), ch2.to(DEVICE), ch3.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            out = model(ch1, ch2, ch3)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pred = out.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += len(labels)

        train_acc = correct / total
        avg_train_loss = total_loss / len(train_loader)

        # 验证阶段
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for ch1, ch2, ch3, labels in val_loader:
                ch1, ch2, ch3, labels = ch1.to(DEVICE), ch2.to(DEVICE), ch3.to(DEVICE), labels.to(DEVICE)
                out = model(ch1, ch2, ch3)
                pred = out.argmax(dim=1)
                val_correct += (pred == labels).sum().item()
                val_total += len(labels)
        val_acc = val_correct / val_total
        scheduler.step()

        # 保存最优模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_save_path)

        # 每10轮打印一次训练信息
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS}, 训练损失: {avg_train_loss:.4f}, 训练准确率: {train_acc:.4f}, 验证准确率: {val_acc:.4f}")

    print(f"\n分类器训练完成，最优验证准确率: {best_val_acc:.4f}")
    print(f"模型已保存至: {os.path.abspath(model_save_path)}")


if __name__ == '__main__':
    train_classifier()