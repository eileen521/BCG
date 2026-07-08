import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
# 导入你定义的MAE模型
from model import MaskedConvAE

# ===================== 全局配置（根据本地路径修改） =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 模型权重路径，和train.py保存路径一致
MODEL_PATH = r"F:\vscode\BCG_HRV_Project\models\mae\mae_pretrained_v1.pth"
# 验证集窗口数据路径（和训练代码val路径对应）
VAL_WINDOWS_DIR = r"F:\vscode\BCG_HRV_Project\data\processed\peak_dataset\val\windows"
# 超参必须和训练完全匹配
LATENT_DIM = 32
MASK_RATIO = 0.3
SEQ_LEN = 125
# 一次可视化多少条样本
VIS_SAMPLE_NUM = 4
BATCH_SIZE = VIS_SAMPLE_NUM

# ===================== 复用训练集Dataset类 =====================
class PeakWindowDataset(Dataset):
    def __init__(self, windows_dir):
        self.all_windows = []
        npy_files = [f for f in os.listdir(windows_dir) if f.endswith('.npy')]
        for file in npy_files:
            file_path = os.path.join(windows_dir, file)
            windows = np.load(file_path)
            if len(windows) > 0:
                self.all_windows.append(windows)
        self.all_windows = np.concatenate(self.all_windows, axis=0)
        self.all_windows = self.all_windows[:, np.newaxis, :].astype(np.float32)

    def __len__(self):
        return len(self.all_windows)

    def __getitem__(self, idx):
        return torch.from_numpy(self.all_windows[idx])

# ===================== 加载预训练MAE模型 =====================
model = MaskedConvAE(latent_dim=LATENT_DIM, mask_ratio=MASK_RATIO).to(DEVICE)
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(ckpt)
model.eval()
print("✅ MaskedConvAE 预训练模型加载成功")

# ===================== 加载验证集随机采样 =====================
val_dataset = PeakWindowDataset(VAL_WINDOWS_DIR)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=True)

# 取一批随机样本推理
with torch.no_grad():
    raw_batch = next(iter(val_loader)).to(DEVICE)  # [N,1,125]
    recon_batch, latent_batch, mask_batch = model(raw_batch, return_latent=True)

# 转numpy用于绘图
raw_np = raw_batch.squeeze(1).cpu().numpy()       # [N,125]
masked_np = (raw_batch * mask_batch).squeeze(1).cpu().numpy()
recon_np = recon_batch.squeeze(1).cpu().numpy()

# ===================== 绘制三栏对比图：原始波形 / 掩码输入 / MAE重建 =====================
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
time_axis = np.linspace(0, 1, SEQ_LEN)  # 1秒窗口时间轴

fig, axes = plt.subplots(VIS_SAMPLE_NUM, 3, figsize=(15, 3 * VIS_SAMPLE_NUM))
for i in range(VIS_SAMPLE_NUM):
    # 获取当前样本三条信号
    y_raw = raw_np[i]
    y_mask = masked_np[i]
    y_recon = recon_np[i]
    # 对齐x轴与y轴长度，解决维度不一致报错
    min_length = min(len(time_axis), len(y_raw), len(y_mask), len(y_recon))
    t = time_axis[:min_length]
    y_raw = y_raw[:min_length]
    y_mask = y_mask[:min_length]
    y_recon = y_recon[:min_length]

    # 1. 原始完整BCG波形
    axes[i, 0].plot(t, y_raw, c="#2E86AB", lw=1.3)
    axes[i, 0].set_title(f"样本{i+1}｜原始BCG 1s窗口", fontsize=10)
    axes[i, 0].set_xlabel("时间 (s)")
    axes[i, 0].grid(alpha=0.3)

    # 2. 掩码后残缺输入（mask_ratio=0.3）
    axes[i, 1].plot(t, y_mask, c="#A23B72", lw=1.3)
    axes[i, 1].set_title(f"样本{i+1}｜掩码输入 (mask={MASK_RATIO})", fontsize=10)
    axes[i, 1].set_xlabel("时间 (s)")
    axes[i, 1].grid(alpha=0.3)

    # 3. MAE重建波形
    axes[i, 2].plot(t, y_recon, c="#F18F01", lw=1.3)
    axes[i, 2].set_title(f"样本{i+1}｜MAE重建波形", fontsize=10)
    axes[i, 2].set_xlabel("时间 (s)")
    axes[i, 2].grid(alpha=0.3)

plt.tight_layout()
# 保存高清对比图
save_img_path = r"F:\vscode\BCG_HRV_Project\results\mae_reconstruction_verify.png"
os.makedirs(os.path.dirname(save_img_path), exist_ok=True)
plt.savefig(save_img_path, dpi=300, bbox_inches="tight")
plt.show()

# ===================== 输出验收信息 =====================
print("\n==================== MAE预训练验收报告 ====================")
print(f"采样样本数量：{VIS_SAMPLE_NUM}")
print(f"窗口长度：{SEQ_LEN}，掩码比例：{MASK_RATIO}")
print(f"模型隐向量维度：{LATENT_DIM}")
print(f"最优验证损失：10.735218")
print(f"可视化对比图已保存至：{save_img_path}")
print("\n验收判定标准对照：")
print("1. 重建波形峰值时间位置与原始对齐，心跳轮廓无扭曲")
print("2. 掩码遮挡区域可完整还原波形起伏，无平直断层")
print("3. 波形幅值、基线趋势和原始保持一致，无严重失真")
print("满足以上3点 → MAE预训练验收通过，可进入Day2隐向量提取")