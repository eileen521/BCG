import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from model import MaskedConvAE
# ===================== 训练超参数 =====================
EPOCHS = 200
LR = 1e-3
BATCH_SIZE = 64
LATENT_DIM = 32
MASK_RATIO = 0.3  # 论文最优30%
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# ======================================================
class PeakWindowDataset(Dataset):
    """加载所有峰值窗口，用于MAE预训练"""
    def __init__(self, windows_dir):
        self.all_windows = []
        if not os.path.exists(windows_dir):
            raise FileNotFoundError(f"窗口目录不存在：{os.path.abspath(windows_dir)}")
        
        npy_files = [f for f in os.listdir(windows_dir) if f.endswith('.npy')]
        print(f"[Dataset] 目录 {windows_dir} 找到npy文件：{len(npy_files)} 个")
        
        for file in npy_files:
            file_path = os.path.join(windows_dir, file)
            windows = np.load(file_path)
            if len(windows) > 0:
                self.all_windows.append(windows)
            else:
                print(f"[Dataset] 跳过空窗口文件：{file}")
        
        if len(self.all_windows) == 0:
            raise ValueError(f"目录 {windows_dir} 下无有效窗口数据，全部为空文件！请重新运行peak_extraction.py生成数据")
        
        self.all_windows = np.concatenate(self.all_windows, axis=0)
        # 增加通道维度 (N, 125) → (N, 1, 125)
        self.all_windows = self.all_windows[:, np.newaxis, :].astype(np.float32)
        print(f"[Dataset] 加载完成，总窗口样本数：{len(self.all_windows)}")
    
    def __len__(self):
        return len(self.all_windows)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.all_windows[idx])

def train_mae():
    # 自动计算项目根路径，解决相对路径错误
    script_path = os.path.abspath(__file__)
    script_dir = os.path.dirname(script_path)
    project_root = os.path.normpath(os.path.join(script_dir, '../../'))
    data_processed = os.path.join(project_root, "data", "processed")
    peak_dataset_root = os.path.join(data_processed, "peak_dataset")

    train_win_path = os.path.join(peak_dataset_root, "train", "windows")
    val_win_path = os.path.join(peak_dataset_root, "val", "windows")
    model_save_path = os.path.join(project_root, "models", "mae", "mae_pretrained_v1.pth")

    # 加载训练集（只用train集训练，val/test不参与）
    print("===== 加载Train数据集 =====")
    train_dataset = PeakWindowDataset(train_win_path)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    
    print("\n===== 加载Val数据集 =====")
    val_dataset = PeakWindowDataset(val_win_path)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 初始化模型
    model = MaskedConvAE(latent_dim=LATENT_DIM, mask_ratio=MASK_RATIO).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    print(f"\n开始训练，模型保存路径：{os.path.abspath(model_save_path)}")
    for epoch in range(EPOCHS):
        # 训练
        model.train()
        total_train_loss = 0
        for batch in tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS} 训练'):
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            recon, mask = model(batch)
            # 只计算被掩码位置的重建损失（和MAE论文一致，更聚焦于修复被遮挡的部分）
            loss = criterion(recon * (1 - mask), batch * (1 - mask))
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
        
        avg_train_loss = total_train_loss / len(train_loader)
        
        # 验证
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                recon, mask = model(batch)
                loss = criterion(recon * (1 - mask), batch * (1 - mask))
                total_val_loss += loss.item()
        avg_val_loss = total_val_loss / len(val_loader)
        scheduler.step()
        
        # 保存最优模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), model_save_path)
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS}, 训练损失: {avg_train_loss:.6f}, 验证损失: {avg_val_loss:.6f}")
    
    print(f"MAE预训练完成，最优验证损失: {best_val_loss:.6f}，模型已保存至 {model_save_path}")

if __name__ == '__main__':
    train_mae()