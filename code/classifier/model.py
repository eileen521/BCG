import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleClassifier(nn.Module):
    """
    多尺度峰值分类器
    三通道输入:
        ch1: 峰值1s窗口 (1, 125)
        ch2: 相邻峰值差分 (1, 80)
        ch3: 峰值前2s历史 (1, 250)
    输出: k个类别的概率
    """
    def __init__(self, num_classes=3):
        super().__init__()
        
        # 通道1特征提取
        self.ch1_encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )
        
        # 通道2特征提取
        self.ch2_encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )
        
        # 通道3特征提取
        self.ch3_encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )
        
        # 跨通道注意力融合（简化版：可学习权重加权）
        self.attention_weights = nn.Parameter(torch.ones(3) / 3)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(32 * 3, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, ch1, ch2, ch3):
        feat1 = self.ch1_encoder(ch1)
        feat2 = self.ch2_encoder(ch2)
        feat3 = self.ch3_encoder(ch3)
        
        # 注意力加权融合
        weights = F.softmax(self.attention_weights, dim=0)
        fused = weights[0] * feat1 + weights[1] * feat2 + weights[2] * feat3
        # 也可以直接拼接，这里用拼接+加权结合
        concat_feat = torch.cat([feat1, feat2, feat3], dim=1)
        
        out = self.classifier(concat_feat)
        return out

if __name__ == '__main__':
    model = MultiScaleClassifier(num_classes=3)
    ch1 = torch.randn(8, 1, 125)
    ch2 = torch.randn(8, 1, 80)
    ch3 = torch.randn(8, 1, 250)
    out = model(ch1, ch2, ch3)
    print(f"输出形状: {out.shape}")