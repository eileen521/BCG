import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedConvAE(nn.Module):
    """
    掩码卷积自编码器
    输入: (batch, 1, 125) 峰值1s窗口
    输出: (batch, 1, 125) 重建波形
    编码器输出: (batch, 32) 32维低维隐向量
    """
    def __init__(self, latent_dim=32, mask_ratio=0.3):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.latent_dim = latent_dim

        # 编码器 下采样，最后flatten为64*16
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 16, latent_dim)
        )

        self.decoder_input = nn.Linear(latent_dim, 64 * 16)

        # 解码器：反卷积还原，最后裁剪到125，彻底解决尺寸漂移
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(64, 32, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 16, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.ConvTranspose1d(16, 1, kernel_size=5, stride=2, padding=2, output_padding=1),
        )

    def generate_mask(self, x):
        batch, _, seq_len = x.shape
        mask = torch.rand(batch, 1, seq_len, device=x.device) > self.mask_ratio
        return mask.float()

    def forward(self, x, return_latent=False):
        B, C, L = x.shape
        mask = self.generate_mask(x)
        x_masked = x * mask

        latent = self.encoder(x_masked)
        recon = self.decoder_input(latent).view(-1, 64, 16)
        recon = self.decoder(recon)

        # 核心修复：不管解码器输出多长，强制裁剪回输入长度125
        recon = recon[..., :L]

        if return_latent:
            return recon, latent, mask
        return recon, mask

if __name__ == '__main__':
    model = MaskedConvAE()
    x = torch.randn(8, 1, 125)
    recon, latent, mask = model(x, return_latent=True)
    print(f"输入形状: {x.shape}")
    print(f"隐向量形状: {latent.shape}")
    print(f"重建形状: {recon.shape}")
    assert recon.size(-1) == 125, f"重建序列长度错误，得到{recon.size(-1)}，需要125"
    print("✅ 模型输入输出长度匹配125，尺寸校验通过")