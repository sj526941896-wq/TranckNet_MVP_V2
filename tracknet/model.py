"""
TrackNetV2 PyTorch 实现.

来源: ChgygLin/TrackNetV2-pytorch (https://github.com/ChgygLin/TrackNetV2-pytorch)
原项目用 TF2 + Keras, ChgygLin 把它转成了 PyTorch, 权重已经存在 tf2torch/track.pt (45MB).

架构:
  - Encoder: VGG16-style, 3 个 maxpool 把分辨率降到 1/8
  - Decoder: UpsamplingNearest2d + skip connections (UNet 风格)
  - 输入: (B, 9, 288, 512) = 3 帧 RGB 堆叠
  - 输出: (B, 3, 288, 512) = 每帧一张热力图 (sigmoid 后)

为什么 9 通道输入: 原作者用 3 帧上下文 (前一帧/当前帧/下一帧),
模型利用时序信息提升对模糊、遮挡的鲁棒性.
"""
from __future__ import annotations
import torch
import torch.nn as nn


class Conv(nn.Module):
    """Conv2d + ReLU + BatchNorm2d. 注意顺序是 conv -> relu -> bn (与 ChgygLin 一致)."""
    def __init__(self, in_ch: int, out_ch: int, k=(3, 3), p="same", act: bool = True):
        super().__init__()
        # padding="same" 是 PyTorch 1.10+ 的特性. 我们要求 torch>=2.0, 没问题.
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU() if act else nn.Identity()

    def forward(self, x):
        return self.bn(self.act(self.conv(x)))


class TrackNet(nn.Module):
    """TrackNetV2: 9-channel input (3 RGB frames), 3-channel output (heatmaps)."""

    def __init__(self):
        super().__init__()

        # ----- Encoder (VGG16-style) -----
        self.conv2d_1 = Conv(9, 64)
        self.conv2d_2 = Conv(64, 64)
        self.max_pooling_1 = nn.MaxPool2d(2, stride=2)

        self.conv2d_3 = Conv(64, 128)
        self.conv2d_4 = Conv(128, 128)
        self.max_pooling_2 = nn.MaxPool2d(2, stride=2)

        self.conv2d_5 = Conv(128, 256)
        self.conv2d_6 = Conv(256, 256)
        self.conv2d_7 = Conv(256, 256)
        self.max_pooling_3 = nn.MaxPool2d(2, stride=2)

        self.conv2d_8 = Conv(256, 512)
        self.conv2d_9 = Conv(512, 512)
        self.conv2d_10 = Conv(512, 512)

        # ----- Decoder (UNet-style with skip) -----
        self.up_sampling_1 = nn.UpsamplingNearest2d(scale_factor=2)
        # cat with conv2d_7 (256 ch) -> 512+256=768
        self.conv2d_11 = Conv(768, 256)
        self.conv2d_12 = Conv(256, 256)
        self.conv2d_13 = Conv(256, 256)

        self.up_sampling_2 = nn.UpsamplingNearest2d(scale_factor=2)
        # cat with conv2d_4 (128 ch) -> 256+128=384
        self.conv2d_14 = Conv(384, 128)
        self.conv2d_15 = Conv(128, 128)

        self.up_sampling_3 = nn.UpsamplingNearest2d(scale_factor=2)
        # cat with conv2d_2 (64 ch) -> 128+64=192
        self.conv2d_16 = Conv(192, 64)
        self.conv2d_17 = Conv(64, 64)

        # 最后一层: 1x1 conv, 输出 3 通道 (每帧一个热力图), 无 BN/ReLU
        self.conv2d_18 = nn.Conv2d(64, 3, kernel_size=1, padding=0)

    def forward(self, x):
        # Encoder
        x = self.conv2d_1(x)
        x1 = self.conv2d_2(x)             # skip 1 (64 ch, full res)
        x = self.max_pooling_1(x1)

        x = self.conv2d_3(x)
        x2 = self.conv2d_4(x)             # skip 2 (128 ch, 1/2 res)
        x = self.max_pooling_2(x2)

        x = self.conv2d_5(x)
        x = self.conv2d_6(x)
        x3 = self.conv2d_7(x)             # skip 3 (256 ch, 1/4 res)
        x = self.max_pooling_3(x3)

        x = self.conv2d_8(x)
        x = self.conv2d_9(x)
        x = self.conv2d_10(x)             # bottleneck (512 ch, 1/8 res)

        # Decoder
        x = self.up_sampling_1(x)
        x = torch.cat([x, x3], dim=1)     # 512+256=768
        x = self.conv2d_11(x)
        x = self.conv2d_12(x)
        x = self.conv2d_13(x)

        x = self.up_sampling_2(x)
        x = torch.cat([x, x2], dim=1)     # 256+128=384
        x = self.conv2d_14(x)
        x = self.conv2d_15(x)

        x = self.up_sampling_3(x)
        x = torch.cat([x, x1], dim=1)     # 128+64=192
        x = self.conv2d_16(x)
        x = self.conv2d_17(x)
        x = self.conv2d_18(x)

        return torch.sigmoid(x)


# 用于 self-check: 跑个 dummy forward 看 shape 对不对
if __name__ == "__main__":
    m = TrackNet()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"TrackNet: {n_params / 1e6:.2f}M params")
    dummy = torch.zeros(1, 9, 288, 512)
    out = m(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {out.shape}")
    assert out.shape == (1, 3, 288, 512), f"unexpected: {out.shape}"
    print("✅ model forward OK")
