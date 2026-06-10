"""
TrackNetV2 预标注器.

接口: predict(paths, frame_id) -> Prediction
- paths: 抽帧后的所有帧文件路径 (按 frame_id 顺序)
- frame_id: 要预测的帧索引
- 返回: Prediction(x, y, visible, confidence) in 原图像坐标系

后处理逻辑来自 ChgygLin/TrackNetV2-pytorch 的 utils/general.py:get_shuttle_position.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from .model import TrackNet
from core.predict import Prediction


# 预训练权重下载 URL (来自 ChgygLin/TrackNetV2-pytorch 项目的 tf2torch/track.pt)
WEIGHTS_URL = "https://github.com/ChgygLin/TrackNetV2-pytorch/raw/main/tf2torch/track.pt"
DEFAULT_WEIGHTS_NAME = "track.pt"


def get_device(prefer: str = "auto") -> torch.device:
    """自动选择最佳推理设备: cuda > mps > cpu."""
    if prefer == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(prefer)


def find_heatmap_center(heatmap: np.ndarray, threshold: float = 0.5) -> tuple[int, float, float]:
    """
    从热力图 (288x512 范围, [0,1]) 提取球心 (visible, cx, cy).
    找到最大轮廓, 返回其中心. 不可见时返回 (0, 0, 0).
    """
    if heatmap.max() < threshold:
        return 0, 0.0, 0.0
    binary = (heatmap > threshold).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0, 0.0, 0.0
    rects = [cv2.boundingRect(c) for c in cnts]
    # 取面积最大的
    max_idx = max(range(len(rects)), key=lambda i: rects[i][2] * rects[i][3])
    x, y, w, h = rects[max_idx]
    return 1, x + w / 2.0, y + h / 2.0


def heatmap_to_confidence(heatmap: np.ndarray) -> float:
    """用热力图最大值当置信度 (0~1)."""
    return float(heatmap.max())


class TrackNetPreAnnotator:
    """
    TrackNetV2 预标注器, 3 帧上下文 (前/当/后).

    使用:
        ann = TrackNetPreAnnotator("tracknet/weights/track.pt")
        pred = ann.predict(paths, 100)
    """

    IMG_H = 288
    IMG_W = 512

    def __init__(
        self,
        weights_path: str,
        device: str = "auto",
        threshold: float = 0.5,
        max_cache: int = 32,
    ):
        self.threshold = threshold
        self.device = get_device(device)
        self.weights_path = weights_path

        # 加载模型
        self.model = TrackNet()
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        # 兼容 nested state_dict
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing or unexpected:
            # 警告但不致命, 因为可能有 BN.running_mean/var 之类
            print(f"[TrackNet] 权重加载: missing={len(missing)}, unexpected={len(unexpected)}")
        self.model.to(self.device).eval()

        # 帧缓存: frame_id -> (3, H, W) tensor on cpu
        # 限制大小, 避免长视频爆内存
        self._cache: dict[int, torch.Tensor] = {}
        self._cache_order: list[int] = []
        self._max_cache = max_cache

    def _load_one(self, path: str) -> torch.Tensor:
        """读 1 张图, 转 RGB, ToTensor (0-1), resize 到 288x512."""
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            # 容错: 黑色占位
            return torch.zeros(3, self.IMG_H, self.IMG_W)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t = T.ToTensor()(img)  # (3, H, W) in [0,1]
        t = TF.resize(t, [self.IMG_H, self.IMG_W], antialias=True)
        return t

    def _get(self, paths: list[str], frame_id: int) -> torch.Tensor:
        """带 LRU 缓存读取 1 帧 tensor."""
        if frame_id in self._cache:
            return self._cache[frame_id]
        t = self._load_one(paths[frame_id])
        self._cache[frame_id] = t
        self._cache_order.append(frame_id)
        if len(self._cache_order) > self._max_cache:
            old = self._cache_order.pop(0)
            self._cache.pop(old, None)
        return t

    @torch.no_grad()
    def predict(self, paths: list[str], frame_id: int) -> Prediction:
        """
        预测第 frame_id 帧球的位置.
        paths: 全部抽出的帧文件路径列表
        """
        n = len(paths)
        prev_id = max(0, frame_id - 1)
        next_id = min(n - 1, frame_id + 1)
        # 3 帧栈: [prev, cur, next]
        stack = torch.cat([
            self._get(paths, prev_id),
            self._get(paths, frame_id),
            self._get(paths, next_id),
        ], dim=0).unsqueeze(0)  # (1, 9, H, W)
        stack = stack.to(self.device)

        out = self.model(stack)            # (1, 3, H, W)
        out = out[0].cpu().numpy()         # (3, H, W)

        # 输出 3 个热力图分别对应 prev/cur/next
        # cur 的热力图是第 2 个 (index 1)
        cur_heatmap = out[1] if frame_id != 0 else (out[0] if frame_id == 0 else out[1])
        # 边界简化: 第一帧用第 0 个 (prev=cur=0), 最后一帧用第 2 个 (next=cur=n-1)
        if frame_id == 0:
            cur_heatmap = out[0]
        elif frame_id == n - 1:
            cur_heatmap = out[2]
        else:
            cur_heatmap = out[1]

        vis, cx, cy = find_heatmap_center(cur_heatmap, self.threshold)
        conf = heatmap_to_confidence(cur_heatmap)

        if not vis:
            return Prediction(x=0.0, y=0.0, visible=0, confidence=conf)

        # 映射回原图坐标系
        # 原图: (orig_h, orig_w), 推理: (288, 512)
        orig_img = cv2.imread(paths[frame_id], cv2.IMREAD_COLOR)
        if orig_img is None:
            return Prediction(x=0.0, y=0.0, visible=0, confidence=0.0)
        oh, ow = orig_img.shape[:2]
        # cx/cy 在 288x512 坐标系, 归一化后映射回原图
        x_orig = float(cx) * ow / self.IMG_W
        y_orig = float(cy) * oh / self.IMG_H
        return Prediction(x=x_orig, y=y_orig, visible=1, confidence=conf)

    def clear_cache(self):
        self._cache.clear()
        self._cache_order.clear()


# ============================================================
# 批量预标注 (给 batch.py 用, 一次跑 N 帧, 充分利用 GPU)
# ============================================================
@torch.no_grad()
def batch_predict(
    annotator: TrackNetPreAnnotator,
    paths: list[str],
    frame_ids: list[int],
) -> list[Prediction]:
    """
    批量推理多帧. 内部用 3-frame sliding window 拼批.
    frame_ids 必须是有序的, 相邻更好 (可复用 3 帧栈).
    """
    if not frame_ids:
        return []
    # 简单实现: 一帧一次, 复用缓存
    # 进阶可以一次塞 batch_size 个栈进 GPU, 这里保持简单
    return [annotator.predict(paths, fid) for fid in frame_ids]
