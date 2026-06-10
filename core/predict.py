"""
预标注接口.

接口: PreAnnotator.predict(paths, frame_id) -> Prediction
- paths: 该视频抽出的所有帧路径列表
- frame_id: 要预测的帧索引
- 返回: Prediction(x, y, visible, confidence) - 坐标是原图像素

实现:
- MockPreAnnotator: mock 数据 (sine 曲线动点), 用来跑通 UI
- TrackNetPreAnnotator: 真实推理, 在 tracknet/preannotator.py

工厂:
- get_pre_annotator() 按 (权重是否存在) 自动选择实现
"""
from __future__ import annotations
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Optional


@dataclass
class Prediction:
    x: float          # 原图像素 x
    y: float          # 原图像素 y
    visible: int      # 1 = 检测到, 0 = 不可见
    confidence: float # 0~1


class PreAnnotator(Protocol):
    def predict(self, paths: list[str], frame_id: int) -> Prediction: ...


# ============================================================
# Mock 实现 - 用 UI 调试, 不依赖 torch
# ============================================================
class MockPreAnnotator:
    """
    Mock 预标注器: 沿正弦曲线生成会动的点, 用于 UI 调试.
    假设原图是 (H, W), 球在中央区域来回走.
    """
    def __init__(self, width: int = 1280, height: int = 720, seed: int = 42):
        self.w = width
        self.h = height
        self.rng = random.Random(seed)

    def predict(self, paths: list[str], frame_id: int) -> Prediction:
        t = frame_id * 0.05
        cx = self.w / 2
        cy = self.h / 2
        x = cx + 0.35 * self.w * math.sin(t)
        y = cy + 0.30 * self.h * math.sin(t * 1.3 + 0.7)
        if self.rng.random() < 0.05:
            return Prediction(x=0.0, y=0.0, visible=0, confidence=0.0)
        conf = max(0.4, 0.95 - 0.005 * abs(math.sin(t * 0.3)))
        return Prediction(x=x, y=y, visible=1, confidence=conf)


# ============================================================
# 工厂 - 优先用 TrackNet (如果权重存在), 否则 Mock
# ============================================================
# 默认权重路径
DEFAULT_WEIGHTS_PATH = str(
    Path(__file__).parent.parent / "tracknet" / "weights" / "track.pt"
)


def has_tracknet_weights(weights_path: str = DEFAULT_WEIGHTS_PATH) -> bool:
    """检查 TrackNet 权重是否存在且大小合理."""
    p = Path(weights_path)
    if not p.exists():
        return False
    # 至少 10MB (压缩 / 部分下载可能 10MB+)
    return p.stat().st_size > 10 * 1024 * 1024


def has_torch() -> bool:
    try:
        import torch  # noqa
        return True
    except Exception:
        # 不仅是 ImportError, torch 本身可能也有安装问题 (比如 numpy 版本冲突)
        return False


def get_pre_annotator(
    width: int = 1280,
    height: int = 720,
    weights_path: str = DEFAULT_WEIGHTS_PATH,
    force: str = "auto",  # "auto" | "mock" | "tracknet"
) -> PreAnnotator:
    """
    工厂: 返回合适的预标注器.

    force:
      - "auto"     -> 有 TrackNet 权重就用, 没有用 mock
      - "mock"     -> 强制 mock
      - "tracknet" -> 强制 TrackNet (权重不存在会抛错)
    """
    if force == "mock":
        return MockPreAnnotator(width=width, height=height)

    if force == "tracknet" or (force == "auto" and has_tracknet_weights(weights_path)):
        if not has_torch():
            raise RuntimeError(
                "需要 torch 才能用 TrackNet 预标注. "
                "请先 pip install -r requirements.txt"
            )
        # 延迟导入, 避免 mock 模式加载 torch
        from tracknet.preannotator import TrackNetPreAnnotator
        return TrackNetPreAnnotator(
            weights_path=weights_path,
            device="auto",
        )

    # fallback
    return MockPreAnnotator(width=width, height=height)
