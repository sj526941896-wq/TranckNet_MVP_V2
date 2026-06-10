"""视频处理: 抽帧 + 元信息."""
from __future__ import annotations
import cv2
import os
from pathlib import Path
from dataclasses import dataclass


@dataclass
class VideoInfo:
    path: str
    fps: float
    total_frames: int
    width: int
    height: int
    duration_sec: float

    def __str__(self) -> str:
        return (
            f"{Path(self.path).name} | "
            f"{self.width}x{self.height} | "
            f"{self.fps:.1f}fps | "
            f"{self.total_frames} 帧 | "
            f"{self.duration_sec:.1f}s"
        )


def get_video_info(video_path: str) -> VideoInfo:
    """读取视频元信息."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        dur = total / fps if fps > 0 else 0.0
        return VideoInfo(
            path=video_path,
            fps=fps,
            total_frames=total,
            width=w,
            height=h,
            duration_sec=dur,
        )
    finally:
        cap.release()


def extract_frames(
    video_path: str,
    output_dir: str,
    target_fps: float = 10.0,
    max_frames: int | None = None,
    overwrite: bool = False,
) -> tuple[list[str], VideoInfo]:
    """
    从视频抽帧, 保存到 output_dir/frame_000000.jpg 格式.
    返回: (抽出的帧文件路径列表, 视频信息)
    """
    info = get_video_info(video_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    src_fps = info.fps
    if src_fps <= 0:
        src_fps = 30.0

    # 抽帧步长: 每 step 帧采一帧
    step = max(1, round(src_fps / target_fps))

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path}")

    paths: list[str] = []
    frame_idx = 0
    saved_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                fname = out / f"frame_{saved_idx:06d}.jpg"
                if overwrite or not fname.exists():
                    cv2.imwrite(str(fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                paths.append(str(fname))
                saved_idx += 1
                if max_frames is not None and saved_idx >= max_frames:
                    break
            frame_idx += 1
    finally:
        cap.release()

    return paths, info


def frame_id_from_path(path: str) -> int:
    """从 frame_000123.jpg 提取 123."""
    stem = Path(path).stem  # frame_000123
    return int(stem.split("_")[-1])
