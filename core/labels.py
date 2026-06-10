"""标注持久化: JSONL 流式读写."""
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Iterator


SCHEMA_VERSION = 1


def labels_path_for(video_name: str, labels_dir: str = "labels") -> str:
    """根据视频名生成标注文件路径, 同名视频复用同一文件."""
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(video_name).stem)
    return str(Path(labels_dir) / f"{safe}.jsonl")


def load_annotations(jsonl_path: str) -> dict[int, dict]:
    """
    加载 JSONL 标注文件, 返回 {frame_id: {x, y, visible, confidence, modified}} 的 dict.
    文件不存在返回空 dict.
    """
    out: dict[int, dict] = {}
    p = Path(jsonl_path)
    if not p.exists():
        return out
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            fid = rec.get("frame_id")
            if fid is None:
                continue
            out[int(fid)] = {
                "x": float(rec.get("x", 0.0)),
                "y": float(rec.get("y", 0.0)),
                "visible": int(rec.get("visible", 0)),
                "confidence": float(rec.get("confidence", 0.0)),
                "modified": bool(rec.get("modified", False)),
            }
    return out


def save_annotation(jsonl_path: str, frame_id: int, x: float, y: float,
                    visible: int, confidence: float = 0.0, modified: bool = False) -> None:
    """追加一条标注到 JSONL (流式, 简单可靠). 默认 modified=False (机器预标注),
    人工修时才传 True."""
    p = Path(jsonl_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "frame_id": int(frame_id),
        "x": float(x),
        "y": float(y),
        "visible": int(visible),
        "confidence": float(confidence),
        "modified": bool(modified),
    }
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def get_count(jsonl_path: str) -> tuple[int, int, int]:
    """返回 (总标注数, 可见数, 人工修改数)."""
    total, visible, modified = 0, 0, 0
    p = Path(jsonl_path)
    if not p.exists():
        return 0, 0, 0
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += 1
            if int(rec.get("visible", 0)) == 1:
                visible += 1
            if bool(rec.get("modified", False)):
                modified += 1
    return total, visible, modified
