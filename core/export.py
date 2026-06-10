"""标注导出: JSON + YOLO 格式."""
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Iterable


def export_json(annotations: dict[int, dict], video_info: dict, out_path: str) -> str:
    """
    导出为 JSON, 包含元信息.
    annotations: {frame_id: {x, y, visible, confidence, modified}}
    """
    out = {
        "schema_version": 1,
        "video": video_info,
        "frame_count": len(annotations),
        "annotations": [
            {
                "frame_id": int(fid),
                "x": float(a["x"]),
                "y": float(a["y"]),
                "visible": int(a["visible"]),
                "confidence": float(a.get("confidence", 0.0)),
                "modified": bool(a.get("modified", False)),
            }
            for fid, a in sorted(annotations.items())
        ],
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return str(p)


def export_yolo_point(annotations: dict[int, dict], video_info: dict,
                      out_dir: str) -> str:
    """
    导出 YOLO 关键点格式 (每帧一个 .txt):
    每行: class_id cx cy w h  (cx,cy 是归一化中心, w,h 是固定 0.05 模拟点大小)
    我们把 ball 当作 1 个点的 0-width 框, YOLO 训练时按 object detection 处理.
    不可见帧跳过 (不写),训练时 YOLO 视作 background.
    """
    p = Path(out_dir) / f"{Path(video_info['path']).stem}.yolo"
    p.mkdir(parents=True, exist_ok=True)
    w = int(video_info["width"])
    h = int(video_info["height"])
    written = 0
    for fid, a in sorted(annotations.items()):
        if int(a.get("visible", 0)) != 1:
            continue
        cx = float(a["x"]) / max(w, 1)
        cy = float(a["y"]) / max(h, 1)
        # 用 1% 宽高作为点的"框",实际是单点近似
        bw = 0.01
        bh = 0.01
        line = f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"
        with (p / f"frame_{int(fid):06d}.txt").open("w") as f:
            f.write(line)
        written += 1
    # 写一个 classes.txt
    with (Path(out_dir) / "classes.txt").open("w") as f:
        f.write("tennis_ball\n")
    return str(p)


def export_summary(annotations: dict[int, dict]) -> dict:
    """汇总统计, 给 UI 状态栏用."""
    total = len(annotations)
    visible = sum(1 for a in annotations.values() if int(a.get("visible", 0)) == 1)
    modified = sum(1 for a in annotations.values() if bool(a.get("modified", False)))
    return {
        "total_labeled": total,
        "visible": visible,
        "modified_by_human": modified,
        "skipped": total - visible,
    }
