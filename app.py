"""
TrackNet 网球自动标注平台 - Gradio UI 入口.

用法:
  python app.py              # 启动 UI, 默认 localhost:7860
  python app.py --port 8080  # 自定义端口
"""
from __future__ import annotations
import argparse
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np

# 让 core/ 可被导入
sys.path.insert(0, str(Path(__file__).parent))

from core.video import extract_frames, get_video_info, frame_id_from_path
from core.labels import (
    load_annotations, save_annotation,
    labels_path_for, get_count,
)
from core.predict import get_pre_annotator
from core.export import export_json, export_yolo_point, export_summary


# ============================================================
# 状态/常量
# ============================================================
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
LABELS_DIR = ROOT / "labels"
OUTPUT_DIR = ROOT / "output"

# 标注点在图上画多大 (像素半径)
POINT_RADIUS = 8
POINT_COLOR = (0, 0, 255)       # BGR 红
SKIP_TEXT_COLOR = (128, 128, 128)


# ============================================================
# 工具函数
# ============================================================
def render_frame(image_path: str, annotation: dict | None,
                 frame_id: int, total: int) -> np.ndarray:
    """在原图上画出标注点, 返回 BGR numpy."""
    img = cv2.imread(image_path)
    if img is None:
        # 占位空图
        img = np.full((480, 640, 3), 30, dtype=np.uint8)
        cv2.putText(img, f"missing: {Path(image_path).name}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        return img

    h, w = img.shape[:2]

    # 顶部信息条
    info = f"Frame {frame_id}/{max(total-1, 0)}  |  {w}x{h}"
    cv2.rectangle(img, (0, 0), (w, 28), (0, 0, 0), -1)
    cv2.putText(img, info, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)

    if annotation is None:
        # 未标注
        cv2.putText(img, "UNLABELED", (w - 130, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    else:
        vis = int(annotation.get("visible", 0))
        if vis == 1:
            x = float(annotation["x"])
            y = float(annotation["y"])
            cv2.circle(img, (int(x), int(y)), POINT_RADIUS, POINT_COLOR, -1, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), POINT_RADIUS + 2, (255, 255, 255), 1, cv2.LINE_AA)
            tag = f"({x:.0f},{y:.0f})"
            if annotation.get("modified"):
                tag += " [M]"
            cv2.putText(img, tag, (8, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, POINT_COLOR, 1, cv2.LINE_AA)
        else:
            cv2.putText(img, "SKIPPED (visible=0)", (8, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, SKIP_TEXT_COLOR, 1, cv2.LINE_AA)

    return img


# ============================================================
# 核心 actions
# ============================================================
def on_upload(video_path: str, target_fps: float, progress=gr.Progress()):
    """
    上传后: 抽帧 + 加载/初始化标注 + 跳到第 0 帧.
    返回需要更新的所有组件的值.
    """
    if not video_path:
        raise gr.Error("请先上传视频")

    try:
        progress(0, desc="读取视频信息...")
        info = get_video_info(video_path)
        video_name = Path(video_path).name

        # 抽帧目录: data/<video_stem>/
        frame_dir = DATA_DIR / Path(video_path).stem
        progress(0.05, desc=f"抽帧: {info} ...")

        paths, info = extract_frames(
            video_path, str(frame_dir), target_fps=target_fps
        )
        total = len(paths)
        if total == 0:
            raise gr.Error("抽帧结果为空,请检查视频")

        # 加载已有标注
        jsonl_path = labels_path_for(video_name, str(LABELS_DIR))
        annotations = load_annotations(jsonl_path)
        progress(0.95, desc=f"加载 {len(annotations)} 条历史标注...")

        # 准备预标注器
        annotator = get_pre_annotator(width=info.width, height=info.height)

        # 缺哪些帧需要预标注?
        missing = [i for i in range(total) if i not in annotations]

        def lazy_pre(i: int) -> dict:
            pred = annotator.predict(paths, i)
            return {
                "x": pred.x, "y": pred.y,
                "visible": pred.visible,
                "confidence": pred.confidence,
                "modified": False,
            }

        # 先给第一帧做预标注(如果有缺失),让 UI 立即有内容
        if 0 not in annotations and 0 in missing:
            annotations[0] = lazy_pre(0)
            save_annotation(jsonl_path, 0, **annotations[0])

        # 画第一帧
        cur_path = paths[0]
        rendered = render_frame(cur_path, annotations.get(0), 0, total)
        video_info_dict = {
            "path": video_path, "name": video_name,
            "fps": info.fps, "total_frames_src": info.total_frames,
            "width": info.width, "height": info.height,
            "duration_sec": info.duration_sec,
            "extracted_frames": total,
            "target_fps": target_fps,
        }
        summary = export_summary(annotations)
        status = (
            f"✅ 已抽帧 {total} 张 | 已有标注 {summary['total_labeled']} | "
            f"可见 {summary['visible']} | 人工修 {summary['modified_by_human']}"
        )

        return (
            paths,                                    # 0  state_frame_paths
            annotations,                              # 1  state_annotations
            jsonl_path,                              # 2  state_jsonl_path
            video_info_dict,                          # 3  state_video_info
            0,                                        # 4  state_frame_idx
            gr.update(value=rendered),               # 5  image
            gr.update(maximum=total - 1, value=0),    # 6  frame_slider
            f"{0}/{total - 1}",                       # 7  frame_label
            status,                                   # 8  status_top
            "",                                       # 9  click_info
        )
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f"处理失败: {e}")


def goto_frame(frame_idx: int, paths, annotations, video_info):
    """跳到指定帧, 缺则预标注."""
    if not paths:
        raise gr.Error("请先上传视频")
    total = len(paths)
    fid = max(0, min(int(frame_idx), total - 1))

    # 缺则预标注
    if fid not in annotations:
        annotator = get_pre_annotator(
            width=int(video_info.get("width", 1280)),
            height=int(video_info.get("height", 720)),
        )
        pred = annotator.predict(paths, fid)
        annotations[fid] = {
            "x": pred.x, "y": pred.y,
            "visible": pred.visible,
            "confidence": pred.confidence,
            "modified": False,
        }
        # 持久化
        jsonl_path = labels_path_for(
            Path(video_info.get("name", "")).name, str(LABELS_DIR)
        )
        # 实际 jsonl_path 在 state 中,这里简化:不持久化延迟标注
        # 如果在 state 里有,会在 on_save 时统一存

    rendered = render_frame(paths[fid], annotations.get(fid), fid, total)
    return (
        fid,
        gr.update(value=rendered),
        gr.update(value=fid),
        f"{fid}/{total - 1}",
    )


def on_click(image_arr, evt: gr.SelectData, edit_mode, frame_idx, paths, annotations, jsonl_path):
    """点击图: 在 edit_mode 下更新当前帧标注."""
    if not paths or frame_idx is None:
        return gr.update(), gr.update(), "", annotations
    if not edit_mode:
        return gr.update(), gr.update(), "💡 编辑模式未开,点击不会改标注", annotations

    x, y = evt.index
    fid = int(frame_idx)
    if fid not in annotations:
        annotations[fid] = {
            "x": 0.0, "y": 0.0, "visible": 1, "confidence": 0.0, "modified": False
        }
    annotations[fid].update({
        "x": float(x), "y": float(y),
        "visible": 1, "modified": True,
    })
    # 立即持久化
    save_annotation(
        jsonl_path, fid,
        x=annotations[fid]["x"], y=annotations[fid]["y"],
        visible=1, confidence=annotations[fid].get("confidence", 0.0),
        modified=True,
    )
    total = len(paths)
    rendered = render_frame(paths[fid], annotations[fid], fid, total)
    summary = export_summary(annotations)
    status = (
        f"✅ 标注 fid={fid} -> ({x:.0f},{y:.0f}) | "
        f"总 {summary['total_labeled']} | 可见 {summary['visible']} | "
        f"人工 {summary['modified_by_human']}"
    )
    return gr.update(value=rendered), gr.update(value=status), status, annotations


def mark_skip(frame_idx, paths, annotations, jsonl_path):
    """标记当前帧 visible=0."""
    if not paths or frame_idx is None:
        return gr.update(), gr.update(), annotations
    fid = int(frame_idx)
    if fid not in annotations:
        annotations[fid] = {
            "x": 0.0, "y": 0.0, "visible": 0, "confidence": 0.0, "modified": True
        }
    else:
        annotations[fid].update({"visible": 0, "modified": True})
    save_annotation(
        jsonl_path, fid,
        x=0.0, y=0.0, visible=0, confidence=0.0, modified=True,
    )
    total = len(paths)
    rendered = render_frame(paths[fid], annotations[fid], fid, total)
    return gr.update(value=rendered), gr.update(value=f"⏭️  fid={fid} 标为不可见"), annotations


def mark_visible(frame_idx, paths, annotations, jsonl_path):
    """恢复当前帧 visible=1 (用上次预标注位置)."""
    if not paths or frame_idx is None:
        return gr.update(), gr.update(), annotations
    fid = int(frame_idx)
    if fid in annotations:
        annotations[fid]["visible"] = 1
        annotations[fid]["modified"] = True
        save_annotation(
            jsonl_path, fid,
            x=annotations[fid]["x"], y=annotations[fid]["y"],
            visible=1, confidence=annotations[fid].get("confidence", 0.0),
            modified=True,
        )
    total = len(paths)
    rendered = render_frame(paths[fid], annotations.get(fid), fid, total)
    return gr.update(value=rendered), gr.update(value=f"👁️  fid={fid} 恢复可见"), annotations


def do_export(annotations, video_info, fmt: str):
    """导出标注."""
    if not annotations or not video_info:
        return "❌ 无标注可导出", ""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(video_info["path"]).stem
    if fmt == "json":
        out = OUTPUT_DIR / f"{stem}.json"
        path = export_json(annotations, video_info, str(out))
    elif fmt == "yolo":
        out = OUTPUT_DIR / f"{stem}_yolo"
        path = export_yolo_point(annotations, video_info, str(out))
    else:
        return f"❌ 未知格式: {fmt}", ""
    summary = export_summary(annotations)
    msg = (
        f"✅ 导出完成: {path}\n"
        f"   总 {summary['total_labeled']} | 可见 {summary['visible']} | "
        f"跳过 {summary['skipped']} | 人工修 {summary['modified_by_human']}"
    )
    return msg, path


def bulk_preannotate(paths, annotations, video_info, jsonl_path, progress=gr.Progress()):
    """
    批量预标注: 对所有未标注帧跑预标注器, 写 JSONL.
    完成后返回 (更新后的 annotations, 状态信息).
    """
    if not paths:
        raise gr.Error("请先上传视频")
    if not jsonl_path:
        raise gr.Error("无 JSONL 路径, 请先上传视频")

    total = len(paths)
    missing = [i for i in range(total) if i not in annotations]
    if not missing:
        summary = export_summary(annotations)
        return annotations, f"✅ 全部 {total} 帧已标注, 无需补"

    annotator = get_pre_annotator(
        width=int(video_info.get("width", 1280)),
        height=int(video_info.get("height", 720)),
    )
    model_name = type(annotator).__name__
    progress(0, desc=f"开始批量预标注 ({model_name}), 需处理 {len(missing)} 帧...")

    step = max(1, len(missing) // 100)  # 进度条分 100 步
    new_count = 0
    try:
        for n, fid in enumerate(missing):
            pred = annotator.predict(paths, fid)
            annotations[fid] = {
                "x": pred.x, "y": pred.y,
                "visible": pred.visible,
                "confidence": pred.confidence,
                "modified": False,
            }
            # 边跑边存 (崩了不丢)
            save_annotation(
                jsonl_path, fid,
                x=pred.x, y=pred.y,
                visible=pred.visible,
                confidence=pred.confidence,
                modified=False,
            )
            new_count += 1
            if n % step == 0:
                progress(n / len(missing), desc=f"预标注 {n + 1}/{len(missing)} 帧...")
    except Exception as e:
        traceback.print_exc()
        return annotations, f"❌ 中断: {e} (已保存 {new_count} 条)"

    summary = export_summary(annotations)
    msg = (
        f"✅ 批量预标注完成: 新增 {new_count} 条 (用 {model_name})\n"
        f"   总 {summary['total_labeled']} | 可见 {summary['visible']} | "
        f"跳过 {summary['skipped']}"
    )
    progress(1.0, desc="完成")
    return annotations, msg


# ============================================================
# UI 构建
# ============================================================
def build_ui():
    with gr.Blocks(title="TrackNet 网球标注平台", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🎾 TrackNet 网球自动标注平台\n"
            "上传视频 → 抽帧 → 预标注 → 人工修正 → 导出"
        )

        # ---------- 状态 ----------
        paths_state = gr.State([])
        annotations_state = gr.State({})
        jsonl_state = gr.State("")
        video_info_state = gr.State({})
        frame_idx_state = gr.State(0)
        edit_mode_state = gr.State(False)

        # ---------- 1. 上传 + 抽帧 ----------
        with gr.Row():
            with gr.Column(scale=2):
                video_in = gr.Video(label="1. 上传网球视频 (mp4/mov/avi)", sources=["upload"])
                with gr.Row():
                    fps_slider = gr.Slider(
                        minimum=1, maximum=30, value=10, step=1,
                        label="抽帧率 (fps)"
                    )
                    max_frames_num = gr.Number(
                        value=0, label="最多抽帧数 (0=不限制)", precision=0
                    )
                start_btn = gr.Button("开始抽帧 + 加载标注", variant="primary")

            with gr.Column(scale=3):
                status_top = gr.Textbox(label="状态", interactive=False, value="等待上传...")

        # ---------- 2. 标注区 ----------
        with gr.Row():
            with gr.Column(scale=4):
                image_out = gr.Image(
                    label="当前帧 (点击图上 = 设置新位置)",
                    interactive=True, height=560,
                )
                click_info = gr.Textbox(label="点击信息", interactive=False)

            with gr.Column(scale=1):
                gr.Markdown("### 导航")
                frame_label = gr.Textbox(value="0/0", label="当前/总帧", interactive=False)
                frame_slider = gr.Slider(
                    minimum=0, maximum=0, value=0, step=1,
                    label="跳到帧", interactive=True
                )
                with gr.Row():
                    prev_btn = gr.Button("◀ 上一帧")
                    next_btn = gr.Button("下一帧 ▶")

                gr.Markdown("### 标注操作")
                edit_mode = gr.Checkbox(
                    value=False, label="编辑模式 (勾选后点击图生效)"
                )
                with gr.Row():
                    skip_btn = gr.Button("⏭️  标记不可见", variant="stop")
                    visible_btn = gr.Button("👁️  恢复可见")
                bulk_btn = gr.Button(
                    "⚡ 批量预标注全部未标注帧",
                    variant="primary",
                    info="对所有未标注帧跑预标注, 需要几秒到几十秒"
                )

        # ---------- 3. 导出 ----------
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 导出")
                with gr.Row():
                    export_json_btn = gr.Button("导出 JSON")
                    export_yolo_btn = gr.Button("导出 YOLO 格式")
                export_out = gr.Textbox(label="导出结果", interactive=False)
                export_file = gr.File(label="下载", interactive=False)

        # ============================================================
        # 事件绑定
        # ============================================================
        start_btn.click(
            on_upload,
            inputs=[video_in, fps_slider],
            outputs=[
                paths_state, annotations_state, jsonl_state, video_info_state,
                frame_idx_state, image_out, frame_slider,
                frame_label, status_top, click_info,
            ],
        )

        # 翻帧
        def _goto_slider(v, paths, anns, vi):
            return goto_frame(v, paths, anns, vi)
        def _goto_prev(cur, paths, anns, vi):
            return goto_frame(max(int(cur) - 1, 0), paths, anns, vi)
        def _goto_next(cur, paths, anns, vi):
            return goto_frame(int(cur) + 1, paths, anns, vi)

        frame_slider.release(
            _goto_slider,
            inputs=[frame_slider, paths_state, annotations_state, video_info_state],
            outputs=[frame_idx_state, image_out, frame_slider, frame_label],
        )
        prev_btn.click(
            _goto_prev,
            inputs=[frame_idx_state, paths_state, annotations_state, video_info_state],
            outputs=[frame_idx_state, image_out, frame_slider, frame_label],
        )
        next_btn.click(
            _goto_next,
            inputs=[frame_idx_state, paths_state, annotations_state, video_info_state],
            outputs=[frame_idx_state, image_out, frame_slider, frame_label],
        )

        # 点击修标注
        image_out.select(
            on_click,
            inputs=[image_out, edit_mode, frame_idx_state, paths_state,
                    annotations_state, jsonl_state],
            outputs=[image_out, status_top, click_info, annotations_state],
        )

        skip_btn.click(
            mark_skip,
            inputs=[frame_idx_state, paths_state, annotations_state, jsonl_state],
            outputs=[image_out, status_top, annotations_state],
        )
        visible_btn.click(
            mark_visible,
            inputs=[frame_idx_state, paths_state, annotations_state, jsonl_state],
            outputs=[image_out, status_top, annotations_state],
        )

        # 导出
        def _do_json(anns, vi):
            msg, path = do_export(anns, vi, "json")
            return msg, path
        def _do_yolo(anns, vi):
            msg, path = do_export(anns, vi, "yolo")
            return msg, path

        export_json_btn.click(
            _do_json,
            inputs=[annotations_state, video_info_state],
            outputs=[export_out, export_file],
        )
        export_yolo_btn.click(
            _do_yolo,
            inputs=[annotations_state, video_info_state],
            outputs=[export_out, export_file],
        )

        # 批量预标注
        bulk_btn.click(
            bulk_preannotate,
            inputs=[paths_state, annotations_state, video_info_state, jsonl_state],
            outputs=[annotations_state, status_top],
        )

    return demo


# ============================================================
# 入口
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true",
                    help="生成 Gradio 公网链接 (调试用)")
    args = ap.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    LABELS_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    demo = build_ui()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
