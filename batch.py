"""
批量预标注 CLI - 适合在 5080 上跑长视频.

用法:
  python batch.py video.mp4 --fps 10
  python batch.py videos/ --fps 10 --device cuda
  python batch.py video.mp4 --fps 10 --output labels/
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import Iterable

# 让 core/ 可被导入
sys.path.insert(0, str(Path(__file__).parent))

from core.video import extract_frames, get_video_info
from core.labels import save_annotation, load_annotations, labels_path_for
from core.predict import get_pre_annotator, Prediction
from core.export import export_json


def process_video(
    video_path: str,
    target_fps: float = 10.0,
    output_dir: str = "labels",
    device_hint: str = "auto",
    overwrite: bool = False,
) -> dict:
    """处理单个视频: 抽帧 + 预标注 + 写 JSONL."""
    p = Path(video_path)
    if not p.exists():
        raise FileNotFoundError(video_path)

    print(f"\n[{p.name}] 读取视频信息...")
    info = get_video_info(str(p))
    print(f"  {info}")

    # 抽帧到 data/<stem>/
    frame_dir = Path("data") / p.stem
    print(f"  抽帧 @ {target_fps}fps -> {frame_dir}/")
    paths, _ = extract_frames(
        str(p), str(frame_dir), target_fps=target_fps, overwrite=overwrite
    )
    print(f"  抽出 {len(paths)} 帧")

    if not paths:
        print("  ⚠️  抽帧为空, 跳过")
        return {"video": str(p), "frames": 0, "labeled": 0}

    # 加载已有 (断点续跑)
    jsonl_path = labels_path_for(p.name, output_dir)
    existing = load_annotations(jsonl_path) if not overwrite else {}
    print(f"  已有 {len(existing)} 条标注")

    # 预标注
    annotator = get_pre_annotator(width=info.width, height=info.height)
    print(f"  预标注中...")
    new_count = 0
    for i, fpath in enumerate(paths):
        if i in existing:
            continue
        pred = annotator.predict(paths, i)
        save_annotation(
            jsonl_path, i,
            x=pred.x, y=pred.y,
            visible=pred.visible,
            confidence=pred.confidence,
            modified=False,
        )
        new_count += 1
        if (i + 1) % 200 == 0:
            print(f"    {i + 1}/{len(paths)}", flush=True)

    print(f"  ✅ 新增 {new_count} 条 | 总 {len(existing) + new_count} 条 -> {jsonl_path}")
    return {
        "video": str(p),
        "frames": len(paths),
        "labeled": len(existing) + new_count,
        "jsonl": jsonl_path,
    }


def iter_videos(paths: Iterable[str]) -> Iterable[Path]:
    for p in paths:
        pp = Path(p)
        if pp.is_dir():
            yield from sorted(pp.glob("**/*.mp4"))
            yield from sorted(pp.glob("**/*.mov"))
            yield from sorted(pp.glob("**/*.avi"))
        elif pp.is_file():
            yield pp
        else:
            print(f"⚠️  跳过不存在: {pp}")


def main():
    ap = argparse.ArgumentParser(description="批量预标注")
    ap.add_argument("inputs", nargs="+", help="视频文件或目录")
    ap.add_argument("--fps", type=float, default=10.0, help="抽帧率")
    ap.add_argument("--output", default="labels", help="JSONL 输出目录")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--overwrite", action="store_true",
                    help="覆盖已有标注")
    ap.add_argument("--export-json", action="store_true",
                    help="跑完顺便导出 JSON")
    args = ap.parse_args()

    Path("data").mkdir(exist_ok=True)
    Path(args.output).mkdir(parents=True, exist_ok=True)

    results = []
    for v in iter_videos(args.inputs):
        try:
            r = process_video(
                str(v),
                target_fps=args.fps,
                output_dir=args.output,
                device_hint=args.device,
                overwrite=args.overwrite,
            )
            results.append(r)
        except Exception as e:
            print(f"❌ {v}: {e}")
            import traceback
            traceback.print_exc()

    print("\n======== 汇总 ========")
    for r in results:
        print(f"  {Path(r['video']).name}: {r.get('labeled', 0)} 条")
    print(f"共处理 {len(results)} 个视频")


if __name__ == "__main__":
    main()
